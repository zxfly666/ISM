"""Fresh EVAL Wolff chains with the pinned historical sampler and QA checks."""

import argparse
import csv
import hashlib
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from critical_ising.stage1_data import ParentPool, inspect_parent_source, tokens_to_spins
from mslearnability import runner
from mslearnability.artifacts import replace_json
from msrope import statistics as io
from msrope2 import reference as historical
from q0 import data as qa


GROUPS = {"main": range(4), "control": range(4, 8)}


def seed_for(purpose, group, index=0):
    label = f"ms-continuation-validation-01-r2|{purpose}|{group}|{index}"
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")


def start_record(root):
    path = root / "manifests/run_start.json"
    if not path.is_file():
        now = time.time()
        runner._retain(path, {"start": now, "deadline": now + 360 * 60})
    return io.read(path)


def _seed_inventory(repo, root, native_sources):
    seeds = {int(source.seed) for values in native_sources.values() for source in values}
    files = []
    for path in sorted(repo.rglob("chain_metrics.csv")):
        if path.is_relative_to(root):
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if "seed" not in (rows.fieldnames or []):
                continue
            for row in rows:
                seeds.add(int(row["seed"]))
        files.append(str(path.relative_to(repo)))
    # The release may contain only the cropped bank and omit its native chain CSV.
    seeds.update(qa._chain_seed(historical.BASE_SEED, 512, chain) for chain in range(8))
    return seeds, files


def _plan(repo, root, native_sources):
    old_seeds, files = _seed_inventory(repo, root, native_sources)
    seeds = {}
    used = set(old_seeds)
    for group, chains in GROUPS.items():
        for chain in chains:
            offset = chain
            value = seed_for("EVAL-MC", group, offset) & 0xFFFFFFFF
            while value in used:
                offset += 8
                value = seed_for("EVAL-MC", group, offset) & 0xFFFFFFFF
            seeds[str(chain)] = {"seed": value, "sequence_index": offset}
            used.add(value)
    config_path = repo / "configs/stage0_l512_test_expanded.json"
    config = io.read(config_path)
    recipe = {key: config[key] for key in (
        "sizes", "n_chains", "n_samples_per_chain", "adaptation_sweeps",
        "pilot_cluster_steps", "pilot_rounds", "burnin_sweeps",
        "sweeps_between_samples", "save_samples", "fft_batch_size",
        "eta_fit_r_min", "eta_fit_r_max_fraction", "betas",
    )}
    expected = ([512], 4, 512, 50.0, 2.0)
    actual = tuple(recipe[k] for k in (
        "sizes", "n_chains", "n_samples_per_chain", "burnin_sweeps", "sweeps_between_samples",
    ))
    if actual != expected:
        raise ValueError("Pinned MC configuration differs")
    plan = {"seeds": seeds, "recipe": recipe, "known_historical_seeds": sorted(old_seeds),
            "historical_chain_csv": files, "recipe_sha256": io.sha(config_path),
            "min_conservative_ess": 500, "allowed_counts_per_chain": [512, 1024]}
    runner._retain(root / "manifests/eval_mc_plan.json", plan)
    return plan


def _preserved_prefix(first, extended):
    for path0, path1 in zip(first, extended, strict=True):
        with np.load(path0 / "parents.npz", allow_pickle=False) as old:
            with np.load(path1 / "parents.npz", allow_pickle=False) as new:
                if not np.array_equal(old["spins"], new["spins"][:512]):
                    raise ValueError("Extended MC chain changed its original 512 samples")
        if io.read(path0 / "sampler.json")["fixed_cluster_steps_per_gap"] != (
            io.read(path1 / "sampler.json")["fixed_cluster_steps_per_gap"]
        ):
            raise ValueError("Extended MC chain changed its production interval")


def _crop(sources, quality, seed, width):
    pool = ParentPool(sources, seed=seed)
    try:
        crops = pool.fixed_evaluation_crops(crop_size=width, seed=seed,
                                           augment_d4=False, global_spin_flip=False)
        meta = qa._crop_metadata(crops, sources)
        if len(crops.tokens) != sum(source.n_samples for source in sources):
            raise ValueError("Reference crop dropped parent identities")
        return dict(meta, spins=tokens_to_spins(crops.tokens), parent_indices=meta["parent_ids"],
                    g_chain_ids=np.array([source.chain for source in sources]),
                    g_max=np.asarray(quality["chain_g_max"], dtype=float))
    finally:
        pool.clear_cache()


def val_reference(native_sources):
    sources = list(native_sources["val"])
    seeds = seed_for("VAL-GEN-crop", "VAL")
    if len(sources) != 4 or any(s.n_samples != 512 for s in sources):
        raise ValueError("Unexpected validated VAL lineage")
    quality = {"chain_g_max": [
        float(io.read(source.path.parent / "metrics.json")["g_max"]) for source in sources
    ]}
    result = _crop(sources, quality, seeds, 64)
    result["native_val_source"] = sources
    return result


def prepare(repo, root, deadline):
    start = time.monotonic()
    result_path = root / "preflight/reference/complete.json"
    if result_path.is_file():
        complete = io.read(result_path)
        for group, entry in complete["banks"].items():
            if io.sha(root / entry["path"]) != entry["sha256"]:
                raise ValueError(f"Frozen MC bank changed: {group}")
        return complete
    paths, _, _, _, native_sources = runner.sources(repo, root)
    plan = _plan(repo, root, native_sources)
    old_hashes = {io.sha(source.path) for values in native_sources.values() for source in values}
    workers, _ = historical._worker_limit()
    state = root / "preflight/reference"
    final_sources = {}
    final_quality = {}
    seen = set()
    for count in (512, 1024):
        jobs, waiting_groups = [], {}
        for group, chains in GROUPS.items():
            if group in final_sources:
                continue
            out = f"{group}_{count}"
            config = dict(plan["recipe"], base_seed=0, n_samples_per_chain=count,
                          run_name=f"mscont_r2_{group}", output_dir=out)
            runner._retain(state / out / "run_config.json", config)
            targets = []
            for chain in chains:
                target = state / out / "samples" / f"chain_{chain:03d}"
                targets.append(target)
                seed = plan["seeds"][str(chain)]["seed"]
                if not target.is_dir():
                    stage = state / out / ".partial" / f"{target.name}_{uuid4().hex}"
                    jobs.append(dict(config=config, split=group, chain=chain, seed=seed,
                                     final_dir=str(target), staging_dir=str(stage), deadline=deadline))
            waiting_groups[group] = (config, targets)
        if not waiting_groups:
            break
        historical._run_jobs(jobs, workers, deadline, state / "progress.json")
        for group, (config, targets) in waiting_groups.items():
            sources = []
            fingerprints = []
            for chain, target in zip(GROUPS[group], targets, strict=True):
                seed = plan["seeds"][str(chain)]["seed"]
                verified = qa._verify_chain(target, config, group, chain, seed)
                path = target / "parents.npz"
                source = inspect_parent_source(path, source_run=config["run_name"], split=group)
                if (source.chain, source.seed, source.n_samples, source.length) != (chain, seed, count, 512):
                    raise ValueError("MC parent identities differ from plan")
                if io.sha(path) in old_hashes or verified["spins_sha256"] in seen:
                    raise ValueError("Unexpected MC parent reuse")
                fingerprints.append(verified["spins_sha256"])
                sources.append(source)
            if count == 1024:
                original = [state / f"{group}_512" / "samples" / p.name for p in targets]
                _preserved_prefix(original, targets)
            quality = qa._aggregate_split(state, config, targets, deadline)
            runner._retain(state / f"{group}_{count}/quality.json", quality)
            if not quality["validation"]["passed"]:
                raise qa.DataQualityError(f"Historical physical QA rejected EVAL-{group}")
            if quality["conservative_slow_ess"] < plan["min_conservative_ess"]:
                if count == 1024:
                    raise qa.DataQualityError(f"EVAL-{group} ESS failed after the allowed extension")
                runner.log("Fresh MC ESS below 500; extending all four chains", group)
                continue
            final_sources[group], final_quality[group] = sources, quality
            seen.update(fingerprints)
    banks = {}
    for group, sources in final_sources.items():
        bank = _crop(sources, final_quality[group], seed_for("EVAL-crop", group), 128)
        out = root / "reference" / f"{group}_W128.npz"
        qa._npz_once(out, **bank)
        banks[group] = {"path": str(out.relative_to(root)), "sha256": io.sha(out),
                        "ESS": final_quality[group]["conservative_slow_ess"],
                        "fields": len(bank["spins"])}
    complete = {"complete": True, "banks": banks, "seconds": time.monotonic() - start}
    replace_json(result_path, complete)
    replace_json(state / "progress.json", complete)
    return complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    record = start_record(args.root)
    print(prepare(args.repo, args.root, record["deadline"]), flush=True)


if __name__ == "__main__":
    main()
