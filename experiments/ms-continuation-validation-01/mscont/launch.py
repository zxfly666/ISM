"""Stage the audited continuation, lock its resources, and run the analysis."""

import argparse
import fcntl
import shutil
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np
from mslearnability import context, generation, runner
from mslearnability.artifacts import replace_json
from msrope import statistics as io

from . import evaluation, reference, training, validation


def _status(root, stage, **values):
    prior = root / "status.json"
    state = io.read(prior) if prior.exists() else {}
    if values.get("status") in ("running", "complete"):
        state.pop("error", None)
        state.pop("message", None)
    state.update(phase=stage, updated_epoch=time.time(), **values)
    replace_json(prior, state)
    runner.log("MS-Continuation-Validation-01", stage, values.get("status", "running"))


def _archive_fields(hist, lineage, width):
    frozen = hist / "mechanism/p3_factorial" / f"{lineage}_{'A' if width == 64 else 'N'}.npz"
    trained = hist / "evaluation/stage_c/generation" / f"medium_{lineage}_C_W{width}_E64.npz"
    first, second = io.npz(frozen), io.npz(trained)
    if not np.array_equal(first["field_ids"], second["field_ids"]) or not np.array_equal(
        first["reveal_step"], second["reveal_step"]
    ) or not np.array_equal(first["spin_uniform_sha256"], second["spin_uniform_sha256"]):
        raise ValueError("Archived HIST fields are not paired")
    return first["spins"], second["spins"]


def _pilot(repo, root, hist, test, deadline):
    out = root / "preflight/precision.json"
    if out.exists():
        return io.read(out)
    started = time.monotonic()
    ref_rows, block = evaluation._reference_draws(test, reference.seed_for("pilot-reference", "HIST"), 2000)
    ref_weights = evaluation._weights(ref_rows, len(test["spins"]))
    refs = {w: io.per_configuration_statistics(generation.center(test["spins"], w), deadline)
            for w in (64, 128)}
    means = {w: evaluation._sample_means(refs[w], ref_weights) for w in refs}
    guard_keys = set(evaluation.ABSOLUTE_LIMITS) - {evaluation.FAR_SHARED}
    pilot = {}
    for seed in runner.SEEDS:
        results = {}
        left, right = _archive_fields(hist, seed, 64)
        full = [io.compare_statistics(io.per_configuration_statistics(fields, deadline), refs[64], 64)
                for fields in (left, right)]
        gate = [all(result[key] <= evaluation.ABSOLUTE_LIMITS[key] for key in guard_keys) for result in full]
        for size in (64, 128, 256):
            keep = np.arange(len(left)).reshape(4, -1)[:, :size // 4].reshape(-1)
            rows = evaluation._generation_draws(size, reference.seed_for("pilot-W64", seed, size), 2000)
            wg = evaluation._weights(rows, size)
            paired = [evaluation._inference(io.per_configuration_statistics(fields[keep], deadline),
                                             refs[64], wg, ref_weights, means[64], 64, deadline)["metrics"]
                      for fields in (left, right)]
            difference = paired[1][evaluation.FAR_SHARED] - paired[0][evaluation.FAR_SHARED]
            low, high = np.quantile(difference[1:], [.05, .95])
            agreement = []
            for baseline, values in zip(gate, paired, strict=True):
                status = np.logical_and.reduce([values[key][1:] <= evaluation.ABSOLUTE_LIMITS[key]
                                                for key in sorted(guard_keys)])
                agreement.append(float(np.mean(status == baseline)))
            results[str(size)] = {"central_90_halfwidth": float((high - low) / 2),
                                  "gate_agreement_with_full": agreement}
        left, right = _archive_fields(hist, seed, 128)
        size = len(left)
        weights = evaluation._weights(
            evaluation._generation_draws(size, reference.seed_for("pilot-W128", seed), 2000), size)
        paired = [evaluation._inference(io.per_configuration_statistics(fields, deadline),
                                        refs[128], weights, ref_weights, means[128], 128, deadline)["metrics"]
                  for fields in (left, right)]
        precision = {}
        for key in (evaluation.FAR_SHARED, evaluation.FAR_NATIVE):
            contrast = paired[1][key] - paired[0][key]
            precision[key] = float(np.quantile(contrast[1:] - contrast[0], .95))
        pilot[str(seed)] = {"W64": results, "W128_centered_U95": precision}
    use_128 = all(row["W64"]["128"]["central_90_halfwidth"] <= .03
                  and min(row["W64"]["128"]["gate_agreement_with_full"]) >= .80 for row in pilot.values())
    result = {"n_val": 128 if use_128 else 256, "historical_only": True, "reference_block_length": block,
              "lineages": pilot, "seconds": time.monotonic() - started}
    runner._retain(out, result)
    return result


def _mc_guard(bank):
    from critical_ising.diagnostics import integrated_autocorrelation_time

    wide = io.per_configuration_statistics(bank["spins"])["G_raw"]
    core = io.per_configuration_statistics(generation.center(bank["spins"], 64))["G_raw"]
    series = ((wide[:, 17:33]).mean(1), (wide[:, 33:65]).mean(1), (core[:, 17:33]).mean(1))
    out = dict(bank)
    out["g_max"] = np.array(bank["g_max"], copy=True)
    for index, chain in enumerate(bank["g_chain_ids"]):
        rows = np.flatnonzero(bank["chain_ids"] == chain)
        rows = rows[np.argsort(bank["parent_indices"][rows])]
        for values in series:
            stat = integrated_autocorrelation_time(values[rows])
            value = stat["statistical_inefficiency"]
            if not np.isfinite(value) or value <= 0:
                raise ValueError("EVAL correlation-chain inefficiency is invalid")
            out["g_max"][index] = max(out["g_max"][index], value)
    return out


def _resource_lock(repo, root, hist, package, start, options, precision, val_bank, weights, deadline):
    path = root / "manifests/protocol_lock.json"
    code = {p.relative_to(package).as_posix(): io.sha(p)
            for p in sorted(package.rglob("*")) if p.is_file()
            and (p.suffix == ".py" or p.name in ("SPEC_ZH.md", "REPRODUCE.md"))}
    if path.exists():
        record = io.read(path)
        if record["sources"] != code or record["deadline"] != deadline:
            raise ValueError("Locked implementation or deadline differs")
        return record
    model = context.load_model(weights[f"medium_{runner.SEEDS[0]}"], "cuda")
    timed = runner._time_model_checks(model, "cuda", deadline)
    if not (timed["weights_unchanged"] and timed["context"]["bf16"]["passed"]
            and timed["context"]["fp32"]["passed"]):
        raise ValueError("Numerical or parameter immutability preflight failed")
    from .mechanism import suffix_batch

    field = runner._sample_settings(model, 128, "N", "cuda", deadline=deadline)
    reveal, uniforms, _ = generation.random_fields(128, field["field_ids"], 917107)
    restored = suffix_batch(model, field["prefix_spins"], reveal, uniforms, "cuda", deadline)
    if not np.array_equal(restored, field["spins"]):
        raise ValueError("W128 same-weight phase suffix altered the sampled field")
    lineage = runner.SEEDS[0]
    batches, _ = validation._legacy_batches(repo, lineage)
    cleaned = ((val_bank["spins"][:128].astype(np.int64) + 1) // 2)
    val_scores, _, _ = validation._score_legacy(model, batches, cleaned, "cuda", deadline)
    anchor = io.read(hist / "training" / f"medium_{lineage}_C" / "validation/00000.json")["validation_nelbo"]
    v0_error = abs(val_scores["V0"] - anchor["val_loss"])
    v1_error = abs(val_scores["V1"] - anchor["val_loss_W64"])
    if max(v0_error, v1_error) > 2e-6:
        raise ValueError(f"Historical V0/V1 parity failed: {v0_error:.8g}, {v1_error:.8g}")
    runner._retain(root / "preflight/extra_numeric_checks.json", {
        "same_weight_suffix_bitwise": True, "V0_absolute_delta": v0_error, "V1_absolute_delta": v1_error,
        "V0_V1_tolerance": 2e-6,
    })
    val_timing = validation.benchmark_validation(model, val_bank, {"device": "cuda"}, deadline)
    estimates = timed["timing"]
    w64 = max(.272, estimates["W64_A"]["seconds_per_field"])
    w128 = max(.797, estimates["W128_N"]["seconds_per_field"])
    ghost = max(.412, estimates["W64_B"]["seconds_per_field"])
    raw = max(.240, estimates["W64_R64"]["seconds_per_field"])
    refined = max(1.03, estimates["W128_F"]["seconds_per_field"])
    n_val = precision["n_val"]
    # Reserve possible C25 replay even when exact historical reuse is expected.
    train_time = options["all_rerun_training_seconds"]
    path_seconds = 14 * 128 * val_timing["seconds_per_field_full_teacher_forced"]
    traffic = 5120 * (w64 + w128) + (14 * n_val * w64)
    # The pilot includes 16 paired metric passes; allow for full candidate
    # MC/control, physical gates, reused path scoring and final output.
    analysis_reserve = max(900., (precision["seconds"] / 16.) * 75)
    components = {"P1": train_time, "P2_path": path_seconds, "P3_and_VAL_generation": traffic,
                  "statistics_diagnostics_io": analysis_reserve}
    core = sum(components.values())
    increments = {"phase_swap": 1024 * w128, "ghost": 1536 * ghost, "r64": 1536 * raw,
                  "local_joint": 150., "total_swap": 1024 * w128, "refined": 1024 * refined}
    left = deadline - time.time()
    reserve = 1800
    def fits(seconds):
        return seconds * 1.20 + reserve <= left

    if not fits(core):
        replace_json(root / "preflight/resource_rejection.json", {
            "core_seconds": core, "time_left": left, "timing": components,
            "sampler": timed, "validation": val_timing,
        })
        raise TimeoutError("P0 estimates that the mandatory tier exceeds the six-hour window")
    flags = dict.fromkeys(increments, False)
    budget = core
    for name, extra in increments.items():
        if not fits(budget + extra):
            break
        budget += extra
        flags[name] = True
    tier = "complete" if all(flags[name] for name in ("phase_swap", "ghost", "r64", "local_joint")) else "core"
    record = dict(device="cuda", n_val=n_val, draws=2000, val_path_batch_size=8,
                  reuse_c25=options["reuse_c25"], resource_tier=tier, **flags, start=start, deadline=deadline,
                  seconds_left_at_lock=left, nominal_seconds=budget, remaining_with_reserve=1.20 * budget + reserve,
                  components=components, optional_seconds=increments, sources=code,
                  sampler_preflight=timed, validation_benchmark=val_timing,
                  eval_generation_seeds={str(s): reference.seed_for("EVAL-generation", s) for s in runner.SEEDS},
                  eval_bootstrap_seeds={str(s): reference.seed_for("EVAL-generation-bootstrap", s) for s in runner.SEEDS},
                  eval_mc_main_bootstrap_seed=reference.seed_for("EVAL-MC-bootstrap", "main"),
                  eval_mc_control_bootstrap_seed=reference.seed_for("EVAL-MC-bootstrap", "control"),
                  seeds={p: {str(s): reference.seed_for(p, s) for s in runner.SEEDS}
                         for p in ("VAL-GEN", "VAL-PATH-reveal", "VAL-PATH-donor", "VAL-bootstrap")})
    fresh = set(record["eval_generation_seeds"].values()) | set(record["seeds"]["VAL-GEN"].values())
    if len(fresh) != 4 or fresh.intersection(runner.SEEDS):
        raise ValueError("VAL, EVAL or historical generation seed collision")
    runner._retain(path, record)
    return record


def _load_mc(repo, root, deadline):
    path = root / "preflight/reference/complete.json"
    pid_path = root / "reference.pid"
    if not path.exists() and pid_path.exists():
        pid = int(pid_path.read_text().strip())
        proc = Path(f"/proc/{pid}/stat")
        while not path.exists() and proc.exists():
            io.check(deadline)
            try:
                if proc.read_text().split(") ", 1)[1].startswith("Z "):
                    break
            except FileNotFoundError:
                break
            time.sleep(2)
        if not path.exists():
            raise RuntimeError("Fresh MC process stopped before QA completion; see reference.log")
    complete = reference.prepare(repo, root, deadline)
    return tuple(_mc_guard(io.npz(root / complete["banks"][key]["path"])) for key in ("main", "control"))


def run(repo, root, hist):
    package = Path(__file__).resolve().parents[1]
    initial = reference.start_record(root)
    deadline = initial["deadline"]
    with runner._exclusive(root / "run.lock"):
        if (root / "status.json").is_file() and io.read(root / "status.json").get("status") == "complete":
            return
        root.mkdir(parents=True, exist_ok=True)
        spec = root / "SPEC_ZH.md"
        for document in (spec, root / "REPRODUCE.md"):
            if not document.exists():
                shutil.copyfile(package / document.name, document)
        stage = "P0-preflight"
        try:
            _status(root, stage, status="running", complete=False, deadline_epoch=deadline)
            paths, weights, _, test_path, native_sources = runner.sources(repo, root)
            val_bank = reference.val_reference(native_sources)
            options = training.preflight_training(repo, root, hist, deadline)
            precision = _pilot(repo, root, hist, io.npz(test_path), deadline)
            eval_main, eval_control = _load_mc(repo, root, deadline)
            runner._retain(root / "preflight/eval_radial_g_max.json", {
                key: {key2: value[key2].tolist() for key2 in ("g_max", "g_chain_ids")}
                for key, value in (("main", eval_main), ("control", eval_control))
            })
            lock = _resource_lock(repo, root, hist, package, initial["start"], options, precision, val_bank, weights, deadline)
            archive = root / "source_snapshot.tar.gz"
            if not archive.exists():
                partial = root / ".source_snapshot.tar.gz.tmp"
                with tarfile.open(partial, "w:gz") as bundle:
                    for relative in lock["sources"]:
                        bundle.add(package / relative, arcname=f"mscontinuation01/{relative}", recursive=False)
                partial.replace(archive)
            runner._retain(root / "manifests/source_snapshot.json", {
                "sha256": io.sha(archive), "files": lock["sources"],
            })
            stage = "P1-training"
            _status(root, stage, resource_tier=lock["resource_tier"], n_val=lock["n_val"], reuse_c25=lock["reuse_c25"])
            candidates = training.run_training(repo, root, hist, lock, deadline)
            runner._retain(root / "manifests/candidate_lock.json", io.read(root / "manifests/training_weights.json"))
            stage = "P2-validation"
            _status(root, stage)
            selection = validation.run_validation(repo, root, candidates, val_bank, lock, deadline)
            stage = "P3-P5-evaluation"
            _status(root, stage)
            results = evaluation.run_evaluation(repo, root, candidates, eval_main, eval_control, selection, lock, deadline)
            stage = "P6-P7-mechanism"
            _status(root, stage)
            from .mechanism import run_mechanism
            mechanisms = run_mechanism(repo, root, candidates, val_bank, eval_main, lock, deadline)
            stage = "P8-report"
            _status(root, stage)
            from .report import build_report
            build_report(root, results, mechanisms, lock, deadline)
            _status(root, "complete", status="complete", complete=True)
        except BaseException as exc:
            _status(root, stage, status="failed", complete=False,
                    error=type(exc).__name__, message=str(exc))
            traceback.print_exc()
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo.resolve(), args.root.resolve(), args.history.resolve())


if __name__ == "__main__":
    main()
