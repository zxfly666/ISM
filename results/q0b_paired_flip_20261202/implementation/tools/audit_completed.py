"""Independently audit persisted Q0-B artifacts without running the model."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[2]
for package in (REPO / "src", REPO / "q0_w96_l1_medium_early20/src", REPO / "q0b/src"):
    sys.path.insert(0, str(package))
from q0.common import atomic_json, canonical_hash, read_json, sha256
from q0b.evaluation import validate_trajectory
from q0b.report import allmask_series, late_diagnostics


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def audit(root):
    status = read_json(root / "status.json")
    identity = read_json(root / "manifests/identity.json")
    plan = read_json(root / "plan/shared_update_plan_manifest.json")
    seeds = read_json(root / "manifests/seeds.json")["generation_seeds"]
    lock = read_json(root / "configs/budget_lock.json")
    preflight = read_json(root / "preflight/result.json")
    require(status["complete"] and status["local_update"] == 5000 and status["lineage_update"] == 20000,
            "Run didn't reach the fixed endpoint")
    require(preflight["passed"] and lock["feasible"] and lock["identity"] == identity,
            "GPU/Budget gate or formal identity invalid")
    require(status["updated_unix"] <= lock["wall_clock"]["deadline_unix"],
            "Formal endpoint report exceeded the deadline")
    plan_path = root / "plan/shared_update_plan.jsonl"
    require(sha256(plan_path) == plan["plan_file_sha256"] and plan["identity_sha256"] == identity["plan_sha256"],
            "Plan checksum differs")
    steps, specs = read_rows(root / "logs/updates.jsonl"), read_rows(plan_path)
    require(len(steps) == len(specs) == 5000, "Fixed counts absent")
    hashes = set()
    for update, (row, spec) in enumerate(zip(steps, specs, strict=True), start=1):
        require(row["local_update"] == spec["update_id"] == update, f"Invalid cursor at {update}")
        require(row["lineage_update"] == 15000 + update, f"Invalid lineage at {update}")
        for key in ("task_role", "early_index", "sampled_t", "A", "B", "mask_seed", "dropout_seed"):
            require(row[key] == spec[key], f"Plan mismatch at update {update}: {key}")
        p = row["pairing"]
        require(p["plan_sha256"] == plan["identity_sha256"] and p["update_spec_sha256"] == canonical_hash(spec),
                f"Plan hash mismatch at {update}")
        require(p["forwards"] == p["backwards"] == 4 and p["optimizer_steps"] == 2
                and p["shared_dropout"] and p["shared_mask"] and p["P_second_target_exact_flip"],
                f"Paired update evidence invalid at {update}")
        require(p["mask_count"] + p["visible_count"] == 96**2, f"Mask count invalid at {update}")
        for arm in ("C", "P"):
            require(row["arms"][arm]["optimizer_step"] == 15000 + update
                    and row["arms"][arm]["learning_rate"] == 1e-5, f"{arm} optimizer drift at {update}")
        hashes.add(p["dropout_state_sha256"])
    require(len(hashes) == 5000, "Dropout replay was reused across updates")
    task_counts = Counter(row["task_role"] for row in steps)
    require(dict(task_counts) == {"ordinary": 4000, "early": 1000}, "Task counts differ")
    ckpt_root = root / "checkpoints"
    for tag, step in [*( (f"step_{u:06}", u) for u in range(1000, 5001, 1000)), ("latest", 5000)]:
        gen = read_json(ckpt_root / f"{tag}.json")
        require(gen["local_update"] == step and gen["lineage_update"] == 15000 + step, "Checkpoint lineage differs")
        require(gen["identity"] == identity and set(gen["arms"]) == {"C", "P"}, "Checkpoint identity differs")
        for arm in gen["arms"].values():
            file = (ckpt_root / arm["path"]).resolve()
            require(file.is_relative_to(ckpt_root.resolve()) and sha256(file) == arm["sha256"],
                    f"Checkpoint bytes differ: {file.name}")
    stage = root / "evaluation/final"
    stats = read_json(stage / "statistics/summary.json")
    require(stats["complete"] and stats["generation_count"] == 128 and stats["reference_split"] == "val",
            "Invalid final paired generation summary")
    require(stats["crn_audit"]["passed"] and stats["uncertainty"]["repeats"] == 2000,
            "Seed/reveal pairing or bootstrap count differs")
    for i, seed in enumerate(seeds):
        paths = [stage / arm / "generation/samples" / f"sample_{i:03d}.npz" for arm in ("C", "P")]
        with np.load(paths[0], allow_pickle=False) as c, np.load(paths[1], allow_pickle=False) as p:
            require(int(c["generation_id"]) == int(p["generation_id"]) == i
                    and int(c["seed"]) == int(p["seed"]) == seed, "Generated sample identity differs")
            for sample in (c, p):
                validate_trajectory(sample["spins"], sample)
            for key in ("mask_sha256", "reveal_sha256", "reveal_step", "current_t"):
                require(np.array_equal(c[key], p[key]), f"Common generation random numbers differ: {i} {key}")
    draws = root / "evaluation/final/statistics/paired_bootstrap"
    draw_count = 0
    for chunk in sorted(draws.glob("draws_*.npz")):
        with np.load(chunk, allow_pickle=False) as bundle:
            n = len(bundle["draw_ids"])
            require(np.array_equal(bundle["draw_ids"], np.arange(draw_count, draw_count + n)),
                    "Bootstrap row ordering differs")
            require(np.allclose(bundle["P_metrics"] - bundle["C_metrics"], bundle["P_minus_C_metrics"],
                                equal_nan=True, atol=0, rtol=0), "Bootstrap pair subtraction differs")
            require(bundle["seed_indices"].shape == (n, 128)
                    and bundle["reference_indices"].shape == (n, stats["reference_count"]),
                    "Bootstrap sample identities missing")
            draw_count += n
    require(draw_count == 2000, "Bootstrap incomplete")
    series = allmask_series(root)
    require(all(sorted(items) == list(range(0, 5001, 250)) for items in series.values()),
            "All-MASK monitoring incomplete")
    cfg = read_json(root / "configs/effective_config.json")
    require(late_diagnostics(series, cfg, endpoint=True) == read_json(stage / "direction_stability.json"),
            "Report direction rule inconsistent")
    require((root / "REPORT_ZH.md").is_file() and all((root / "figures" / f"{name}.pdf").is_file()
            for name in ("allmask", "correlations", "distributions")), "Report or physical plots absent")
    return {"passed": True, "local_updates": len(steps), "task_counts": dict(task_counts),
            "matched_generation_ids": len(seeds), "bootstrap_draw_count": draw_count,
            "checkpoint_pair_tags_verified": 6, "allmask_nodes_per_arm": len(series["C"]),
            "completion_elapsed_seconds": status["elapsed_seconds"], "identity": identity,
            "scope": "Structural and byte-level verification of persisted results. No training or sampling."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = audit(args.run.resolve())
    atomic_json(args.run / "audit_completed.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
