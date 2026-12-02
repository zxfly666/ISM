"""Validate the frozen source, lock one common sample count, and run four arms."""

from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import signal
import time
import traceback

import numpy as np
import torch

from q0 import evaluation as q0e
from q0.common import atomic_json, canonical_hash, environment_report, event, read_json, sha256, status, sync
from q0.training import make_model
from . import report, sampler, source, statistics
from .config import REPO_ROOT, load_config, source_manifest


def freeze_json(path, record):
    if path.exists():
        if canonical_hash(read_json(path)) != canonical_hash(record):
            raise ValueError(f"Frozen metadata differs: {path}")
    else:
        atomic_json(path, record, exclusive=True)
    return record


def setup():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Q0-C requires one available CUDA GPU")
    name = torch.cuda.get_device_name(0)
    if "4090" not in name or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Q0-C requires one BF16-capable RTX 4090, found {name}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_frozen_model(bundle):
    cfg = bundle.q0a.manifest["q0a_config"]
    model = make_model(cfg["model"], device="cuda:0")
    model.load_state_dict(bundle.checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    if (sum(p.numel() for p in model.parameters()) != 1603840
            or q0e._model_hash(model) != bundle.q0a.manifest["model_sha256"]
            or any(p.dtype != torch.float32 or p.requires_grad for p in model.parameters())):
        raise ValueError("Loaded frozen weight identity differs from Q0-A 15k")
    return model


def with_time(operation):
    sync()
    started = time.monotonic()
    result = operation()
    sync()
    return result, time.monotonic() - started


def choose_count(config, clock, measurements, *, now=None):
    budget = config["budget"]
    arms = config["arms"]
    started = clock["started_unix"]
    spent = (time.time() if now is None else now) - started
    unit = sum(measurements["arms"][name]["conservative_seconds_per_sample"] for name in arms)
    if not all(math.isfinite(x) and x >= 0 for x in (spent, unit, measurements["analysis_seconds"])) or unit <= 0:
        raise ValueError("Invalid Q0-C timing measurements")
    costs = {}
    for n in config["sampling"]["common_candidates"]:
        expected = n * unit + measurements["analysis_seconds"] + budget["output_io_and_report_unscaled_seconds"]
        projected = spent + expected * budget["timing_margin"] + budget["reserve_seconds"]
        costs[str(n)] = {
            "generation_unscaled_seconds": n * unit,
            "total_projected_seconds": projected,
            "fits": projected <= budget["total_seconds"],
            "maximum_network_forwards": n * sum(v["steps"] * (2 if v["symmetric"] else 1)
                                                for v in arms.values()),
        }
    selected = next((n for n in config["sampling"]["common_candidates"] if costs[str(n)]["fits"]), None)
    return {
        "feasible": selected is not None, "sample_count_per_arm": selected,
        "measurements": measurements, "spent_at_gate_seconds": spent,
        "predicted_seconds_by_count": costs, "reserve_seconds": budget["reserve_seconds"],
        "timing_margin": budget["timing_margin"], "wall_clock": clock,
        "rule": "Prefer 128 if it fits, otherwise 64 for every arm; leave all four locked if neither fits.",
    }


@contextmanager
def stop_at_boundary():
    requested = [False]

    def handler(_signum, _frame):
        requested[0] = True

    previous = {sig: signal.signal(sig, handler) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield lambda: requested[0]
    finally:
        for sig, callback in previous.items():
            signal.signal(sig, callback)


def preflight_seed(arm, index):
    label = f"Q0C preflight distinct from original generation:{arm}:{index}"
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (2**63 - 1)


class Protocol:
    def __init__(self, root, source_run, pinned_archive, cfg, clock, stopped):
        self.root, self.source_run, self.pinned_archive = root, source_run, pinned_archive
        self.cfg, self.clock, self.stopped = cfg, clock, stopped
        self.deadline = clock["deadline_unix"] - cfg["budget"]["hard_stop_grace_seconds"]

    def stage(self, state, **details):
        return status(self.root, state, parent_update=15000, training_updates=0, **details)

    def check_time(self, _event=None):
        if self.stopped():
            raise InterruptedError("Stop requested. Saved complete individual samples remain resumable.")
        if time.time() >= self.deadline:
            raise TimeoutError("Original Q0-C deadline reached")

    def prepare(self):
        self.stage("verifying_source")
        root = self.root
        self.bundle = source.verify_source(self.source_run, repo_root=REPO_ROOT, pinned_archive=self.pinned_archive)
        self.a_config = self.bundle.q0a.manifest["q0a_config"]
        self.model = load_frozen_model(self.bundle)
        self.model_sha = self.bundle.q0a.manifest["model_sha256"]
        code = source_manifest()
        source.freeze_manifests(root / "manifests", self.bundle, config=self.cfg, code_manifest=code)
        freeze_json(root / "configs/effective_config.json", self.cfg)
        self.identity = freeze_json(root / "manifests/identity.json", {
            "config_sha256": canonical_hash(self.cfg), "source_sha256": code["aggregate_sha256"],
            "q0a_source_sha256": self.bundle.q0a.identity_sha256, "model_sha256": self.model_sha,
            "q0a_checkpoint_sha256": self.bundle.q0a.manifest["checkpoint_sha256"],
            "clock_sha256": sha256(root / "manifests/runtime_budget.json"),
        })
        env = root / "manifests/environment.json"
        if not env.exists():
            atomic_json(env, {**environment_report(),
                              "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                              "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                              "model_frozen": True, "optimizer_constructed": False}, exclusive=True)
        event(root, "q0a_15k_verified_and_frozen", identity=self.identity)

    def sample(self, name, seed):
        self.check_time()
        arm = self.cfg["arms"][name]
        return sampler.sample_with_trajectory(
            self.model, seed=int(seed), steps=arm["steps"], symmetrize=arm["symmetric"],
            width=96, record=True, deadline=self.deadline, progress=self.check_time,
        )

    def preflight(self):
        root = self.root
        path = root / "configs/budget_lock.json"
        verified = root / "preflight/result.json"
        if not path.exists() and verified.exists():
            # Recover a gate that was fully measured and committed before its second
            # published index reached disk. Preserve the original count decision.
            pending = read_json(verified)["budget_lock"]
            if pending["identity"] != self.identity or pending["wall_clock"] != self.clock:
                raise ValueError("Recovered preflight gate has mismatched identities")
            atomic_json(path, pending, exclusive=True)
        if path.exists():
            lock = read_json(path)
            if lock["identity"] != self.identity or lock["wall_clock"] != self.clock:
                raise ValueError("Budget lock belongs to a different protocol or runtime")
            if not read_json(verified)["passed"]:
                raise ValueError("Verified GPU preflight state is missing")
            return lock
        self.stage("preflight")
        work = root / "preflight" / f"attempt_{time.time_ns()}"
        work.mkdir(parents=True)
        try:
            seed0 = self.bundle.generation_seeds[0]
            equivalence = sampler.check_sampler_equivalence(
                self.model, seed=seed0, archived_spins=self.bundle.generated_spins[0], deadline=self.deadline
            )
            if not equivalence["passed"] or not equivalence["archived_spins_equal"]:
                raise ValueError("R64 must reproduce the original sampler and the first archived Q0-A field")
            atomic_json(work / "upstream_equivalence.json", {**equivalence,
                        "first_archived_q0a_field_bitwise_equal": True}, exclusive=True)
            single = np.full((1, 96, 96), 2, dtype=np.int64)
            allmask_invariant = sampler.check_symmetry_invariants(self.model, single, [1.0])
            single[0, 48, 48] = 1
            invariant = sampler.check_symmetry_invariants(
                self.model, single, [1 - 1 / (96 * 96)]
            )
            if not invariant["passed"] or not allmask_invariant["allmask_exact_half"]:
                raise ValueError("Symmetric predictor violates complementarity or changes D")
            atomic_json(work / "symmetry_invariants.json", {"single_spin": invariant, "allmask": allmask_invariant},
                        exclusive=True)
            torch.cuda.reset_peak_memory_stats()
            measurements = {"arms": {}}
            compare = {}
            for name, arm in self.cfg["arms"].items():
                rows = []
                for i in range(self.cfg["budget"]["timed_samples_per_arm"]):
                    # Same step count uses the same preflight seed to check independent reveal positions.
                    seed = preflight_seed(str(arm["steps"]), i)
                    if seed in self.bundle.generation_seeds:
                        raise ValueError("Timing seed collides with the frozen generation seed list")
                    (spins, trace), elapsed = with_time(lambda: self.sample(name, seed))
                    forward_count = int(trace["actual_network_forwards"])
                    rows.append({"seed": seed, "seconds": elapsed, "network_forwards": forward_count})
                    compare[name, i] = trace
                measurements["arms"][name] = {
                    "samples": rows,
                    "conservative_seconds_per_sample": max(row["seconds"] for row in rows),
                    "mean_seconds_per_sample": float(np.mean([row["seconds"] for row in rows])),
                }
            for steps in (64, 256):
                for i in range(self.cfg["budget"]["timed_samples_per_arm"]):
                    compare_reveals(compare[f"R{steps}", i], compare[f"S{steps}", i])
            del compare
            measurements["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            study, elapsed = with_time(lambda: statistics.benchmark_statistics(
                self.source_run, self.a_config, self.bundle.generated_spins,
                self.bundle.generation_seeds, output_dir=work / "statistics",
                seed=self.cfg["statistics"]["seed"], deadline=self.deadline, expected_count=128))
            if not study["passed"]:
                raise ValueError("Four-arm paired statistics did not pass the timing fixture")
            measurements["analysis_seconds"] = elapsed
            lock = choose_count(self.cfg, self.clock, measurements)
            lock["identity"] = self.identity
            payload = {"passed": True, "timing_only": True, "attempt": work.name,
                       "archive_equivalence": equivalence, "symmetry": invariant, "symmetry_allmask": allmask_invariant,
                       "matched_reveals_checked_at_64_and_256": True,
                       "analysis": study, "measurements": measurements, "budget_lock": lock}
            atomic_json(verified, payload, exclusive=True)
            atomic_json(path, lock, exclusive=True)
            event(root, "q0c_budget_locked", count_per_arm=lock["sample_count_per_arm"],
                  projected=lock["predicted_seconds_by_count"])
            return lock
        except Exception as exc:
            atomic_json(work / "failure.json", {"type": type(exc).__name__, "message": str(exc),
                                               "traceback": traceback.format_exc()})
            raise

    def generate(self, name, seeds, completed):
        count = len(seeds)
        arm = self.cfg["arms"][name]
        root = self.root / "generation" / name
        samples = root / "samples"
        identity = {**self.identity, "arm": name, **arm, "generation_count": count, "generation_seeds": seeds}
        freeze_json(root / "identity.json", identity)
        samples.mkdir(exist_ok=True)
        paths = [samples / f"sample_{i:03}.npz" for i in range(count)]
        cached = len([p for p in paths if p.exists()])
        self.stage("generation", arm=name, arm_completed=cached, per_arm=count,
                   completed_samples=completed + cached, target_samples=4 * count)
        expected_names = {p.name for p in paths}
        if set(p.name for p in samples.glob("sample_*.npz")) - expected_names:
            raise ValueError(f"Extra unplanned sample in {name}")
        identity_sha = canonical_hash(identity)
        total_forwards, active_seconds, r64_archive_matches = 0, 0.0, 0
        for i, path in enumerate(paths):
            self.check_time()
            if not path.exists():
                (spins, trace), elapsed = with_time(lambda: self.sample(name, seeds[i]))
                q0e._save_npz(path, spins=spins,
                              generation_id=np.array(i, dtype=np.int64), arm=np.array(name),
                              arm_identity_sha256=np.array(identity_sha), model_sha256=np.array(self.model_sha),
                              elapsed_seconds=np.array(elapsed), **trace)
            saved = q0e._load_npz(path)
            expected = {"seed": seeds[i], "generation_id": i, "arm": name,
                        "arm_identity_sha256": identity_sha, "model_sha256": self.model_sha,
                        "steps": arm["steps"], "symmetrized": arm["symmetric"]}
            if any(saved[field].item() != value for field, value in expected.items()):
                raise ValueError(f"Saved sample identity differs: {path}")
            sampler.validate_trajectory(saved["spins"], saved, steps=arm["steps"])
            total_forwards += int(saved["actual_network_forwards"])
            active_seconds += float(saved["elapsed_seconds"])
            if name == "R64":
                r64_archive_matches += int(np.array_equal(saved["spins"], self.bundle.generated_spins[i]))
            if (i + 1) % 8 == 0 or i + 1 == count:
                self.stage("generation", arm=name, arm_completed=i + 1, per_arm=count,
                           completed_samples=completed + i + 1, target_samples=4 * count)
        summary = {
            "complete": True, "arm": name, "steps": arm["steps"], "symmetric": arm["symmetric"],
            "generation_seeds": seeds, "count": count, "generation_count": count,
            "total_network_forwards": total_forwards,
            "network_forwards_upper_bound": count * arm["steps"] * (2 if arm["symmetric"] else 1),
            "active_generation_seconds": active_seconds,
            "old_q0a_fields_bitwise_equal": r64_archive_matches if name == "R64" else None,
            "model_sha256": self.model_sha, "reference_split": "test",
            "arm_identity_sha256": identity_sha,
        }
        freeze_json(root / "summary.json", summary)
        event(self.root, "arm_complete", arm=name, sample_count=count, forwards=total_forwards,
              active_seconds=active_seconds)
        return summary

    def audit_reveals(self, n):
        root = self.root / "generation"
        for steps in (64, 256):
            for i in range(n):
                files = [root / f"{raw}{steps}" / "samples" / f"sample_{i:03}.npz" for raw in ("R", "S")]
                with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
                    if int(a["seed"]) != int(b["seed"]) or int(a["generation_id"]) != int(b["generation_id"]):
                        raise ValueError(f"CRN identity mismatch for {steps}, sample {i}")
                    compare_reveals(a, b)
        return freeze_json(self.root / "manifests/common_random_numbers.json", {
            "passed": True, "generation_seeds_aligned_across_four_arms": True,
            "strict_same_step_reveal_pairs": {"R64_vs_S64": n, "R256_vs_S256": n},
            "across_step_counts": "Same seed and sample identity; different schedule, reveal paths do not have to match.",
        })

    def execute(self, lock):
        if not lock["feasible"]:
            self.stage("budget_infeasible", complete=False, predicted=lock["predicted_seconds_by_count"])
            return 3
        n = lock["sample_count_per_arm"]
        seeds = list(self.bundle.seed_prefix(n))
        freeze_json(self.root / "manifests/locked_seeds.json", {
            "sample_count_per_arm": n, "generation_seeds": seeds,
            "rule": "Prefix of original Q0-A seeds, shared across four arms",
        })
        summaries = {}
        for j, name in enumerate(self.cfg["arms"]):
            summaries[name] = self.generate(name, seeds, j * n)
        self.check_time()
        crn = self.audit_reveals(n)
        if q0e._model_hash(self.model) != self.model_sha or any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise ValueError("Frozen parameters changed or received gradients")
        self.stage("statistics", completed_samples=4*n, target_samples=4*n, per_arm=n)
        del self.model
        torch.cuda.empty_cache()

        def progress(record):
            self.check_time()
            done = record.get("completed")
            if isinstance(done, int) and (done % 200 == 0 or done == record.get("total")):
                self.stage("statistics", completed_samples=4*n, target_samples=4*n, per_arm=n,
                           stats_progress=record)

        result = statistics.evaluate_four_arms(
            {name: self.root / "generation" / name for name in self.cfg["arms"]},
            self.source_run, self.a_config, output_dir=self.root / "statistics", generation_seeds=seeds,
            seed=self.cfg["statistics"]["seed"], expected_count=n, deadline=self.deadline, progress=progress)
        if not result["complete"]:
            raise TimeoutError("Four-arm statistics did not complete by the original deadline")
        atomic_json(self.root / "evaluation_status.json", {
            "complete": True, "training_updates": 0, "sample_count_per_arm": n, "total_samples": 4*n,
            "total_network_forwards": sum(r["total_network_forwards"] for r in summaries.values()),
            "arm_summaries": summaries, "common_random_numbers": crn,
            "wall_seconds_before_report": time.time()-self.clock["started_unix"],
        })
        report.build_report(self.root)
        self.check_time()
        self.stage("complete", complete=True, sample_count_per_arm=n, completed_samples=4*n,
                   target_samples=4*n, report="REPORT_ZH.md")
        return 0


def compare_reveals(a, b):
    for key in ("mask_sha256", "reveal_sha256", "reveal_step", "current_t", "model_called"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Original and symmetric sampler reveal mismatch: {key}")


def run(root: Path, source_run: Path, pinned_archive: Path, *, resume=False):
    if root == source_run or root.is_relative_to(source_run) or source_run.is_relative_to(root):
        raise ValueError("Cannot perform Q0-C within the frozen source run")
    config = load_config()
    clock = read_json(root / "manifests/runtime_budget.json")
    if clock["total_seconds"] != config["budget"]["total_seconds"]:
        raise ValueError("Invalid Q0-C wall-clock budget")
    with stop_at_boundary() as stop:
        try:
            setup()
            protocol = Protocol(root, source_run, pinned_archive, config, clock, stop)
            protocol.prepare()
            lock = protocol.preflight()
            return protocol.execute(lock)
        except Exception as exc:
            path = root / "status.json"
            old = read_json(path) if path.exists() else {}
            state = "incomplete" if isinstance(exc, (InterruptedError, TimeoutError)) else "failed"
            failure = {"type": type(exc).__name__, "message": str(exc), "last_status": old,
                       "traceback": traceback.format_exc()}
            atomic_json(root / "failure.json", failure)
            status(root, state, parent_update=15000, training_updates=0, complete=False,
                   completed_samples=old.get("completed_samples", 0), failure=failure["message"])
            if state == "incomplete":
                return 2
            raise
