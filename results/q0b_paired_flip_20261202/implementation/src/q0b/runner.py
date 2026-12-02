"""Run source checks, the GPU gate, joint training, and validation evaluation."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import time
import traceback

import numpy as np
import torch

from q0.common import (
    append_jsonl, atomic_json, canonical_hash, environment_report, event,
    read_json, sha256, status, sync,
)
from q0.evaluation import _model_hash
from .config import REPO_ROOT, load_config, source_manifest
from . import evaluation, plan as pairing, report, source
from .preflight_training import run_training_preflight
from .training import TrainingCoordinator


def freeze_json(path, value):
    if path.exists():
        if canonical_hash(read_json(path)) != canonical_hash(value):
            raise ValueError(f"Frozen identity differs: {path}")
    else:
        atomic_json(path, value, exclusive=True)
    return value


def seconds(operation):
    sync()
    started = time.monotonic()
    result = operation()
    sync()
    return result, time.monotonic() - started


@contextmanager
def stop_at_boundary():
    requested = [False]

    def handle(_sig, _frame):
        requested[0] = True

    previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield lambda: requested[0]
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


def write_status(root, state, step=0, **details):
    return status(root, state, parent_update=15000, local_update=step,
                  lineage_update=15000 + step, expected_local_updates=5000, **details)


def configure_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Q0-B requires one available CUDA GPU")
    details = torch.cuda.get_device_properties(0)
    if "4090" not in details.name or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Fixed protocol requires BF16 on a single RTX 4090, found {details.name}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def budget_estimate(config, clock, measurements):
    budget = config["budget"]
    factor = budget["timing_margin"]
    n = config["local_updates"]
    diag = config["diagnostics"]
    every = diag["checkpoint_interval"]
    event_count = n // every
    components = {
        "paired_training": n * measurements["paired_update_seconds"],
        "allmask": 2 * (n // diag["allmask_interval"] + 1) * measurements["allmask_seconds"],
        "full_conditionals": 3 * measurements["full_condition_seconds"],
        "light_conditionals": 2 * event_count * measurements["light_condition_seconds"],
        "fixed_objective": (1 + 2 * event_count) * measurements["objective_seconds"],
        "checkpoint": (event_count + 2) * measurements["checkpoint_write_seconds"],
        "generation": 2 * config["sampling"]["count_per_arm"] * measurements["generation_seconds"],
        "statistics": measurements["statistics_seconds"],
        "plots_report_and_io": 90.0,
    }
    final_components = ("full_conditionals", "fixed_objective", "checkpoint", "generation",
                        "statistics", "plots_report_and_io")
    spent = time.time() - clock["started_unix"]
    projected = spent + sum(components.values()) * factor + budget["reserve_seconds"]
    return {
        "feasible": projected <= budget["total_seconds"],
        "fixed_local_updates": n, "seconds_spent_at_gate": spent, "measurements": measurements,
        "estimated_components_unscaled_seconds": components,
        "timing_margin": factor, "reserve_seconds": budget["reserve_seconds"],
        "projected_total_seconds": projected,
        "evaluation_reservation_seconds": sum(components[k] for k in final_components) * factor + 60,
        "wall_clock": clock,
    }


def latest_checkpoint(dir_path):
    if not dir_path.exists():
        return None
    candidates = []
    for item in [*dir_path.glob("step_*.json"), dir_path / "latest.json"]:
        if item.exists():
            value = read_json(item)
            candidates.append((int(value["local_update"]), item.name == "latest.json", item))
    return max(candidates)[2] if candidates else None


def rollback_log(path, stop, archive_dir):
    """Archive uncommitted records and preserve only the committed prefix."""
    if not path.exists():
        if stop and path.name == "updates.jsonl":
            raise FileNotFoundError(f"Missing training evidence at update {stop}: {path}")
        return []
    committed = []
    found_tail = False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            if row["local_update"] <= stop and not found_tail:
                committed.append(row)
                continue
        except (ValueError, KeyError, TypeError):
            pass
        found_tail = True
    if path.name == "updates.jsonl" and [row["local_update"] for row in committed] != list(range(1, stop + 1)):
        raise ValueError(f"Training log does not contain the entire checkpoint prefix: {path}")
    if found_tail:
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, archive_dir / path.name)
        temp = path.with_suffix(".rollback.tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for row in committed:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(path)
    return committed


def summarize_chunk(root, rows):
    record = {"local_update": rows[-1]["local_update"], "updates": len(rows), "arms": {},
              "roles": {name: sum(row["task_role"] == name for row in rows)
                        for name in ("ordinary", "early")}}
    record["paired_updates_per_second"] = len(rows) / max(
        1e-9, sum(row["step_elapsed_seconds"] for row in rows)
    )
    for arm in ("C", "P"):
        values = [row["arms"][arm] for row in rows]
        record["arms"][arm] = {
            "mean_loss": float(np.mean([row["loss"] for row in values])),
            "mean_gradient_norm": float(np.mean([row["gradient_norm_before_clip"] for row in values])),
            "clip_fraction": float(np.mean([row["clipped"] for row in values])),
            "learning_rate": values[-1]["learning_rate"], "adamw_step": values[-1]["optimizer_step"],
            "memory": rows[-1]["memory"],
        }
    append_jsonl(root / "logs/training_summary.jsonl", record)


class Protocol:
    def __init__(self, root, source_run, pinned_archive, cfg, clock):
        self.root = root
        self.source_run = source_run
        self.archive = pinned_archive
        self.cfg = cfg
        self.clock = clock
        self.deadline = clock["deadline_unix"] - cfg["budget"]["hard_stop_grace_seconds"]
        self.a_cfg = read_json(source_run / "configs/effective_config.json")
        self.source = None
        self.plan = None
        self.diag_manifest = None
        self.seed_manifest = None
        self.identity = None

    def prepare(self, *, resume):
        root = self.root
        write_status(root, "checking_source")
        self.source = source.verify_source(self.source_run, repo_root=REPO_ROOT, pinned_archive=self.archive)
        self.diag_manifest = evaluation.freeze_diagnostics(
            self.source_run, self.a_cfg, root / "manifests"
        )
        frozen = root / "plan"
        source_id = self.source.manifest["identity_sha256"]
        if resume and (frozen / "shared_update_plan_manifest.json").is_file():
            self.plan = pairing.load_plan(frozen, self.source.sources, expected_source_identity=source_id)
        else:
            self.plan = pairing.freeze_plan(
                frozen, self.source.sources, source_identity=source_id, master_seed=self.cfg["seed"]
            )
        self.seed_manifest = freeze_json(root / "manifests/seeds.json", {
            "master_seed": self.cfg["seed"], "generation_seeds": list(self.source.generation_seeds),
            "bootstrap_seed": self.cfg["statistics"]["seed"], "shared_plan_sha256": self.plan.sha256,
            "derivation": "Q0-B frozen update plan and original Q0-A generation seeds; separate paired bootstrap seed",
        })
        code = freeze_json(root / "manifests/source.json", source_manifest())
        freeze_json(root / "manifests/q0a_source.json", self.source.manifest)
        freeze_json(root / "configs/effective_config.json", self.cfg)
        env = root / "manifests/environment.json"
        if not env.exists():
            atomic_json(env, environment_report(), exclusive=True)
        self.identity = freeze_json(root / "manifests/identity.json", {
            "config_sha256": canonical_hash(self.cfg), "source_sha256": code["aggregate_sha256"],
            "q0a_source_identity": source_id, "q0a_checkpoint_sha256": self.cfg["source"]["q0a_checkpoint_sha256"],
            "plan_sha256": self.plan.sha256, "seed_manifest_sha256": canonical_hash(self.seed_manifest),
            "clock_sha256": sha256(root / "manifests/runtime_budget.json"),
        })
        event(root, "source_and_plan_verified", identity=self.identity)

    def engine(self, *, preflight=False, checkpoint=None, budget_lock=None):
        return TrainingCoordinator(
            self.cfg, self.source.sources, torch.device("cuda:0"), self.seed_manifest, self.identity,
            plan=self.plan, source_bundle=self.source, checkpoint=checkpoint, budget_lock=budget_lock,
            preflight=preflight,
        )

    def eval_identity(self, arm, step):
        return {**self.identity, "arm": arm, "local_update": step, "lineage_update": 15000 + step}

    def diagnostic(self, model, directory, arm, step, mode):
        return evaluation.conditional_diagnostic(
            model, self.source_run, self.a_cfg, output_dir=directory, frozen_manifest=self.diag_manifest,
            mode=mode, output_identity=self.eval_identity(arm, step), deadline=self.deadline,
        )

    def objective(self, model, directory, arm, step):
        result = evaluation.validation(
            model, self.source_run, self.a_cfg, output_dir=directory,
            output_identity=self.eval_identity(arm, step), deadline=self.deadline,
        )
        if not result["complete"]:
            raise TimeoutError(f"Validation objective incomplete at {arm}, update {step}")
        return result

    def allmask(self, model, directory, arm, step):
        target = directory / "summary.json"
        identity = {**self.eval_identity(arm, step), "model_sha256": _model_hash(model)}
        if target.exists():
            record = read_json(target)
            if record["identity"] != identity:
                raise ValueError(f"All-MASK identity differs: {target}")
            return record
        record = {**evaluation.allmask(model, self.a_cfg), "identity": identity}
        atomic_json(target, record, exclusive=True)
        return record

    def preflight(self):
        root = self.root
        lock_path = root / "configs/budget_lock.json"
        if lock_path.exists():
            lock = read_json(lock_path)
            if lock.get("identity") != self.identity or lock.get("wall_clock") != self.clock:
                raise ValueError("Preflight lock doesn't match this run")
            if not read_json(root / "preflight/result.json")["passed"]:
                raise ValueError("An invalid preflight cannot be resumed")
            return lock
        write_status(root, "gpu_preflight")
        out = root / "preflight" / f"attempt_{time.time_ns()}"
        out.mkdir(parents=True)
        checks = run_training_preflight(
            self.cfg, self.source.sources, torch.device("cuda:0"), self.seed_manifest, self.identity,
            plan=self.plan, source_bundle=self.source, output_dir=out / "training",
            evaluation_callback=lambda model: self.allmask(model, out / "isolation", "preflight", 0),
        )
        atomic_json(out / "training_checks.json", checks)
        if not checks["passed"]:
            raise RuntimeError("Training preflight failed; see training_checks.json")
        engine = self.engine(preflight=True, budget_lock=self.clock)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(self.cfg["budget"]["warmup_updates"]):
            engine.step()
        timing = []
        for _ in range(self.cfg["budget"]["timed_updates"]):
            _, duration = seconds(engine.step)
            timing.append(duration)
        measurements = {
            "paired_update_seconds": float(np.mean(timing)),
            "paired_update_p95_seconds": float(np.quantile(timing, 0.95)),
            "timed_paired_updates": len(timing),
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        tagged, measurements["checkpoint_write_seconds"] = seconds(
            lambda: engine.save(out / "checkpoint", self.clock, evaluation_completed={}, tag="latest"))
        _, measurements["checkpoint_restore_seconds"] = seconds(
            lambda: engine.restore(tagged, budget_lock=self.clock)
        )
        with engine.evaluation_context("C") as model:
            timed = (
                ("allmask", lambda: self.allmask(model, out / "allmask", "preflight", 48)),
                ("objective", lambda: self.objective(model, out / "objective", "preflight", 48)),
                ("light_condition", lambda: self.diagnostic(model, out / "light", "preflight", 48, "light")),
                ("full_condition", lambda: self.diagnostic(model, out / "full", "preflight", 48, "full")),
            )
            for name, task in timed:
                result, measurements[name + "_seconds"] = seconds(task)
                if isinstance(result, dict) and result.get("complete") is False:
                    raise RuntimeError(f"{name} timed preflight did not complete")
            sample_seeds = self.seed_manifest["generation_seeds"][:self.cfg["budget"]["timed_generation_samples"]]
            trace_test = evaluation.audit_sampler_equivalence(
                model, self.a_cfg, seed=sample_seeds[0], deadline=self.deadline
            )
            if not trace_test["passed"]:
                raise RuntimeError("Sampler recording changes outputs or random draws")
            sample_times = []
            for seed in sample_seeds:
                _, duration = seconds(lambda: evaluation.sample_with_trajectory(
                    model, seed=seed, deadline=self.deadline))
                sample_times.append(duration)
            measurements["generation_seconds"] = max(sample_times)
            measurements["generation_sample_seconds"] = sample_times
        del engine
        torch.cuda.empty_cache()
        stats_check, measurements["statistics_seconds"] = seconds(lambda: evaluation.benchmark_statistics(
            self.source_run, self.a_cfg, self.source.generated_spins, self.seed_manifest["generation_seeds"],
            output_dir=out / "statistics", seed=self.seed_manifest["bootstrap_seed"], deadline=self.deadline))
        if not stats_check["passed"]:
            raise RuntimeError("Paired statistics preflight failed")
        lock = budget_estimate(self.cfg, self.clock, measurements)
        lock["identity"] = self.identity
        atomic_json(root / "preflight/result.json", {"passed": True, "training": checks,
                    "sampler": trace_test, "statistics": stats_check, "measurements": measurements,
                    "attempt": out.name})
        atomic_json(lock_path, lock, exclusive=True)
        event(root, "gpu_preflight_complete", projected_seconds=lock["projected_total_seconds"],
              feasible=lock["feasible"])
        return lock

    def train_diagnostics(self, engine, step, completed):
        every = self.cfg["diagnostics"]["checkpoint_interval"]
        allmask = self.cfg["diagnostics"]["allmask_interval"]
        if step % allmask:
            return
        root = self.root / "diagnostics" / f"step_{step:06}"
        arms = ("origin",) if step == 0 else ("C", "P")
        for arm in arms:
            with engine.evaluation_context("C" if arm == "origin" else arm) as model:
                folder = root / arm
                record = self.allmask(model, folder / "allmask", arm, step)
                if step % every == 0 and step != self.cfg["local_updates"]:
                    self.objective(model, folder / "objective", arm, step)
                    diagnostics = self.diagnostic(
                        model, folder / "conditional", arm, step, "full" if step == 0 else "light"
                    )
                    if not diagnostics["complete"]:
                        raise TimeoutError(f"Training diagnostic incomplete at {arm}, update {step}")
                completed.setdefault(f"{step:06}", {})[arm] = record.get("mean_p_plus")
        atomic_json(self.root / "diagnostics/completed.json", completed)

    def final(self, engine, step, lock, *, endpoint):
        root = self.root
        out = root / ("evaluation/final" if endpoint else f"evaluation/incomplete_{step:06}")
        for arm in ("C", "P"):
            phase = "final_evaluation" if endpoint else "incomplete_evaluation"
            write_status(root, phase, step, arm=arm)

            def progress(info):
                current = info.get("completed")
                if isinstance(current, int) and (current % 8 == 0 or current == info.get("total")):
                    write_status(root, phase, step, arm=arm, evaluation_event=info["event"], evaluation_progress=info)

            with engine.evaluation_context(arm) as model:
                self.objective(model, out / arm / "objective", arm, step)
                diagnostics = self.diagnostic(model, out / arm / "conditional", arm, step, "full")
                if not diagnostics["complete"]:
                    raise TimeoutError(f"Final conditional evaluation incomplete for arm {arm}")
                generated = evaluation.generate_evaluate(
                    model, self.source_run, self.a_cfg, output_dir=out / arm / "generation",
                    generation_seed_manifest=self.seed_manifest, output_identity=self.eval_identity(arm, step),
                    count=self.cfg["sampling"]["count_per_arm"], reference_split="val", deadline=self.deadline,
                    progress=progress,
                )
                if not generated["complete"]:
                    raise TimeoutError(f"Final generation incomplete for arm {arm}")
        write_status(root, "paired_statistics", step)
        result = evaluation.evaluate_paired(
            out / "C" / "generation", out / "P" / "generation", self.source_run, self.a_cfg,
            output_dir=out / "statistics", generation_seed_manifest=self.seed_manifest,
            seed=self.seed_manifest["bootstrap_seed"], output_identity=self.eval_identity("paired", step),
            deadline=self.deadline,
        )
        if not result["complete"]:
            raise TimeoutError("Paired statistics incomplete")
        report.build_report(root, out, endpoint=endpoint, local_update=step)
        return out

    def execute(self, lock, *, resume, stopped):
        root = self.root
        checkpoint = latest_checkpoint(root / "checkpoints") if resume else None
        engine = self.engine(checkpoint=checkpoint, budget_lock=lock)
        step = int(engine.local_update)
        logs = root / "logs"
        archive = root / "rollback" / f"update_{step:06}_{time.time_ns()}"
        history = rollback_log(logs / "updates.jsonl", step, archive)
        rollback_log(logs / "training_summary.jsonl", step, archive)
        completed_path = root / "diagnostics/completed.json"
        completed = read_json(completed_path) if completed_path.exists() else {}
        completed = {node: detail for node, detail in completed.items() if int(node) <= step}
        n = self.cfg["local_updates"]
        interval = self.cfg["diagnostics"]["checkpoint_interval"]
        summary_every = self.cfg["diagnostics"]["summary_interval"]
        tail = history[-(step % summary_every):] if step % summary_every else []
        self.train_diagnostics(engine, step, completed)
        event(root, "formal_training_started" if step == 0 else "formal_training_resumed", local_update=step)
        write_status(root, "training", step)
        reason = None
        while step < n:
            remaining = self.deadline - time.time()
            if stopped() or remaining < lock["evaluation_reservation_seconds"]:
                reason = "stop_signal" if stopped() else "evaluation_reservation"
                break
            row = engine.step()
            step = int(row["local_update"])
            append_jsonl(logs / "updates.jsonl", row)
            tail.append(row)
            if step % summary_every == 0:
                summarize_chunk(root, tail)
                tail = []
                write_status(root, "training", step, projected_seconds=lock["projected_total_seconds"])
            if step % interval == 0:
                with (logs / "updates.jsonl").open("ab") as stream:
                    os.fsync(stream.fileno())
                engine.save(root / "checkpoints", lock, evaluation_completed=completed, tag=f"step_{step:06}")
                event(root, "pair_checkpoint_committed", local_update=step)
            self.train_diagnostics(engine, step, completed)
        if reason:
            if (logs / "updates.jsonl").exists():
                with (logs / "updates.jsonl").open("ab") as stream:
                    os.fsync(stream.fileno())
            engine.save(root / "checkpoints", lock, evaluation_completed=completed, tag="latest")
            event(root, "training_stopped_at_pair_boundary", local_update=step, reason=reason)
            if reason == "stop_signal" or self.deadline - time.time() < 90:
                write_status(root, "incomplete", step, reason=reason, complete=False)
                return 2
        out = self.final(engine, step, lock, endpoint=(step == n))
        engine.save(root / "checkpoints", lock, evaluation_completed={
            **completed, "final": {"complete": step == n, "local_update": step},
        }, tag="latest")
        write_status(root, "complete" if step == n else "incomplete", step, complete=step == n,
                     report="REPORT_ZH.md", projected_seconds=lock["projected_total_seconds"],
                     evaluation_directory=out.relative_to(root).as_posix())
        return 0 if step == n else 2


def run(root: Path, source_run: Path, pinned_archive: Path, *, resume=False):
    if root == source_run or root.is_relative_to(source_run) or source_run.is_relative_to(root):
        raise ValueError("The Q0-A source and Q0-B run must be separate")
    cfg = load_config()
    clock = read_json(root / "manifests/runtime_budget.json")
    if clock["total_seconds"] != cfg["budget"]["total_seconds"]:
        raise ValueError("Invalid Q0-B wall-clock budget")
    with stop_at_boundary() as stopped:
        try:
            configure_cuda()
            protocol = Protocol(root, source_run, pinned_archive, cfg, clock)
            protocol.prepare(resume=resume)
            lock = protocol.preflight()
            if not lock["feasible"]:
                write_status(root, "budget_infeasible", complete=False, projected_seconds=lock["projected_total_seconds"])
                return 3
            if stopped():
                write_status(root, "incomplete", reason="stop_signal_before_training", complete=False)
                return 2
            return protocol.execute(lock, resume=resume, stopped=stopped)
        except Exception as error:
            existing = root / "status.json"
            last = read_json(existing) if existing.exists() else {}
            failure = {"stage": last.get("state"), "local_update": last.get("local_update", 0),
                       "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
            atomic_json(root / "failure.json", failure)
            write_status(root, "failed", failure["local_update"], complete=False, failure=failure["message"])
            raise
