"""Fixed Q0 training mechanics, isolated random streams, and full restoration.

This module does not run a campaign, select a checkpoint, or launch evaluation.
Every public ``step`` is exactly two microbatches and one AdamW update. CPU
``_test_only`` instances are deliberately marked and cannot restore into a run.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np
import torch

from critical_ising.masked_generation import corrupt_tokens, nelbo_loss_and_accuracy
from critical_ising.masked_transformer import MaskedSpinTransformer, MaskedTransformerConfig
from critical_ising.stage1_data import ParentPool, ParentSource, assert_disjoint_splits
from critical_ising.stage1_pipeline import _learning_rate


CHECKPOINT_SCHEMA = "q0-full-training-v1"
EXPECTED_PARAMETERS = 1_603_840
MODEL_CONFIG = dict(n_layer=8, n_embd=128, n_head=8, mlp_ratio=4, bias=True,
                    dropout=0.05, rope_base=32.0, rope_coordinate_scale=1.0)
TRAIN_STREAMS = ("model", "parent", "task", "early", "ordinary_time", "corruption")
EARLY_TIMES = tuple(math.cos(math.pi * j / 128.0) for j in range(13))


def _json_copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _hash_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _require(mapping, keys, name):
    missing = set(keys).difference(mapping)
    if missing:
        raise ValueError(f"Incomplete {name}: missing {sorted(missing)}")


def _finite_tensors(values, name):
    tensors = [value for value in values if isinstance(value, torch.Tensor) and value.is_floating_point()]
    if tensors and not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise ValueError(f"Non-finite {name}")


def make_model(model_config: Mapping, device="cpu", *, require_medium=True):
    """Instantiate the original model without altering any upstream layer."""
    config = MaskedTransformerConfig(**dict(model_config))
    if require_medium and asdict(config) != asdict(MaskedTransformerConfig(**MODEL_CONFIG)):
        raise ValueError("Q0 requires the exact Medium architecture and RoPE coordinate scale 1")
    model = MaskedSpinTransformer(config).to(device=device, dtype=torch.float32)
    count = sum(parameter.numel() for parameter in model.parameters())
    if require_medium and count != EXPECTED_PARAMETERS:
        raise ValueError(f"Parameter count {count} != {EXPECTED_PARAMETERS}")
    return model


class TaskSchedule:
    """Independent 8:2 task blocks, 13-point early cycles, and ordinary times."""

    def __init__(self, task_seed: int, early_seed: int, ordinary_seed: int):
        self.task_rng = np.random.default_rng(task_seed)
        self.early_rng = np.random.default_rng(early_seed)
        self.ordinary_rng = np.random.default_rng(ordinary_seed)
        self.task_block: list[str] = []
        self.task_cursor = 0
        self.early_order: list[int] = []
        self.early_cursor = 0
        self.microsteps = 0
        self.task_counts = {"ordinary": 0, "early": 0}
        self.early_counts = [0] * 13

    def next(self) -> dict:
        if self.task_cursor == len(self.task_block):
            self.task_block = self.task_rng.permutation(["ordinary"] * 8 + ["early"] * 2).tolist()
            self.task_cursor = 0
        role = self.task_block[self.task_cursor]
        self.task_cursor += 1
        if role == "early":
            if self.early_cursor == len(self.early_order):
                self.early_order = self.early_rng.permutation(13).tolist()
                self.early_cursor = 0
            index = int(self.early_order[self.early_cursor])
            self.early_cursor += 1
            requested_t = EARLY_TIMES[index]
            sampled_t = float(np.float32(requested_t))
            self.early_counts[index] += 1
        else:
            index = None
            requested_t = float(self.ordinary_rng.uniform(0.2, 1.0))
            # Keep the half-open ordinary interval after FP32 conversion.
            sampled_t = float(min(np.float32(requested_t), np.nextafter(np.float32(1), np.float32(0))))
        self.microsteps += 1
        self.task_counts[role] += 1
        return dict(role=role, early_index=index, sampled_t=sampled_t,
                    sampled_t_float64=requested_t, global_microstep=self.microsteps)

    def state_dict(self):
        return deepcopy(dict(task_rng=self.task_rng.bit_generator.state,
                             early_rng=self.early_rng.bit_generator.state,
                             ordinary_rng=self.ordinary_rng.bit_generator.state,
                             task_block=self.task_block, task_cursor=self.task_cursor,
                             early_order=self.early_order, early_cursor=self.early_cursor,
                             microsteps=self.microsteps, task_counts=self.task_counts,
                             early_counts=self.early_counts))

    def load_state_dict(self, state):
        names = ("task_rng", "early_rng", "ordinary_rng", "task_block", "task_cursor",
                 "early_order", "early_cursor", "microsteps", "task_counts", "early_counts")
        _require(state, names, "task schedule")
        n = int(state["microsteps"])
        counts = state["task_counts"]
        if n < 0 or set(counts) != {"ordinary", "early"} or sum(counts.values()) != n:
            raise ValueError("Invalid task counters")
        if any(type(x) is not int or x < 0 for x in counts.values()):
            raise ValueError("Invalid task counter types")
        block, cursor = state["task_block"], state["task_cursor"]
        if n == 0:
            if block or cursor != 0:
                raise ValueError("Invalid initial task block")
        else:
            if sorted(block) != ["early"] * 2 + ["ordinary"] * 8 or cursor != (n - 1) % 10 + 1:
                raise ValueError("Invalid task block or cursor")
            completed = (n - cursor) // 10
            if any(counts[k] != completed * (8 if k == "ordinary" else 2) + block[:cursor].count(k)
                   for k in counts):
                raise ValueError("Task block coverage disagrees with counters")
        order, ecursor, coverage = state["early_order"], state["early_cursor"], state["early_counts"]
        if len(coverage) != 13 or any(type(x) is not int or x < 0 for x in coverage):
            raise ValueError("Invalid early coverage")
        early_n = counts["early"]
        if early_n == 0:
            if order or ecursor != 0 or any(coverage):
                raise ValueError("Invalid initial early cycle")
        else:
            if sorted(order) != list(range(13)) or ecursor != (early_n - 1) % 13 + 1:
                raise ValueError("Invalid early permutation or cursor")
            complete_cycles = (early_n - ecursor) // 13
            if coverage != [complete_cycles + int(j in order[:ecursor]) for j in range(13)]:
                raise ValueError("Early coverage disagrees with permutation")
        # Validate states on new generators before changing this schedule.
        replacements = {}
        for key in ("task_rng", "early_rng", "ordinary_rng"):
            rng = np.random.default_rng()
            rng.bit_generator.state = deepcopy(state[key])
            replacements[key] = rng
        for key, value in replacements.items():
            setattr(self, key, value)
        for key in names[3:]:
            setattr(self, key, deepcopy(state[key]))


def rollback_log_records(records: Sequence[Mapping], checkpoint_update: int):
    """Pure log reconciliation; preserve rolled-back rows in the caller's archive.

    The returned event identifies discarded positions, including duplicate update
    records. The last record at or below the saved boundary wins; nothing after
    the checkpoint is silently counted as continuing optimization.
    """
    if checkpoint_update < 0:
        raise ValueError("checkpoint_update must be non-negative")
    chosen = {}
    discarded = []
    for index, value in enumerate(records):
        update = int(value["update"])
        if update < 1 or int(value.get("global_microstep", 2 * update)) != 2 * update:
            raise ValueError("Malformed training-log update")
        if update > checkpoint_update:
            discarded.append(dict(row=index, update=update, reason="after_checkpoint"))
        else:
            if update in chosen:
                discarded.append(dict(row=chosen[update][0], update=update, reason="duplicate_update"))
            chosen[update] = (index, dict(value))
    valid = [chosen[k][1] for k in sorted(chosen)]
    event = dict(event="training_log_rollback", checkpoint_update=checkpoint_update,
                 checkpoint_microstep=2 * checkpoint_update, discarded=discarded,
                 retained_updates=[int(row["update"]) for row in valid])
    return valid, event


class TrainingEngine:
    def __init__(self, cfg, sources, device, seed_manifest, identity, *, locked_updates,
                 checkpoint=None, preflight=False, _test_only=False):
        self.cfg = _json_copy(cfg)
        self.identity = _json_copy(identity)
        self.seed_manifest = _json_copy(seed_manifest)
        self.preflight = bool(preflight)
        self.test_only = bool(_test_only)
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU logic checks and CUDA training are supported")
        if self.test_only and self.device.type != "cpu":
            raise ValueError("_test_only fixtures must use CPU")
        if not self.identity:
            raise ValueError("A nonempty immutable source/data identity is required")
        if bool(seed_manifest.get("preflight", False)) != self.preflight:
            raise ValueError("Preflight must use its independent seed manifest")
        _require(seed_manifest, ("streams",), "seed manifest")
        streams = seed_manifest["streams"]
        _require(streams, TRAIN_STREAMS, "training random streams")
        if any(type(streams[k]) is not int or streams[k] < 0 for k in TRAIN_STREAMS):
            raise ValueError("Training stream seeds must be non-negative integers")
        if len({streams[k] for k in TRAIN_STREAMS}) != len(TRAIN_STREAMS):
            raise ValueError("Training random streams must have distinct seeds")
        self.locked_updates = int(locked_updates)
        self.training = self.cfg["training"]
        self.width = int(self.training["width"])
        self._validate_configuration()
        if isinstance(sources, Mapping):
            assert_disjoint_splits(sources)
            train_sources = sources["train"]
        else:
            train_sources = sources
        self.sources = tuple(train_sources)
        if not self.sources or any(source.split != "train" for source in self.sources):
            raise ValueError("TrainingEngine accepts only train ParentSources")
        if not self.test_only and (len(self.sources) != 8 or any(s.n_samples != 512 or s.length != 512 for s in self.sources)):
            raise ValueError("Q0 uses all eight L512 training chains and all 512 frames per chain")
        self.parent_manifest = [dict(source_run=s.source_run, split=s.split, chain=s.chain,
                                     seed=s.seed, n_samples=s.n_samples, length=s.length,
                                     file=s.path.name, sha256=_hash_file(s.path)) for s in self.sources]
        self.pool = ParentPool(self.sources, seed=streams["parent"], augment_d4=True,
                               global_spin_flip=True, parent_limit=None)
        self.selected_parent_indices = {k: list(v) for k, v in self.pool.selected_parent_indices.items()}
        if self.pool.selected_parent_count != sum(s.n_samples for s in self.sources):
            raise ValueError("Training unexpectedly restricted the parent pool")
        self.schedule = TaskSchedule(streams["task"], streams["early"], streams["ordinary_time"])
        self.cuda_index = None
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            self.cuda_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.device = torch.device("cuda", self.cuda_index)
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("The fixed training group requires BF16 support")
        self.cuda_devices = [] if self.cuda_index is None else [self.cuda_index]
        with torch.random.fork_rng(devices=self.cuda_devices):
            torch.random.default_generator.manual_seed(streams["model"])
            if self.cuda_index is not None:
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(streams["model"])
            self.model = make_model(cfg["model"], self.device, require_medium=not self.test_only)
            self.model_cpu_rng = torch.get_rng_state().clone()
            self.model_cuda_rng = None if self.cuda_index is None else torch.cuda.get_rng_state(self.device).clone()
        self.corruption_rng = torch.Generator(device=self.device)
        self.corruption_rng.manual_seed(streams["corruption"])
        self.lr_config = dict(peak=float(self.training["learning_rate"]),
                              minimum=float(self.training["min_learning_rate"]),
                              warmup_updates=int(self.training["warmup_updates"]),
                              total_updates=self.locked_updates)
        # Match upstream parameter handling: one group, including biases and norms.
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr_config["peak"],
                                          betas=tuple(self.training["betas"]),
                                          eps=float(self.training["eps"]),
                                          weight_decay=float(self.training["weight_decay"]))
        self.update = 0
        self.global_microstep = 0
        self.all_mask_t_counts: dict[str, int] = {}
        self.k_zero_count = 0
        self.clipped_updates = 0
        self.active_seconds = 0.0
        self._at_boundary = True
        self._failed = False
        self.failure_info = None
        self.budget_lock = None
        self.last_restore = None
        if checkpoint is not None:
            self.restore(checkpoint)

    def _validate_configuration(self):
        t = self.training
        fixed = dict(microbatch_size=1, gradient_accumulation_steps=2, rope_scale=1.0,
                     ordinary_time_min=0.2, ordinary_time_max=1.0, ordinary_per_block=8,
                     early_per_block=2, early_indices=list(range(13)),
                     force_all_mask_probability=0.0, ensure_at_least_one=False,
                     mask_conditioning="sampled_t", ema=False)
        for key, value in fixed.items():
            if t.get(key) != value:
                raise ValueError(f"Q0 requires training.{key}={value!r}")
        if self.locked_updates < 1 or self.width < 1:
            raise ValueError("Invalid width or locked updates")
        if t.get("gradient_checkpointing", False):
            raise ValueError("Gradient checkpointing is not active in this fixed, preflighted recipe")
        if not self.test_only:
            required = dict(width=96, learning_rate=1e-4, min_learning_rate=1e-5,
                            warmup_updates=1000, betas=[0.9, 0.95], eps=1e-8,
                            weight_decay=0.01, gradient_clip_norm=1.0, precision="bf16")
            for key, value in required.items():
                if t.get(key) != value:
                    raise ValueError(f"Q0 requires training.{key}={value!r}")
            if self.locked_updates > 15000 or (not self.preflight and
                    (self.locked_updates < 5000 or self.locked_updates % 500 != 0)):
                raise ValueError("The formal cosine endpoint must be a 500-update multiple in [5000,15000]")
            if self.cfg["data"]["train_widths"] != [96] or self.cfg["data"]["batch_size_by_width"] != {"96": 1}:
                raise ValueError("Inherited multiscale data schedule is forbidden")
            if not self.cfg["data"]["augment_d4"] or not self.cfg["data"]["global_spin_flip"]:
                raise ValueError("Original D4 and spin-flip augmentation is required")

    @contextmanager
    def _model_random_stream(self):
        with torch.random.fork_rng(devices=self.cuda_devices):
            torch.set_rng_state(self.model_cpu_rng)
            if self.cuda_index is not None:
                torch.cuda.set_rng_state(self.model_cuda_rng, self.device)
            try:
                yield
            finally:
                self.model_cpu_rng = torch.get_rng_state().clone()
                if self.cuda_index is not None:
                    self.model_cuda_rng = torch.cuda.get_rng_state(self.device).clone()

    @contextmanager
    def evaluation_context(self):
        """Keep caller Torch RNG and per-module train/eval modes unchanged."""
        modes = [(module, module.training) for module in self.model.modules()]
        with torch.random.fork_rng(devices=self.cuda_devices):
            try:
                self.model.eval()
                with torch.inference_mode():
                    yield self.model
            finally:
                for module, mode in modes:
                    module.training = mode

    def _sync(self):
        if self.cuda_index is not None:
            torch.cuda.synchronize(self.device)

    def _memory(self):
        if self.cuda_index is None:
            return dict(allocated_bytes=None, reserved_bytes=None, peak_allocated_bytes=None,
                        peak_reserved_bytes=None, free_bytes=None, total_bytes=None)
        free, total = torch.cuda.mem_get_info(self.device)
        return dict(allocated_bytes=torch.cuda.memory_allocated(self.device),
                    reserved_bytes=torch.cuda.memory_reserved(self.device),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                    free_bytes=free, total_bytes=total)

    def step(self) -> dict:
        if self._failed or not self._at_boundary:
            raise RuntimeError("Engine is inside a failed/partial update; restore a complete checkpoint")
        if self.update >= self.locked_updates:
            raise StopIteration("The frozen optimizer-update endpoint has been reached")
        if self.device.type != "cuda" and not self.test_only:
            raise RuntimeError("Formal/preflight updates require CUDA; CPU is only for _test_only logic fixtures")
        self._sync()
        started = time.perf_counter()
        next_update = self.update + 1
        lr = _learning_rate(next_update, **self.lr_config)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()
        self._at_boundary = False
        micros = []
        try:
            with self._model_random_stream():
                for _ in range(2):
                    task = self.schedule.next()
                    batch = self.pool.sample_batch(batch_size=1, crop_size=self.width)
                    clean = torch.from_numpy(batch.tokens).to(self.device, dtype=torch.long)
                    sampled_t = torch.tensor([task["sampled_t"]], device=self.device, dtype=torch.float32)
                    corrupted, mask = corrupt_tokens(clean, sampled_t, force_all_mask_probability=0.0,
                                                     ensure_at_least_one=False, generator=self.corruption_rng)
                    context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.cuda_index is not None else nullcontext()
                    with context:
                        logits = self.model(corrupted, mask_ratio=sampled_t, rope_scale=1.0)
                    # The original function explicitly converts logits to FP32.
                    loss, accuracy = nelbo_loss_and_accuracy(logits.float(), clean, mask, sampled_t)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("Non-finite microbatch NELBO")
                    (loss / 2.0).backward()
                    hidden = int(mask.sum().item())
                    visible = self.width ** 2 - hidden
                    magnetic = float((2 * batch.tokens.astype(np.float64) - 1).mean())
                    row = dict(task, loss=float(loss.detach()),
                               accuracy=float(accuracy) if bool(torch.isfinite(accuracy)) else None,
                               K=visible, visible_count=visible, mask_count=hidden,
                               realized_mask_ratio=hidden / self.width ** 2,
                               crop_magnetization=magnetic,
                               pre_flip_crop_magnetization=-magnetic if bool(batch.spin_flipped[0]) else magnetic,
                               spin_flipped=bool(batch.spin_flipped[0]), d4_index=int(batch.d4_index[0]),
                               source_key=batch.source_keys[0], split_key=batch.split_keys[0],
                               parent_index=int(batch.parent_indices[0]), top=int(batch.top[0]), left=int(batch.left[0]),
                               width=self.width, rope_scale=1.0,
                               clean_sha256=hashlib.sha256(batch.tokens.tobytes()).hexdigest(),
                               mask_sha256=hashlib.sha256(mask.detach().cpu().numpy().tobytes()).hexdigest())
                    micros.append(row)
                    if visible == 0:
                        self.k_zero_count += 1
                        key = format(task["sampled_t"], ".9g")
                        self.all_mask_t_counts[key] = self.all_mask_t_counts.get(key, 0) + 1
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                            max_norm=float(self.training["gradient_clip_norm"]), error_if_nonfinite=True)
                before = float(norm)
                self.optimizer.step()
                # A finite gradient norm does not by itself certify the updated state.
                if not bool(torch.stack([torch.isfinite(p).all() for p in self.model.parameters()]).all()):
                    raise FloatingPointError("Non-finite parameters after AdamW")
            self.update = next_update
            self.global_microstep += 2
            if self.schedule.microsteps != self.global_microstep:
                raise RuntimeError("Microstep clock drift")
            clipped = before > float(self.training["gradient_clip_norm"])
            self.clipped_updates += int(clipped)
            self.optimizer.zero_grad(set_to_none=True)
            self._at_boundary = True
            self._sync()
            duration = time.perf_counter() - started
            self.active_seconds += duration
            by_role = {role: [row["loss"] for row in micros if row["role"] == role] for role in ("ordinary", "early")}
            return dict(update=self.update, global_microstep=self.global_microstep,
                        learning_rate=lr, loss=sum(row["loss"] for row in micros) / 2,
                        ordinary_loss=float(np.mean(by_role["ordinary"])) if by_role["ordinary"] else None,
                        early_loss=float(np.mean(by_role["early"])) if by_role["early"] else None,
                        ordinary_count=len(by_role["ordinary"]), early_count=len(by_role["early"]),
                        task_counts=deepcopy(self.schedule.task_counts), early_time_counts=self.schedule.early_counts.copy(),
                        k_zero_count=self.k_zero_count, all_mask_t_counts=self.all_mask_t_counts.copy(),
                        gradient_norm_before_clip=before, clipped=clipped,
                        clipping_scale=min(1.0, float(self.training["gradient_clip_norm"]) / (before + 1e-6)),
                        clipped_fraction=self.clipped_updates / self.update,
                        step_elapsed_seconds=duration, active_training_seconds=self.active_seconds,
                        updates_per_second=1.0 / duration, tokens_per_second=2 * self.width ** 2 / duration,
                        memory=self._memory(), microsteps=micros, preflight=self.preflight, test_only=self.test_only)
        except BaseException as exc:
            self._failed = True
            self.failure_info = dict(update_attempted=next_update, last_completed_update=self.update,
                                     completed_microsteps_in_attempt=len(micros), microsteps=micros,
                                     error_type=type(exc).__name__, error=str(exc))
            raise

    def state_dict(self, budget_lock) -> dict:
        if not self._at_boundary or self._failed or self.global_microstep != 2 * self.update:
            raise RuntimeError("Checkpointing a partial or failed optimizer update is forbidden")
        if not isinstance(budget_lock, Mapping):
            raise ValueError("A complete immutable budget-lock mapping is required")
        lock = _json_copy(budget_lock)
        if lock.get("locked_updates") != self.locked_updates:
            raise ValueError("Budget-lock endpoint differs from the frozen LR clock")
        if self.budget_lock is not None and lock != self.budget_lock:
            raise ValueError("Budget lock cannot be rewritten during a run")
        self.budget_lock = lock
        self._sync()
        return dict(schema=CHECKPOINT_SCHEMA, config=deepcopy(self.cfg), identity=deepcopy(self.identity),
                    seed_manifest=deepcopy(self.seed_manifest), locked_updates=self.locked_updates,
                    lr_config=deepcopy(self.lr_config), budget_lock=deepcopy(lock),
                    preflight=self.preflight, test_only=self.test_only, device_type=self.device.type,
                    model_state=deepcopy(self.model.state_dict()), optimizer_state=deepcopy(self.optimizer.state_dict()),
                    update=self.update, global_microstep=self.global_microstep,
                    model_cpu_rng=self.model_cpu_rng.clone(),
                    model_cuda_rng=None if self.model_cuda_rng is None else self.model_cuda_rng.clone(),
                    corruption_rng=self.corruption_rng.get_state().clone(),
                    task_schedule=self.schedule.state_dict(), parent_rng=deepcopy(self.pool.rng.bit_generator.state),
                    parent_manifest=deepcopy(self.parent_manifest), selected_parent_indices=deepcopy(self.selected_parent_indices),
                    counters=dict(k_zero_count=self.k_zero_count, all_mask_t_counts=deepcopy(self.all_mask_t_counts),
                                  clipped_updates=self.clipped_updates, active_seconds=self.active_seconds),
                    runtime=dict(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                                 parameter_dtype="float32", optimizer_dtype="float32",
                                 autocast="bfloat16" if self.device.type == "cuda" else "disabled_CPU_test"))

    def save(self, path, budget_lock):
        """Atomically replace an explicitly named checkpoint at an update boundary."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        state = self.state_dict(budget_lock)
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as output:
                torch.save(state, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return dict(path=str(path), sha256=_hash_file(path), update=self.update,
                    global_microstep=self.global_microstep, save_seconds=time.perf_counter() - started)

    def restore(self, checkpoint, *, budget_lock=None):
        """Restore trusted local full state; every required field is mandatory."""
        state = deepcopy(checkpoint) if isinstance(checkpoint, Mapping) else torch.load(checkpoint, map_location="cpu", weights_only=False)
        required = ("schema", "config", "identity", "seed_manifest", "locked_updates", "lr_config",
                    "budget_lock", "preflight", "test_only", "device_type", "model_state", "optimizer_state",
                    "update", "global_microstep", "model_cpu_rng", "model_cuda_rng", "corruption_rng",
                    "task_schedule", "parent_rng", "parent_manifest", "selected_parent_indices", "counters", "runtime")
        _require(state, required, "checkpoint")
        expected = dict(schema=CHECKPOINT_SCHEMA, config=self.cfg, identity=self.identity,
                        seed_manifest=self.seed_manifest, locked_updates=self.locked_updates,
                        lr_config=self.lr_config, preflight=self.preflight, test_only=self.test_only,
                        device_type=self.device.type, parent_manifest=self.parent_manifest,
                        selected_parent_indices=self.selected_parent_indices)
        for key, value in expected.items():
            if state[key] != value:
                raise ValueError(f"Checkpoint identity mismatch: {key}")
        for source, recorded in zip(self.sources, self.parent_manifest, strict=True):
            if _hash_file(source.path) != recorded["sha256"]:
                raise ValueError(f"Training parent file changed since engine construction: {source.source_key}")
        lock = state["budget_lock"]
        if not isinstance(lock, Mapping) or lock.get("locked_updates") != self.locked_updates:
            raise ValueError("Checkpoint budget endpoint mismatch")
        wanted_lock = budget_lock if budget_lock is not None else self.budget_lock
        if wanted_lock is not None and lock != _json_copy(wanted_lock):
            raise ValueError("Checkpoint budget lock differs from current immutable lock")
        update, micro = state["update"], state["global_microstep"]
        if type(update) is not int or not 0 <= update <= self.locked_updates or micro != 2 * update:
            raise ValueError("Checkpoint is not at a complete optimizer-update boundary")
        schedule = TaskSchedule(1, 2, 3)
        schedule.load_state_dict(state["task_schedule"])
        if schedule.microsteps != micro:
            raise ValueError("Checkpoint task and optimizer clocks disagree")
        _require(state["counters"], ("k_zero_count", "all_mask_t_counts", "clipped_updates", "active_seconds"), "checkpoint counters")
        counters = state["counters"]
        if not isinstance(counters["all_mask_t_counts"], dict) or any(
                type(value) is not int or value < 0 for value in counters["all_mask_t_counts"].values()):
            raise ValueError("Invalid all-MASK time coverage")
        if not 0 <= counters["k_zero_count"] <= micro or sum(counters["all_mask_t_counts"].values()) != counters["k_zero_count"]:
            raise ValueError("Invalid all-MASK checkpoint counts")
        if (not 0 <= counters["clipped_updates"] <= update or
                not math.isfinite(counters["active_seconds"]) or counters["active_seconds"] < 0):
            raise ValueError("Invalid update checkpoint counters")
        model_state = state["model_state"]
        current = self.model.state_dict()
        if set(model_state) != set(current):
            raise ValueError("Model state keys differ")
        for key, tensor in model_state.items():
            if tensor.shape != current[key].shape or tensor.dtype != current[key].dtype:
                raise ValueError(f"Model tensor shape/dtype differs: {key}")
        _finite_tensors(model_state.values(), "checkpoint model")
        optimizer_state = state["optimizer_state"]
        _require(optimizer_state, ("state", "param_groups"), "optimizer")
        groups = optimizer_state["param_groups"]
        if len(groups) != 1 or len(groups[0]["params"]) != len(list(self.model.parameters())):
            raise ValueError("AdamW parameter grouping differs")
        current_group = self.optimizer.state_dict()["param_groups"][0]
        if groups[0]["params"] != current_group["params"]:
            raise ValueError("AdamW parameter order differs")
        for key, wanted in current_group.items():
            if key not in {"params", "lr", "initial_lr"} and groups[0].get(key) != wanted:
                raise ValueError(f"AdamW saved setting differs: {key}")
        expected_lr = _learning_rate(update, **self.lr_config) if update else self.lr_config["peak"]
        for key, wanted in dict(lr=expected_lr, betas=tuple(self.training["betas"]),
                                eps=self.training["eps"], weight_decay=self.training["weight_decay"]).items():
            if groups[0][key] != wanted:
                raise ValueError(f"AdamW saved {key} differs from frozen configuration")
        states = optimizer_state["state"]
        if update and set(states) != set(groups[0]["params"]):
            raise ValueError("Missing AdamW per-parameter moments")
        if not update and states:
            raise ValueError("Initial checkpoint has nonempty AdamW state")
        for parameter_id, parameter in zip(groups[0]["params"], self.model.parameters(), strict=True):
            if update:
                item = states[parameter_id]
                _require(item, ("step", "exp_avg", "exp_avg_sq"), "AdamW moments")
                if (not isinstance(item["step"], torch.Tensor) or item["step"].numel() != 1 or
                        item["step"].dtype != torch.float32 or float(item["step"]) != update):
                    raise ValueError("AdamW step does not match the global update")
                for name in ("exp_avg", "exp_avg_sq"):
                    if item[name].shape != parameter.shape or item[name].dtype != torch.float32:
                        raise ValueError("AdamW moment shape/dtype mismatch")
                _finite_tensors(item.values(), "AdamW moments")
        # Validate RNG payloads before installing model or optimizer state.
        parent_rng = np.random.default_rng()
        parent_rng.bit_generator.state = deepcopy(state["parent_rng"])
        cpu_probe = torch.Generator(device="cpu")
        cpu_probe.set_state(state["model_cpu_rng"].cpu())
        corruption_probe = torch.Generator(device=self.device)
        corruption_probe.set_state(state["corruption_rng"].cpu())
        if self.cuda_index is None:
            if state["model_cuda_rng"] is not None:
                raise ValueError("CPU checkpoint unexpectedly contains CUDA model RNG")
        else:
            if state["model_cuda_rng"] is None:
                raise ValueError("Missing CUDA dropout RNG")
            cuda_probe = torch.Generator(device=self.device)
            cuda_probe.set_state(state["model_cuda_rng"].cpu())
        previous_update = self.update
        self.model.load_state_dict(model_state, strict=True)
        self.optimizer.load_state_dict(optimizer_state)
        self.schedule = schedule
        self.pool.rng = parent_rng
        self.corruption_rng = corruption_probe
        self.model_cpu_rng = state["model_cpu_rng"].cpu().clone()
        self.model_cuda_rng = None if state["model_cuda_rng"] is None else state["model_cuda_rng"].cpu().clone()
        self.update, self.global_microstep = update, micro
        self.k_zero_count = counters["k_zero_count"]
        self.all_mask_t_counts = deepcopy(counters["all_mask_t_counts"])
        self.clipped_updates = counters["clipped_updates"]
        self.active_seconds = float(counters["active_seconds"])
        self.budget_lock = _json_copy(lock)
        self._at_boundary, self._failed, self.failure_info = True, False, None
        self.optimizer.zero_grad(set_to_none=True)
        self.last_restore = dict(event="checkpoint_restore", restored_update=update,
                                 restored_global_microstep=micro, previous_engine_update=previous_update,
                                 rollback_logs_after_update=update, numerical_equivalence="must be checked for the actual backend")
        return deepcopy(self.last_restore)


__all__ = ["TrainingEngine", "TaskSchedule", "make_model", "rollback_log_records", "EARLY_TIMES", "EXPECTED_PARAMETERS"]
