"""Constrained CPU logic tests; the CLI preflight separately tests real W96 CUDA."""
from copy import deepcopy
import importlib
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
for folder in (REPO / "src", PACKAGE / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from q0.common import read_json, seed_manifest
from q0.training import (EARLY_TIMES, EXPECTED_PARAMETERS, TaskSchedule,
                         TrainingEngine, make_model, rollback_log_records)
from critical_ising.masked_generation import corrupt_tokens, nelbo_loss_and_accuracy
from critical_ising.stage1_data import inspect_parent_source
from critical_ising.stage1_pipeline import _learning_rate


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def setup(tmp_path):
    cfg = read_json(PACKAGE / "configs/q0.json")
    cfg["model"].update(n_layer=1, n_embd=16, n_head=2)
    cfg["training"].update(width=4, warmup_updates=2)
    rng = np.random.default_rng(712)
    path = tmp_path / "train_chain0.npz"
    np.savez(path, spins=rng.choice([-1, 1], size=(7, 8, 8)).astype(np.int8),
             beta=np.log1p(np.sqrt(2)) / 2, length=8, chain=0, seed=482)
    source = inspect_parent_source(path, source_run="cpu_test", split="train")
    seeds = seed_manifest(271829)
    identity = {"source_sha256": "test-source-v1", "data_manifest_sha256": "test-data-v1"}
    lock = {"locked_updates": 15, "warmup_updates": 2, "cosine_endpoint": 15, "purpose": "CPU logic test only"}
    return dict(cfg=cfg, sources={"train": [source]}, device="cpu",
                seed_manifest=seeds, identity=identity, locked_updates=15,
                _test_only=True), lock


def same_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same_tree(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same_tree(a, b)
    else:
        assert left == right


def test_exact_medium_parameters_and_fixed_configuration():
    cfg = read_json(PACKAGE / "configs/q0.json")
    model = make_model(cfg["model"])
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAMETERS == 1_603_840
    assert model.config.n_layer == 8 and model.config.n_head == 8
    assert model.config.n_embd // model.config.n_head == 16
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert model.config.dropout == 0.05
    assert model.config.rope_coordinate_scale == 1.0
    assert cfg["training"]["width"] == 96 and cfg["sampling"]["width"] == 96
    stub = TrainingEngine.__new__(TrainingEngine)
    stub.cfg = cfg; stub.training = cfg["training"]; stub.width = 96
    stub.locked_updates = 5000; stub.test_only = False; stub.preflight = False
    stub._validate_configuration()
    for field, wrong in (("width", 64), ("rope_scale", 0.3), ("microbatch_size", 2),
                         ("ensure_at_least_one", True), ("force_all_mask_probability", 0.02)):
        changed = deepcopy(cfg["training"]); changed[field] = wrong
        stub.training = changed
        with pytest.raises(ValueError):
            stub._validate_configuration()
    bad_model = dict(cfg["model"], rope_coordinate_scale=0.3)
    with pytest.raises(ValueError):
        make_model(bad_model)


def test_task_blocks_early_cycles_and_rng_independence():
    schedule = TaskSchedule(11, 12, 13)
    rows = [schedule.next() for _ in range(130)]
    for start in range(0, 130, 10):
        roles = [r["role"] for r in rows[start:start + 10]]
        assert roles.count("ordinary") == 8 and roles.count("early") == 2
    early = [r for r in rows if r["role"] == "early"]
    assert sorted(r["early_index"] for r in early[:13]) == list(range(13))
    assert sorted(r["early_index"] for r in early[13:]) == list(range(13))
    assert schedule.early_counts == [2] * 13
    for row in rows:
        if row["role"] == "ordinary":
            assert 0.2 <= row["sampled_t"] < 1
        else:
            assert row["sampled_t"] == float(np.float32(EARLY_TIMES[row["early_index"]]))
            assert row["sampled_t"] >= 0.95
    first, second = TaskSchedule(11, 12, 13), TaskSchedule(11, 12, 13)
    for _ in range(100):
        second.ordinary_rng.random(3)
        a, b = first.next(), second.next()
        assert (a["role"], a["early_index"]) == (b["role"], b["early_index"])


def test_original_nelbo_and_unmodified_bernoulli_mask():
    clean = torch.tensor([[[0, 1], [1, 0]]])
    generator = torch.Generator().manual_seed(77)
    noisy, mask = corrupt_tokens(clean, 1.0, ensure_at_least_one=False,
                                  force_all_mask_probability=0.0, generator=generator)
    assert bool(mask.all()) and torch.equal(noisy, torch.full_like(clean, 2))
    logits = torch.tensor([[[[1.0, 0.0], [0.2, -0.1]], [[-1.0, 0.1], [0.4, 0.8]]]], requires_grad=True)
    subset = torch.tensor([[[True, False], [True, False]]])
    loss, _ = nelbo_loss_and_accuracy(logits, clean, subset, 0.2)
    per_site = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), clean.reshape(-1), reduction="none").reshape_as(clean)
    expected = (per_site * subset).sum() / (4 * 0.2)
    assert torch.equal(loss, expected)
    assert not torch.isclose(loss, per_site[subset].mean())
    zero_loss, accuracy = nelbo_loss_and_accuracy(logits, clean, torch.zeros_like(subset), 0.2)
    assert zero_loss.item() == 0 and torch.isnan(accuracy)


def test_two_microbatches_equal_manual_gradient_accumulation(setup):
    kwargs, _ = setup
    engine, reference = TrainingEngine(**kwargs), TrainingEngine(**kwargs)
    before_cpu_rng = torch.get_rng_state().clone()
    record = engine.step()
    assert torch.equal(torch.get_rng_state(), before_cpu_rng)
    manual_losses, manual_tasks = [], []
    reference.optimizer.zero_grad(set_to_none=True)
    reference.model.train()
    lr = _learning_rate(1, **reference.lr_config)
    for group in reference.optimizer.param_groups:
        group["lr"] = lr
    with reference._model_random_stream():
        for _ in range(2):
            task = reference.schedule.next()
            batch = reference.pool.sample_batch(batch_size=1, crop_size=4)
            clean = torch.from_numpy(batch.tokens).long()
            t = torch.tensor([task["sampled_t"]], dtype=torch.float32)
            noisy, mask = corrupt_tokens(clean, t, ensure_at_least_one=False,
                                          force_all_mask_probability=0, generator=reference.corruption_rng)
            logits = reference.model(noisy, mask_ratio=t, rope_scale=1.0)
            loss, _ = nelbo_loss_and_accuracy(logits.float(), clean, mask, t)
            manual_losses.append(float(loss)); manual_tasks.append(task)
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(reference.model.parameters(), 1.0, error_if_nonfinite=True)
        reference.optimizer.step()
    assert record["loss"] == sum(manual_losses) / 2
    assert record["global_microstep"] == 2 and record["update"] == 1
    for row, task in zip(record["microsteps"], manual_tasks, strict=True):
        assert row["sampled_t"] == task["sampled_t"]
        assert row["width"] == 4 and row["rope_scale"] == 1
        assert row["K"] + row["mask_count"] == 16
    same_tree(engine.model.state_dict(), reference.model.state_dict())
    same_tree(engine.optimizer.state_dict(), reference.optimizer.state_dict())


def test_midblock_full_restore_matches_continuous_cpu(setup, tmp_path):
    kwargs, lock = setup
    continuous = TrainingEngine(**kwargs)
    for _ in range(3):
        continuous.step()
    assert continuous.schedule.task_cursor == 6
    path = tmp_path / "latest.pt"
    continuous.save(path, lock)
    resumed = TrainingEngine(**kwargs, checkpoint=path)
    assert resumed.update == 3 and resumed.global_microstep == 6
    for _ in range(9):
        left, right = continuous.step(), resumed.step()
        for key in ("update", "global_microstep", "learning_rate", "loss", "microsteps", "task_counts",
                    "early_time_counts", "k_zero_count", "all_mask_t_counts", "gradient_norm_before_clip"):
            same_tree(left[key], right[key])
    same_tree(continuous.model.state_dict(), resumed.model.state_dict())
    same_tree(continuous.optimizer.state_dict(), resumed.optimizer.state_dict())
    same_tree(continuous.schedule.state_dict(), resumed.schedule.state_dict())
    same_tree(continuous.pool.rng.bit_generator.state, resumed.pool.rng.bit_generator.state)
    assert all(int(s["step"]) == 12 for s in resumed.optimizer.state.values())
    assert all(s["exp_avg"].dtype == torch.float32 and s["exp_avg_sq"].dtype == torch.float32
               for s in resumed.optimizer.state.values())


def test_evaluation_does_not_change_next_training_step(setup):
    kwargs, lock = setup
    a = TrainingEngine(**kwargs)
    a.step(); snapshot = a.state_dict(lock)
    b = TrainingEngine(**kwargs, checkpoint=snapshot)
    cpu_state = torch.get_rng_state().clone()
    with a.evaluation_context() as model:
        assert not model.training
        _ = torch.rand(37)
        _ = model(torch.full((1, 4, 4), 2), mask_ratio=1.0, rope_scale=1.0)
    assert a.model.training and torch.equal(torch.get_rng_state(), cpu_state)
    # Even unrelated caller randomness cannot consume the engine dropout stream.
    torch.rand(53)
    ra, rb = a.step(), b.step()
    same_tree(ra["microsteps"], rb["microsteps"])
    same_tree(a.model.state_dict(), b.model.state_dict())


def test_restore_refuses_missing_state_wrong_identity_and_budget(setup):
    kwargs, lock = setup
    engine = TrainingEngine(**kwargs)
    engine.step(); original = engine.state_dict(lock)
    for key in ("optimizer_state", "model_cpu_rng", "corruption_rng", "parent_rng", "task_schedule", "identity"):
        bad = deepcopy(original); del bad[key]
        with pytest.raises(ValueError, match="missing"):
            engine.restore(bad)
    for key in ("config", "identity", "seed_manifest"):
        bad = deepcopy(original); bad[key]["unexpected"] = True
        with pytest.raises(ValueError, match="identity"):
            engine.restore(bad)
    bad = deepcopy(original); bad["global_microstep"] += 1
    with pytest.raises(ValueError, match="boundary"):
        engine.restore(bad)
    bad = deepcopy(original); bad["task_schedule"]["early_cursor"] += 1
    with pytest.raises(ValueError):
        engine.restore(bad)
    bad = deepcopy(original); first = next(iter(bad["optimizer_state"]["state"].values())); del first["exp_avg"]
    with pytest.raises(ValueError):
        engine.restore(bad)
    with pytest.raises(ValueError, match="budget lock"):
        engine.restore(original, budget_lock=dict(lock, reason="changed"))
    with pytest.raises(ValueError, match="cannot be rewritten"):
        engine.state_dict(dict(lock, reason="changed"))
    bad_kwargs = deepcopy(kwargs); bad_kwargs["preflight"] = True
    with pytest.raises(ValueError, match="independent seed"):
        TrainingEngine(**bad_kwargs)


def test_invalid_spins_and_failed_half_update_cannot_be_saved(setup, tmp_path, monkeypatch):
    kwargs, lock = setup
    source = kwargs["sources"]["train"][0]
    np.savez(source.path, spins=np.zeros((7, 8, 8), dtype=np.int8),
             beta=np.log1p(np.sqrt(2)) / 2, length=8, chain=0, seed=482)
    engine = TrainingEngine(**kwargs)
    with pytest.raises(ValueError, match="spins"):
        engine.step()
    with pytest.raises(RuntimeError, match="partial or failed"):
        engine.save(tmp_path / "bad.pt", lock)
    assert not (tmp_path / "bad.pt").exists()
    assert engine.failure_info["last_completed_update"] == 0


def test_second_microbatch_failure_is_not_a_checkpoint_boundary(setup, tmp_path, monkeypatch):
    kwargs, lock = setup
    engine = TrainingEngine(**kwargs)
    module = importlib.import_module("q0.training")
    original = module.nelbo_loss_and_accuracy
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise FloatingPointError("injected second-microbatch failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "nelbo_loss_and_accuracy", fail_second)
    with pytest.raises(FloatingPointError):
        engine.step()
    assert engine.update == 0 and engine.global_microstep == 0
    assert engine.failure_info["completed_microsteps_in_attempt"] == 1
    with pytest.raises(RuntimeError, match="partial or failed"):
        engine.save(tmp_path / "partial.pt", lock)
    assert not (tmp_path / "partial.pt").exists()


def test_parent_file_change_is_detected_even_on_same_engine_restore(setup):
    kwargs, lock = setup
    engine = TrainingEngine(**kwargs)
    snapshot = engine.state_dict(lock)
    source = kwargs["sources"]["train"][0]
    with source.path.open("ab") as output:
        output.write(b"changed-after-construction")
    with pytest.raises(ValueError, match="parent file changed"):
        engine.restore(snapshot)


def test_log_rollback_is_explicit_and_deduplicated():
    rows = [dict(update=i, global_microstep=2 * i, marker=k)
            for k, i in enumerate((1, 2, 3, 4, 5, 3))]
    valid, event = rollback_log_records(rows, 3)
    assert [x["update"] for x in valid] == [1, 2, 3]
    assert valid[-1]["marker"] == 5
    assert [x["reason"] for x in event["discarded"]].count("after_checkpoint") == 2
    assert [x["reason"] for x in event["discarded"]].count("duplicate_update") == 1
    assert event["checkpoint_microstep"] == 6
