"""Q0-A branching and atomic two-arm Q0-B checkpoint transactions."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import random
import time
from typing import Mapping
from uuid import uuid4

import numpy as np
import torch

from q0.common import atomic_json, canonical_hash, read_json, sha256, validate_config
from q0.training import make_model

SCHEMA = "q0b-paired-checkpoint-v1"


@dataclass
class Arm:
    name: str
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return deepcopy(value)


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=[s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])


def validate_rng(state):
    require(set(state) == {"python", "numpy", "torch_cpu", "torch_cuda"}, "Incomplete process RNG state")
    random.Random().setstate(state["python"])
    probe = np.random.RandomState(); probe.set_state(state["numpy"])
    torch.Generator(device="cpu").set_state(state["torch_cpu"])
    require(isinstance(state["torch_cuda"], list), "Invalid CUDA RNG state list")
    for item in state["torch_cuda"]:
        require(isinstance(item, torch.Tensor) and item.dtype == torch.uint8 and item.ndim == 1 and item.numel() > 0,
                "Invalid CUDA RNG payload")
    if torch.cuda.is_available():
        require(len(state["torch_cuda"]) == torch.cuda.device_count(), "CUDA RNG device count changed")
        for index, item in enumerate(state["torch_cuda"]):
            torch.Generator(device=f"cuda:{index}").set_state(item.cpu())
    else:
        require(not state["torch_cuda"], "CUDA checkpoint cannot resume without CUDA")


def install_rng(state):
    validate_rng(state)
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values(): yield from _tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value: yield from _tensors(child)


def assert_independent_arms(arms):
    require(set(arms) == {"C", "P"}, "Exactly C and P arms are required")
    pointers = []
    for name in ("C", "P"):
        arm = arms[name]
        tensors = list(arm.model.parameters()) + list(_tensors(arm.optimizer.state_dict()))
        pointers.append({(str(x.device), x.untyped_storage().data_ptr()) for x in tensors if x.numel()})
    require(not pointers[0].intersection(pointers[1]), "C/P share mutable parameter or optimizer storage")
    return True


def validate_arm_payload(arm, payload, cfg, expected_step):
    require(set(payload) == {"model_state", "optimizer_state"}, "Incomplete arm payload")
    target = arm.model.state_dict(); model = payload["model_state"]
    require(set(model) == set(target), "Model keys differ")
    for key, tensor in model.items():
        require(isinstance(tensor, torch.Tensor) and tensor.shape == target[key].shape and tensor.dtype == torch.float32 and
                bool(torch.isfinite(tensor).all()), f"Invalid model tensor: {key}")
    opt = payload["optimizer_state"]
    require(set(opt) == {"state", "param_groups"} and len(opt["param_groups"]) == 1, "Invalid AdamW groups")
    group = opt["param_groups"][0]; current = arm.optimizer.state_dict()["param_groups"][0]
    require(group["params"] == current["params"], "AdamW parameter order differs")
    for key, wanted in current.items():
        if key not in ("lr", "initial_lr"):
            require(group.get(key) == wanted, f"AdamW option differs: {key}")
    require(group["lr"] == cfg["training"]["learning_rate"], "AdamW learning rate differs")
    require(set(opt["state"]) == set(group["params"]), "Missing per-parameter AdamW state")
    for pid, param in zip(group["params"], arm.model.parameters(), strict=True):
        item = opt["state"][pid]
        require(set(item) == {"step", "exp_avg", "exp_avg_sq"}, "Incomplete AdamW moments")
        step = item["step"]
        require(isinstance(step, torch.Tensor) and step.dtype == torch.float32 and step.numel() == 1 and
                float(step) == expected_step, "AdamW step does not equal lineage update")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = item[key]
            require(tensor.shape == param.shape and tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()),
                    f"Invalid AdamW {key}")
        require(bool((item["exp_avg_sq"] >= 0).all()), "Negative AdamW squared moment")


def branch_from_q0a(source_checkpoint, q0b_config, *, device="cpu", verified_sha256=None, _test_only=False):
    """Create independent C/P objects, retaining Q0-A AdamW moments and steps.

    A mapping is accepted only with the hash certified by source.verify_source;
    a path is hashed here. This is deliberately separate from Q0-B resume.
    """
    cfg = q0b_config
    if isinstance(source_checkpoint, Mapping):
        state = source_checkpoint
        require(verified_sha256 is not None or _test_only, "In-memory source requires verified checkpoint hash")
        actual = verified_sha256
    else:
        path = Path(source_checkpoint)
        actual = sha256(path)
        state = torch.load(path, map_location="cpu", weights_only=False)
    if not _test_only:
        require(actual == cfg["source"]["q0a_checkpoint_sha256"], "Q0-A checkpoint SHA256 mismatch")
        validate_config(state["config"])
        require(state["identity"]["source_sha256"] == cfg["source"]["q0a_source_sha256"], "Q0-A source identity mismatch")
        require(state["config"]["model"] == cfg["model"], "Source model configuration differs")
        require(state["preflight"] is False and state["test_only"] is False, "Source is not a formal checkpoint")
    require(state["schema"] == "q0-full-training-v1", "Source is not Q0-A full training state")
    require(state["update"] == cfg["parent_update"] and state["global_microstep"] == 2*cfg["parent_update"] and
            state["locked_updates"] == cfg["parent_update"], "Source has not reached the required parent endpoint")
    arms = {}
    devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        for name in ("C", "P"):
            model = make_model(cfg["model"], device, require_medium=not _test_only)
            if not _test_only:
                require(sum(p.numel() for p in model.parameters()) == 1603840, "Wrong model size")
            t = cfg["training"]
            optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], betas=tuple(t["betas"]),
                                          eps=t["eps"], weight_decay=t["weight_decay"])
            arm = Arm(name, model, optimizer)
            payload = dict(model_state=state["model_state"], optimizer_state=cpu_copy(state["optimizer_state"]))
            # Retain every moment and step, changing only the declared LR clock.
            for group in payload["optimizer_state"]["param_groups"]:
                group["lr"] = t["learning_rate"]
            validate_arm_payload(arm, payload, cfg, cfg["parent_update"])
            model.load_state_dict(payload["model_state"], strict=True)
            optimizer.load_state_dict(payload["optimizer_state"])
            arms[name] = arm
    assert_independent_arms(arms)
    return arms


def _write_tensor_file(path, state):
    with path.open("xb") as output:
        torch.save(state, output); output.flush(); os.fsync(output.fileno())


def _sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


def save_pair(directory, arms, common, *, tag="latest"):
    """Write both immutable arms before publishing any resumable common manifest."""
    require(tag == "latest" or tag == f"step_{common['local_update']:06d}", "Invalid checkpoint tag")
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    commit_id = f"u{common['local_update']:06d}_{uuid4().hex}"
    commit_dir = directory / "commits" / commit_id; commit_dir.mkdir(parents=True)
    common = cpu_copy(common)
    rows = {}
    for name in ("C", "P"):
        state = dict(schema=SCHEMA, arm=name, common=common,
                     model_state=cpu_copy(arms[name].model.state_dict()),
                     optimizer_state=cpu_copy(arms[name].optimizer.state_dict()))
        path = commit_dir / f"{name}.pt"
        _write_tensor_file(path, state)
        rows[name] = dict(path=path.relative_to(directory).as_posix(), sha256=sha256(path), local_update=common["local_update"])
    _sync_directory(commit_dir)
    _sync_directory(commit_dir.parent)
    manifest = dict(schema=SCHEMA, commit_id=commit_id, local_update=common["local_update"],
                    lineage_update=common["lineage_update"], parent_update=common["parent_update"],
                    plan_sha256=common["plan_sha256"], identity=common["identity"], arms=rows,
                    committed_unix=time.time())
    target = directory / f"{tag}.json"
    if tag != "latest" and target.exists():
        raise FileExistsError(f"Refusing to overwrite a retained checkpoint: {target}")
    atomic_json(target, manifest, exclusive=(tag != "latest"))
    if tag != "latest": atomic_json(directory / "latest.json", manifest)
    _sync_directory(directory)
    return target


def _same(left, right):
    if isinstance(left, torch.Tensor): return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray): return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict): return isinstance(right, dict) and left.keys() == right.keys() and all(_same(left[k],right[k]) for k in left)
    if isinstance(left, (list,tuple)): return isinstance(right,type(left)) and len(left)==len(right) and all(_same(a,b) for a,b in zip(left,right))
    return left == right


def resume_q0b(q0b_checkpoint, frozen_q0b_manifest):
    """Read and validate a complete common commit; never infer a pair from files.

    frozen_q0b_manifest maps immutable common-header keys to expected values.
    Installation into models is performed only after both payloads validate.
    """
    checkpoint = Path(q0b_checkpoint).resolve()
    manifest = read_json(checkpoint)
    require(manifest["schema"] == SCHEMA and set(manifest["arms"]) == {"C","P"}, "Incomplete paired manifest")
    states = {}
    for name in ("C", "P"):
        row = manifest["arms"][name]
        path = (checkpoint.parent / row["path"]).resolve()
        require(path.is_relative_to(checkpoint.parent / "commits"), "Checkpoint path escapes commit storage")
        require(sha256(path) == row["sha256"], f"Checkpoint hash mismatch: {name}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        require(state["schema"] == SCHEMA and state["arm"] == name, "Wrong arm checkpoint identity")
        require(state["common"]["local_update"] == manifest["local_update"] == row["local_update"], "Partial paired progress")
        for key, expected in frozen_q0b_manifest.items():
            require(_same(state["common"].get(key), expected), f"Q0-B frozen checkpoint identity differs: {key}")
        states[name] = state
    require(_same(states["C"]["common"], states["P"]["common"]), "C/P checkpoint common states differ")
    common = states["C"]["common"]
    for key in ("lineage_update", "parent_update", "plan_sha256", "identity"):
        require(manifest[key] == common[key], f"Pair manifest/header mismatch: {key}")
    validate_rng(common["rng_state"])
    return dict(common=common, arms={name: {key: states[name][key] for key in ("model_state","optimizer_state")}
                                    for name in ("C","P")}, manifest=manifest)
