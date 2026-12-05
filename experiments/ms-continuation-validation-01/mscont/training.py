"""Matched hard-label continuation with the pinned V2 runner and input stream."""

from collections import Counter
from copy import deepcopy
import csv
from functools import lru_cache
import gzip
import hashlib
from itertools import zip_longest
from pathlib import Path
import time
from types import FunctionType

import numpy as np


SEEDS = (271830, 271831)
START = 50_000
UPDATES = 15_000
WIDTHS = (32, 48, 64)
BATCHES = {32: 4, 48: 2, 64: 1}
NODES = (0, 5000, 10_000, 15_000)
ARMS = ("C0", "C25")
SCRATCH_UPDATES = 60
EXPECTED_REPLACEMENTS = {271830: 2412, 271831: 2400}
EXPECTED_SCHEDULES = {
    271830: "acdef08de907fabd1cdbbbbf61947b830e82082a83bad08880b673a981888bc2",
    271831: "85578df2df0f69c470ebfde2b39eb5d794e044eb5517ce25a089efc2333ffed0",
}
PINNED_CODE = {
    "training": "9075c2c51d0238e24e7705d0e1d0c7a2576477c0bce3ca63e86ff6ac453f0422",
    "training_inputs": "9f6950c5c4debd6b52127628da261f6b22d656d2dc99275bd55c2841251d9d38",
    "runner": "9d2ed745d2e06c52762ece054874cf5f9f6304a1d117d4c6a25f96463cf69d0a",
}
HISTORICAL_HASHES = {
    271830: {
        "branch_config.json": "0408ea363f18926a44b4fc24a40a1170d030e38fe8fc25dcd11294fad0bf963d",
        "training_status.json": "f11ef26c13858d699ce25d16686f260de2bee42be40d1d87e4deccef3fcbf968",
        "rope_scale_schedule.npz": "a71471c8bb6fdbcf5ccc68fe29867bbb4bc4685aa4c559655670ca16aa3ab69c",
        "checkpoint_00000.pt": "69b6acc1103310efb2ff91735880d8f660022f333d51130690b3061a559f11ba",
        "checkpoint_05000.pt": "d16d8252170c0e59dadab386eec796c9cbe70f40f95a0f143833557497470a86",
        "checkpoint_10000.pt": "431fc829f00661c398deee8c2f22d94c8c77e0ea1656df5d45157645456d2663",
        "checkpoint_final.pt": "18e75e19659513db160715d14776df4d57f270bd61d2c3349cd85893dbd1b6ce",
    },
    271831: {
        "branch_config.json": "0bd65eaa5143cad6a38df679501cb72698c3224a5df5bf687e2329f2e314d894",
        "training_status.json": "e10b6ad52336a3a87b2dc569479df1894d33306d88d1628a48d9e58b84c22ade",
        "rope_scale_schedule.npz": "7b82dd7d9473e8694cdd76380c88eaab9faadd60de696dbef701c27974dca771",
        "checkpoint_00000.pt": "eac7f4d8dc3eda79324a46f0dcef4f2ce7f7e88a3af0668d2e23ee4755a927b7",
        "checkpoint_05000.pt": "da2cd6035cc39785f342dc00b6abeebc8731dfa053feafcc8bc8e8f72f1df8b1",
        "checkpoint_10000.pt": "5429ddf0c58bf2de7f39f72e95662507324676067ef6d4ea483930e23cb51dd3",
        "checkpoint_final.pt": "a2185510f84e279dc2155cab9f16d357c25e03d01cc7adda3aae9fe280b2d805",
    },
}


class PairingError(ValueError):
    """Training artifacts or realized events fail the paired protocol."""


def _require(condition, message):
    if not condition:
        raise PairingError(message)


def _event_slot(update, micro):
    global_index = 2 * (START + update - 1) + micro
    width = WIDTHS[global_index % len(WIDTHS)]
    w64_visit = (global_index - 2 * START) // len(WIDTHS) + 1
    return width, width == 64 and w64_visit % 4 == 0


def _checkpoint_path(folder, update):
    return folder / ("checkpoint_final.pt" if update == UPDATES else f"checkpoint_{update:05d}.pt")


@lru_cache(maxsize=1)
def _backend():
    from mslearnability import runner, training as native, training_inputs

    sha = native.sha256
    modules = (native, training_inputs, runner)
    for module in modules:
        identity = module.__name__.rsplit(".", 1)[-1]
        _require(sha(Path(module.__file__)) == PINNED_CODE[identity],
                 f"Imported V2 {identity} source does not match the frozen code")
    return runner, native, training_inputs


def _private_function(function, names):
    local = FunctionType(function.__code__, names, function.__name__, function.__defaults__, function.__closure__)
    local.__kwdefaults__ = function.__kwdefaults__
    return local


def _training_functions(native, **overrides):
    names = dict(native._train.__globals__, **overrides)
    names["_train"] = _private_function(native._train, names)
    return _private_function(native.train_branch, names)


@lru_cache(maxsize=1)
def _capacity_inputs_type():
    _, native, inputs = _backend()

    class PairedCapacityInputs(inputs.CapacityInputs):
        def schedule(self, seed, updates):
            try:
                result = super().schedule(seed, updates)
                self.schedule_provenance = {"kind": "verified archived table and original seed"}
                return result
            except (OSError, KeyError, ValueError) as exc:
                failure = str(exc)

            def recover(schedule_seed):
                return inputs.build_rope_scale_schedule(list(native.historical.SCALES), len(WIDTHS),
                                                        START + max(updates, UPDATES), 2, schedule_seed)

            # Regenerate from the pinned Capacity seed rule and authenticate the original full table.
            historical_seed = 332829 + (seed - 271829)
            candidate = recover(historical_seed)
            digest = native.historical._array_hash(candidate[:START + UPDATES])
            if digest == EXPECTED_SCHEDULES[seed]:
                kind, selected_seed = "original table recovered by its pinned full hash", historical_seed
            else:
                selected_seed = 1_622_021 + seed
                kind = "new matched near-equal-frequency schedule"
                candidate = recover(selected_seed)
            self.schedule_provenance = {"kind": kind, "seed": selected_seed, "archive_failure": failure}
            return candidate[:START + updates]

    return PairedCapacityInputs


@lru_cache(maxsize=1)
def _paired_trainer():
    _, native, inputs = _backend()

    class PairedStream(inputs.TaskStream):
        def __init__(self, ordinary, seed, updates, schedule, arm, state=None):
            super().__init__(ordinary, seed, updates, schedule, arm, state)
            self.force_lambda_one = {"C0": False, "C25": True}[arm]

        def sample(self, update, micro):
            width, slot = _event_slot(update, micro)
            batch, clean, sampled_t, corrupted, mask = self.ordinary.sample(width, BATCHES[width])
            scale = 1.0 if slot and self.force_lambda_one else float(self.schedule[START + update - 1, micro])
            return inputs.TrainingEvent(batch, clean, sampled_t, corrupted, mask, scale, slot, -1, None)

    return _training_functions(native, TaskStream=PairedStream, CapacityInputs=_capacity_inputs_type(),
                               FORMAL_NODES={UPDATES: NODES}, ARMS=ARMS)


def _environment(repo, root):
    runner, native, _ = _backend()
    paths, _, _, _, sources = runner.sources(Path(repo).resolve(), Path(root).resolve())
    args = runner._training_args(paths, sources, "cuda")
    return native, _capacity_inputs_type()(paths["capacity"]), args


def _event_rows(native, folder, status):
    try:
        native._verify_chunks(folder, status["chunks"], status["updates"])
        for chunk in status["chunks"]:
            with gzip.open(folder / chunk["pair_path"], "rt", newline="", encoding="utf8") as file:
                rows = csv.DictReader(file)
                _require(tuple(rows.fieldnames or ()) == native.PAIR_COLUMNS, "Invalid event trace schema")
                yield from rows
    except (ValueError, KeyError, OSError) as exc:
        raise PairingError(f"Invalid event chunks in {folder}: {exc}") from exc


def _time_stream(origin):
    rng = np.random.default_rng()
    rng.bit_generator.state = deepcopy(origin["random_state"]["sampled_t_verified_reference"])
    return rng


def _trace_audit(native, arms, schedule, origin, updates, deadline=None):
    """Compare realized rows and authenticate every planned scale/time value."""
    _require(set(arms) in ({"C25"}, set(ARMS)), "Unexpected trace audit arms")
    rng = _time_stream(origin)
    exposure = {arm: {width: {"scales": Counter(), "visible_k": Counter(),
                             "sampled_t_bins": np.zeros(16, dtype=np.int64)}
                      for width in WIDTHS} for arm in arms}
    hashers = {arm: hashlib.sha256() for arm in arms}
    assigned = changed = total = 0
    for index, rows in enumerate(zip_longest(*arms.values())):
        _require(all(row is not None for row in rows), "The paired traces have different lengths")
        update, micro = divmod(index, 2)
        update += 1
        _require(update <= updates, "The trace has excess events")
        if index % 512 == 0:
            native.check_time(deadline)
        width, slot = _event_slot(update, micro)
        scale = float(schedule[START + update - 1, micro])
        times = rng.uniform(.2, 1.0, BATCHES[width]).astype(np.float32)
        time_hash = native.historical._array_hash(times)
        time_bin = np.bincount(np.clip(((times.astype(np.float64) - .2) / .05).astype(int), 0, 15),
                               minlength=16)
        assigned += int(slot)
        changed += int(slot and scale != 1.0)
        for arm, row in zip(arms, rows, strict=True):
            expected_scale = 1.0 if arm == "C25" and slot else scale
            location = f"{arm} {update}/{micro}"
            _require(
                (int(row["update"]), int(row["micro"]), int(row["width"]), int(row["batch_size"]))
                == (update, micro, width, BATCHES[width])
                and int(row["auxiliary"]) == slot and float(row["rope_scale"]) == expected_scale,
                f"Event location, role or scale differs at {location}",
            )
            _require(row["time_sha256"] == time_hash and row["assigned_k"] == "-1"
                     and row["soft"] == "0" and row["fallback"] == "0" and row["support"] == "",
                     f"Ordinary Bernoulli hard-label path differs at {location}")
            counts = [int(value) for value in row["observed_k"].split(",")]
            _require(len(counts) == BATCHES[width] and all(0 <= k <= width * width for k in counts),
                     f"Invalid realized visible counts at {location}")
            width_exposure = exposure[arm][width]
            width_exposure["scales"][str(expected_scale)] += 1
            width_exposure["visible_k"].update(map(str, counts))
            width_exposure["sampled_t_bins"] += time_bin
            hashers[arm].update(bytes.fromhex(native.canonical_hash(row)))
        if len(rows) == 2:
            differences = [field for field in native.PAIR_COLUMNS if rows[0][field] != rows[1][field]]
            expected = ["rope_scale"] if slot and scale != 1.0 else []
            _require(differences == expected, f"Out-of-protocol input at {update}/{micro}: {differences}")
        total += 1
    _require(total == 2 * updates, "The training trace has missing events")
    _require(updates != UPDATES or assigned == 2500, "Incorrect formal count of W64 intervention slots")
    for by_width in exposure.values():
        for width, values in by_width.items():
            values["scales"] = dict(values["scales"])
            values["visible_k"] = dict(values["visible_k"])
            values["sampled_t_bins"] = values["sampled_t_bins"].tolist()
            values["microbatches"] = sum(values["scales"].values())
            values["windows"] = sum(values["visible_k"].values())
            _require(updates != UPDATES or (values["microbatches"], values["windows"])
                     == (10_000, 10_000 * BATCHES[width]), "Formal exposure counts differ")
    return {"events": total, "designated_slots": assigned, "changed_slots": changed,
            "exposure": exposure, "sampled_t_bin_edges": np.linspace(.2, 1, 17).tolist(),
            "event_hashes": {arm: digest.hexdigest() for arm, digest in hashers.items()}}


def _tree_equal(left, right, torch):
    if torch.is_tensor(left) or torch.is_tensor(right):
        return torch.is_tensor(left) and torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            _tree_equal(value, right[key], torch) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            _tree_equal(x, y, torch) for x, y in zip(left, right, strict=True)
        )
    return left == right


def _checkpoint_audit(native, folder, status, origin, arm, deadline):
    result = {}
    for step in NODES:
        native.check_time(deadline)
        path = _checkpoint_path(folder, step)
        result[str(START + step)] = native.sha256(path)
        expected = (status["final_checkpoint_sha256"] if step == UPDATES
                    else status["nodes"][str(step)]["checkpoint_sha256"])
        _require(result[str(START + step)] == expected, f"Checkpoint digest differs: {path}")
        state = native.torch.load(path, weights_only=True, map_location="cpu")
        optimizer = state["optimizer_state"]
        _require(state["seed"] == status["seed"] and state["arm"] == arm
                 and state["update"] == START + step and state["branch_updates"] == step
                 and state["loss_objective"] == "nelbo" and state["mask_conditioning"] == "sampled_t"
                 and state["model_config"] == origin["model_config"]
                 and len(optimizer["state"]) == 56 and len(optimizer["param_groups"]) == 1
                 and all(int(value["step"].item()) == START + step for value in optimizer["state"].values()),
                 f"Checkpoint training identity differs: {path}")
        _require(native._state_hash(state["model_state"]) == status["nodes"][str(step)]["model_sha256"],
                 f"Checkpoint model fingerprint differs: {path}")
        if step == 0:
            historical_rng = origin["random_state"]
            expected_group = [dict(group, lr=native.LR) for group in origin["optimizer_state"]["param_groups"]]
            _require(_tree_equal(state["model_state"], origin["model_state"], native.torch)
                     and _tree_equal(optimizer["state"], origin["optimizer_state"]["state"], native.torch)
                     and _tree_equal(optimizer["param_groups"], expected_group, native.torch),
                     f"Restored F50 model or optimizer differs: {path}")
            _require(all(_tree_equal(state["task_state"][key], historical_rng[key], native.torch)
                         for key in ("parent_pool", "sampled_t_verified_reference", "corruption_generator"))
                     and all(_tree_equal(state["model_rng"][key], historical_rng[key], native.torch)
                             for key in ("global_torch", "python", "numpy_global")),
                     f"Restored F50 data, mask or dropout RNG differs: {path}")
    return result


def _historical_branch(native, hist, seed, origin, schedule, deadline):
    folder = hist / "training" / f"medium_{seed}_C"
    hashes = HISTORICAL_HASHES[seed]
    for name, wanted in hashes.items():
        path = folder / name
        _require(path.is_file() and native.sha256(path) == wanted, f"Historical file missing or different: {path}")
    status = native.read_json(folder / "training_status.json")
    config = native.read_json(folder / "branch_config.json")
    _require(status["seed"] == config["seed"] == seed and status["arm"] == config["arm"] == "C"
             and config["origin_sha256"] == native.ORIGINS[seed] and status["complete"]
             and status["formal_updates"] == UPDATES and config["planned_updates"] == UPDATES
             and config["extended_schedule_sha256"] == native.historical._array_hash(schedule),
             "Historical C25 identity does not match the nominal protocol")
    with np.load(folder / "rope_scale_schedule.npz", allow_pickle=False) as archive:
        _require(np.array_equal(archive["suffix"], schedule[START:]), "Unoverridden V2 scale schedule differs")
    _checkpoint_audit(native, folder, status, origin, "C", deadline)
    matched = _trace_audit(native, {"C25": _event_rows(native, folder, status)}, schedule, origin, UPDATES, deadline)
    _require(matched["changed_slots"] == EXPECTED_REPLACEMENTS[seed]
             and matched["exposure"]["C25"][64]["scales"]["1.0"] == {271830: 2769, 271831: 2757}[seed],
             "Legacy C25 lambda exposure counts differ")
    return folder, status, matched


def _scratch_fingerprints(native, root, status):
    result = {}
    for chunk in status["chunks"]:
        with gzip.open(root / chunk["metrics_path"], "rt", newline="", encoding="utf8") as file:
            for row in csv.DictReader(file):
                if row["audit_model_sha256"]:
                    result[row["update"]] = [row["audit_model_sha256"], row["audit_adamw_sha256"]]
    _require(set(result) == {"1", "30", "31", "32", str(SCRATCH_UPDATES)}, "Scratch fingerprints are incomplete")
    return result


def _scratch(native, args, seed, folder, origin, schedule, deadline):
    common = dict(**args, seed=seed, updates=SCRATCH_UPDATES, checkpoint_interval=30,
                  scratch=True, deadline=deadline)
    train = _paired_trainer()
    legacy_train = _training_functions(native, CapacityInputs=_capacity_inputs_type())
    work = {label: folder / label for label in ("legacy", "C0", "C25", "C25_resumed")}
    status = {"legacy": legacy_train(**common, arm="C", output_dir=work["legacy"])}
    for label in ARMS:
        status[label] = train(**common, arm=label, output_dir=work[label])
    interrupted = train(**common, arm="C25", output_dir=work["C25_resumed"], stop_after=31)
    _require(interrupted["complete"] or interrupted["durable_update"] == 31, "Scratch interruption missed its checkpoint")
    status["C25_resumed"] = train(**common, arm="C25", output_dir=work["C25_resumed"])
    _require(all(row["complete"] for row in status.values()), "Incomplete scratch parity run")
    _trace_audit(native, {arm: _event_rows(native, work[arm], status[arm]) for arm in ARMS},
                 schedule, origin, SCRATCH_UPDATES, deadline)
    fingers = {label: _scratch_fingerprints(native, work[label], status[label])
               for label in ("legacy", "C25", "C25_resumed")}
    native_rows = list(_event_rows(native, work["legacy"], status["legacy"]))
    for label in ("C25", "C25_resumed"):
        _require(fingers["legacy"] == fingers[label]
                 and native_rows == list(_event_rows(native, work[label], status[label])),
                 f"Legacy/new scratch train or rollback differs at {label}")
    legacy = native.torch.load(work["legacy"] / "checkpoint_final.pt", map_location="cpu", weights_only=True)
    for label in ("C25", "C25_resumed"):
        restored = native.torch.load(work[label] / "checkpoint_final.pt", map_location="cpu", weights_only=True)
        _require(all(_tree_equal(legacy[key], restored[key], native.torch)
                     for key in ("optimizer_state", "task_state", "model_rng", "model_state")),
                 f"Scratch optimizer or RNG state differs at {label}")
    return status, native_rows, fingers


def preflight_training(repo, root, hist, deadline):
    """Measure an exact short replay and decide if the published C25 is reusable."""
    repo, root = Path(repo).resolve(), Path(root).resolve()
    hist = Path(hist).resolve() if hist is not None else repo / "results/ms_learnability_01_v2_full"
    native, release, args = _environment(repo, root)
    folder = root / "preflight" / "training"
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / "summary.json"
    if summary_path.exists():
        saved = native.read_json(summary_path)
        _require(saved["historical_root"] == str(hist) and saved["capacity_manifest_sha256"] == release.identity
                 and saved["implementation_sha256"] == native.sha256(Path(__file__)),
                 "Preflight identity differs from this invocation")
        return saved

    started = time.monotonic()
    origins = native.audit_origins(args["capacity_release"])
    reuse, evidence = {}, {}
    for seed in SEEDS:
        seed_folder = folder / str(seed)
        seed_folder.mkdir(exist_ok=True)
        schedule = release.schedule(seed, UPDATES)
        origin = release.origin(seed)
        scratch, scratch_rows, fingerprints = _scratch(native, args, seed, seed_folder, origin, schedule, deadline)
        seed_key = str(seed)
        evidence[seed_key] = {
            "scratch": {"fingerprints": fingerprints, "timing": {arm: scratch[arm]["timing"] for arm in ARMS},
                        "backward_determinism": scratch["C25"]["backward_determinism"]},
            "full_schedule_sha256": native.historical._array_hash(schedule),
            "schedule_provenance": release.schedule_provenance,
        }
        try:
            historical, status, audit = _historical_branch(native, hist, seed, origin, schedule, deadline)
            _require(status["backward_determinism"] == scratch["C25"]["backward_determinism"],
                     "Historical and live CUDA training environments differ")
            for archived, observed in zip(_event_rows(native, historical, status), scratch_rows):
                _require(archived == observed, "Exact scratch replay differs from the archived C25 prefix")
            reuse[seed_key] = True
            evidence[seed_key]["historical"] = audit
        except (PairingError, OSError, KeyError) as exc:
            reuse[seed_key] = False
            evidence[seed_key]["historical_reuse_rejection"] = str(exc)
        native.atomic_json(seed_folder / "evidence.json", evidence[seed_key])
        print(f"P0 training {seed}: historical C25 reusable={reuse[seed_key]}", flush=True)
    rate = max(.052, *(row["seconds_per_update"] for info in evidence.values()
                       for row in info["scratch"]["timing"].values()))
    branch_seconds = UPDATES * rate + 75
    result = {"complete": True, "historical_root": str(hist), "historical_sha256": HISTORICAL_HASHES,
              "pinned_code_sha256": PINNED_CODE, "implementation_sha256": native.sha256(Path(__file__)),
              "capacity_manifest_sha256": release.identity, "origins": origins,
              "reuse_c25": reuse, "evidence": evidence, "estimated_branch_seconds": branch_seconds,
              "estimated_training_seconds": branch_seconds * (len(SEEDS) + sum(not ready for ready in reuse.values())),
              "all_rerun_training_seconds": branch_seconds * (2 * len(SEEDS)),
              "wall_seconds": time.monotonic() - started}
    native.atomic_json(summary_path, result)
    return result


def _run_branch(native, args, seed, arm, folder, deadline):
    def progress(event):
        if event["update"] % 1000 == 0:
            print(f"P1 {seed} {arm}: {event['update']}/{event['total']} updates", flush=True)

    status = _paired_trainer()(**args, seed=seed, arm=arm, updates=UPDATES, output_dir=folder,
                              progress=progress, deadline=deadline)
    _require(status["complete"] and status["formal_updates"] == UPDATES, f"Incomplete formal train at {folder}")
    return status


def run_training(repo, root, hist, lock, deadline):
    """Run both fixed starts and expose weight paths only after complete audits."""
    repo, root = Path(repo).resolve(), Path(root).resolve()
    hist = Path(hist).resolve() if hist is not None else repo / "results/ms_learnability_01_v2_full"
    native, release, args = _environment(repo, root)
    frozen = native.read_json(root / "preflight/training/summary.json")
    _require(frozen["complete"] and frozen["historical_root"] == str(hist)
             and frozen["capacity_manifest_sha256"] == release.identity
             and frozen["implementation_sha256"] == native.sha256(Path(__file__)),
             "Training preflight does not match the active inputs")
    if "reuse_c25" in lock:
        _require(lock["reuse_c25"] == frozen["reuse_c25"], "Resource lock differs from the C25 reuse decision")
    output = {}
    weight_lock = {}
    audit_root = root / "audit" / "training"
    audit_root.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        seed_key = str(seed)
        origin, schedule = release.origin(seed), release.schedule(seed, UPDATES)
        _require(native.historical._array_hash(schedule) == frozen["evidence"][seed_key]["full_schedule_sha256"],
                 "Full training schedule differs from P0")
        c0 = root / "training" / f"medium_{seed}_C0"
        c25 = root / "training" / f"medium_{seed}_C25"
        fallback = audit_root / f"{seed}_historical_reuse_failed.json"
        status0 = _run_branch(native, args, seed, "C0", c0, deadline)
        sha0 = _checkpoint_audit(native, c0, status0, origin, "C0", deadline)
        reused = False
        if frozen["reuse_c25"][seed_key] and not fallback.exists():
            try:
                c25_archived, status25, _ = _historical_branch(native, hist, seed, origin, schedule, deadline)
                _require(status0["backward_determinism"] == status25["backward_determinism"],
                         "New training used a different CUDA kernel environment")
                paired = _trace_audit(native, {"C0": _event_rows(native, c0, status0),
                                              "C25": _event_rows(native, c25_archived, status25)},
                                      schedule, origin, UPDATES, deadline)
                c25 = c25_archived
                sha25 = {str(START + step): HISTORICAL_HASHES[seed][_checkpoint_path(c25, step).name]
                         for step in NODES}
                reused = True
            except (PairingError, OSError, KeyError) as exc:
                native.atomic_json(fallback, {"failure": str(exc), "decision": "run new matching C25"})
                print(f"P1 {seed}: historical pair rejected, running matched C25: {exc}", flush=True)
        if not reused:
            status25 = _run_branch(native, args, seed, "C25", c25, deadline)
            sha25 = _checkpoint_audit(native, c25, status25, origin, "C25", deadline)
            paired = _trace_audit(native, {"C0": _event_rows(native, c0, status0),
                                          "C25": _event_rows(native, c25, status25)},
                                  schedule, origin, UPDATES, deadline)
        native.atomic_json(audit_root / f"{seed}.json",
                           {"complete": True, "seed": seed, "reused_historical_c25": reused,
                            "C25_version": "V2 archived C" if reused else "new matched replay",
                            "model_checkpoint_sha256": {"C0": sha0, "C25": sha25}, **paired})
        output[seed] = {"F50": {START: release.seed_file(seed, "checkpoint_final.pt")},
                        "C0": {START + step: _checkpoint_path(c0, step) for step in NODES[1:]},
                        "C25": {START + step: _checkpoint_path(c25, step) for step in NODES[1:]}}
        weights_sha = {"F50": {str(START): native.ORIGINS[seed]}, "C0": sha0, "C25": sha25}
        weight_lock[seed_key] = {arm: {str(step): {"path": str(path), "sha256": weights_sha[arm][str(step)]}
                                       for step, path in nodes.items()} for arm, nodes in output[seed].items()}
        print(f"P1 {seed}: complete full {paired['events']}-event audit, C25 reused={reused}", flush=True)
    path = root / "manifests" / "training_weights.json"
    if path.exists():
        _require(native.read_json(path) == weight_lock, "Previously frozen weights differ")
    else:
        native.atomic_json(path, weight_lock)
    return output
