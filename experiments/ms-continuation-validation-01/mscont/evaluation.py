"""Formal EVAL generation, paired endpoint inference and locked model selection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from mslearnability import context, generation
from msrope import statistics as native


SEEDS = (271830, 271831)
ARMS = ("C0", "C25")
NODES = (55000, 60000, 65000)
ENDPOINTS = ("F50", "C0-65k", "C25-65k")
GEOMETRIES = {"W64": 64, "W128": 128, "W128core": 64}
CONTRASTS = {
    "continuation": ("F50", "C0-65k"),
    "exposure": ("C0-65k", "C25-65k"),
    "total": ("F50", "C25-65k"),
}
SELECTION_RULES = ("V0", "V1", "V2", "V3", "V4", "V5", "V0-Gated", "V5-Gated")
SELECTION_CONTRASTS = {
    "V5-Gated_vs_V0": ("V0", "V5-Gated"),
    "V5-Gated_vs_V0-Gated": ("V0-Gated", "V5-Gated"),
    "V5-Gated_vs_V5": ("V5", "V5-Gated"),
    "V0-Gated_vs_V0": ("V0", "V0-Gated"),
    "V5_vs_V0": ("V0", "V5"),
}
FAR_SHARED = "G_raw_shared_far_relative_error"
FAR_NATIVE = "G_raw_far_relative_error"
SIGNED_SHARED = "G_raw_shared_far_signed_error"
SHARED = slice(17, 33)
ABSOLUTE_LIMITS = {
    "G_raw_main_relative_error": .10,
    "G_connected_main_relative_error": .12,
    FAR_SHARED: .10,
    "W1_M": .10,
    "W1_abs_M": .10,
    "W1_energy": .10,
    "abs_delta_Binder": .08,
}
TARGETS = {
    "W64_shared": ("W64", FAR_SHARED),
    "W128_shared": ("W128", FAR_SHARED),
    "W128_natural_far": ("W128", FAR_NATIVE),
}
DRAWS = 2000
MIN_VALID = .99
MARGIN = .03


def generation_path(root, seed, tag, width, arm="E64"):
    return Path(root) / "evaluation" / "generation" / str(seed) / f"{tag}_W{width}_{arm}.npz"


def _default_seed(purpose, subject):
    material = f"ms-continuation-validation-01-r2|{purpose}|{subject}|0".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _locked_seed(lock, key, seed, purpose):
    seeds = lock.get(key, {})
    return int(seeds.get(str(seed), seeds.get(seed, _default_seed(purpose, seed))))


def _candidate_paths(candidates, seed):
    arms = candidates[seed]
    paths = {"F50": Path(arms["F50"][50000])}
    for arm in ARMS:
        for step in NODES:
            paths[f"{arm}-{step // 1000}k"] = Path(arms[arm][step])
    return paths


def _identity(reference):
    digest = hashlib.sha256()
    for key in ("spins", "chain_ids", "parent_indices", "g_max"):
        array = np.ascontiguousarray(reference[key])
        digest.update(f"{key}|{array.dtype.str}|{array.shape}".encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _reference_draws(bank, seed, count):
    spins = bank["spins"]
    if spins.ndim != 3 or spins.shape[1:] != (128, 128):
        raise ValueError("EVAL MC reference must contain the frozen W128 crops")
    if len(bank["chain_ids"]) != len(spins) or len(bank["parent_indices"]) != len(spins):
        raise ValueError("EVAL MC reference identities do not match the spin arrays")
    groups = native.reference_groups(bank)
    if len(groups) != 4 or any(
        len(group) != len(np.unique(bank["parent_indices"][group])) for group in groups
    ):
        raise ValueError("EVAL MC requires four distinct parent-chain histories")
    g_max = np.asarray(bank["g_max"])
    if not g_max.size or not np.isfinite(g_max).all() or np.any(g_max < 1):
        raise ValueError("EVAL MC block-length inputs are invalid")
    length = max(4, int(np.ceil(2 * g_max.max())))
    if length > min(map(len, groups)):
        raise ValueError("EVAL MC block length exceeds the shortest reference chain")
    rng = np.random.default_rng(seed)
    rows = np.stack([native.reference_indices(groups, rng, length) for _ in range(count)])
    return rows, length


def _generation_draws(size, seed, count):
    # W64's native batches contain two consecutive identities. Each matching
    # W128 pair comprises two singleton batches, so the joint tape uses W64 pairs.
    groups = np.arange(size).reshape(4, size // 8, 2)
    rng = np.random.default_rng(seed)
    return np.stack([native.generation_indices(groups, rng) for _ in range(count)])


def _weights(rows, size):
    return np.vstack([
        np.full(size, 1 / size),
        np.stack([np.bincount(row, minlength=size) / len(row) for row in rows]),
    ])


def _save_tape(path, **arrays):
    if path.exists():
        existing = native.npz(path)
        if set(existing) != set(arrays) or any(
            not np.array_equal(existing[key], array, equal_nan=np.asarray(array).dtype.kind in "fc")
            for key, array in arrays.items()
        ):
            raise ValueError(f"Frozen resampling identities differ in {path}")
    else:
        native.save_npz(path, **arrays)


def _statistics(path, spins, deadline, **binding):
    if path.exists():
        existing = native.npz(path)
        if any(not np.array_equal(existing.pop(key, None), value) for key, value in binding.items()):
            raise ValueError(f"Per-field statistics fingerprint differs in {path}")
        if len(existing["M"]) != len(spins):
            raise ValueError(f"Per-field statistics sample count differs in {path}")
        return existing
    stats = native.per_configuration_statistics(spins, deadline)
    native.save_npz(path, **binding, **stats)
    return stats


def _relative(actual, expected):
    norms = np.linalg.norm(expected, axis=-1)
    errors = np.linalg.norm(actual - expected, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(norms > 0, errors / norms, np.where(errors == 0, 0., np.inf))


def _sample_means(stats, weights):
    # Only the columns needed for resampling are multiplied. The archived
    # per-field statistics retain all radial, directional, and moment columns.
    columns = np.column_stack([
        stats["M"], stats["M2"], stats["M4"], stats["energy"], stats["G_raw"],
        stats["M"] > 0, stats["M"] < 0, stats["abs_M"],
    ])
    mean = weights @ columns
    length = len(stats["r"])
    raw = mean[:, 4:4 + length]
    with np.errstate(divide="ignore", invalid="ignore"):
        binder = np.where(mean[:, 1] > 0, 1 - mean[:, 2] / (3 * mean[:, 1] ** 2), np.nan)
    return {
        "raw": raw,
        "connected": raw - mean[:, :1] ** 2,
        "mean_M": mean[:, 0],
        "mean_M2": mean[:, 1],
        "mean_M4": mean[:, 2],
        "energy_mean": mean[:, 3],
        "positive_fraction": mean[:, 4 + length],
        "negative_fraction": mean[:, 5 + length],
        "mean_abs_M": mean[:, 6 + length],
        "Binder": binder,
    }


def _w1_draws(metric, left_weights, right_weights, deadline):
    values = np.empty(len(left_weights), dtype=float)
    # Match the frozen WeightedW1 support and stable sort exactly. Chunking
    # bounds the temporary CDF matrices even when the MC quality tier doubles.
    for start in range(0, len(values), 64):
        native.check(deadline)
        block = slice(start, start + 64)
        left = np.cumsum(left_weights[block][:, metric.li], axis=1)
        right = np.cumsum(right_weights[block][:, metric.ri], axis=1)
        left = np.pad(left, ((0, 0), (1, 0)))
        right = np.pad(right, ((0, 0), (1, 0)))
        values[block] = np.abs(left[:, metric.lp] - right[:, metric.rp]) @ metric.dx
    return values


def _inference(stats, ref_stats, weights, ref_weights, ref_mean, width, deadline):
    observed = _sample_means(stats, weights)
    raw = observed["raw"]
    reference = ref_mean["raw"]
    connected = observed["connected"]
    main = slice(2, width // 4 + 1)
    far = slice(width // 4 + 1, width // 2 + 1)
    contrasts = {
        "G_raw_main_relative_error": _relative(raw[:, main], reference[:, main]),
        "G_connected_main_relative_error": _relative(connected[:, main], ref_mean["connected"][:, main]),
        FAR_SHARED: _relative(raw[:, SHARED], reference[:, SHARED]),
        FAR_NATIVE: _relative(raw[:, far], reference[:, far]),
        SIGNED_SHARED: (raw[:, SHARED] - reference[:, SHARED]).mean(axis=1),
        "abs_delta_Binder": np.abs(observed["Binder"] - ref_mean["Binder"]),
    }
    for key in ("mean_M", "mean_M2", "mean_M4", "mean_abs_M", "energy_mean",
                "positive_fraction", "negative_fraction", "Binder"):
        contrasts[key] = observed[key]
        contrasts[f"delta_{key}"] = observed[key] - ref_mean[key]
    for key, metric in native.w1_context(stats, ref_stats).items():
        if key in ABSOLUTE_LIMITS:
            contrasts[key] = _w1_draws(metric, weights, ref_weights, deadline)
    return {"metrics": contrasts, "raw": raw, "connected": connected}


def _interval(samples):
    point = float(samples[0])
    values = np.asarray(samples[1:])
    values = values[np.isfinite(values)]
    low, upper95, high = np.quantile(values, [.025, .95, .975]) if len(values) else (np.nan,) * 3
    return {
        "estimate": point, "low": float(low), "high": float(high),
        "upper95": float(upper95), "finite_repeats": len(values),
        "total_repeats": len(samples) - 1,
        "available": bool(
            np.isfinite(point) and len(values) >= MIN_VALID * (len(samples) - 1)
        ),
    }


def _curve(samples):
    items = [_interval(samples[:, i]) for i in range(samples.shape[1])]
    return {
        key: [item[key] for item in items]
        for key in ("estimate", "low", "high", "finite_repeats", "available")
    }


def _summary(inference):
    return {key: _interval(samples) for key, samples in inference["metrics"].items()}


def _point_control(stats, ref_stats, width):
    result = native.compare_statistics(stats, ref_stats, width)
    g = stats["G_raw"].mean(axis=0)
    ref = ref_stats["G_raw"].mean(axis=0)
    result[FAR_SHARED] = float(_relative(g[SHARED], ref[SHARED]))
    result[SIGNED_SHARED] = float((g[SHARED] - ref[SHARED]).mean())
    return result


def _point_report(stats, stats_control, outcome, width, ref_mean):
    return {
        "samples": len(stats["M"]),
        "ensemble": native.ensemble_statistics(stats),
        "metrics": _summary(outcome),
        "reference_control_sensitivity": _point_control(stats, stats_control, width),
        "curves": {
            "G_raw": _curve(outcome["raw"]),
            "G_connected": _curve(outcome["connected"]),
            "G_raw_signed_residual": _curve(outcome["raw"] - ref_mean["raw"]),
        },
    }


def _check_banks(native_bank, wide_bank, size):
    ids = generation.field_ids(size)
    for width, bank in ((64, native_bank), (128, wide_bank)):
        if not np.array_equal(bank["field_ids"], ids):
            raise ValueError(f"Unexpected W{width} formal generation identities")
        if not np.array_equal(bank["repeat_index"], ids >> 32):
            raise ValueError(f"Unexpected W{width} repeat boundaries")
        expected_batch = (ids & 0xFFFFFFFF) // (2 if width == 64 else 1)
        if not np.array_equal(bank["batch_index"], expected_batch):
            raise ValueError(f"Unexpected W{width} native bootstrap batch partition")
    if int(native_bank["seed"]) != int(wide_bank["seed"]):
        raise ValueError("Native/expanded generation RNG namespaces do not match")
    for name in ("reveal_step", "subbatch"):
        if not np.array_equal(native_bank[name], generation.center(wide_bank[name], 64)):
            raise ValueError(f"W128 core and W64 {name} do not match")
    # The full-width artifact binds the original uniform hashes, while the
    # native artifact binds the corresponding hashes after the central crop.
    seed = int(native_bank["seed"])
    for start in range(0, size, 32):
        block = slice(start, start + 32)
        _, uniform, _ = generation.random_fields(128, ids[block], seed)
        wide_hashes = [_array_sha(field) for field in uniform]
        core_hashes = [_array_sha(field) for field in generation.center(uniform, 64)]
        if not np.array_equal(wide_hashes, wide_bank["spin_uniform_sha256"][block]):
            raise ValueError("W128 original draw hash differs")
        if not np.array_equal(core_hashes, native_bank["spin_uniform_sha256"][block]):
            raise ValueError("W128 core and W64 spin draw hashes differ")


def _array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _generate(root, seed, tag, checkpoint, weight_sha, random_seed, device, r64, deadline):
    size = 512 if tag in ENDPOINTS else 256
    model = context.load_model(checkpoint, device).eval()
    parameter_id = generation.parameter_sha256(model)
    directory = root / "evaluation" / "statistics" / str(seed) / "fields"
    banks = {}
    paths = {}
    requests = [(64, "E64", size), (128, "E64", size)]
    if r64 and tag in ENDPOINTS:
        requests.append((64, "R64", 256))
    for width, arm, count in requests:
        path = generation_path(root, seed, tag, width, arm)
        label = f"W{width}" if arm == "E64" else "R64"
        print(f"EVAL {seed} {tag} W{width} {arm} {count}", flush=True)
        banks[label] = generation.generate_bank(
            model, path, width=width, arm=arm, count=count, seed=random_seed, device=device,
            model_sha256=weight_sha, amp_dtype="bfloat16", batch_size=2 if width == 64 else 1,
            capture_trajectory=tag in ENDPOINTS and arm == "E64", deadline=deadline,
        )
        paths[label] = path
    if model.training or generation.parameter_sha256(model) != parameter_id:
        raise RuntimeError(f"Frozen parameters or mode changed during EVAL: {seed} {tag}")
    del model
    _check_banks(banks["W64"], banks["W128"], size)
    if "R64" in banks:
        e64 = banks["W64"]
        raw = banks["R64"]
        rows = np.searchsorted(e64["field_ids"], raw["field_ids"])
        for name in ("field_ids", "repeat_index", "batch_index", "reveal_step",
                     "subbatch", "spin_uniform_sha256"):
            if not np.array_equal(raw[name], e64[name][rows]):
                raise ValueError(f"W64 E64/R64 matched identity field differs: {name}")
    outputs = {}
    for label, bank in banks.items():
        identity = {"field_ids": bank["field_ids"], "raw_sha256": np.asarray(native.sha(paths[label]))}
        outputs[label] = _statistics(directory / f"{tag}_{label}.npz", bank["spins"], deadline, **identity)
        if label == "W128":
            outputs["W128core"] = _statistics(
                directory / f"{tag}_W128core.npz", generation.center(bank["spins"], 64),
                deadline, **identity,
            )
    return outputs, parameter_id


def _contrasts(before, after):
    return {
        geometry: {
            key: _interval(samples - before[geometry]["metrics"][key])
            for key, samples in outcome["metrics"].items()
        }
        for geometry, outcome in after.items()
    }


def _effect_flags(interval):
    if not interval["available"]:
        return {"available": False}
    return {
        "available": True,
        "observed_substantial_harm": interval["estimate"] >= MARGIN and interval["low"] > 0,
        "supports_harm_over_margin": interval["low"] > MARGIN,
        "retained": interval["upper95"] < MARGIN,
        "equivalent": interval["low"] > -MARGIN and interval["high"] < MARGIN,
        "observed_substantial_improvement": interval["estimate"] <= -MARGIN and interval["high"] < 0,
        "supports_improvement_over_margin": interval["high"] < -MARGIN,
    }


def _scale_norm(curves, ref_mean):
    norm = np.linalg.norm(ref_mean["raw"][:, SHARED], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.norm(curves, axis=1) / norm


def _scale_summary(curves, limit):
    mean = _interval(curves.mean(axis=1))
    rms = _interval(np.sqrt(np.mean(curves ** 2, axis=1)))
    available = mean["available"] and rms["available"]
    return {
        "curve": _curve(curves), "mean": mean, "RMS": rms, "limit": limit,
        "available": available,
        "compatible": available and mean["low"] > -limit and mean["high"] < limit
        and rms["upper95"] < limit,
        "supports_difference_over_limit": available
        and (mean["high"] < -limit or mean["low"] > limit or rms["low"] > limit),
    }


def _scale(before, after, ref_mean):
    ha = before["W128core"]["raw"][:, SHARED]
    la = before["W64"]["raw"][:, SHARED]
    hb = after["W128core"]["raw"][:, SHARED]
    lb = after["W64"]["raw"][:, SHARED]
    ga = ha - la
    gb = hb - lb
    dh, dl = hb - ha, lb - la
    additive = _scale_summary(gb - ga, .01)
    positive = (ha > 0) & (la > 0) & (hb > 0) & (lb > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where(positive, np.log(hb) - np.log(lb) - np.log(ha) + np.log(la), np.nan)
    log = _scale_summary(log_ratio, float(np.log(1.05)))
    log["conditional_on_all_radii_positive"] = True
    log["point_valid_at_all_radii"] = bool(positive[0].all())
    log["replicates_valid_at_all_radii"] = int(positive[1:].all(axis=1).sum())
    if additive["compatible"] and log["supports_difference_over_limit"]:
        pattern = "compatible_with_common_additive_change"
    elif log["compatible"] and additive["supports_difference_over_limit"]:
        pattern = "compatible_with_common_multiplicative_change"
    elif additive["supports_difference_over_limit"] and log["supports_difference_over_limit"]:
        pattern = "additional_scale_differential_under_both_scales"
    elif additive["compatible"] and log["compatible"]:
        pattern = "compatible_with_both_small_interactions"
    elif additive["compatible"]:
        pattern = "additive_compatible_multiplicative_unresolved"
    elif log["compatible"]:
        pattern = "multiplicative_compatible_additive_unresolved"
    else:
        pattern = "not_resolved_at_frozen_tolerances"
    norm_a = _scale_norm(ga, ref_mean)
    norm_b = _scale_norm(gb, ref_mean)
    norm_change = _interval(norm_b - norm_a)
    report = {
        "r": list(range(17, 33)),
        "A": {"core": _curve(ha), "native": _curve(la), "gap": _curve(ga), "J_G": _interval(norm_a)},
        "B": {"core": _curve(hb), "native": _curve(lb), "gap": _curve(gb), "J_G": _interval(norm_b)},
        "delta_core": _curve(dh), "delta_native": _curve(dl),
        "common_change": _curve((dh + dl) / 2),
        "additive": additive, "log": log, "cross_product": _curve(hb * la - lb * ha),
        "J_G_change": norm_change,
        "supports_larger_absolute_gap": norm_change["available"] and norm_change["low"] > 0,
        "pattern": pattern,
    }
    return report, positive


def _p4(endpoints, ref_mean):
    factors, scale, log_flags = {}, {}, {}
    for name, (before, after) in CONTRASTS.items():
        metrics = _contrasts(endpoints[before], endpoints[after])
        factors[name] = {
            "before": before, "after": after,
            "geometries": metrics, "primary": _effect_flags(metrics["W128"][FAR_SHARED]),
        }
        scale[name], log_flags[name] = _scale(endpoints[before], endpoints[after], ref_mean)
    for geometry, outcome in endpoints["F50"].items():
        for key, a in outcome["metrics"].items():
            b = endpoints["C0-65k"][geometry]["metrics"][key]
            c = endpoints["C25-65k"][geometry]["metrics"][key]
            valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
            if not np.allclose((c - a)[valid], (c - b)[valid] + (b - a)[valid], rtol=0, atol=1e-12):
                raise RuntimeError("Paired total effects fail the continuation-plus-exposure identity")
    cont, exposure, total = (factors[key]["primary"] for key in CONTRASTS)
    if cont.get("observed_substantial_harm") and exposure.get("observed_substantial_harm"):
        decision = "both_factors_supported"
    elif cont.get("retained") and exposure.get("observed_substantial_harm"):
        decision = "exposure_increment_supported"
    elif cont.get("observed_substantial_harm") and exposure.get("equivalent"):
        decision = "common_continuation_supported"
    elif total.get("equivalent") or total.get("observed_substantial_improvement"):
        decision = "historical_material_harm_not_reproduced"
    else:
        decision = "not_resolved_at_frozen_tolerances"
    return {"factors": factors, "scale": scale, "decision": decision, "paired_identity_check": True}, log_flags


def _absolute(which):
    checks = {}
    for geometry in ("W64", "W128"):
        limits = ABSOLUTE_LIMITS | ({FAR_NATIVE: .10} if geometry == "W128" else {})
        for key, threshold in limits.items():
            item = _interval(which[geometry]["metrics"][key])
            checks[f"{geometry}:{key}"] = {
                **item, "limit": threshold,
                "point_pass": bool(np.isfinite(item["estimate"]) and item["estimate"] <= threshold),
                "interval_pass": item["available"] and item["upper95"] < threshold,
            }
    return {
        "all_point_estimates_pass": all(item["point_pass"] for item in checks.values()),
        "all_one_sided_bounds_pass": all(item["interval_pass"] for item in checks.values()),
        "checks": checks,
    }


def _ranks_and_regret(track, selections, scores, outcomes):
    ranking = {}
    regret = {}
    for target, (geometry, key) in TARGETS.items():
        values = np.asarray([outcomes[tag][geometry]["metrics"][key][0] for tag in track])
        ranks = rankdata(values)
        ranking[target] = {
            "EVAL_scores": dict(zip(track, values)),
            "EVAL_ranks": dict(zip(track, ranks)),
            "validation": {},
        }
        for rule in SELECTION_RULES[:6]:
            val = np.asarray([np.nan if scores[tag].get(rule) is None else scores[tag][rule] for tag in track])
            val_ranks = rankdata(val) if np.isfinite(val).all() else np.full(len(track), np.nan)
            if np.isfinite(ranks).all() and np.isfinite(val_ranks).all() and np.ptp(ranks) and np.ptp(val_ranks):
                rho = float(np.corrcoef(val_ranks, ranks)[0, 1])
            else:
                rho = None
            ranking[target]["validation"][rule] = {
                "scores": dict(zip(track, val)), "ranks": dict(zip(track, val_ranks)), "spearman": rho,
            }
        if np.isfinite(values).all():
            best = int(np.argmin(values))
            regret[target] = {
                "empirical_best": track[best],
                "empirical_best_error": values[best],
                "rules": {
                    rule: None if tag is None else float(values[track.index(tag)] - values[best])
                    for rule, tag in selections.items()
                },
            }
        else:
            regret[target] = {"unavailable": "At least one fixed candidate has undefined EVAL error"}
    return ranking, regret


def _rule_contrast(outcomes, first, second, hashes):
    if first is None or second is None:
        return {"before": first, "after": second, "status": "abstention"}
    before = {key: outcomes[first][key] for key in ("W64", "W128")}
    # Equal weight hashes refer to exactly the same protocol and random tape.
    same = hashes[first] == hashes[second]
    after = before if same else {key: outcomes[second][key] for key in before}
    metrics = _contrasts(before, after)
    return {"before": first, "after": second, "status": "same_weights" if same else "compared", "metrics": metrics}


def _p5(arm, selections, scores, outcomes, hashes):
    track = ["F50", *(f"{arm}-{node // 1000}k" for node in NODES)]
    for rule in SELECTION_RULES:
        selected = selections[rule]
        if selected not in track and (selected is not None or not rule.endswith("-Gated")):
            raise ValueError(f"Locked selection does not refer to this candidate track: {arm}/{rule}/{selected}")
    comparisons = {
        label: _rule_contrast(outcomes, selections[before], selections[after], hashes)
        for label, (before, after) in SELECTION_CONTRASTS.items()
    }
    selected = selections["V5-Gated"]
    ranking, regret = _ranks_and_regret(track, selections, scores, outcomes)
    retention = _rule_contrast(outcomes, "F50", selected, hashes)
    result = {
        "selection": selections, "comparisons": comparisons, "retention": retention,
        "ranking": ranking, "regret": regret, "covered": selected is not None,
        "complete_success": False,
    }
    if selected is None:
        result.update(status="abstention", absolute=None)
        return result
    direction = comparisons["V5-Gated_vs_V0"]["metrics"]["W64"][FAR_SHARED]
    ni = {
        target: retention["metrics"][geom][key]
        for target, (geom, key) in TARGETS.items()
    }
    retained = all(item["available"] and item["upper95"] < MARGIN for item in ni.values())
    improves = direction["available"] and direction["estimate"] <= -MARGIN and direction["high"] < 0
    absolute = _absolute(outcomes[selected])
    result.update(
        status="evaluated", absolute=absolute, improves_W64=improves, retained_F50=retained,
        retention_checks=ni,
        improvement_beyond_margin=direction["available"] and direction["high"] < -MARGIN,
        complete_success=improves and retained and absolute["all_one_sided_bounds_pass"],
    )
    return result


def _reference_data(directory, eval_main, eval_control, lock, deadline):
    stats = {"main": {}, "control": {}}
    rows, weights, lengths = {}, {}, {}
    for name, bank in (("main", eval_main), ("control", eval_control)):
        seed = int(lock.get(f"eval_mc_{name}_bootstrap_seed", _default_seed("eval-mc-bootstrap", name)))
        rows[name], lengths[name] = _reference_draws(bank, seed, DRAWS)
        weights[name] = _weights(rows[name], len(bank["spins"]))
        for width in (64, 128):
            stats[name][width] = _statistics(
                directory / f"{name}_W{width}.npz", generation.center(bank["spins"], width), deadline,
                reference_sha256=np.asarray(_identity(bank)),
            )
    _save_tape(directory / "bootstrap_identities.npz", main_rows=rows["main"], control_rows=rows["control"])
    main_mean = {w: _sample_means(stats["main"][w], weights["main"]) for w in (64, 128)}
    report = {"block_lengths": lengths, "MAIN": {}, "CONTROL": {}, "control_vs_main": {}}
    for width in (64, 128):
        main, control = stats["main"][width], stats["control"][width]
        result = _inference(control, main, weights["control"], weights["main"], main_mean[width], width, deadline)
        report["MAIN"][f"W{width}"] = native.ensemble_statistics(main)
        report["CONTROL"][f"W{width}"] = native.ensemble_statistics(control)
        report["control_vs_main"][f"W{width}"] = _summary(result)
    return stats, weights["main"], main_mean, report


def run_evaluation(repo, root, candidates, eval_main, eval_control, selection, lock, deadline):
    """Run P3–P5 using the locked candidate set, EVAL banks and VAL choices."""
    root = Path(root)
    directory = root / "evaluation"
    device = lock.get("device", "cuda")
    run_r64 = bool(lock.get("r64", False))
    selections = selection.get("selections", selection)
    scores = native.read(root / "validation" / "scores.json")
    paths = {seed: _candidate_paths(candidates, seed) for seed in SEEDS}
    hashes = {seed: {tag: native.sha(path) for tag, path in paths[seed].items()} for seed in SEEDS}
    selection_path = root / "validation" / "selection_lock.json"
    frozen = native.read(selection_path)
    scores_sha = native.sha(root / "validation" / "scores.json")
    if frozen["selections"] != selections or frozen["scores_sha256"] != scores_sha:
        raise ValueError("EVAL choices and scores differ from the frozen validation selection")
    for seed, weights in hashes.items():
        for tag, weight_sha in weights.items():
            if frozen["candidates"][str(seed)][tag]["checkpoint_sha256"] != weight_sha:
                raise ValueError(f"EVAL candidate hash differs from frozen selection: {seed}/{tag}")
    gen_seeds = {seed: _locked_seed(lock, "eval_generation_seeds", seed, "eval-generation") for seed in SEEDS}
    stat_seeds = {seed: _locked_seed(lock, "eval_bootstrap_seeds", seed, "eval-generation-bootstrap") for seed in SEEDS}
    native.save_json(directory / "identity.json", {
        "candidates": hashes, "MAIN": _identity(eval_main), "CONTROL": _identity(eval_control),
        "selections": selections, "validation_scores_sha256": scores_sha,
        "validation_selection_sha256": native.sha(selection_path),
        "generation_seeds": gen_seeds, "bootstrap_seeds": stat_seeds, "r64": run_r64,
        "device": device, "draws": DRAWS, "evaluation_source_sha256": native.sha(Path(__file__)),
    })
    completed = directory / "summary.json"
    if completed.exists():
        for seed in SEEDS:
            for tag in paths[seed]:
                for width in (64, 128):
                    if not generation_path(root, seed, tag, width).exists():
                        raise ValueError(f"Completed EVAL lacks its raw generation bank: {seed}/{tag}/W{width}")
                if run_r64 and tag in ENDPOINTS and not generation_path(root, seed, tag, 64, "R64").exists():
                    raise ValueError(f"Completed EVAL lacks its R64 sensitivity bank: {seed}/{tag}")
        return native.read(completed)
    results = {"schema": "ms_continuation_validation_r2_eval", "seeds": {}}
    refs, mc_weights, mc_means, results["reference"] = _reference_data(
        directory / "reference", eval_main, eval_control, lock, deadline,
    )
    for seed in SEEDS:
        native.check(deadline)
        seed_key = str(seed)
        per_seed = directory / "statistics" / seed_key
        rows = {size: _generation_draws(size, stat_seeds[seed], DRAWS) for size in (256, 512)}
        common = generation.field_ids(256)
        terminal = generation.field_ids(512)
        subset = np.searchsorted(terminal, common)
        _save_tape(per_seed / "bootstrap_identities.npz", ids_256=common[rows[256]], ids_512=terminal[rows[512]])
        sample_weights = {size: _weights(rows[size], size) for size in rows}
        candidate_view, endpoint_view = {}, {}
        p3 = {"candidate_256": {}, "endpoint_512": {}, "R64_256": {}, "parameter_sha256": {}}
        for tag, checkpoint in paths[seed].items():
            stats, parameter_id = _generate(root, seed, tag, checkpoint, hashes[seed][tag],
                                            gen_seeds[seed], device, run_r64, deadline)
            p3["parameter_sha256"][tag] = parameter_id
            candidate_view[tag], p3["candidate_256"][tag] = {}, {}
            if tag in ENDPOINTS:
                endpoint_view[tag], p3["endpoint_512"][tag] = {}, {}
            for geometry, width in GEOMETRIES.items():
                fields = stats[geometry]
                part = native.subset(fields, subset) if tag in ENDPOINTS else fields
                expected = ((256, part, candidate_view, p3["candidate_256"]),)
                if tag in ENDPOINTS:
                    expected += ((512, fields, endpoint_view, p3["endpoint_512"]),)
                for count, sample, view, report in expected:
                    computed = _inference(sample, refs["main"][width], sample_weights[count],
                                          mc_weights, mc_means[width], width, deadline)
                    view[tag][geometry] = computed
                    report[tag][geometry] = _point_report(
                        sample, refs["control"][width], computed, width, mc_means[width],
                    )
            if "R64" in stats:
                raw = _inference(stats["R64"], refs["main"][64], sample_weights[256],
                                 mc_weights, mc_means[64], 64, deadline)
                p3["R64_256"][tag] = _point_report(stats["R64"], refs["control"][64], raw, 64, mc_means[64])
                p3["R64_256"][tag]["R64_minus_E64"] = _contrasts(
                    {"W64": candidate_view[tag]["W64"]}, {"W64": raw},
                )["W64"]
        p4, log_flags = _p4(endpoint_view, mc_means[64])
        _save_tape(per_seed / "scale_log_positive.npz", **log_flags)
        p5 = {
            arm: _p5(arm, selections[seed_key][arm], scores[seed_key], candidate_view, hashes[seed])
            for arm in ARMS
        }
        result = {"P3": p3, "P4": p4, "P5": p5}
        native.save_json(per_seed / "summary.json", result)
        results["seeds"][seed_key] = result
    main_rows = [results["seeds"][str(seed)]["P5"]["C25"] for seed in SEEDS]
    results["decision"] = {
        "coverage_C25": sum(row["covered"] for row in main_rows),
        "complete_success_C25": all(row["complete_success"] for row in main_rows),
        "P4_by_seed": {se: record["P4"]["decision"] for se, record in results["seeds"].items()},
        "conditional_scope": "Fixed training lineages and choices, shared independent EVAL MC and generation draws",
    }
    native.save_json(directory / "summary.json", results)
    return results
