"""Frozen P2 scoring and checkpoint selection for the continuation experiment."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import rel_entr

from critical_ising import masked_generation
from critical_ising.stage1_data import ParentPool
from mslearnability import context, diagnostics, generation, physics, runner
from mslearnability.training import _deterministic_training
from mslearnability.training_inputs import CapacityInputs
from msrope import statistics as io
from msrope2 import training as historical


WIDTHS = (32, 48, 64)
EARLY_STEPS = (0, 1, 2, 4, 8, 12)
RULES = ("V0", "V1", "V2", "V3", "V4", "V5", "V0-Gated", "V5-Gated")
GUARDS = {
    "G_raw_main_relative_error": .10,
    "G_connected_main_relative_error": .12,
    "W1_M": .10, "W1_abs_M": .10, "W1_energy": .10,
    "abs_delta_Binder": .08,
}
BRIDGES = ("V1-Matched", "V2-Path-Raw", "V2-Schedule-Raw", "V2-Schedule-E64",
           "V2-Uniform-Raw", "V2-Uniform-E64", "V3-Raw", "V3-NoZero")


def _seed(lock, purpose, seed):
    by_group = lock.get("seeds", {}).get(purpose, {})
    if str(seed) in by_group:
        return int(by_group[str(seed)])
    payload = f"ms-continuation-validation-01-r2|{purpose}|{seed}|0"
    return int.from_bytes(sha256(payload.encode()).digest()[:8], "big")


def _digest(array):
    value = np.ascontiguousarray(array)
    checksum = sha256(repr((value.dtype.str, value.shape)).encode())
    checksum.update(value.tobytes())
    return checksum.hexdigest()


def _select_donors(bank, seed):
    rng = np.random.default_rng(seed)
    groups = io.reference_groups(bank)
    if len(groups) != 4 or any(len(group) != 512 for group in groups):
        raise ValueError("VAL-PATH requires the four original chains with 512 parents each")
    return np.concatenate([
        [stratum[rng.integers(len(stratum))] for stratum in np.array_split(group, 32)]
        for group in groups
    ])


def _forward(model, tokens, time_value):
    with torch.autocast(tokens.device.type, torch.bfloat16, enabled=tokens.is_cuda):
        return model(tokens, mask_ratio=time_value, rope_scale=1.).float()


def _selected_logp(logits, target):
    return F.log_softmax(logits, dim=-1).gather(-1, target[..., None]).squeeze(-1)


@torch.inference_mode()
def _score_paths(model, clean_fields, reveal, device, deadline, batch_size):
    """Score Path/Schedule on the same teacher-forced prefixes and logits."""
    grid = generation.native_grid()
    score = np.zeros((2, 2, len(clean_fields), 64), dtype=np.float64)
    counts = np.zeros((2, len(clean_fields), 64), dtype=np.int64)
    for start in range(0, len(clean_fields), batch_size):
        stop = min(start + batch_size, len(clean_fields))
        clean = torch.as_tensor(clean_fields[start:stop], device=device, dtype=torch.long)
        tape = torch.as_tensor(reveal[start:stop], device=device)
        for j, t in enumerate(grid[:-1]):
            io.check(deadline)
            hidden = tape >= j
            due = tape == j
            hidden_count = hidden.flatten(1).sum(1)
            due_count = due.flatten(1).sum(1)
            counts[:, start:stop, j] = torch.stack((due_count, hidden_count)).cpu().numpy()
            # Empty due sets still contribute to the Schedule estimator.
            if not bool(hidden.any()):
                continue
            visible = hidden.logical_not()
            corrupted = torch.where(hidden, 2, clean)
            sampled_t = torch.full((len(clean),), float(t), device=device)
            raw = _selected_logp(_forward(model, corrupted, sampled_t), clean)
            e64 = raw
            if j < 13:
                active = visible.flatten(1).any(1)
                e64 = torch.full_like(raw, -math.log(2))
                if bool(active.any()):
                    flipped = torch.where(hidden[active], 2, 1 - clean[active])
                    other = _selected_logp(_forward(model, flipped, sampled_t[active]), 1 - clean[active])
                    e64[active] = torch.logaddexp(raw[active], other) - math.log(2)
            per_site = -torch.stack((raw, e64))
            scored = torch.stack([
                torch.where(mask, per_site, 0.).flatten(2).sum(2)
                for mask in (due, hidden)
            ], dim=1)
            if not bool(torch.isfinite(scored).all()):
                raise ValueError(f"V2 non-finite log score at schedule step {j}")
            score[:, :, start:stop, j] = scored.cpu().numpy()
    if not np.all(counts[0].sum(axis=1) == 64**2):
        raise ValueError("Every teacher-forced spin must be due at exactly one step")
    first = score[1, 1, :, 0] / counts[1, :, 0]
    if not np.allclose(first, math.log(2), rtol=0, atol=3e-7):
        raise ValueError("All-MASK E64 truth score differs from log(2)")
    fixed_n = score[:, 1] / (64**2 * grid[:-1])
    early_numerator = score[:, 1][:, :, EARLY_STEPS]
    early_counts = counts[1][:, EARLY_STEPS]
    early = np.divide(early_numerator, early_counts, out=np.full_like(early_numerator, np.nan),
                      where=early_counts != 0)
    if not np.isfinite(early).all():
        raise ValueError("An early diagnostic prefix has no remaining hidden site")
    by_donor = np.stack([
        score[1, 0].sum(1) / 64**2,
        early[1].mean(1),
        score[0, 0].sum(1) / 64**2,
        fixed_n[0] @ (grid[:-1] - grid[1:]),
        fixed_n[1] @ (grid[:-1] - grid[1:]),
        fixed_n[0].mean(1),
        fixed_n[1].mean(1),
        early[0].mean(1),
        early[1, :, 1:].mean(1),
    ])
    if not np.allclose(by_donor[8], (6 * by_donor[1] - math.log(2)) / 5, atol=2e-7, rtol=0):
        raise ValueError("V3 all-MASK term fails the affine control")
    return {
        "path_loss_sums": score, "path_counts": counts,
        "path_times": grid, "early_scores": early,
        "path_donors": by_donor,
    }


@torch.inference_mode()
def _score_legacy(model, batches, path_clean, device, deadline):
    """Preserve the legacy CUDA batch shapes and historical microbatch averaging."""
    all_losses = {w: np.full((4, 128), np.nan) for w in WIDTHS}
    rows = {w: np.zeros(4, dtype=int) for w in WIDTHS}
    batch_values = {w: [] for w in WIDTHS}
    masks = {w: np.zeros((4, 128), dtype=int) for w in WIDTHS}
    matched = np.full((4, 128), np.nan)
    audit = {w: np.zeros((4, 3), dtype=float) for w in WIDTHS}
    model.eval()
    for batch in batches:
        io.check(deadline)
        width, g = int(batch["width"]), int(batch["grid_index"])
        clean = batch["clean"].to(device)
        damaged = batch["corrupted"].to(device)
        mask = batch["mask"].to(device)
        times = batch["sampled_t"].to(device)
        offset = rows[width][g]
        slot = slice(offset, offset + len(clean))
        rows[width][g] += len(clean)
        logits = _forward(model, damaged, times)
        loss, correct, selected = masked_generation._masked_site_terms(logits, clean, mask)
        denominator = width**2 * times
        donor = (loss * selected).flatten(1).sum(1) / denominator
        all_losses[width][g, slot] = donor.cpu().numpy()
        batch_values[width].append(float(donor.mean()))
        masks[width][g, slot] = selected.flatten(1).sum(1).cpu().numpy()
        audit[width][g] += [float((loss * selected).sum()), float((correct * selected).sum()),
                           float(selected.sum())]
        if width == 64:
            # Reuse the original W64 donor slots and their masks without redrawing them.
            clean_match = torch.as_tensor(path_clean[slot], device=device, dtype=torch.long)
            damaged_match = torch.where(mask, 2, clean_match)
            logp_match = _selected_logp(_forward(model, damaged_match, times), clean_match)
            matched[g, slot] = ((-logp_match * mask).flatten(1).sum(1) / denominator).cpu().numpy()
    if any(not np.all(rows[w] == 128) for w in WIDTHS):
        raise ValueError("Legacy validation donor count differs")
    historical_batch_counts = [len(batch_values[w]) for w in WIDTHS]
    if historical_batch_counts != [128, 256, 512]:
        raise ValueError("Historical 1:2:4 width weighting changed")
    widths = [float(np.mean(batch_values[w])) for w in WIDTHS]
    records = {f"W{w}": {"nelbo": widths[index],
                           "by_time": all_losses[w].mean(1).tolist(),
                           "masked_CE_by_time": (audit[w][:, 0] / audit[w][:, 2]).tolist(),
                           "accuracy_by_time": (audit[w][:, 1] / audit[w][:, 2]).tolist()}
               for index, w in enumerate(WIDTHS)}
    raw = {"V0": float(np.average(widths, weights=(1, 2, 4))), "V1": widths[-1],
           "V0-Balanced": float(np.mean(widths)), "V1-Matched": float(matched.mean())}
    arrays = {f"legacy_W{w}": all_losses[w] for w in WIDTHS}
    arrays.update({f"legacy_masks_W{w}": masks[w] for w in WIDTHS})
    arrays["legacy_matched"] = matched
    return raw, arrays, records


def _binary_metrics(predicted, truth):
    invalid = ~np.isfinite(truth) | (truth < 0) | (truth > 1)
    valid = ~invalid
    if not valid.any():
        return {"samples": 0, "invalid_reference": int(invalid.sum())}
    q, p = np.broadcast_arrays(np.asarray(predicted, dtype=float), truth)
    q, p = q[valid], p[valid]
    kl = rel_entr(p, q) + rel_entr(1 - p, 1 - q)
    return {"samples": len(p), "invalid_reference": int(invalid.sum()),
            "probability_rmse": np.sqrt(np.mean((q - p)**2)),
            "probability_mae": np.mean(np.abs(q - p)),
            "bernoulli_kl": np.mean(kl), "infinite_kl": int(np.isinf(kl).sum())}


def _physics_v4(model, reference_maps, shell, radius, reference_joint, triangles, device, deadline):
    predictor = diagnostics.Inference(model, device, deadline)
    p = diagnostics._one_maps(predictor, "A64")
    response = diagnostics.response_statistics(p, reference_maps, shell, radius)
    truth_one = .5 * (1 + reference_maps[:, None] * np.asarray(diagnostics.SIGNS)[None, :, None, None])
    unseen = radius > 0
    one_calibration = _binary_metrics(p.transpose(1, 0, 2, 3)[:, unseen],
                                      truth_one.transpose(1, 0, 2, 3)[:, unseen])
    response["probability_mae"] = one_calibration["probability_mae"]
    response["bernoulli_kl"] = one_calibration["bernoulli_kl"]
    response["infinite_kl"] = one_calibration["infinite_kl"]
    p0 = predictor.predict([diagnostics.Input(np.empty((0, 2), dtype=int), np.empty(0, dtype=int))],
                           width=64, t=diagnostics.T_PRIMARY)
    # Target j under observed anchor and i, preserving frozen triangle order.
    pred2 = diagnostics._two_conditionals(predictor, triangles, width=64, which="ij", t=diagnostics.T_PRIMARY)
    denominator = reference_joint.sum(axis=-1)
    truth2 = np.divide(reference_joint[..., 1], denominator,
                       out=np.full_like(denominator, np.nan), where=denominator > 0)
    sign = np.asarray(list(product((-1, 1), repeat=4)))
    neighbors = np.array([(30, 31), (31, 30), (31, 32), (32, 31)])
    gibbs = predictor.bank([diagnostics.Input(neighbors, row) for row in sign], width=64,
                           targets=np.array([(31, 31)]), t=diagnostics.T_PRIMARY).ravel()
    beta = .5 * np.log(1 + np.sqrt(2))
    truth_gibbs = 1 / (1 + np.exp(-2 * beta * sign.sum(1)))
    detail = {"K0": _binary_metrics(p0, np.full(p0.shape, .5)),
              "K1": response, "K2": _binary_metrics(pred2, truth2),
              "Gibbs": _binary_metrics(gibbs, truth_gibbs)}
    detail["K0"]["flip_bias_mean_abs"] = np.mean(np.abs(2 * p0 - 1))
    detail["K2"]["flip_bias_mean_abs"] = np.mean(np.abs(pred2 + pred2[:, ::-1, ::-1] - 1))
    detail["Gibbs"]["flip_bias_mean_abs"] = np.mean(np.abs(gibbs + gibbs[::-1] - 1))
    return detail, {"prob_K0": p0, "prob_K1": p, "prob_K2": pred2, "prob_Gibbs": gibbs}


def _legacy_mapping(batches, bank):
    sources = bank.get("native_val_source", bank.get("native_val_sources"))
    if isinstance(sources, dict):
        sources = sources.get("val")
    if not sources:
        return {}, "No audited native VAL source handles"
    pool = ParentPool(sources, seed=historical.HISTORICAL_SEED + 1,
                      augment_d4=False, global_spin_flip=False)
    source_by_key = {source.source_key: source for source in sources}
    if "source_keys" in bank:
        source_keys = list(map(str, bank["source_keys"]))
    else:
        source_for_chain = {source.chain: source.source_key for source in sources}
        source_keys = [source_for_chain.get(int(chain), "") for chain in bank["chain_ids"]]
    lookup = {(key, int(parent)): row for row, (key, parent) in enumerate(
        zip(source_keys, bank["parent_indices"], strict=True))}
    result = {}
    try:
        for width in WIDTHS:
            crop = pool.fixed_evaluation_crops(crop_size=width,
                                               seed=historical.HISTORICAL_SEED + 3000 + width,
                                               max_parents=128)
            archived = np.concatenate([batch["clean"].numpy() for batch in batches
                                       if batch["width"] == width and batch["grid_index"] == 0])
            if not np.array_equal(archived, crop.tokens):
                return {}, f"Reconstructed W{width} clean tensors do not match archived arrays"
            keys = list(zip(crop.source_keys, map(int, crop.parent_indices), strict=True))
            if any(key not in lookup or key[0] not in source_by_key for key in keys):
                return {}, f"Reconstructed W{width} parents do not map to the VAL reference bank"
            result[width] = np.array([lookup[key] for key in keys])
    finally:
        pool.clear_cache()
    return result, "All three reconstructed clean tensors are bitwise-identical to archived donors"


def _legacy_batches(repo, lineage):
    paths = runner._source_paths(repo)
    config = CapacityInputs(paths["capacity"]).config(lineage)
    return historical._load_frozen_batches(config, historical._fixed_training(paths["fixed"]))


def _score_candidate(out, model_path, inputs, batches, physical, lock, lineage, deadline):
    device = torch.device(lock.get("device", "cuda"))
    count = int(lock["n_val"])
    model_sha = io.sha(model_path)
    identity = {
        "checkpoint_sha256": model_sha, "config": inputs["identity"],
        "n_val": count, "seed_val_gen": _seed(lock, "VAL-GEN", lineage),
    }
    scores_file = out / "scores.json"
    arrays_file = out / "donor_statistics.npz"
    donor_summary_file = out / "donor_summary.json"
    generated_file = out / "generated.npz"
    identity_file = out / "identity.json"
    io.save_json(identity_file, identity)
    if scores_file.exists():
        archived = io.read(scores_file)
        if (archived["array_sha256"] != io.sha(arrays_file)
                or archived["generation_sha256"] != io.sha(generated_file)):
            raise ValueError(f"Validation candidate changed on disk: {out}")
        return archived, io.npz(arrays_file), io.npz(generated_file)
    model = context.load_model(model_path, str(device))
    before = context.parameter_hash(model)
    if donor_summary_file.exists():
        # An interrupted run may have completed donor logits but not VAL generation.
        arrays = io.npz(arrays_file)
        scored = io.read(donor_summary_file)
        if scored["array_sha256"] != io.sha(arrays_file):
            raise ValueError("Cached donor scores do not match their digest")
    else:
        with _deterministic_training(device):
            legacy, arrays, details = _score_legacy(model, batches, inputs["clean"], device, deadline)
        path = _score_paths(model, inputs["clean"], inputs["reveal"], device, deadline,
                            int(lock.get("val_path_batch_size", 8)))
        maps, shell, radius, reference_joint, triangles = physical
        physics_detail, physics_arrays = _physics_v4(
            model, maps, shell, radius, reference_joint, triangles, device, deadline)
        rule_values = {"V2": float(path["path_donors"][0].mean()),
                       "V3": float(path["path_donors"][1].mean()),
                       "V4": float(physics_detail["K1"]["E_D"])}
        rule_values.update({name: float(value.mean()) for name, value in
                            zip(BRIDGES[1:], path["path_donors"][2:], strict=True)})
        arrays.update(path, **physics_arrays)
        _seal_arrays(arrays_file, **arrays)
        scored = {"scores": legacy | rule_values, "legacy": details, "physics": physics_detail,
                  "array_sha256": io.sha(arrays_file)}
        io.save_json(donor_summary_file, scored)
    generated = generation.generate_bank(
        model, generated_file, width=64, arm="E64", count=count,
        seed=identity["seed_val_gen"], device=str(device), amp_dtype="bfloat16",
        model_sha256=model_sha, batch_size=2, capture_trajectory=False, deadline=deadline,
    )
    if context.parameter_hash(model) != before:
        raise ValueError("A frozen validation model changed during scoring")
    reference_stats = inputs["reference_stats"]
    generated_stats = io.per_configuration_statistics(generated["spins"], deadline)
    metrics = io.compare_statistics(generated_stats, reference_stats, 64)
    scores = scored["scores"] | {"V5": metrics["G_raw_far_relative_error"]}
    failures = [key for key, cap in GUARDS.items() if not np.isfinite(metrics[key]) or metrics[key] > cap]
    summary = scored | {
        "scores": scores, "val_gen": metrics, "gate_failures": failures, "gate_pass": not failures,
        "generation_sha256": io.sha(generated_file), "checkpoint_sha256": model_sha,
    }
    io.save_json(scores_file, summary)
    return summary, arrays, generated


def _draw_weights(indices, size):
    result = np.zeros((len(indices), size), dtype=np.float64)
    for row, sampled in enumerate(indices):
        result[row] = np.bincount(sampled, minlength=size) / len(sampled)
    return result


def _seal_arrays(path, **arrays):
    if path.exists():
        saved = io.npz(path)
        if set(saved) != set(arrays) or any(_digest(saved[key]) != _digest(value)
                                             for key, value in arrays.items()):
            raise ValueError(f"Cached validation arrays changed: {path}")
    else:
        io.save_npz(path, **arrays)


def _draw_averages(values, weights):
    denominator = weights.sum(axis=1)
    return np.divide(weights @ np.asarray(values), denominator,
                     out=np.full(len(weights), np.nan), where=denominator > 0)


def _all_w1(distance, a, b, deadline):
    values = []
    for start in range(0, len(a), 128):
        io.check(deadline)
        left = a[start:start + 128]
        right = b[start:start + 128]
        lc = np.column_stack([np.zeros(len(left)), np.cumsum(left[:, distance.li], axis=1)])
        rc = np.column_stack([np.zeros(len(right)), np.cumsum(right[:, distance.ri], axis=1)])
        values.append(np.abs(lc[:, distance.lp] - rc[:, distance.rp]) @ distance.dx)
    return np.concatenate(values)


def _correlation_draws(fields, anchors, radius):
    # Each draw's V4 denominator and truth curve are re-estimated from the same VAL MC draw.
    flat = fields.reshape(len(fields), -1).astype(np.float32)
    radial_weights = diagnostics._shell_matrix(radius).astype(np.float32).reshape(33, len(anchors), -1)
    curves = np.zeros((len(fields), 33), dtype=np.float32)
    for index, (y, x) in enumerate(anchors):
        products = flat[:, y * 64 + x, None] * flat
        curves += products @ radial_weights[:, index].T
    return curves


def _bootstrap_candidate(record, arrays, gen, inputs, tape, deadline):
    counts = tape["reference_weights"]
    draw = {"V1-Matched": _draw_averages(arrays["legacy_matched"].mean(0), tape["path_weights"])}
    for key, value in zip(("V2", "V3", *BRIDGES[1:]), arrays["path_donors"], strict=True):
        draw[key] = _draw_averages(value, tape["path_weights"])
    if tape["legacy_weights"]:
        widths = np.asarray([_draw_averages(arrays[f"legacy_W{w}"].mean(0), tape["legacy_weights"][w])
                             for w in WIDTHS])
        draw["V0"] = np.average(widths, axis=0, weights=(1, 2, 4))
        draw["V1"] = widths[-1]
    ref_curve = tape["conditional_reference"]
    observed_response = np.r_[0., np.asarray(record["physics"]["K1"]["D"])]
    draw["V4"] = physics._relative(observed_response[17:33], ref_curve[:, 17:33])

    generated = io.per_configuration_statistics(gen["spins"], deadline)
    reference = inputs["reference_stats"]
    native_counts = tape["generator_weights"]
    m, rm = native_counts @ generated["M"], counts @ reference["M"]
    m2, rm2 = native_counts @ generated["M2"], counts @ reference["M2"]
    m4, rm4 = native_counts @ generated["M4"], counts @ reference["M4"]
    g, rg = native_counts @ generated["G_raw"], tape["reference_raw"]
    gc, rgc = g - m[:, None]**2, rg - rm[:, None]**2
    draw["V5"] = physics._relative(g[:, 17:33], rg[:, 17:33])
    guard = {
        "G_raw_main_relative_error": physics._relative(g[:, 2:17], rg[:, 2:17]),
        "G_connected_main_relative_error": physics._relative(gc[:, 2:17], rgc[:, 2:17]),
        "abs_delta_Binder": np.abs(rm4 / (3 * np.maximum(rm2, 1e-15)**2)
                                  - m4 / (3 * np.maximum(m2, 1e-15)**2)),
    }
    for name, key in (("W1_M", "M"), ("W1_abs_M", "abs_M"), ("W1_energy", "energy")):
        distance = io.WeightedW1(generated[key], reference[key])
        guard[name] = _all_w1(distance, native_counts, counts, deadline)
    gate = np.column_stack([np.isfinite(guard[k]) & (guard[k] <= cap) for k, cap in GUARDS.items()])
    return draw, gate.all(axis=1), guard


def _bootstrap_tape(bank, inputs, mapping, generated, seed, draws, out):
    rng = np.random.default_rng(seed)
    groups = io.reference_groups(bank)
    length = max(4, int(np.ceil(2 * np.max(bank["g_max"]))))
    if length > min(map(len, groups)):
        raise ValueError("VAL bootstrap block length exceeds the shortest reference series")
    ri = np.asarray([io.reference_indices(groups, rng, length) for _ in range(draws)])
    generator_groups = io.generation_groups(generated)
    gi = np.asarray([io.generation_indices(generator_groups, rng) for _ in range(draws)])
    _seal_arrays(out / "bootstrap_tape.npz", mc_row_indices=ri, generator_row_indices=gi,
                 generator_field_ids=generated["field_ids"], block_length=np.asarray(length),
                 mc_parent_indices=bank["parent_indices"], mc_chain_ids=bank["chain_ids"])
    reference_weights = _draw_weights(ri, len(bank["spins"]))
    return {
        "reference_weights": reference_weights,
        "path_weights": reference_weights[:, inputs["donor_rows"]],
        "legacy_weights": {w: reference_weights[:, rows] for w, rows in mapping.items()},
        "reference_raw": reference_weights @ inputs["reference_stats"]["G_raw"],
        "conditional_reference": reference_weights @ inputs["conditional_curves"],
        "generator_weights": _draw_weights(gi, len(generated["spins"])),
        "field_ids": generated["field_ids"], "block_length": length,
    }


def _ranking(scores, eligible):
    ranks = np.where(eligible & np.isfinite(scores), scores, np.inf)
    choice = ranks.argmin(axis=0)
    has_choice = np.isfinite(ranks).any(axis=0)
    order = np.sort(ranks, axis=0)
    finite_gap = np.isfinite(order[1])
    gap = np.subtract(order[1], order[0], where=finite_gap, out=np.full(ranks.shape[1], np.nan))
    return np.where(has_choice, choice, -1), gap


def _choices(labels, results, bootstrap):
    summary, stability = {}, {}
    for rule in RULES:
        gated = rule.endswith("Gated")
        base = rule.split("-")[0]
        scores = np.asarray([results[key]["scores"][base] for key in labels], dtype=float)
        eligible = np.asarray([results[key]["gate_pass"] or not gated for key in labels])
        selected, gap = _ranking(scores[:, None], eligible[:, None])
        idx = int(selected[0])
        summary[rule] = labels[idx] if idx >= 0 else None
        if any(base not in bootstrap[key][0] for key in labels):
            stability[rule] = {"available": False, "locked_gap": gap[0],
                               "reason": "Original VAL parent identity could not be matched"}
            continue
        draws = np.stack([bootstrap[key][0][base] for key in labels])
        limits = np.stack([bootstrap[key][1] if gated else np.ones(draws.shape[1], dtype=bool) for key in labels])
        selected_boot, gap_boot = _ranking(draws, limits)
        finite = gap_boot[np.isfinite(gap_boot)]
        stability[rule] = {
            "available": True,
            "frequencies": {name: np.mean(selected_boot == j) for j, name in enumerate(labels)},
            "abstention_frequency": np.mean(selected_boot == -1),
            "locked_selection_frequency": np.mean(selected_boot == idx),
            "locked_gap": gap[0],
            "best_second_gap_p05_p50_p95": np.quantile(finite, [.05, .5, .95]) if len(finite) else None,
            "best_second_gap_finite_draws": len(finite),
        }
    return summary, stability


def benchmark_validation(model, val_bank, lock, deadline):
    """Measure path scoring without exposing any new continuation outcome."""
    device = torch.device(lock.get("device", "cuda"))
    size = int(lock.get("val_path_batch_size", 8))
    clean = (physics.center(val_bank["spins"][:size], 64).astype(np.int64) + 1) // 2
    reveal = generation.random_fields(64, np.arange(size), _seed(lock, "VAL-benchmark", "F50"))[0]
    started = time.monotonic()
    _score_paths(model.eval(), clean, reveal, device, deadline, size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    return {"fields": size, "elapsed_seconds": elapsed,
            "seconds_per_field_full_teacher_forced": elapsed / size}


def run_validation(repo, root, candidates, val_bank, lock, deadline):
    """Compute VAL-only scores and atomically freeze the selection preceding EVAL."""
    root, repo = Path(root), Path(repo)
    val = root / "validation"
    draws = int(lock.get("draws", 2000))
    if draws != 2000 or int(lock["n_val"]) not in (128, 256):
        raise ValueError("Validation requires its preregistered sample size and 2,000 draws")
    fields = physics.center(val_bank["spins"], 64)
    if not np.isin(fields, (-1, 1)).all():
        raise ValueError("Non-Ising configurations in the audited VAL reference")
    radius = diagnostics._radius(diagnostics.ANCHORS)
    shell = diagnostics._shell_matrix(radius)
    triangles = diagnostics._triangles()
    reference_joint = diagnostics._triangle_reference(fields, triangles)[0]
    physical = (diagnostics._pair_maps(fields, diagnostics.ANCHORS), shell, radius, reference_joint, triangles)
    reference_stats = io.per_configuration_statistics(fields, deadline)
    conditional_curves = _correlation_draws(fields, diagnostics.ANCHORS, radius)
    identity = {name: _digest(np.asarray(val_bank[name])) for name in ("spins", "chain_ids", "parent_indices", "g_max")}
    output, all_scores, all_stability, candidate_records = {}, {}, {}, {}
    for lineage, arms in sorted(candidates.items(), key=lambda row: int(row[0])):
        key = str(lineage)
        batches, legacy_identity = _legacy_batches(repo, int(key))
        mapping, mapping_status = _legacy_mapping(batches, val_bank)
        donor_rows = _select_donors(val_bank, _seed(lock, "VAL-PATH-donor", key))
        reveal, _, _ = generation.random_fields(64, donor_rows.astype(np.int64),
                                                _seed(lock, "VAL-PATH-reveal", key))
        inp = {"clean": (fields[donor_rows].astype(np.int64) + 1) // 2, "reveal": reveal,
               "reference_stats": reference_stats, "conditional_curves": conditional_curves,
               "donor_rows": donor_rows,
               "identity": {"VAL": identity, "legacy": legacy_identity, "reveal_sha256": _digest(reveal),
                            "donor_rows": donor_rows.tolist(), "legacy_parent_mapping": mapping_status}}
        io.save_json(val / key / "input_lock.json", inp["identity"])
        input_arrays = val / key / "input_rows.npz"
        _seal_arrays(input_arrays, donor_rows=donor_rows, donor_reveal=reveal,
                     donor_parent_indices=val_bank["parent_indices"][donor_rows],
                     donor_chain_ids=val_bank["chain_ids"][donor_rows],
                     **{f"legacy_rows_W{w}": rows for w, rows in mapping.items()})
        paths = {"F50": Path(arms["F50"][50000])}
        for arm_name in ("C0", "C25"):
            for step in (55000, 60000, 65000):
                paths[f"{arm_name}-{step // 1000}k"] = Path(arms[arm_name][step])
        results, bootstrap = {}, {}
        for label, path in paths.items():
            io.check(deadline)
            print(f"[P2] {key} {label} validation", flush=True)
            candidate_out = val / key / label
            record, arrays, generated = _score_candidate(candidate_out, path, inp, batches,
                                                          physical, lock, key, deadline)
            if label == "F50":
                tape = _bootstrap_tape(val_bank, inp, mapping, generated,
                                       _seed(lock, "VAL-bootstrap", key), draws, val / key)
            if not np.array_equal(generated["field_ids"], tape["field_ids"]):
                raise ValueError("VAL generation identities differ across candidates")
            draw, gate, guard_values = _bootstrap_candidate(record, arrays, generated, inp, tape, deadline)
            bootstrap[label] = draw, gate
            results[label] = record
            archive = candidate_out / "bootstrap.npz"
            _seal_arrays(archive, **draw, gate_pass=gate,
                         **{f"gate_{name}": values for name, values in guard_values.items()})
            io.save_json(candidate_out / "stability_summary.json", {
                "gate_pass_frequency": np.mean(gate), "gate_metrics": {
                    name: {"pass_frequency": np.mean(values <= GUARDS[name]),
                           "finite": int(np.isfinite(values).sum())}
                    for name, values in guard_values.items()},
            })
        output[key], all_stability[key] = {}, {}
        for arm in ("C0", "C25"):
            labels = ["F50"] + [f"{arm}-{step}k" for step in (55, 60, 65)]
            output[key][arm], all_stability[key][arm] = _choices(labels, results, bootstrap)
        all_scores[key] = {label: data["scores"] for label, data in results.items()}
        candidate_records[key] = {
            label: {"checkpoint_sha256": data["checkpoint_sha256"], "path": str(paths[label]),
                    "gate_pass": data["gate_pass"], "gate_failures": data["gate_failures"]}
            for label, data in results.items()
        }
    io.save_json(val / "scores.json", all_scores)
    io.save_json(val / "selection_stability.json", all_stability)
    io.save_json(val / "selection_lock.json", {
        "selections": output, "candidates": candidate_records, "n_val": lock["n_val"],
        "scores_sha256": io.sha(val / "scores.json"), "guards": GUARDS,
        "ties": "earliest fixed checkpoint", "scope": "VALIDATION only",
    })
    return output
