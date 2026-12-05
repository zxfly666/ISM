"""Frozen Context probes and matched sampler interventions."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from mslearnability import context, diagnostics, generation, physics
from msrope import statistics as native

from . import evaluation


PREFIX_STEPS = (4, 8, 13, 26)
PROBES = ("A64", "M96", "M128", "P128")


def _endpoint_paths(candidates, seed):
    all_candidates = evaluation._candidate_paths(candidates, seed)
    return {tag: all_candidates[tag] for tag in evaluation.ENDPOINTS}


def _val_donors(root, seed, val):
    directory = root / "validation" / str(seed)
    archived = native.npz(directory / "input_rows.npz")
    original = archived["donor_rows"]
    rows = []
    for chain in np.unique(val["chain_ids"][original]):
        selected = np.flatnonzero(val["chain_ids"][original] == chain)
        if len(selected) != 32:
            raise ValueError("P6 needs the fixed 32 VAL-PATH donor candidates per validation chain")
        order = np.argsort(val["parent_indices"][original[selected]], kind="stable")
        # Try each part of the chain, using the second of each four ordered donors.
        rows.extend(selected[order][1::4])
    indices = original[rows]
    if len(indices) != 32 or len(np.unique(val["chain_ids"][indices])) != 4:
        raise ValueError("P6 requires eight fixed donors from each of four VAL chains")
    spins = generation.center(val["spins"][indices], 64)
    reveals = archived["donor_reveal"][rows]
    tape = native.npz(directory / "bootstrap_tape.npz")
    if not np.array_equal(tape["mc_chain_ids"], val["chain_ids"]) or not np.array_equal(
        tape["mc_parent_indices"], val["parent_indices"]
    ):
        raise ValueError("P6 donors do not align with the frozen VAL chain bootstrap")
    full_weights = evaluation._weights(tape["mc_row_indices"], len(val["spins"]))
    return indices, spins, reveals, full_weights[:, indices]


def _weighted_donors(weights, donor_values):
    valid = ~np.isnan(donor_values)
    finite = np.isfinite(donor_values)
    # BLAS 0 * inf would invalidate draws that omit the offending donor.
    numerator = weights @ np.where(finite, donor_values, 0.)
    denom = weights @ valid.astype(float)
    estimates = np.divide(numerator, denom, out=np.full(len(weights), np.nan), where=denom > 0)
    estimates[(weights @ np.isposinf(donor_values).astype(float)) > 0] = np.inf
    return estimates


def _donor_means(values, targets):
    count = targets.sum(axis=(-1, -2))
    totals = np.where(targets, values, 0.).sum(axis=(-1, -2))
    return np.divide(totals, count, out=np.full(len(values), np.nan), where=count > 0)


def _prefix_values(plus, truth, targets):
    p_true = np.where(truth, plus, 1 - plus)
    with np.errstate(divide="ignore"):
        losses = -np.log(p_true)
    return {
        "CE": _donor_means(losses, targets),
        "Brier": _donor_means((plus - truth) ** 2, targets),
    }


def _prefix_probes(predictor, spins, reveal, weights, arrays):
    output = {}
    times = generation.native_grid()
    truth = spins == 1
    for step in PREFIX_STEPS:
        observed = reveal < step
        cases = [diagnostics.Input(np.argwhere(mask), field[mask]) for field, mask in zip(spins, observed)]
        flipped = [diagnostics.Input(case.positions, -case.signs) for case in cases]
        scores = {}
        report = {}
        for width in (64, 128):
            raw = predictor.bank(cases, width=width, t=float(times[step]))
            symmetric = raw
            if step < generation.EARLY_STEPS:
                inverse = predictor.bank(flipped, width=width, t=float(times[step]))
                symmetric = .5 * (raw + (1 - inverse))
                symmetric = np.where(observed.any(axis=(1, 2))[:, None, None], symmetric, .5)
            scores[width] = {"Raw": raw, "E64": symmetric}
            arrays[f"prefix_j{step}_W{width}_Raw"] = raw
            arrays[f"prefix_j{step}_W{width}_E64"] = symmetric
        for label, targets in (("next_reveal", reveal == step), ("all_hidden", reveal >= step)):
            report[label] = {
                "targets": int(targets.sum()), "empty_donors": int(np.count_nonzero(~targets.any(axis=(1, 2)))),
            }
            for mode in ("Raw", "E64"):
                p64, p128 = scores[64][mode], scores[128][mode]
                diff = (p128 - p64).astype(np.float64)
                both = {key: _prefix_values(value.astype(np.float64), truth, targets)
                        for key, value in (("W64", p64), ("W128", p128))}
                drift = {
                    "mean_abs_q128_minus_q64": _donor_means(np.abs(diff), targets),
                    "mean_signed_q128_minus_q64": _donor_means(diff, targets),
                }
                for width_label, measures in both.items():
                    for name, donor_values in measures.items():
                        arrays[f"prefix_j{step}_{label}_{mode}_{width_label}_{name}"] = donor_values
                a64 = {key: _weighted_donors(weights, values) for key, values in both["W64"].items()}
                a128 = {key: _weighted_donors(weights, values) for key, values in both["W128"].items()}
                report[label][mode] = {
                    "W64": {key: evaluation._interval(value) for key, value in a64.items()},
                    "W128": {key: evaluation._interval(value) for key, value in a128.items()},
                    "W128_minus_W64": {
                        key: evaluation._interval(a128[key] - a64[key]) for key in a64
                    },
                    "drift": {key: evaluation._interval(_weighted_donors(weights, values))
                              for key, values in drift.items()},
                    "infinite_CE_donors_W64": int(np.isposinf(both["W64"]["CE"]).sum()),
                    "infinite_CE_donors_W128": int(np.isposinf(both["W128"]["CE"]).sum()),
                }
        output[str(step)] = report
    return output


def _context_probes(predictor, reference, radius, shell, arrays):
    maps = {label: diagnostics._one_maps(predictor, label) for label in PROBES}
    response = {
        label: diagnostics.response_statistics(probability, reference, shell, radius)
        for label, probability in maps.items()
    }
    far = (radius >= 17) & (radius <= 32)
    d = {label: p[:, 1].astype(float) - p[:, 0].astype(float) for label, p in maps.items()}
    output = {
        "t_primary": diagnostics.T_PRIMARY,
        "probes": response,
        "target_mean_abs_drift": {
            label: float(np.abs(d[label] - d["A64"])[far].mean()) for label in PROBES if label != "A64"
        },
        "radial_mean_abs_drift": {
            label: float(np.abs(shell @ (d[label] - d["A64"]).ravel())[17:33].mean())
            for label in PROBES if label != "A64"
        },
        "excluded_max_abs_probability_error": float(np.max(np.abs(maps["P128"] - maps["A64"]))),
    }
    if output["excluded_max_abs_probability_error"] > .002:
        raise ValueError("P6 frozen single-spin BF16 exclusion parity failed")
    for label, probability in maps.items():
        arrays[f"single_{label}"] = probability
    return output, maps


def _p6(root, paths, val, main, lock, deadline):
    full = bool(lock.get("local_joint", False))
    device = lock.get("device", "cuda")
    directory = root / "mechanism" / "P6"
    radius = diagnostics._radius(diagnostics.ANCHORS)
    shell = diagnostics._shell_matrix(radius)
    reference = diagnostics._pair_maps(main["spins"], diagnostics.ANCHORS)
    triangles = diagnostics._triangles() if full else None
    joint_draws = None
    if full:
        fields = generation.center(main["spins"], 64)
        spins = fields.reshape(len(fields), -1)[:, diagnostics._flat(triangles)].astype(np.float32)
        products = np.stack((spins[..., 0] * spins[..., 1], spins[..., 0] * spins[..., 2],
                             spins[..., 1] * spins[..., 2]), axis=-1)
        tape = native.npz(root / "evaluation" / "reference" / "bootstrap_identities.npz")
        weights = evaluation._weights(tape["main_rows"], len(fields))[1:].astype(np.float32)
        joint_draws = (weights @ products.reshape(len(fields), -1)).reshape(len(weights), len(triangles), 3)
    results = {"seeds": {}, "local_joint": full}
    for seed, endpoints in paths.items():
        seed_name = str(seed)
        indices, spins, reveal, weights = _val_donors(root, seed, val)
        results["seeds"][seed_name] = records = {}
        for tag, checkpoint in endpoints.items():
            native.check(deadline)
            item = directory / seed_name / tag
            archived = item / "summary.json"
            if archived.exists():
                records[tag] = native.read(archived)
                if records[tag]["checkpoint_sha256"] != native.sha(checkpoint) or not (item / "probes.npz").exists():
                    raise ValueError(f"Existing P6 artifact does not bind the fixed weights: {seed_name}/{tag}")
                continue
            print(f"[P6] {seed} {tag} Context and true prefixes", flush=True)
            model = context.load_model(checkpoint, device).eval()
            fingerprint = generation.parameter_sha256(model)
            predictor = diagnostics.Inference(model, device, deadline)
            arrays = {
                "anchors": diagnostics.ANCHORS, "reference_pair_G": reference,
                "donor_rows": indices, "donor_parent_indices": val["parent_indices"][indices],
                "donor_chain_ids": val["chain_ids"][indices], "donor_reveal": reveal,
            }
            single, maps = _context_probes(predictor, reference, radius, shell, arrays)
            parity = context.model_controls(model, device)
            if not parity["fp32"]["passed"] or not parity["bf16"]["passed"]:
                raise ValueError(f"P6 dense-exclusion/packed-core parity failed: {seed_name}/{tag}")
            prefix = _prefix_probes(predictor, spins, reveal, weights, arrays)
            joint = (diagnostics._joint_diagnostics(predictor, triangles, main["spins"], arrays,
                                                   maps, medium=True, tier="fixed_clock",
                                                   mc_draws=joint_draws) if full else None)
            if model.training or generation.parameter_sha256(model) != fingerprint:
                raise RuntimeError("P6 changed frozen network parameters or mode")
            records[tag] = {
                "checkpoint_sha256": native.sha(checkpoint), "parameter_sha256": fingerprint,
                "single_spin": single, "true_prefix": prefix, "parity": parity,
                "local_joint": joint, "model_forward_fields": predictor.forwards,
            }
            evaluation._save_tape(item / "probes.npz", **arrays)
            native.save_json(archived, records[tag])
            del predictor, model
        records["context_contrasts"] = {
            name: {
                key: records[after]["single_spin"][key]["M128"] - records[before]["single_spin"][key]["M128"]
                for key in ("target_mean_abs_drift", "radial_mean_abs_drift")
            }
            for name, (before, after) in evaluation.CONTRASTS.items()
        }
    native.save_json(directory / "summary.json", results)
    return results


def _subset_256(path):
    bank = native.npz(path)
    subset = generation._subgroup(bank, generation.field_ids(256))
    return subset


def _matched_trajectories(root, seeds, main, lock, deadline):
    output = {}
    steps = np.asarray(generation.TRAJECTORY_STEPS)
    seed = int(lock.get("eval_trajectory_mc_match_seed", evaluation._default_seed("eval-trajectory", "MAIN")))
    rows = np.random.default_rng(seed).permutation(len(main["spins"]))[:512]
    if len(rows) != 512:
        raise ValueError("Trajectory audit needs 512 distinct matched MC reference fields")
    for lineage in seeds:
        records = output[str(lineage)] = {}
        for tag in evaluation.ENDPOINTS:
            records[tag] = {}
            for width in (64, 128):
                raw = evaluation.generation_path(root, lineage, tag, width)
                file = root / "mechanism" / "trajectory" / str(lineage) / f"{tag}_W{width}"
                if file.with_suffix(".json").exists():
                    records[tag][f"W{width}"] = native.read(file.with_suffix(".json"))
                    if not file.with_suffix(".npz").exists() or records[tag][f"W{width}"]["raw_sha256"] != native.sha(raw):
                        raise ValueError(f"Matched trajectory cache identity differs: {file}")
                    continue
                print(f"[P6] {lineage} {tag} W{width} matched reveal trajectory", flush=True)
                bank = native.npz(raw)
                field_ids = generation.field_ids(512)
                if not np.array_equal(bank["field_ids"], field_ids) or not np.array_equal(bank["trajectory_steps"], steps):
                    raise ValueError("Formal endpoint failed its locked reveal trajectory identities")
                shape = (len(steps), width // 2 + 1)
                num, den, ref = [np.zeros(shape, dtype=float) for _ in range(3)]
                mc = generation.center(main["spins"][rows], width)
                for block_start in range(0, len(rows), 16):
                    native.check(deadline)
                    block = slice(block_start, block_start + 16)
                    spins = bank["spins"][block]
                    reveal = bank["reveal_step"][block]
                    num += physics._visible_fields(spins, reveal, steps)
                    den += physics._visible_fields(np.ones_like(spins), reveal, steps)
                    ref += physics._visible_fields(mc[block], reveal, steps)
                if np.any(den[0]) or not np.array_equal(den[-1], len(rows) * native.geometry(width)[-1]):
                    raise ValueError("Revealed pair counts do not conserve the empty or complete state")
                native_g = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
                mc_g = np.divide(ref, den, out=np.full_like(ref, np.nan), where=den > 0)
                curves = {
                    "steps": steps, "r": np.arange(width // 2 + 1), "pair_counts": den,
                    "visible_G": native_g, "matched_MC_G": mc_g, "signed_G_residual": native_g - mc_g,
                }
                mean_trajectories = {}
                for key in generation.TRAJECTORY_KEYS:
                    values = bank[key]
                    valid = np.isfinite(values)
                    count = valid.sum(axis=0)
                    sums = np.where(valid, values, 0.).sum(axis=0)
                    mean_trajectories[key] = np.divide(sums, count, out=np.full(len(count), np.nan), where=count > 0)
                records[tag][f"W{width}"] = {
                    **curves, "raw_sha256": native.sha(raw), "means": mean_trajectories,
                }
                evaluation._save_tape(file.with_suffix(".npz"), **curves, pair_sums=num, mc_sums=ref,
                                      mc_rows=rows, field_ids=field_ids)
                native.save_json(file.with_suffix(".json"), records[tag][f"W{width}"])
    return output


@torch.inference_mode()
def suffix_batch(model, prefix, reveal, uniform, device, deadline=None):
    """Resume native W128 E64 at transition 13 with the original random tape."""
    if model.training or prefix.shape != reveal.shape or reveal.shape != uniform.shape or prefix.shape[-2:] != (128, 128):
        raise ValueError("Invalid phase-swap model or W128 suffix block")
    shown = reveal < generation.EARLY_STEPS
    if not np.array_equal(prefix != 0, shown) or not np.isin(prefix, (-1, 0, 1)).all():
        raise ValueError("Phase-swap prefix is inconsistent with the reveal schedule")
    device = torch.device(device)
    start = torch.as_tensor(np.where(shown, (prefix + 1) // 2, generation.MASK), dtype=torch.long, device=device)
    steps = generation.native_grid()
    draw = torch.as_tensor(uniform, device=device)
    tape = torch.as_tensor(reveal, device=device)
    with generation._precision("bfloat16", device):
        for step in range(generation.EARLY_STEPS, generation.STEPS):
            native.check(deadline)
            if not np.any(reveal == step):
                continue
            time = torch.full((len(prefix),), float(steps[step]), dtype=torch.float32, device=device)
            prob = model(start, mask_ratio=time).float().softmax(dim=-1)[..., 1]
            start = torch.where(tape == step, (draw < prob).long(), start)
    states = start.cpu().numpy()
    if not np.isin(states, (0, 1)).all():
        raise RuntimeError("Phase-swap suffix ended with hidden spins")
    spins = (2 * states - 1).astype(np.int8)
    if not np.array_equal(spins[shown], prefix[shown]):
        raise RuntimeError("Phase-swap suffix modified a committed prefix spin")
    return spins


def _phase_bank(root, lineage, early, late, early_bank, late_path, late_model, device, deadline):
    file = root / "mechanism" / "P7" / str(lineage) / "banks" / f"phase_{early}_to_{late}.npz"
    early_path = evaluation.generation_path(root, lineage, early, 128)
    identity = {
        "field_ids": early_bank["field_ids"], "seed": early_bank["seed"],
        "early_native_sha256": np.asarray(native.sha(early_path)),
        "late_checkpoint_sha256": np.asarray(native.sha(late_path)),
        "start_step": np.asarray(generation.EARLY_STEPS),
    }
    existing = native.npz(file) if file.exists() else None
    if existing is not None:
        _check_phase_block(existing, identity, early_bank["prefix_spins"])
        return file, existing
    block_dir = file.with_suffix(".npz.blocks")
    early_spins, visible = generation.trajectory_state(early_bank, generation.EARLY_STEPS)
    if not np.array_equal(early_spins, early_bank["prefix_spins"]):
        raise ValueError("Archived W128 boundary state cannot be restored losslessly")
    spin_hashes = np.asarray([evaluation._array_sha(field) for field in early_spins])
    if not np.array_equal(spin_hashes, early_bank["prefix_sha256"]):
        raise ValueError("Archived W128 prefix hash differs")
    all_spins = []
    for start in range(0, len(early_spins), 16):
        native.check(deadline)
        block = slice(start, start + 16)
        ids = identity["field_ids"][block]
        expected = {**identity, "field_ids": ids}
        basename = block_dir / f"{start:04d}.npz"
        prefix = early_spins[block]
        if basename.exists():
            data = native.npz(basename)
            _check_phase_block(data, expected, prefix)
        else:
            reveal, uniforms, split = generation.random_fields(128, ids, int(identity["seed"]))
            if not np.array_equal(reveal, early_bank["reveal_step"][block]) or not np.array_equal(
                split, early_bank["subbatch"][block]
            ) or not np.array_equal([evaluation._array_sha(field) for field in uniforms],
                                   early_bank["spin_uniform_sha256"][block]):
                raise ValueError("Phase-swap suffix would change the locked W128 random tape")
            spins = np.concatenate([
                suffix_batch(late_model, prefix[i:i + 1], reveal[i:i + 1], uniforms[i:i + 1], device, deadline)
                for i in range(len(ids))
            ])
            data = {**expected, "spins": spins}
            _check_phase_block(data, expected, prefix)
            native.save_npz(basename, **data)
        all_spins.append(data["spins"])
    result = {
        **identity, "spins": np.concatenate(all_spins),
        "prefix_spins": early_spins, "visible_at_swap": visible,
        "reveal_step": early_bank["reveal_step"], "subbatch": early_bank["subbatch"],
        "prefix_sha256": early_bank["prefix_sha256"], "spin_uniform_sha256": early_bank["spin_uniform_sha256"],
    }
    native.save_npz(file, **result)
    return file, result


def _check_phase_block(record, identity, prefix):
    if any(not np.array_equal(record.get(key), value) for key, value in identity.items()):
        raise ValueError("Stored phase-swap artifact differs from frozen identity")
    observed = prefix != 0
    spins = record["spins"]
    if spins.shape != prefix.shape or not np.isin(spins, (-1, 1)).all() or not np.array_equal(
        spins[observed], prefix[observed]
    ):
        raise ValueError("Stored phase-swap spins do not preserve the fixed early prefix")


def _suffix_parity(model, bank, device, deadline):
    for row in (0, len(bank["spins"]) // 2):
        block = slice(row, row + 1)
        reveal, uniforms, _ = generation.random_fields(128, bank["field_ids"][block], int(bank["seed"]))
        same = suffix_batch(model, bank["prefix_spins"][block], reveal, uniforms, device, deadline)
        if not np.array_equal(same, bank["spins"][block]):
            raise ValueError("Same-weight phase resume disagrees bit-for-bit with formal endpoint")
    return True


def _formal_reference(root, width):
    folder = root / "evaluation" / "reference"
    stats = native.npz(folder / f"main_W{width}.npz")
    tape = native.npz(folder / "bootstrap_identities.npz")["main_rows"]
    weights = evaluation._weights(tape, len(stats["M"]))
    return stats, weights, evaluation._sample_means(stats, weights)


def _intervention_scores(root, seed, name, source, specs, width, deadline):
    ids = generation.field_ids(256)
    tape = native.npz(root / "evaluation" / "statistics" / str(seed) / "bootstrap_identities.npz")
    row_indices = np.searchsorted(ids, tape["ids_256"])
    if not np.array_equal(ids[row_indices], tape["ids_256"]):
        raise ValueError("P7 comparison does not align to stored formal EVAL identities")
    weights = evaluation._weights(row_indices, len(ids))
    reference, ref_weights, ref_means = specs
    output = {}
    for label, (path, bank) in source.items():
        if not np.array_equal(bank["field_ids"], ids):
            raise ValueError(f"P7 does not contain the exact intended 256 identities: {name}/{label}")
        destination = root / "mechanism" / "P7" / str(seed) / "fields" / f"{name}_{label}.npz"
        stats = evaluation._statistics(destination, bank["spins"], deadline,
                                       field_ids=ids, raw_sha256=np.asarray(native.sha(path)))
        scores = evaluation._inference(stats, reference, weights, ref_weights, ref_means, width, deadline)
        output[label] = {"stats": stats, **scores}
    return output


def _comparison(scores, coeff):
    metrics = {}
    for key in next(iter(scores.values()))["metrics"]:
        estimate = sum(weight * scores[label]["metrics"][key] for label, weight in coeff.items())
        metrics[key] = evaluation._interval(estimate)
    curves = {
        key: evaluation._curve(sum(weight * scores[label][key] for label, weight in coeff.items()))
        for key in ("raw", "connected")
    }
    return {"coefficients": coeff, "metrics": metrics, "curves": curves}


def _mechanism_report(scores, contrasts):
    return {
        "points": {
            label: {
                "metrics": evaluation._summary(result),
                "ensemble": native.ensemble_statistics(result["stats"]),
            }
            for label, result in scores.items()
        },
        "contrasts": {name: _comparison(scores, coeff) for name, coeff in contrasts.items()},
    }


def _generate_intervention(root, seed, tag, checkpoint, model, baseline, arm, width, batch, device, deadline):
    path = root / "mechanism" / "P7" / str(seed) / "banks" / f"{tag}_{arm}_W{width}.npz"
    output = generation.generate_bank(
        model, path, width=width, arm=arm, count=256, seed=int(baseline["seed"]),
        device=device, model_sha256=native.sha(checkpoint), amp_dtype="bfloat16",
        batch_size=batch, capture_trajectory=False, deadline=deadline,
    )
    for key in ("field_ids", "repeat_index", "batch_index", "reveal_step", "subbatch", "spin_uniform_sha256"):
        if not np.array_equal(output[key], baseline[key]):
            raise ValueError(f"P7 intervention changed paired random identity metadata: {tag}/{arm}/{key}")
    return path, output


def _phase_pair(root, seed, paths, models, first, second, baseline, refs, device, deadline):
    pairs = {"AA": (first, first), "AB": (first, second), "BA": (second, first), "BB": (second, second)}
    inputs = {}
    for cell, (early, late) in pairs.items():
        print(f"[P7] {seed} W128 phase {early} -> {late}", flush=True)
        if early == late:
            inputs[cell] = baseline[early]
        else:
            inputs[cell] = _phase_bank(root, seed, early, late, baseline[early][1], paths[late],
                                       models[late], device, deadline)
    score = _intervention_scores(root, seed, f"phase_{first}_to_{second}", inputs, refs, 128, deadline)
    contrasts = {
        "early_given_later_A": {"BA": 1, "AA": -1},
        "early_given_later_B": {"BB": 1, "AB": -1},
        "late_given_earlier_A": {"AB": 1, "AA": -1},
        "late_given_earlier_B": {"BB": 1, "BA": -1},
        "phase_interaction": {"BB": 1, "BA": -1, "AB": -1, "AA": 1},
    }
    return {
        "switch_after_transitions": generation.EARLY_STEPS, "cell_weights": pairs,
        **_mechanism_report(score, contrasts),
    }


def _p7(root, paths, lock, deadline):
    flags = {name: bool(lock.get(name, False)) for name in ("ghost", "phase_swap", "total_swap", "refined")}
    report = {"flags": flags, "seeds": {}}
    if not any(flags.values()):
        return report
    device = lock.get("device", "cuda")
    ref = {w: _formal_reference(root, w) for w in (64, 128)}
    for seed, endpoints in paths.items():
        records = report["seeds"][str(seed)] = {}
        models = {tag: context.load_model(path, device).eval() for tag, path in endpoints.items()}
        fingerprints = {tag: generation.parameter_sha256(model) for tag, model in models.items()}
        baseline = {
            width: {
                tag: (path, _subset_256(path))
                for tag in endpoints
                for path in [evaluation.generation_path(root, seed, tag, width)]
            }
            for width in (64, 128)
        }
        if flags["ghost"]:
            paths_ghost = {}
            for tag in endpoints:
                paths_ghost[f"N_{tag}"] = baseline[64][tag]
                print(f"[P7] {seed} {tag} W64 Ghost", flush=True)
                paths_ghost[f"G_{tag}"] = _generate_intervention(
                    root, seed, tag, endpoints[tag], models[tag], baseline[64][tag][1], "B", 64, 2, device, deadline,
                )
            scores = _intervention_scores(root, seed, "ghost", paths_ghost, ref[64], 64, deadline)
            ghost_differences = {f"J_{tag}": {f"G_{tag}": 1, f"N_{tag}": -1} for tag in endpoints}
            for name, (before, after) in evaluation.CONTRASTS.items():
                ghost_differences[f"J_change_{name}"] = {
                    f"G_{after}": 1, f"N_{after}": -1, f"G_{before}": -1, f"N_{before}": 1,
                }
            records["ghost"] = _mechanism_report(scores, ghost_differences)
        if flags["phase_swap"] or flags["total_swap"]:
            check = {"C25-65k", "C0-65k" if flags["phase_swap"] else "F50"}
            if flags["total_swap"]:
                check.add("F50")
            records["phase_native_parity"] = {
                tag: _suffix_parity(models[tag], baseline[128][tag][1], device, deadline)
                for tag in sorted(check)
            }
        if flags["phase_swap"]:
            records["phase_swap"] = _phase_pair(
                root, seed, endpoints, models, "C0-65k", "C25-65k", baseline[128], ref[128], device, deadline,
            )
        if flags["total_swap"]:
            records["total_swap"] = _phase_pair(
                root, seed, endpoints, models, "F50", "C25-65k", baseline[128], ref[128], device, deadline,
            )
        if flags["refined"]:
            inputs = {}
            for tag in ("C0-65k", "C25-65k"):
                inputs[f"N_{tag}"] = baseline[128][tag]
                print(f"[P7] {seed} {tag} W128 Early-Refined", flush=True)
                inputs[f"F_{tag}"] = _generate_intervention(
                    root, seed, tag, endpoints[tag], models[tag], baseline[128][tag][1], "F", 128, 1, device, deadline,
                )
            scores = _intervention_scores(root, seed, "refined", inputs, ref[128], 128, deadline)
            records["refined"] = _mechanism_report(scores, {
                "C0_refined_minus_native": {"F_C0-65k": 1, "N_C0-65k": -1},
                "C25_refined_minus_native": {"F_C25-65k": 1, "N_C25-65k": -1},
                "parallel_interaction": {"F_C25-65k": 1, "N_C25-65k": -1, "F_C0-65k": -1, "N_C0-65k": 1},
            })
        if any(model.training or generation.parameter_sha256(model) != fingerprints[tag]
               for tag, model in models.items()):
            raise RuntimeError("P7 changed frozen network parameters or mode")
        native.save_json(root / "mechanism" / "P7" / str(seed) / "summary.json", records)
        del models
    return report


def run_mechanism(repo, root, candidates, val_bank, eval_main, lock, deadline):
    """Evaluate preregistered P6 and the P7 interventions enabled by the resource lock."""
    root = Path(root)
    paths = {seed: _endpoint_paths(candidates, seed) for seed in evaluation.SEEDS}
    result = {
        "P6": _p6(root, paths, val_bank, eval_main, lock, deadline),
    }
    result["trajectory"] = _matched_trajectories(root, paths, eval_main, lock, deadline)
    result["P7"] = _p7(root, paths, lock, deadline)
    native.save_json(root / "mechanism" / "summary.json", result)
    return result
