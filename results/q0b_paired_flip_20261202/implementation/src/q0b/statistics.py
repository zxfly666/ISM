"""Q0-B paired fixed-model inference, using Q0-A physical definitions unchanged."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
from q0 import evaluation as q0e
from q0.common import canonical_hash, json_safe, read_json, sha256


UNCERTAINTY_NOTE = (
    "Intervals describe these fixed models' paired generation and shared validation MC uncertainty; "
    "they exclude retraining variability. P-C is computed within every draw."
)


def compare_statistics(generated, reference, source_config):
    result = q0e.compare_statistics(generated, reference, source_config)
    # Distinguish direction relative to theoretical zero from finite-MC differences.
    result['abs_mean_M'] = abs(float(result['mean_M']))
    return result


def summarize_statistics(generated, reference, source_config):
    return json_safe(dict(metrics=compare_statistics(generated, reference, source_config),
                          generated_ensemble=q0e.ensemble_statistics(generated),
                          reference_ensemble=q0e.ensemble_statistics(reference)))


def validate_seed_alignment(seeds_c, seeds_p, n_c, n_p):
    a, b = [int(s) for s in seeds_c], [int(s) for s in seeds_p]
    if a != b or n_c != n_p or len(a) != n_c or len(set(a)) != n_c:
        raise ValueError('C/P generation seed identities must be unique, ordered, and exactly aligned')
    return a


def paired_statistics(C_stats, P_stats, reference, reference_bank, source_config, *,
                      generation_seeds_C, generation_seeds_P, output_dir, seed,
                      repeats=2000, preflight=False, deadline=None, progress=None):
    """Persist paired draws with common sample IDs AND a shared MC resample.

    This numeric entry point accepts already audited arrays (also C=P preflight
    fixtures). The final evaluation entry point additionally audits CRN traces.
    A shortened repeat count is allowed only in explicitly labelled preflight.
    """
    if not isinstance(repeats, int) or repeats < 1 or (not preflight and repeats != 2000):
        raise ValueError('Formal Q0-B paired bootstrap requires exactly 2000 replicates')
    seeds = validate_seed_alignment(generation_seeds_C, generation_seeds_P,
                                    len(C_stats['M']), len(P_stats['M']))
    if len(reference['M']) != len(reference_bank['chain_ids']):
        raise ValueError('Reference statistics and MC chain identities differ in length')
    for stats in (C_stats, P_stats, reference):
        n = len(stats['M'])
        if n < 2 or not np.array_equal(stats['r'], reference['r']):
            raise ValueError('Need at least two fields and identical physical radial bins')
        for key in ('M', 'abs_M', 'M2', 'M4', 'energy', 'G_raw'):
            if len(stats[key]) != n or not np.isfinite(stats[key]).all():
                raise ValueError(f'Invalid per-configuration statistic: {key}')
    rule = q0e.block_rule(reference_bank, source_config)
    identity = dict(schema='q0b_paired_statistics_v1', C_sha256=q0e._statistics_hash(C_stats),
                    P_sha256=q0e._statistics_hash(P_stats), reference_sha256=q0e._statistics_hash(reference),
                    reference_bank_sha256=q0e._statistics_hash(reference_bank),
                    source_config_sha256=canonical_hash(source_config), seed=int(seed),
                    generation_seeds=seeds, repeats=repeats, preflight=bool(preflight),
                    statistics_source_sha256=sha256(Path(__file__)))
    out = q0e._claim(output_dir, identity)
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    C = compare_statistics(C_stats, reference, source_config)
    P = compare_statistics(P_stats, reference, source_config)
    keys = sorted(C)
    n = len(seeds)
    curves = ('G_raw', 'G_connected')
    started = time.perf_counter()
    for start in range(0, repeats, 25):
        dest = out/f'draws_{start:05d}.npz'
        if dest.exists():
            continue
        if q0e._expired(deadline):
            return dict(complete=False, reason='deadline', completed=start, repeats=repeats)
        rows = {k: [] for k in ('C_metrics', 'P_metrics', 'P_minus_C_metrics', 'seed_indices', 'reference_indices')}
        for prefix in ('C', 'P', 'reference'):
            for curve in curves:
                rows[f'{prefix}_{curve}'] = []
        for draw in range(start, min(start+25, repeats)):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), draw]))
            gi = rng.integers(n, size=n)
            ri = q0e.chain_block_indices(reference_bank, rng, rule['block_length'])
            c = q0e._subset(C_stats, gi)
            p = q0e._subset(P_stats, gi)
            r = q0e._subset(reference, ri)
            cm, pm = compare_statistics(c, r, source_config), compare_statistics(p, r, source_config)
            ca, pa = np.array([cm[k] for k in keys]), np.array([pm[k] for k in keys])
            rows['C_metrics'].append(ca)
            rows['P_metrics'].append(pa)
            rows['P_minus_C_metrics'].append(pa-ca)
            rows['seed_indices'].append(gi)
            rows['reference_indices'].append(ri)
            for prefix, stats in (('C', c), ('P', p), ('reference', r)):
                ensemble = q0e.ensemble_statistics(stats)
                for curve in curves:
                    rows[f'{prefix}_{curve}'].append(ensemble[curve])
        # Fixed original validation reference has four equal-length MC chains.
        # Reject inconsistent arrays rather than silently losing sampled IDs.
        if len({len(v) for v in rows['reference_indices']}) != 1:
            raise ValueError('Unequal-length MC resamples cannot be serialized as a fixed draw matrix')
        q0e._save_npz(dest, keys=np.asarray(keys), draw_ids=np.arange(start, min(start+25, repeats)),
                      **{k: np.asarray(v) for k, v in rows.items()})
        q0e._emit(progress, 'paired_bootstrap', completed=min(start+25, repeats), total=repeats)
    pieces = [q0e._load_npz(out/f'draws_{i:05d}.npz') for i in range(0, repeats, 25)]
    for i, piece in zip(range(0, repeats, 25), pieces):
        if not np.array_equal(piece['keys'], keys) or not np.array_equal(piece['draw_ids'], np.arange(i, min(i+25, repeats))):
            raise ValueError('Cached bootstrap identity/order mismatch')
        if not np.allclose(piece['P_minus_C_metrics'], piece['P_metrics']-piece['C_metrics'], equal_nan=True, rtol=0, atol=0):
            raise ValueError('Cached paired differences are inconsistent')
    uncertainty = dict(repeats=repeats, seed=int(seed), preflight=bool(preflight), block_rule=rule,
                       confidence_level=.95, interval_note=UNCERTAINTY_NOTE,
                       draws_directory=str(out), generation_seed_pairing=True, shared_MC_draw=True)
    for label in ('C', 'P', 'P_minus_C'):
        values = np.concatenate([p[label+'_metrics'] for p in pieces])
        if len(values) != repeats:
            raise ValueError('Incorrect cached replicate count')
        if np.isinf(values).any():
            raise ValueError('Infinite bootstrap statistic')
        ci = {key: q0e._interval(values[:, j]) for j, key in enumerate(keys)}
        curve_ci = {}
        for curve in curves:
            arrays = [p['P_'+curve]-p['C_'+curve] if label == 'P_minus_C' else p[label+'_'+curve] for p in pieces]
            curve_ci[curve] = np.quantile(np.concatenate(arrays), [.025, .975], axis=0).tolist()
        uncertainty[label] = dict(scalar_intervals=ci, curve_intervals=curve_ci)
    uncertainty['reference_curve_intervals'] = {
        c: np.quantile(np.concatenate([p['reference_'+c] for p in pieces]), [.025, .975], axis=0).tolist()
        for c in curves}
    result = json_safe(dict(complete=True, reference_split='val', generation_count=n,
                           reference_count=len(reference['M']),
                           C=summarize_statistics(C_stats, reference, source_config),
                           P=summarize_statistics(P_stats, reference, source_config),
                           P_minus_C={key: P[key]-C[key] for key in keys}, uncertainty=uncertainty,
                           elapsed_seconds=time.perf_counter()-started))
    q0e.atomic_json(out/'summary.json', result, exclusive=True)
    return result
