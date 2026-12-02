"""Four-arm Q0-C statistics on one frozen test reference, with paired draws.

No model is imported or called by this module's entry points. Q0-A numerical
definitions are reused; ± post-processing is a CPU diagnostic, never an arm.
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
from q0 import evaluation as qa
from q0.common import canonical_hash, json_safe, read_json, sha256


ARMS = ('R64', 'R256', 'S64', 'S256')
CONTRASTS = {'S64-R64': ('S64', 'R64'), 'R256-R64': ('R256', 'R64'),
             'S256-S64': ('S256', 'S64'), 'S256-R256': ('S256', 'R256')}
POSTHOC_ARMS = ('R64',)
INTERACTION = '(S256-R256)-(S64-R64)'
EVEN_KEYS = ('mean_abs_M', 'mean_M2', 'mean_M4', 'energy_mean', 'Binder',
             'W1_abs_M', 'W1_energy', 'G_raw_main_relative_error', 'G_raw_far_relative_error')
NOTE = ('Fixed-checkpoint generation and shared test-MC uncertainty only; no retraining uncertainty. '
        'All arms use the same resampled seed identities and one shared MC draw. '
        'The post-hoc ± pair has one effective original sample identity, not two.')


def compare_statistics(generated, reference, source_config):
    values = qa.compare_statistics(generated, reference, source_config)
    values['abs_mean_M'] = abs(values['mean_M'])
    for key in ('mean_abs_M', 'mean_M2', 'energy_mean', 'Binder'):
        values['abs_delta_'+key] = abs(values['delta_'+key])
    return values


def _summary(stats, reference, cfg):
    return dict(metrics=compare_statistics(stats, reference, cfg),
                generated_ensemble=qa.ensemble_statistics(stats))


def posthoc_sign_pair(stats, reference, source_config):
    """Exactly weighted empirical mixture of each original field with its flip.

    Keep the original n as effective n. Reuse even quantities identically rather
    than re-averaging a doubled array with a different floating reduction order.
    The signed-M Wasserstein uses the 2n-point representation of this mixture.
    """
    base = compare_statistics(stats, reference, source_config)
    ge, re = qa.ensemble_statistics(stats), qa.ensemble_statistics(reference)
    sym = {**ge, 'mean_M': 0., 'variance_M': ge['mean_M2'],
           'positive_fraction': (1-ge['zero_fraction'])/2,
           'negative_fraction': (1-ge['zero_fraction'])/2,
           'G_connected': np.array(ge['G_raw'], copy=True)}
    values = dict(base)
    values.update({k: v for k, v in sym.items() if np.isscalar(v)})
    values['abs_mean_M'] = 0.
    values['delta_mean_M'] = -re['mean_M']
    values['delta_variance_M'] = sym['variance_M']-re['variance_M']
    values['W1_M'] = qa.empirical_wasserstein_1d(np.r_[stats['M'], -stats['M']], reference['M'])
    for name, limits in (('main', source_config['statistics']['r_main']), ('far', source_config['statistics']['r_far'])):
        select = (stats['r'] >= limits[0]) & (stats['r'] <= limits[1])
        values[f'G_connected_{name}_relative_error'] = qa._relative(sym['G_connected'], re['G_connected'], select)
    if any(values[k] != base[k] for k in EVEN_KEYS if np.isfinite(base[k])):
        raise AssertionError('Global-sign mixing changed an even statistic')
    return dict(metrics=values, generated_ensemble=sym,
                effective_generation_count=len(stats['M']), represented_spin_fields=2*len(stats['M']),
                new_GPU_samples=0, is_generation_arm=False,
                even_invariance={k: (values[k]-base[k]) for k in EVEN_KEYS},
                interpretation='Even observables are exactly invariant; zero signed mean and Gc change are imposed algebraically.')


def validate_alignment(arm_statistics, seeds_by_arm, q0a_seeds, *, expected_count=None, preflight=False):
    if set(arm_statistics) != set(ARMS) or set(seeds_by_arm) != set(ARMS):
        raise ValueError('Exactly R64/R256/S64/S256 are required; post-hoc mixing is not a fifth arm')
    n = len(arm_statistics['R64']['M'])
    if expected_count is not None and n != expected_count:
        raise ValueError('Sample count differs from the common frozen budget decision')
    if n < 2 or (not preflight and n not in (64, 128)):
        raise ValueError('Formal Q0-C requires 64 or 128 samples in every arm')
    ordered = [int(v) for v in q0a_seeds]
    if not preflight and (len(ordered) != 128 or len(set(ordered)) != 128):
        raise ValueError('Original Q0-A 128-seed manifest required')
    prefix = ordered[:n]
    if len(prefix) != n or len(set(prefix)) != n:
        raise ValueError('Original Q0-A ordered seed prefix is invalid')
    for arm in ARMS:
        if len(arm_statistics[arm]['M']) != n or [int(v) for v in seeds_by_arm[arm]] != prefix:
            raise ValueError(f'Seed ordering/count mismatch: {arm}')
    return prefix


def _contrasts(arm_values):
    result = {label: arm_values[a]-arm_values[b] for label, (a, b) in CONTRASTS.items()}
    interaction = (arm_values['S256']-arm_values['R256'])-(arm_values['S64']-arm_values['R64'])
    return result, interaction


def four_arm_statistics(arm_statistics, reference, reference_bank, source_config, *,
                        generation_seeds_by_arm, q0a_generation_seeds, output_dir, seed,
                        repeats=2000, preflight=False, expected_count=None, deadline=None, progress=None):
    if not isinstance(repeats, int) or repeats < 1 or (not preflight and repeats != 2000):
        raise ValueError('Formal four-arm bootstrap requires exactly 2000 draws')
    seeds = validate_alignment(arm_statistics, generation_seeds_by_arm, q0a_generation_seeds,
                               expected_count=expected_count, preflight=preflight)
    if len(reference['M']) != len(reference_bank['chain_ids']):
        raise ValueError('Reference arrays and chain identities are not aligned')
    if not preflight and len(reference['M']) != 2048:
        raise ValueError('Formal comparison requires the complete 2048-field frozen test reference')
    for stats in (*arm_statistics.values(), reference):
        n = len(stats['M'])
        if not np.array_equal(stats['r'], reference['r']):
            raise ValueError('Physical radial bins differ')
        for key in ('M', 'abs_M', 'M2', 'M4', 'energy', 'G_raw'):
            if len(stats[key]) != n or not np.isfinite(stats[key]).all():
                raise ValueError(f'Invalid per-field statistic {key}')
    rule = qa.block_rule(reference_bank, source_config)
    ident = dict(schema='q0c_four_arm_bootstrap_v1', reference_split='test',
                 arm_statistics_sha256={a: qa._statistics_hash(arm_statistics[a]) for a in ARMS},
                 reference_statistics_sha256=qa._statistics_hash(reference),
                 reference_bank_sha256=qa._statistics_hash(reference_bank),
                 source_config_sha256=canonical_hash(source_config), generation_seeds=seeds,
                 seed=int(seed), repeats=repeats, preflight=bool(preflight),
                 source_sha256=sha256(Path(__file__)))
    out = qa._claim(output_dir, ident)
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    point = {a: _summary(arm_statistics[a], reference, source_config) for a in ARMS}
    posthoc = {a: posthoc_sign_pair(arm_statistics[a], reference, source_config) for a in POSTHOC_ARMS}
    keys = sorted(point['R64']['metrics'])
    pa = {a: np.array([point[a]['metrics'][k] for k in keys]) for a in ARMS}
    pc, pi = _contrasts(pa)
    n = len(seeds)
    started = time.perf_counter()
    for start in range(0, repeats, 25):
        path = out/f'draws_{start:05d}.npz'
        if path.exists():
            continue
        if qa._expired(deadline):
            return dict(complete=False, reason='deadline', completed=start, repeats=repeats)
        rows = {k: [] for k in ('seed_indices', 'reference_indices', 'arm_metrics', 'contrast_metrics',
                                'interaction_metrics', 'posthoc_metrics', 'arm_G_raw', 'arm_G_connected',
                                'reference_G_raw', 'reference_G_connected')}
        for draw in range(start, min(start+25, repeats)):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), draw]))
            gi = rng.integers(n, size=n)
            ri = qa.chain_block_indices(reference_bank, rng, rule['block_length'])
            rs = qa._subset(reference, ri)
            subsets = {a: qa._subset(arm_statistics[a], gi) for a in ARMS}
            values = {a: compare_statistics(subsets[a], rs, source_config) for a in ARMS}
            vectors = {a: np.array([values[a][k] for k in keys]) for a in ARMS}
            contrasts, interaction = _contrasts(vectors)
            mixed = {a: posthoc_sign_pair(subsets[a], rs, source_config) for a in POSTHOC_ARMS}
            ensembles = {a: qa.ensemble_statistics(subsets[a]) for a in ARMS}
            ref_ensemble = qa.ensemble_statistics(rs)
            rows['seed_indices'].append(gi)
            rows['reference_indices'].append(ri)
            rows['arm_metrics'].append([vectors[a] for a in ARMS])
            rows['contrast_metrics'].append([contrasts[c] for c in CONTRASTS])
            rows['interaction_metrics'].append(interaction)
            rows['posthoc_metrics'].append([[mixed[a]['metrics'][k] for k in keys] for a in POSTHOC_ARMS])
            for kind in ('G_raw', 'G_connected'):
                rows['arm_'+kind].append([ensembles[a][kind] for a in ARMS])
                rows['reference_'+kind].append(ref_ensemble[kind])
        if len({len(v) for v in rows['reference_indices']}) != 1:
            raise ValueError('Unequal chain lengths cannot be serialized as fixed reference index matrices')
        qa._save_npz(path, keys=np.array(keys), arms=np.array(ARMS), contrasts=np.array(list(CONTRASTS)),
                     posthoc_arms=np.array(POSTHOC_ARMS), draw_ids=np.arange(start, min(start+25, repeats)),
                     **{k: np.asarray(v) for k, v in rows.items()})
        qa._emit(progress, 'four_arm_bootstrap', completed=min(start+25, repeats), total=repeats)
    chunks = [qa._load_npz(out/f'draws_{i:05d}.npz') for i in range(0, repeats, 25)]
    for start, chunk in zip(range(0, repeats, 25), chunks):
        if not np.array_equal(chunk['keys'], keys) or not np.array_equal(chunk['arms'], ARMS) or not np.array_equal(chunk['draw_ids'], np.arange(start, min(start+25, repeats))):
            raise ValueError('Bootstrap cache ordering/identity mismatch')
        vectors = {a: chunk['arm_metrics'][:, j] for j, a in enumerate(ARMS)}
        cc, ii = _contrasts(vectors)
        if any(not np.array_equal(chunk['contrast_metrics'][:, j], cc[c], equal_nan=True) for j, c in enumerate(CONTRASTS)) or not np.array_equal(chunk['interaction_metrics'], ii, equal_nan=True):
            raise ValueError('Bootstrap contrasts disagree with their shared draws')
    arrays = {key: np.concatenate([c[key] for c in chunks]) for key in
              ('arm_metrics', 'contrast_metrics', 'interaction_metrics', 'posthoc_metrics',
               'arm_G_raw', 'arm_G_connected', 'reference_G_raw', 'reference_G_connected')}
    if any(len(v) != repeats or np.isinf(v).any() for v in arrays.values()):
        raise ValueError('Invalid bootstrap count or infinite statistic')
    def intervals(values):
        return {key: qa._interval(values[:, i]) for i, key in enumerate(keys)}
    uncertainty = dict(repeats=repeats, seed=int(seed), confidence_level=.95, block_rule=rule,
                       generation_seed_pairing=True, shared_MC_draw=True, interval_note=NOTE,
                       preflight=bool(preflight), arms={}, contrasts={}, posthoc={},
                       interaction=intervals(arrays['interaction_metrics']))
    for i, arm in enumerate(ARMS):
        uncertainty['arms'][arm] = dict(scalar_intervals=intervals(arrays['arm_metrics'][:, i]),
            curve_intervals={kind: np.quantile(arrays['arm_'+kind][:, i], [.025, .975], axis=0).tolist()
                             for kind in ('G_raw', 'G_connected')})
    for i, name in enumerate(CONTRASTS):
        uncertainty['contrasts'][name] = intervals(arrays['contrast_metrics'][:, i])
    for i, arm in enumerate(POSTHOC_ARMS):
        uncertainty['posthoc'][arm] = intervals(arrays['posthoc_metrics'][:, i])
    uncertainty['reference_curve_intervals'] = {kind: np.quantile(arrays['reference_'+kind], [.025, .975], axis=0).tolist()
                                               for kind in ('G_raw', 'G_connected')}
    result = json_safe(dict(schema='q0c_four_arm_results_v1', complete=True, reference_split='test',
                           generation_count=n, sample_count_per_arm=n, generation_seeds=seeds,
                           arm_order=list(ARMS), reference_count=len(reference['M']),
                           arms=point, reference_ensemble=qa.ensemble_statistics(reference),
                           contrasts={name: dict(zip(keys, values)) for name, values in pc.items()},
                           interaction=dict(label=INTERACTION, descriptive_only=True, estimates=dict(zip(keys, pi))),
                           posthoc=posthoc, uncertainty=uncertainty,
                           elapsed_seconds=time.perf_counter()-started))
    qa.atomic_json(out/'summary.json', result, exclusive=True)
    return result


def _source_seeds(q0a_run):
    seeds = read_json(Path(q0a_run)/'manifests/seed_manifest.json')['generation_seeds']
    if len(seeds) != 128 or len(set(seeds)) != 128:
        raise ValueError('Original frozen Q0-A seed manifest is invalid')
    return [int(s) for s in seeds]


def read_frozen_single_response(q0a_run):
    folder = Path(q0a_run)/'evaluation/final/conditional_test'
    summary = read_json(folder/'summary.json')
    if not summary.get('complete') or summary.get('split') != 'test':
        raise ValueError('Original Q0-A complete final test conditional result is required')
    path = folder/'probes/probe_predictions.npz'
    arrays = qa._load_npz(path)
    evidence = dict(source='Q0-A final / test / fixed weights', split='test', n_crops=summary['n_crops'],
                    single_relative_errors=summary['probes']['single_relative_errors'],
                    geometry=summary['probes']['curve_geometry'],
                    summary_sha256=sha256(folder/'summary.json'), arrays_sha256=sha256(path),
                    source_summary='evaluation/final/conditional_test/summary.json',
                    source_arrays='evaluation/final/conditional_test/probes/probe_predictions.npz')
    return evidence, {k: arrays[k] for k in ('r', 'single_curves', 'reference_curve', 'reference_curve_interval')}


def _fields_from_directory(directory, seeds):
    directory = Path(directory)
    summary = read_json(directory/'summary.json')
    if summary.get('complete') is not True:
        raise ValueError(f'Generation incomplete: {directory}')
    if 'generation_seeds' in summary and summary['generation_seeds'] != seeds:
        raise ValueError('Generation summary seed order mismatch')
    fields = []
    hashes = {}
    for i, seed in enumerate(seeds):
        path = directory/'samples'/f'sample_{i:03d}.npz'
        data = qa._load_npz(path)
        if int(data['seed']) != seed or int(data['generation_id']) != i or data['spins'].shape != (96, 96) or not np.isin(data['spins'], [-1, 1]).all():
            raise ValueError(f'Generated sample identity/content mismatch: {path}')
        fields.append(data['spins'])
        hashes[path.name] = sha256(path)
    extra = list((directory/'samples').glob('sample_*.npz'))
    if len(extra) != len(seeds):
        raise ValueError('Sample directory contains a different count from the common budget lock')
    return np.stack(fields), dict(summary_sha256=sha256(directory/'summary.json'), samples=hashes)


def evaluate_four_arms(arm_dirs, q0a_run, source_config, *, output_dir, generation_seeds,
                       seed=271832, expected_count=128, deadline=None, progress=None, preflight=False):
    if expected_count not in (64, 128) or set(arm_dirs) != set(ARMS):
        raise ValueError('Four fixed arms with one common 64/128 count required')
    original = _source_seeds(q0a_run)
    seeds = [int(s) for s in generation_seeds]
    if seeds != original[:expected_count]:
        raise ValueError('Generation IDs must be the original Q0-A ordered prefix')
    fields, provenance = {}, {}
    for arm in ARMS:
        value = arm_dirs[arm]
        if isinstance(value, (str, Path)):
            fields[arm], provenance[arm] = _fields_from_directory(value, seeds)
        else:
            fields[arm] = np.asarray(value)
            provenance[arm] = dict(spins_sha256=qa._statistics_hash({'spins': fields[arm]}))
        if fields[arm].shape != (expected_count, 96, 96) or not np.isin(fields[arm], [-1, 1]).all():
            raise ValueError(f'Invalid W96 arm fields: {arm}')
    rp, bank = qa._bank(q0a_run, 'reference', 'test')
    if len(bank['spins']) != 2048:
        raise ValueError('Frozen test reference must retain all 2048 fields')
    probe, probe_arrays = read_frozen_single_response(q0a_run)
    identity = dict(schema='q0c_four_arm_evaluation_v1', reference_split='test',
                    reference_bank_sha256=sha256(rp), source_config_sha256=canonical_hash(source_config),
                    generation_seeds=seeds, arm_sources=provenance, seed=int(seed), preflight=bool(preflight),
                    frozen_probe_summary_sha256=probe['summary_sha256'],
                    frozen_probe_arrays_sha256=probe['arrays_sha256'], source_sha256=sha256(Path(__file__)))
    out = qa._claim(output_dir, identity)
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    stats = {}
    for arm in ARMS:
        stats[arm] = qa._cached_statistics(out/'inputs'/arm, fields[arm], deadline=deadline, progress=progress)
        if stats[arm] is None:
            return dict(complete=False, reason='deadline', phase='field_statistics', arm=arm)
    ref = qa._cached_statistics(out/'inputs'/'test_reference', bank['spins'], deadline=deadline, progress=progress)
    if ref is None:
        return dict(complete=False, reason='deadline', phase='reference_statistics')
    invariance = {}
    for arm in POSTHOC_ARMS:
        flipped = qa._cached_statistics(out/'inputs'/f'{arm}_CPU_flipped', -fields[arm], deadline=deadline, progress=progress)
        if flipped is None:
            return dict(complete=False, reason='deadline', phase='CPU_sign_flip_diagnostic')
        checks = {k: bool(np.array_equal(stats[arm][k], flipped[k])) for k in ('abs_M', 'M2', 'M4', 'energy', 'G_raw')}
        checks['M_sign_reversed'] = bool(np.array_equal(stats[arm]['M'], -flipped['M']))
        if not all(checks.values()):
            raise ValueError(f'CPU global flip changed an even field statistic: {arm}')
        invariance[arm] = dict(passed=True, field_level_checks=checks, effective_generation_count=expected_count,
                               represented_spin_fields=2*expected_count, new_GPU_samples=0)
    result = four_arm_statistics(stats, ref, bank, source_config, generation_seeds_by_arm={a: seeds for a in ARMS},
                                q0a_generation_seeds=original, output_dir=out/'bootstrap', seed=seed,
                                preflight=preflight, expected_count=expected_count, deadline=deadline, progress=progress)
    if not result.get('complete'):
        return result
    result.update(reference_bank_sha256=sha256(rp), frozen_single_response=probe,
                  CPU_even_invariance=invariance, input_provenance=provenance,
                  source_base_commit=source_config.get('base_commit'), directory=str(out))
    artifacts = {
        'distributions.npz': {f'{name}_{k}': s[k] for name, s in (*stats.items(), ('reference', ref))
                              for k in ('M', 'abs_M', 'M2', 'energy')},
        'preview_fields.npz': {**{a: fields[a][:2] for a in ARMS}, 'reference': bank['spins'][:2]},
        'frozen_single_response.npz': probe_arrays,
        'reference_statistics.npz': ref,
    }
    for name, arrays in artifacts.items():
        path = out/name
        if path.exists():
            saved = qa._load_npz(path)
            if qa._statistics_hash(saved) != qa._statistics_hash(arrays):
                raise ValueError(f'Derived artifact changed: {name}')
        else:
            qa._save_npz(path, **arrays)
    qa.atomic_json(out/'summary.json', result, exclusive=True)
    return result


def benchmark_statistics(q0a_run, source_config, baseline_spins, generation_seeds, *,
                         output_dir, seed, deadline=None, expected_count=128):
    """Full-cost four-equal-arm fixture, including 2000 draws and CPU ± checks."""
    out = Path(output_dir)
    if (out/'timing.json').exists():
        return read_json(out/'timing.json')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Partial/cached benchmark needs a fresh directory to avoid understating full cost')
    spins = np.asarray(baseline_spins)
    if len(spins) < expected_count:
        raise ValueError('Insufficient verified baseline fields for the timing fixture')
    started = time.perf_counter()
    result = evaluate_four_arms({a: spins[:expected_count] for a in ARMS}, q0a_run, source_config,
                                output_dir=out, generation_seeds=generation_seeds, seed=seed,
                                expected_count=expected_count, preflight=True, deadline=deadline)
    if not result.get('complete'):
        return dict(passed=False, complete=False, reason='deadline')
    for contrast in result['contrasts'].values():
        if any(v != 0 for v in contrast.values() if v is not None):
            raise AssertionError('Equal-arm fixture has a nonzero contrast')
    timing = dict(passed=True, complete=True, elapsed_seconds=time.perf_counter()-started,
                   sample_count_per_arm=expected_count, reference_count=2048, repeats=2000,
                   equal_arm_zero_contrasts=True, extrapolated=False,
                   CPU_even_invariance=result['CPU_even_invariance'])
    qa.atomic_json(out/'timing.json', timing, exclusive=True)
    return timing
