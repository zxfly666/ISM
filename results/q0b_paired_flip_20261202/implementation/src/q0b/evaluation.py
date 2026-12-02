"""Q0-B explicit validation evaluation and read-only absorbing-sampler tracing.

All inference restores training flags and global RNGs through the Q0-A context.
Absolute UNIX deadlines never extend a run. Source Q0-A files are read-only.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import time
from pathlib import Path

import numpy as np
import torch
from critical_ising.masked_generation import absorbing_diffusion_sample
from q0 import evaluation as q0e
from q0.common import canonical_hash, json_safe, read_json, sha256
from .statistics import paired_statistics, summarize_statistics


LIGHT_TIMES = (.025, .1, .5, .95, .99, .999)
LATE_UPDATES = (3250, 3500, 3750, 4000, 4250, 4500, 4750, 5000)


def _manifest(value):
    return read_json(Path(value)) if isinstance(value, (str, Path)) else value


def _identity(model, cfg, output_identity, **extra):
    return dict(schema='q0b_evaluation_v1', model_sha256=q0e._model_hash(model),
                source_config_sha256=canonical_hash(cfg), output_identity=output_identity or {},
                evaluation_source_sha256=sha256(Path(__file__)), **extra)


def _incomplete(out, **extra):
    return dict(complete=False, reason='deadline', directory=str(out), **extra)


def allmask(model, source_config):
    """Return all Q0-A fields, including raw logit and probability spatial maps."""
    return q0e.allmask(model, source_config)


def late_allmask_statistics(records):
    """Only the pre-registered eight nodes may define A_late; never shorten."""
    by_update = {}
    for row in records:
        update = int(row.get('local_update', row.get('update', -1)))
        if update in by_update:
            raise ValueError('Duplicate all-MASK update')
        by_update[update] = row
    missing = sorted(set(LATE_UPDATES)-set(by_update))
    if missing:
        return dict(complete=False, missing_updates=missing, required_updates=list(LATE_UPDATES))
    values = np.array([by_update[u]['mean_p_plus']-.5 for u in LATE_UPDATES], dtype=float)
    space = np.array([by_update[u]['mean_abs_p_minus_half'] for u in LATE_UPDATES], dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(space).all():
        raise ValueError('Nonfinite late-window all-MASK evidence')
    return dict(complete=True, updates=list(LATE_UPDATES), A_late=float(np.abs(values).mean()),
                RMS=float(np.sqrt(np.mean(values**2))), max_abs_bias=float(np.abs(values).max()),
                signed_bias=float(values.mean()), spatial_mean_abs_bias=float(space.mean()),
                final_abs_bias=float(abs(values[-1])), final_spatial_mean_abs_bias=float(space[-1]))


def freeze_diagnostics(q0a_run, source_config, output_dir):
    """Freeze crop/time/geometric identities before training; return a dict."""
    bp, bank = q0e._bank(q0a_run, 'conditional', 'val')
    rp, _ = q0e._bank(q0a_run, 'reference', 'val')
    op, _ = q0e._bank(q0a_run, 'objective', 'val')
    if len(bank['clean_tokens']) != 16 or not np.array_equal(bank['times'], source_config['diagnostics']['t_grid']):
        raise ValueError('Q0-B requires the original sixteen-crop validation conditional bank')
    light_indices = []
    for t in LIGHT_TIMES:
        ix = np.flatnonzero(np.asarray(bank['times']) == t)
        if len(ix) != 1:
            raise ValueError(f'Frozen Q0-A validation bank lacks unique time {t}')
        light_indices.append(int(ix[0]))
    result = dict(schema='q0b_frozen_validation_v1', reference_split='val',
                  source_config_sha256=canonical_hash(source_config),
                  conditional_bank_sha256=sha256(bp), reference_bank_sha256=sha256(rp),
                  objective_bank_sha256=sha256(op),
                  full_crop_indices=list(range(16)), full_time_indices=list(range(len(bank['times']))),
                  light_crop_indices=list(range(4)), light_time_indices=light_indices,
                  light_times=list(LIGHT_TIMES),
                  single_visible_position=source_config['diagnostics']['single_visible_position'],
                  double_visible_geometries=source_config['diagnostics']['double_visible_geometries'],
                  light_double_geometry_indices=[0], late_allmask_updates=list(LATE_UPDATES))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'manifest.json'
    if path.exists():
        if read_json(path) != result:
            raise ValueError('Frozen diagnostic manifest changed')
    else:
        q0e.atomic_json(path, result, exclusive=True)
    return result


def validation(model, q0a_run, source_config, *, output_dir, output_identity=None, deadline=None, progress=None):
    op, _ = q0e._bank(q0a_run, 'objective', 'val')
    out = q0e._claim(output_dir, _identity(model, source_config, output_identity,
                                         kind='objective_validation', bank_sha256=sha256(op)))
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    result = q0e.validation(model, q0a_run, source_config, split='validation', output_dir=out/'raw',
                            deadline=deadline, progress=progress)
    if result.get('complete'):
        result = {**result, 'split': 'val', 'directory': str(out)}
        q0e.atomic_json(out/'summary.json', result, exclusive=True)
    return result


def gibbs_signed_metrics(clean, mask, logits, beta):
    """Add signed error to original unflipped Gibbs groups; no extra forwards."""
    x = 2*np.asarray(clean, dtype=np.int8)-1
    mask = np.asarray(mask, dtype=bool)
    pick = mask[1:-1, 1:-1] & ~mask[:-2, 1:-1] & ~mask[2:, 1:-1] & ~mask[1:-1, :-2] & ~mask[1:-1, 2:]
    h = x[:-2, 1:-1]+x[2:, 1:-1]+x[1:-1, :-2]+x[1:-1, 2:]
    p = torch.as_tensor(logits).float().softmax(-1)[1:-1, 1:-1, 1].cpu().numpy()
    exact = 1/(1+np.exp(-2*float(beta)*h.astype(float)))
    result = {}
    for value in (-4, -2, 0, 2, 4):
        errors = (p-exact)[pick & (h == value)]
        result[str(value)] = dict(n=len(errors), absolute_error_sum=float(np.abs(errors).sum()),
                                  signed_error_sum=float(errors.sum()),
                                  MAE=float(np.abs(errors).mean()) if len(errors) else None,
                                  signed_error=float(errors.mean()) if len(errors) else None)
    return result


def rival_decomposition(p1, p2, geometry=None):
    if not (0 <= p1 <= 1 and 0 <= p2 <= 1):
        raise ValueError('Rival probabilities must lie in [0,1]')
    return dict(p1=float(p1), p2=float(p2), sign_order=[[-1, 1], [1, -1]],
                b_direction=float((p1+p2-1)/2), b_contrast=float((p1-p2)/2),
                expected_probability=.5, geometry=geometry,
                interpretation='Direction cancellation does not establish correct spatial inference.')


def _sum_gibbs(rows):
    result = {}
    for h in (-4, -2, 0, 2, 4):
        group = [r[str(h)] for r in rows]
        n = sum(r['n'] for r in group)
        result[str(h)] = dict(n=n, MAE=sum(r['absolute_error_sum'] for r in group)/n if n else None,
                              signed_error=sum(r['signed_error_sum'] for r in group)/n if n else None)
    return result


def conditional_diagnostic(model, q0a_run, source_config, *, output_dir, frozen_manifest,
                           mode='full', output_identity=None, deadline=None, progress=None):
    frozen = _manifest(frozen_manifest)
    bp, bank = q0e._bank(q0a_run, 'conditional', 'val')
    rp, _ = q0e._bank(q0a_run, 'reference', 'val')
    if (frozen['source_config_sha256'] != canonical_hash(source_config)
            or frozen['conditional_bank_sha256'] != sha256(bp) or frozen['reference_bank_sha256'] != sha256(rp)):
        raise ValueError('Frozen validation diagnostic identity mismatch')
    if mode not in ('light', 'full'):
        raise ValueError('Diagnostic mode must be full or light')
    out = q0e._claim(output_dir, _identity(model, source_config, output_identity,
                    kind='conditional_validation', mode=mode, frozen_manifest_sha256=canonical_hash(frozen)))
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    rows, gibbs = [], []
    if mode == 'full':
        result = q0e.conditional(model, q0a_run, source_config, split='validation', final=True,
                                 output_dir=out/'raw', deadline=deadline, progress=progress)
        if not result.get('complete'):
            return _incomplete(out)
        for i in frozen['full_crop_indices']:
            for j in frozen['full_time_indices']:
                if bank['times'][j] <= source_config['diagnostics']['gibbs_max_t']:
                    saved = q0e._load_npz(out/'raw'/f'crop_{i:03d}_t{j:02d}.npz')
                    gibbs.append(gibbs_signed_metrics(bank['clean_tokens'][i], bank['masks'][i, j],
                                                      saved['logits'], source_config['data']['beta']))
        double = result['probes']['double']
        p1, p2 = [(double['predicted_spin_mean'][0][j]+1)/2 for j in (1, 2)]
    else:
        raw = out/'raw'
        raw.mkdir(exist_ok=True)
        crop_ids, time_ids = frozen['light_crop_indices'], frozen['light_time_indices']
        pools = {j: [] for j in time_ids}
        with q0e.evaluation_context(model):
            for i in crop_ids:
                for j in time_ids:
                    t, mask, clean = float(bank['times'][j]), bank['masks'][i, j].astype(bool), bank['clean_tokens'][i]
                    path = raw/f'crop_{i:03d}_t{j:02d}.npz'
                    if not path.exists():
                        if q0e._expired(deadline):
                            return _incomplete(out)
                        tokens = np.where(mask, 2, clean)[None]
                        z = q0e._forward(model, tokens, [t])[0].cpu().numpy()
                        zf = q0e._forward(model, q0e.flip_tokens(tokens), [t])[0].cpu().numpy()
                        q0e._save_npz(path, logits=z, flipped_logits=zf, crop_index=np.array(i), time_index=np.array(j))
                    saved = q0e._load_npz(path)
                    z, zf = torch.from_numpy(saved['logits']), torch.from_numpy(saved['flipped_logits'])
                    rows.append(dict(crop=i, time_index=j, sampled_t=t,
                                     **q0e.flip_jensen_metrics(z, zf, clean, mask)))
                    pools[j].append(((z.double().softmax(-1)[..., 1]+zf.double().softmax(-1)[..., 1]-1)/2).numpy()[mask])
                    if t <= source_config['diagnostics']['gibbs_max_t']:
                        gibbs.append(gibbs_signed_metrics(clean, mask, saved['logits'], source_config['data']['beta']))
            target = source_config['diagnostics']['single_visible_position']
            geometry = frozen['double_visible_geometries'][0]
            predictions = []
            for a, b in itertools.product((-1, 1), repeat=2):
                path = raw/f'double_g0_a{a:+d}_b{b:+d}.npz'
                if not path.exists():
                    if q0e._expired(deadline):
                        return _incomplete(out)
                    x = np.full((1, 96, 96), 2, dtype=np.int64)
                    for pos, spin in zip(geometry, (a, b)):
                        x[(0,)+tuple(pos)] = (spin+1)//2
                    q0e._save_npz(path, logits=q0e._forward(model, x, [math.cos(math.pi/128)])[0].cpu().numpy())
                logits = torch.from_numpy(q0e._load_npz(path)['logits'])
                predictions.append(float(logits.softmax(-1)[tuple(target)+(1,)]))
        per_time = []
        for j in time_ids:
            selected = [r for r in rows if r['time_index'] == j]
            values = {}
            for key in ('ce_original', 'ce_flipped', 'ce_pair', 'ce_sym', 'jensen_gap', 'flip_mean', 'flip_abs_mean', 'flip_abs_q95'):
                valid = [r[key] for r in selected if r.get(key) is not None]
                values[key] = float(np.mean(valid)) if valid else None
            pool = np.concatenate(pools[j])
            values['flip_abs_q95_mean_per_crop'] = values['flip_abs_q95']
            values['flip_abs_q95'] = float(np.quantile(np.abs(pool), .95)) if len(pool) else None
            values['flip_signed_q95'] = float(np.quantile(pool, .95)) if len(pool) else None
            per_time.append(dict(sampled_t=float(bank['times'][j]), n_crops=len(selected),
                                 n_hidden=sum(r['n_hidden'] for r in selected), **values))
        p1, p2 = predictions[1:3]
        result = dict(complete=True, n_crops=4, per_time=per_time, per_crop=rows,
                      allmask=allmask(model, source_config),
                      probes=dict(single_relative_errors=[], double=dict(target=target, geometries=[geometry],
                                  sign_order=list(itertools.product((-1, 1), repeat=2)),
                                  predicted_probability_plus=[predictions],
                                  predicted_spin_mean=[[2*p-1 for p in predictions]])))
    result = json_safe({**result, 'directory': str(out), 'split': 'val', 'reference_split': 'val', 'mode': mode,
                       'gibbs_by_neighbor_sum': _sum_gibbs(gibbs),
                       'rival_decomposition': rival_decomposition(p1, p2, frozen['double_visible_geometries'][0]),
                       'decomposition_extra_model_forwards': 0,
                       'probe_predictions_path': 'raw/probes/probe_predictions.npz' if mode == 'full' else None})
    q0e.atomic_json(out/'summary.json', result, exclusive=True)
    return result


def _mask_hash(mask):
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def validate_trajectory(spins, trace, steps=64):
    """Rebuild every pre-reveal state and reveal mask from final spins + first reveal."""
    x, reveal = np.asarray(spins), np.asarray(trace['reveal_step'])
    if x.ndim != 2 or x.shape != reveal.shape or not np.isin(x, [-1, 1]).all():
        raise ValueError('Invalid final spins or reveal_step shape')
    if not np.issubdtype(reveal.dtype, np.integer) or np.any((reveal < 0) | (reveal >= steps)):
        raise ValueError('Each position must have exactly one valid first reveal step')
    for key in ('current_t', 'visible_count', 'mask_count', 'visible_spin_sum', 'visible_magnetization',
                'mask_mean_p_plus', 'mask_sha256', 'reveal_sha256', 'model_called'):
        if len(trace[key]) != steps:
            raise ValueError(f'Trajectory is not {steps} steps: {key}')
    for j in range(steps):
        masked, newly = reveal >= j, reveal == j
        visible = ~masked
        n = int(visible.sum())
        total = int(x[visible].sum())
        if (str(trace['mask_sha256'][j]) != _mask_hash(masked)
                or str(trace['reveal_sha256'][j]) != _mask_hash(newly)
                or int(trace['mask_count'][j]) != int(masked.sum())
                or int(trace['visible_count'][j]) != n or int(trace['visible_spin_sum'][j]) != total):
            raise ValueError(f'Trajectory reconstruction mismatch at step {j}')
        expected_t = float(np.float32(math.cos(math.pi*j/(2*steps))))
        if float(trace['current_t'][j]) != expected_t:
            raise ValueError('Trajectory time differs from original cosine schedule')
        mag, p = float(trace['visible_magnetization'][j]), float(trace['mask_mean_p_plus'][j])
        if (n and not math.isclose(mag, total/n, rel_tol=0, abs_tol=1e-12)) or (not n and not math.isnan(mag)):
            raise ValueError('Visible magnetization does not reconstruct')
        if masked.any():
            if not bool(trace['model_called'][j]) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('Invalid sampled probability trajectory')
        elif bool(trace['model_called'][j]) or not math.isnan(p):
            raise ValueError('Completed absorbing path must not have extra model forwards')
    return dict(passed=True, steps=steps, model_forwards=int(np.sum(trace['model_called'])),
                reconstructable=True, probability_trajectory_valid=True)


def sample_with_trajectory(model, *, seed, width=96, steps=64, record=True, deadline=None, progress=None):
    """Observe original sampler calls; infer reveals from successive input states.

    No torch RNG function is intercepted or called by the observer. Previously
    revealed values are checked for immutability. Idle tails are reconstructed
    without extra forwards when the upstream sampler terminates early.
    """
    rows, snapshots = [], []
    reveal_step = np.full((width, width), -1, dtype=np.int16)
    def finish_previous(tokens):
        before = snapshots[-1]
        visible = before != 2
        if not np.array_equal(tokens[visible], before[visible]):
            raise ValueError('Absorbing sampler modified a revealed spin')
        reveal = (before == 2) & (tokens != 2)
        if np.any(reveal_step[reveal] != -1):
            raise ValueError('Repeated reveal')
        reveal_step[reveal] = len(rows)-1
        rows[-1]['reveal_sha256'] = _mask_hash(reveal)
    with q0e.evaluation_context(model):
        wrapper = q0e._FixedRopeModel(model, deadline)
        def observe(module, args, kwargs, logits):
            tokens = args[0][0].detach().cpu().numpy().copy()
            if rows:
                finish_previous(tokens)
            masked = tokens == 2
            visible = ~masked
            count = int(visible.sum())
            total = int((2*tokens[visible]-1).sum())
            p = logits.float().softmax(-1)[0, ..., 1]
            rows.append(dict(current_t=float(kwargs['mask_ratio'][0]), visible_count=count,
                             mask_count=int(masked.sum()), visible_spin_sum=total,
                             visible_magnetization=total/count if count else np.nan,
                             mask_mean_p_plus=float(p[torch.as_tensor(masked, device=p.device)].mean()),
                             mask_sha256=_mask_hash(masked), model_called=True))
            snapshots.append(tokens)
            q0e._emit(progress, 'sampling_step', seed=int(seed), step=len(rows)-1)
        handle = wrapper.register_forward_hook(observe, with_kwargs=True) if record else None
        try:
            result = absorbing_diffusion_sample(wrapper, (1, width, width), steps=steps,
                    temperature=1., schedule='cosine', seed=int(seed), device=q0e._device(model))
        finally:
            if handle is not None:
                handle.remove()
        tokens = result[0].detach().cpu().numpy()
        spins = (tokens.astype(np.int8)*2-1)
    if not record:
        return spins, {}
    finish_previous(tokens)
    while len(rows) < steps:
        j = len(rows)
        empty = np.zeros((width, width), dtype=bool)
        rows.append(dict(current_t=float(np.float32(math.cos(math.pi*j/(2*steps)))),
                         visible_count=width*width, mask_count=0, visible_spin_sum=int(spins.sum()),
                         visible_magnetization=float(spins.mean()), mask_mean_p_plus=np.nan,
                         mask_sha256=_mask_hash(empty), reveal_sha256=_mask_hash(empty), model_called=False))
    trace = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    trace['reveal_step'] = reveal_step
    validate_trajectory(spins, trace, steps)
    return spins, trace


def audit_sampler_equivalence(model, source_config, *, seed, deadline=None):
    width, steps = source_config['sampling']['width'], source_config['sampling']['steps']
    counts = []
    calls = [0]
    handle = model.register_forward_hook(lambda *args: calls.__setitem__(0, calls[0]+1))
    try:
        a, trace = sample_with_trajectory(model, seed=seed, width=width, steps=steps, record=True, deadline=deadline)
        counts.append(calls[0]); calls[0] = 0
        b, _ = sample_with_trajectory(model, seed=seed, width=width, steps=steps, record=False, deadline=deadline)
        counts.append(calls[0]); calls[0] = 0
        c, _ = q0e.sample_with_trajectory(model, seed=seed, width=width, steps=steps, record=False, deadline=deadline)
        counts.append(calls[0])
    finally:
        handle.remove()
    result = dict(passed=bool(np.array_equal(a, b) and np.array_equal(a, c) and len(set(counts)) == 1),
                  forward_counts=counts, recorded_equals_unrecorded=bool(np.array_equal(a, b)),
                  recorded_equals_Q0A_sampler=bool(np.array_equal(a, c)),
                  trajectory=validate_trajectory(a, trace, steps), extra_random_draws=0)
    if not result['passed']:
        raise ValueError(f'Sampler observer changed generation: {result}')
    return result


def _seed_list(manifest):
    value = _manifest(manifest)
    seeds = value['generation_seeds'] if isinstance(value, dict) else value
    seeds = [int(s) for s in seeds]
    if len(seeds) != 128 or len(set(seeds)) != 128:
        raise ValueError('Exactly 128 unique frozen generation seeds are required')
    return seeds


def _reference_statistics(q0a_run, cfg, output_dir, deadline, progress):
    path, bank = q0e._bank(q0a_run, 'reference', 'val')
    out = q0e._claim(output_dir, dict(bank_sha256=sha256(path), definition='Q0-A open window unchanged',
                                    source_config_sha256=canonical_hash(cfg), source_sha256=sha256(Path(__file__))))
    stats = q0e._cached_statistics(out/'statistics', bank['spins'], deadline=deadline, progress=progress)
    return path, bank, stats


def generate_evaluate(model, q0a_run, source_config, *, output_dir, generation_seed_manifest,
                      output_identity=None, count=128, reference_split='val', deadline=None, progress=None):
    if count != 128 or reference_split != 'val':
        raise ValueError('Q0-B formal generation is explicitly 128 samples with validation reference')
    expected = dict(width=96, steps=64, schedule='cosine', temperature=1., rope_scale=1., batch_size=1)
    if any(source_config['sampling'].get(k) != v for k, v in expected.items()):
        raise ValueError('Q0-A sampler protocol changed')
    seeds = _seed_list(generation_seed_manifest)
    refpath, _ = q0e._bank(q0a_run, 'reference', 'val')
    ident = _identity(model, source_config, output_identity, kind='generation', count=count,
                      reference_split='val', reference_sha256=sha256(refpath), generation_seeds=seeds)
    out = q0e._claim(output_dir, ident)
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    samples = out/'samples'
    samples.mkdir(exist_ok=True)
    fields = []
    for i, seed in enumerate(seeds):
        path = samples/f'sample_{i:03d}.npz'
        if not path.exists():
            if q0e._expired(deadline):
                return _incomplete(out, generated=i, expected=count)
            try:
                spins, trace = sample_with_trajectory(model, seed=seed, deadline=deadline, progress=progress)
            except TimeoutError:
                return _incomplete(out, generated=i, expected=count)
            q0e._save_npz(path, spins=spins, seed=np.array(seed, dtype=np.int64), generation_id=np.array(i),
                          model_sha256=np.array(ident['model_sha256']),
                          config_sha256=np.array(ident['source_config_sha256']),
                          output_identity_sha256=np.array(canonical_hash(output_identity or {})), **trace)
        z = q0e._load_npz(path)
        if int(z['seed']) != seed or int(z['generation_id']) != i or str(z['model_sha256']) != ident['model_sha256'] or str(z['config_sha256']) != ident['source_config_sha256'] or str(z['output_identity_sha256']) != canonical_hash(output_identity or {}):
            raise ValueError('Persisted generated sample identity mismatch')
        validate_trajectory(z['spins'], z)
        fields.append(z['spins'])
        q0e._emit(progress, 'generation_sample_complete', completed=i+1, total=count)
    stats = q0e._cached_statistics(out/'statistics', np.stack(fields), deadline=deadline, progress=progress)
    _, bank, reference = _reference_statistics(q0a_run, source_config, out/'reference_cache', deadline, progress)
    if stats is None or reference is None:
        return _incomplete(out, generated=count)
    if not (out/'per_configuration_statistics.npz').exists():
        q0e._save_npz(out/'per_configuration_statistics.npz', **stats)
    result = dict(complete=True, generation_count=count, generation_seeds=seeds, reference_split='val',
                  reference_count=len(reference['M']), reference_bank_sha256=sha256(refpath),
                  directory=str(out), **summarize_statistics(stats, reference, source_config))
    q0e.atomic_json(out/'summary.json', result, exclusive=True)
    return result


def _audit_sample_directory(directory, seeds, *, q0b=True):
    directory = Path(directory)
    ident = read_json(directory/'identity.json')
    summary = read_json(directory/'summary.json')
    if summary.get('generation_seeds') != seeds or summary.get('generation_count') != 128 or not summary.get('complete'):
        raise ValueError('Generation summary seeds/count/completion mismatch')
    rows = []
    for i, seed in enumerate(seeds):
        z = q0e._load_npz(directory/'samples'/f'sample_{i:03d}.npz')
        if int(z['seed']) != seed or int(z['generation_id']) != i or z['spins'].shape != (96, 96) or not np.isin(z['spins'], [-1, 1]).all():
            raise ValueError('Raw sample identity or field mismatch')
        if q0b:
            if str(z['model_sha256']) != ident['model_sha256'] or str(z['config_sha256']) != ident['source_config_sha256'] or str(z['output_identity_sha256']) != canonical_hash(ident['output_identity']):
                raise ValueError('Raw sample model/config identity mismatch')
            validate_trajectory(z['spins'], z)
        rows.append(z)
    stats = q0e._load_npz(directory/'per_configuration_statistics.npz')
    if not np.array_equal(np.array([z['spins'].mean() for z in rows]), stats['M']):
        raise ValueError('Persisted statistics are not aligned to raw sample magnetizations')
    return rows, stats


def audit_common_random_numbers(C_samples, P_samples):
    if len(C_samples) != len(P_samples):
        raise ValueError('Different CRN sample counts')
    for i, (c, p) in enumerate(zip(C_samples, P_samples)):
        if int(c['seed']) != int(p['seed']) or int(c['generation_id']) != int(p['generation_id']):
            raise ValueError(f'CRN seed ordering mismatch at {i}')
        validate_trajectory(c['spins'], c)
        validate_trajectory(p['spins'], p)
        for key in ('mask_sha256', 'reveal_sha256', 'reveal_step', 'current_t'):
            if not np.array_equal(c[key], p[key]):
                raise ValueError(f'CRN {key} differs at sample {i}')
    return dict(passed=True, samples=len(C_samples), steps=64,
                all_mask_hashes_equal=True, all_reveal_hashes_equal=True, all_reveal_steps_equal=True)


def evaluate_paired(C_dir, P_dir, q0a_run, source_config, *, output_dir, generation_seed_manifest,
                    seed=271831, output_identity=None, deadline=None, progress=None):
    seeds = _seed_list(generation_seed_manifest)
    for directory in (C_dir, P_dir):
        identity = read_json(Path(directory)/'identity.json')
        if identity.get('source_config_sha256') != canonical_hash(source_config) or identity.get('reference_split') != 'val':
            raise ValueError('Paired arms must use this source configuration and validation reference')
    c, cs = _audit_sample_directory(C_dir, seeds)
    p, ps = _audit_sample_directory(P_dir, seeds)
    crn = audit_common_random_numbers(c, p)
    # Q0-A seeds can differ from Q0-B; it is a descriptive baseline, not a third paired arm.
    baseline_dir = Path(q0a_run)/'evaluation/final'
    q0a_seeds = _seed_list(Path(q0a_run)/'manifests/seed_manifest.json')
    _, bs = _audit_sample_directory(baseline_dir, q0a_seeds, q0b=False)
    identity = dict(schema='q0b_paired_evaluation_v1', C_identity=read_json(Path(C_dir)/'identity.json'),
                    P_identity=read_json(Path(P_dir)/'identity.json'), source_config_sha256=canonical_hash(source_config),
                    baseline_statistics_sha256=q0e._statistics_hash(bs), output_identity=output_identity or {},
                    bootstrap_seed=int(seed), source_sha256=sha256(Path(__file__)))
    out = q0e._claim(output_dir, identity)
    if (out/'summary.json').exists():
        return read_json(out/'summary.json')
    refpath, bank, reference = _reference_statistics(q0a_run, source_config, out/'reference_cache', deadline, progress)
    if reference is None:
        return _incomplete(out)
    result = paired_statistics(cs, ps, reference, bank, source_config,
                              generation_seeds_C=seeds, generation_seeds_P=seeds,
                              output_dir=out/'paired_bootstrap', seed=seed, deadline=deadline, progress=progress)
    if not result.get('complete'):
        return _incomplete(out)
    result.update(crn_audit=crn, baseline=summarize_statistics(bs, reference, source_config),
                  baseline_note='Q0-A original 128 fields re-evaluated against identical validation reference; descriptive, not paired arm.',
                  reference_bank_sha256=sha256(refpath), directory=str(out))
    arrays = {f'{name}_{key}': stats[key] for name, stats in (('C', cs), ('P', ps), ('baseline', bs), ('reference', reference))
              for key in ('M', 'abs_M', 'energy')}
    if not (out/'distributions.npz').exists():
        q0e._save_npz(out/'distributions.npz', **arrays)
    if not (out/'reference_statistics.npz').exists():
        q0e._save_npz(out/'reference_statistics.npz', **reference)
    q0e.atomic_json(out/'summary.json', result, exclusive=True)
    return result


def benchmark_statistics(q0a_run, source_config, baseline_spins, generation_seeds, *,
                         output_dir, seed, deadline=None):
    """Time the actual 128-field/2048-MC/2000-draw algorithm with C=P."""
    seeds = _seed_list(generation_seeds)
    if np.asarray(baseline_spins).shape != (128, 96, 96):
        raise ValueError('Full-cost statistics preflight requires the original 128 W96 baseline fields')
    out = q0e._claim(output_dir, dict(kind='statistics_preflight', spins_sha256=q0e._statistics_hash({'spins': baseline_spins}),
                                    generation_seeds=seeds, seed=int(seed), source_config_sha256=canonical_hash(source_config)))
    if (out/'timing.json').exists():
        return read_json(out/'timing.json')
    if any(p.name != 'identity.json' for p in out.iterdir()):
        raise ValueError('Interrupted statistics timing requires a fresh preflight directory; cached draws must not understate cost')
    started = time.perf_counter()
    gs = q0e._cached_statistics(out/'generated_statistics', np.asarray(baseline_spins), deadline=deadline)
    _, bank, reference = _reference_statistics(q0a_run, source_config, out/'reference_cache', deadline, None)
    if gs is None or reference is None:
        return dict(passed=False, complete=False, reason='deadline')
    result = paired_statistics(gs, gs, reference, bank, source_config,
                              generation_seeds_C=seeds, generation_seeds_P=seeds,
                              output_dir=out/'paired_bootstrap', seed=seed, preflight=True,
                              deadline=deadline)
    if not result.get('complete'):
        return dict(passed=False, complete=False, reason='deadline')
    finite = [v for v in result['P_minus_C'].values() if v is not None]
    if not all(v == 0 for v in finite):
        raise ValueError('C=P statistics preflight has nonzero paired differences')
    check = dict(passed=True, complete=True, repeats=2000, generation_count=128,
                 reference_count=len(reference['M']), elapsed_seconds=time.perf_counter()-started,
                 zero_paired_difference=True, extrapolated=False, directory=str(out))
    if not (out/'timing.json').exists():
        q0e.atomic_json(out/'timing.json', check, exclusive=True)
    return check
