"""Frozen Q0 diagnostics and resumable evaluation; never alter the upstream sampler.

Deadlines are absolute UNIX seconds. Progress callbacks receive one JSON-safe
dictionary. Every inference entry point restores global RNGs and every module's
training flag. Generated seeds describe samples of one fixed trained model.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from critical_ising.crops import open_window_correlation
from critical_ising.masked_generation import absorbing_diffusion_sample, nelbo_loss_and_accuracy
from critical_ising.stage1_metrics import open_boundary_energy, empirical_wasserstein_1d
from .common import atomic_json as _common_atomic_json, canonical_hash, json_safe, preserve_rng, read_json, sha256

UNCERTAINTY_NOTE = ('Intervals describe generation variability of this fixed trained model and MC reference uncertainty; '
                    'they do not include variation from retraining.')


def atomic_json(path,value,*,exclusive=False):
    """Use the shared durable, no-replace commit for immutable evidence."""
    return _common_atomic_json(path,value,exclusive=exclusive)


def _emit(progress, event, **payload):
    if progress is not None:
        progress(json_safe({'event': event, **payload}))


def _expired(deadline):
    return deadline is not None and time.time() >= float(deadline)


def _device(model):
    return next(model.parameters(), torch.empty(0)).device


def _model_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(a.dtype).encode())
        digest.update(str(tuple(a.shape)).encode()); digest.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _identity(model, cfg, **extra):
    return {'model_sha256': _model_hash(model), 'config_sha256': canonical_hash(cfg),
            'evaluator_source_sha256': sha256(Path(__file__)), **extra}


def _claim(directory, identity, *, allowed_existing=()):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    dest = directory / 'identity.json'
    if dest.exists():
        if read_json(dest) != identity:
            raise ValueError(f'Evaluation identity mismatch: {directory}')
    else:
        existing=[p for p in directory.iterdir() if not p.name.endswith('.tmp')]
        if any(p.name not in allowed_existing for p in existing):
            raise ValueError(f'Evaluation files exist without identity: {directory}')
        for child in existing:
            if not (child/'identity.json').exists():raise ValueError(f'Existing diagnostic has no identity: {child}')
            child_id=read_json(child/'identity.json')
            if any(child_id.get(k)!=identity.get(k) for k in ('model_sha256','config_sha256','evaluator_source_sha256')):
                raise ValueError(f'Existing diagnostic belongs to another evaluation: {child}')
        atomic_json(dest, identity, exclusive=True)
    return directory


def _save_npz(path, **arrays):
    """Commit a complete result once, leaving interrupted temporary files harmless."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite evaluation evidence: {path}')
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays); handle.flush(); os.fsync(handle.fileno())
    try:
        os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def _bank(run_dir, kind, split):
    tag = 'val' if split in ('val', 'validation') else split
    if tag not in ('val', 'test'):
        raise ValueError('Evaluation split must be val/validation or test')
    path = Path(run_dir) / 'banks' / f'{kind}_{tag}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'Missing frozen bank: {path}')
    manifest_path=Path(run_dir)/'manifests/data_manifest.json'
    if not manifest_path.exists():raise ValueError('Missing audited frozen-bank manifest')
    record=read_json(manifest_path).get('banks',{}).get(f'{kind}_{tag}')
    if not record or record.get('path')!=f'banks/{kind}_{tag}.npz' or record.get('sha256')!=sha256(path):
        raise ValueError(f'Frozen bank does not match audited data manifest: {path}')
    return path, _load_npz(path)


@contextmanager
def evaluation_context(model):
    with preserve_rng(model), torch.inference_mode():
        model.eval()
        yield


def _forward(model, tokens, times):
    device = _device(model)
    x = torch.as_tensor(tokens, dtype=torch.long, device=device)
    if x.ndim == 2: x = x.unsqueeze(0)
    t = torch.as_tensor(times, dtype=torch.float32, device=device).reshape(-1)
    if t.numel() == 1: t = t.expand(x.shape[0])
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        logits = model(x, mask_ratio=t, rope_scale=1.0)
    if logits.shape != (*x.shape, 2) or not bool(torch.isfinite(logits).all()):
        raise FloatingPointError('Invalid or non-finite evaluation logits')
    return logits.float()


def flip_tokens(tokens):
    """Exchange only spin tokens 0/1, preserving MASK=2."""
    if torch.is_tensor(tokens):
        if not bool(((tokens >= 0) & (tokens <= 2)).all()): raise ValueError('Illegal token')
        return torch.where(tokens < 2, 1 - tokens, tokens)
    x = np.asarray(tokens)
    if not np.isin(x, [0, 1, 2]).all(): raise ValueError('Illegal token')
    return np.where(x < 2, 1 - x, x)


def flip_jensen_metrics(logits, flipped_logits, targets, masks):
    """Per-crop hidden-site means using stable log-probability mixtures."""
    # Analysis in float64 avoids cancellation in the diagnostic difference of
    # large cross-entropies; the actual optimization/validation loss stays FP32.
    log1 = F.log_softmax(logits.double(), dim=-1)
    log2 = F.log_softmax(flipped_logits.double(), dim=-1).flip(-1)
    y = torch.as_tensor(targets, device=logits.device, dtype=torch.long)
    selected = torch.as_tensor(masks, device=logits.device, dtype=torch.bool)
    if not bool(selected.any()):
        return {'n_hidden': 0, 'ce_pair': None, 'ce_sym': None, 'jensen_gap': None,
                'flip_mean': None, 'flip_abs_mean': None, 'flip_abs_q95': None}
    ce1 = -log1.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    ce2 = -log2.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    ces = -(torch.logaddexp(log1, log2) - math.log(2)).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    b = (log1[..., 1].exp() - log2[..., 1].exp()) / 2
    pair = ((ce1 + ce2) / 2)[selected]
    sym = ces[selected]
    gap = pair - sym
    if float(gap.min()) < -2e-6:
        raise FloatingPointError('Negative Jensen gap exceeds FP32 roundoff')
    return {'n_hidden': int(selected.sum()), 'ce_original': float(ce1[selected].mean()),
            'ce_flipped': float(ce2[selected].mean()), 'ce_pair': float(pair.mean()),
            'ce_sym': float(sym.mean()), 'jensen_gap': float(gap.mean()),
            'flip_mean': float(b[selected].mean()), 'flip_abs_mean': float(b[selected].abs().mean()),
            'flip_abs_q95': float(torch.quantile(b[selected].abs(), .95)),
            'flip_signed_q95': float(torch.quantile(b[selected], .95))}


def allmask(model, cfg):
    width = int(cfg['diagnostics']['width'])
    with evaluation_context(model):
        logits = _forward(model, np.full((1, width, width), 2), [1.0])
        p = logits.softmax(-1)[0, ..., 1].cpu().numpy()
        z = (logits[0, ..., 1] - logits[0, ..., 0]).cpu().numpy()
    return {'sampled_t': 1.0, 'rope_scale': 1.0, 'mean_p_plus': float(p.mean()),
            'mean_abs_p_minus_half': float(np.abs(p - .5).mean()),
            'p95_abs_p_minus_half': float(np.quantile(np.abs(p - .5), .95)),
            'max_abs_p_minus_half': float(np.abs(p - .5).max()),
            'raw_logit_difference_mean': float(z.mean()), 'raw_logit_difference_min': float(z.min()),
            'raw_logit_difference_max': float(z.max()), 'raw_logit_difference_map': z.tolist(),
            'positive_probability_map': p.tolist()}


class _FixedRopeModel(torch.nn.Module):
    def __init__(self, model, deadline=None):
        super().__init__(); self.inner = model;self.deadline=deadline

    def forward(self, tokens, mask_ratio):
        if _expired(self.deadline):raise TimeoutError('Evaluation deadline before sampler forward')
        return _forward(self.inner, tokens, mask_ratio)


def sample_with_trajectory(model, *, width=96, seed, steps=64, record=True, progress=None, deadline=None):
    """The unchanged upstream sampler, with a read-only post-forward hook.

    Recorded state is BEFORE that step's reveals. The hook draws no randomness
    and does not query the model. Fixed rope=1 and CUDA BF16 apply in both modes.
    """
    rows = []
    with evaluation_context(model):
        wrapper = _FixedRopeModel(model,deadline)
        def hook(module, args, kwargs, logits):
            tokens = args[0]; t = kwargs['mask_ratio']; hidden = tokens.eq(2)
            visible = ~hidden
            rows.append({'current_t': float(t[0]), 'visible_count': int(visible.sum()),
                         'mask_count': int(hidden.sum()),
                         'visible_spin_sum': int(((tokens * 2 - 1) * visible).sum()),
                         'mask_mean_p_plus': float(logits.float().softmax(-1)[..., 1][hidden].mean())})
            _emit(progress, 'sampling_step', seed=int(seed), step=len(rows), **rows[-1])
        handle = wrapper.register_forward_hook(hook, with_kwargs=True) if record else None
        try:
            tokens = absorbing_diffusion_sample(wrapper, (1, width, width), steps=steps,
                       temperature=1.0, schedule='cosine', seed=int(seed), device=_device(model))
        finally:
            if handle is not None: handle.remove()
        spins = (tokens[0].cpu().numpy().astype(np.int8) * 2 - 1)
    return spins, rows


def sample_with_trace(model, seed, cfg, record=True):
    """File-free preflight entry point; output spin tokens have shape (1,W,W)."""
    spins, rows = sample_with_trajectory(model, width=int(cfg['sampling']['width']),
                                        steps=int(cfg['sampling']['steps']), seed=int(seed), record=record)
    return torch.from_numpy(((spins+1)//2)[None]).long(), rows


def per_configuration_statistics(spins):
    """Use upstream open-boundary definitions, caching one radial curve per field."""
    x = np.asarray(spins)
    if x.ndim != 3 or x.shape[1] != x.shape[2] or not np.isin(x, [-1, 1]).all():
        raise ValueError('Spins must be a nonempty square {-1,+1} bank')
    energy = open_boundary_energy(x)
    m = x.mean((1, 2), dtype=np.float64)
    curves = [open_window_correlation(a[None]) for a in x]
    return {'M': m, 'abs_M': np.abs(m), 'M2': m*m, 'M4': m**4, 'energy': energy,
            'G_raw': np.stack([r['correlation_raw'] for r in curves]),
            'r': curves[0]['r'], 'pair_count_per_configuration': curves[0]['pair_count']}


def _subset(stats, indices):
    return {key: value if key in ('r', 'pair_count_per_configuration') else value[indices]
            for key, value in stats.items()}


def ensemble_statistics(stats):
    m = np.asarray(stats['M']); mean = float(m.mean()); m2 = float(np.mean(stats['M2']))
    m4 = float(np.mean(stats['M4'])); g = np.mean(stats['G_raw'], axis=0)
    return {'n': len(m), 'mean_M': mean, 'mean_abs_M': float(np.mean(stats['abs_M'])),
            'mean_M2': m2, 'mean_M4': m4, 'variance_M': m2-mean**2,
            'positive_fraction': float(np.mean(m > 0)), 'negative_fraction': float(np.mean(m < 0)),
            'zero_fraction': float(np.mean(m == 0)), 'energy_mean': float(np.mean(stats['energy'])),
            'Binder': 1-m4/(3*m2*m2) if m2 > 0 else float('nan'),
            'G_raw': g, 'G_connected': g-mean**2, 'r': stats['r']}


def _relative(candidate, reference, selected):
    den = float(np.linalg.norm(reference[selected]))
    return float(np.linalg.norm((candidate-reference)[selected])/den) if den > 0 and np.any(selected) else float('nan')


def compare_statistics(generated, reference, cfg):
    g = ensemble_statistics(generated); r = ensemble_statistics(reference)
    result = {k: v for k, v in g.items() if np.isscalar(v)}
    for key in ('mean_M','mean_abs_M','mean_M2','variance_M','energy_mean','Binder'):
        result[f'delta_{key}'] = g[key]-r[key]
    for key in ('M', 'abs_M', 'energy'):
        result[f'W1_{key}'] = empirical_wasserstein_1d(generated[key], reference[key])
    for name, limits in [('main', cfg['statistics']['r_main']), ('far', cfg['statistics']['r_far'])]:
        selected = (g['r'] >= limits[0]) & (g['r'] <= limits[1])
        for typ in ('raw', 'connected'):
            result[f'G_{typ}_{name}_relative_error'] = _relative(g[f'G_{typ}'], r[f'G_{typ}'], selected)
    return result


def block_rule(reference_bank, cfg):
    chains = np.unique(reference_bank['chain_ids'])
    inefficiency = np.asarray(reference_bank['g_max'], dtype=float)
    if not np.isfinite(inefficiency).all() or np.any(inefficiency < 1):
        raise ValueError('Reference statistical inefficiencies must be finite and >=1')
    length = max(int(cfg['statistics']['minimum_block_length']), math.ceil(2*float(inefficiency.max())))
    counts = [int(np.sum(reference_bank['chain_ids'] == c)) for c in chains]
    effective = sum(n/length for n in counts)
    return {'block_length': length, 'chain_counts': counts, 'g_max': float(inefficiency.max()),
            'approximate_effective_blocks': effective,
            'interval_reliable': effective >= cfg['statistics']['minimum_effective_blocks'] and min(counts) >= length,
            'rule': 'max(4,ceil(2*g_max)); no downward clipping',
            'warning': None if effective >= cfg['statistics']['minimum_effective_blocks'] and min(counts) >= length
                       else 'Too few effective MC time blocks; intervals are unreliable.'}


def chain_block_indices(bank, rng, block_length, *, sample_count=None, allowed_chains=None):
    chains = np.unique(bank['chain_ids']) if allowed_chains is None else np.asarray(allowed_chains)
    if len(chains) < 1: raise ValueError('No bootstrap chains')
    order = bank.get('ordinals', bank.get('parent_ids'))
    if order is None: raise ValueError('Reference bank has no chain time order')
    selected = []
    if sample_count is None:
        chosen = rng.choice(chains, size=len(chains), replace=True)
        lengths = [int(np.sum(bank['chain_ids'] == c)) for c in chosen]
    else:
        chosen = rng.choice(chains, size=len(chains), replace=True)
        lengths = [sample_count // len(chains) + int(i < sample_count % len(chains)) for i in range(len(chains))]
    for chain, target in zip(chosen, lengths):
        ix = np.flatnonzero(bank['chain_ids'] == chain)
        ix = ix[np.argsort(order[ix], kind='stable')]
        chunks = []
        for _ in range(math.ceil(target / block_length)):
            start = int(rng.integers(len(ix)))
            chunks.extend(ix[(start + np.arange(block_length)) % len(ix)].tolist())
        selected.extend(chunks[:target])
    return np.asarray(selected, dtype=np.int64)


def _cached_statistics(directory, spins, *, deadline=None, progress=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    files = []
    for start in range(0, len(spins), 32):
        path = directory/f'chunk_{start:06d}.npz'; files.append(path)
        if path.exists(): continue
        if _expired(deadline): return None
        _save_npz(path, **per_configuration_statistics(spins[start:start+32]))
        _emit(progress, 'physical_statistics', completed=min(start+32, len(spins)), total=len(spins))
    chunks = [_load_npz(p) for p in files]
    return {k: chunks[0][k] if k in ('r', 'pair_count_per_configuration') else np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def _interval(values):
    a = np.asarray(values, dtype=float); finite = a[np.isfinite(a)]
    return {'lower': float(np.quantile(finite, .025)) if len(finite) else None,
            'upper': float(np.quantile(finite, .975)) if len(finite) else None,
            'finite_replicates': len(finite), 'total_replicates': len(a)}


def _statistics_hash(stats):
    h=hashlib.sha256()
    for key,value in sorted(stats.items()):
        a=np.ascontiguousarray(value)
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def bootstrap_statistics(generated, reference, bank, cfg, *, final, seed, output_dir,
                         deadline=None, progress=None):
    """Cache each bootstrap chunk; recompute nonlinear ensemble quantities each draw."""
    repeats = int(cfg['statistics']['bootstrap_final' if final else 'bootstrap_intermediate'])
    rule = block_rule(bank, cfg); chains = np.unique(bank['chain_ids'])
    out = _claim(output_dir,{'generated_statistics_sha256':_statistics_hash(generated),
         'reference_statistics_sha256':_statistics_hash(reference),'config_sha256':canonical_hash(cfg),
         'reference_chain_ids':canonical_hash(np.asarray(bank['chain_ids']).tolist()),
         'reference_order':canonical_hash(np.asarray(bank.get('ordinals',bank.get('parent_ids'))).tolist()),
         'seed':int(seed),'repeats':repeats,'block_length':rule['block_length'],'evaluator_source_sha256':sha256(Path(__file__))})
    if len(chains) < 2: raise ValueError('MC–MC calibration requires independent chain groups')
    groups = (chains[::2], chains[1::2]); n = len(generated['M'])
    keys = sorted(compare_statistics(generated, reference, cfg))
    for start in range(0, repeats, 25):
        path = out/f'draws_{start:05d}.npz'
        if path.exists(): continue
        if _expired(deadline): return None
        metrics=[]; calibration=[]; raw=[]; connected=[]; ref_raw=[]; ref_connected=[]
        for draw in range(start, min(repeats,start+25)):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), draw]))
            gi = rng.integers(n,size=n); ri = chain_block_indices(bank,rng,rule['block_length'])
            gs = _subset(generated,gi); rs = _subset(reference,ri)
            compared=compare_statistics(gs,rs,cfg)
            metrics.append([compared[k] for k in keys])
            ge=ensemble_statistics(gs); re=ensemble_statistics(rs)
            raw.append(ge['G_raw']); connected.append(ge['G_connected'])
            ref_raw.append(re['G_raw']); ref_connected.append(re['G_connected'])
            ai=chain_block_indices(bank,rng,rule['block_length'],sample_count=n,allowed_chains=groups[0])
            bi=chain_block_indices(bank,rng,rule['block_length'],sample_count=n,allowed_chains=groups[1])
            mc=compare_statistics(_subset(reference,ai),_subset(reference,bi),cfg)
            calibration.append([mc[k] for k in keys])
        _save_npz(path,metrics=np.array(metrics),mc_mc=np.array(calibration),G_raw=np.array(raw),G_connected=np.array(connected),
                  reference_G_raw=np.array(ref_raw),reference_G_connected=np.array(ref_connected),keys=np.array(keys))
        _emit(progress,'bootstrap',completed=min(start+25,repeats),total=repeats)
    chunks=[_load_npz(p) for p in sorted(out.glob('draws_*.npz'))]
    values=np.concatenate([c['metrics'] for c in chunks]); mc=np.concatenate([c['mc_mc'] for c in chunks])
    if len(values)!=repeats: raise ValueError('Unexpected cached bootstrap draw count')
    curves={name:np.quantile(np.concatenate([c[name] for c in chunks]),[.025,.975],axis=0).tolist()
            for name in ('G_raw','G_connected','reference_G_raw','reference_G_connected')}
    return {'repeats':repeats,'seed':int(seed),'block_rule':rule,'interval_note':UNCERTAINTY_NOTE,
            'confidence_level':.95,'scalar_intervals':{k:_interval(values[:,i]) for i,k in enumerate(keys)},
            'curve_intervals':curves,'MC_MC_nn':{'n':n,'label':f'MC–MC({n},{n})',
            'note':'Independent chain groups, each side n; not the null distribution of model versus all2048 reference crops.',
            'chain_groups':[g.tolist() for g in groups],
            'quantiles':{k:{'q05':float(np.nanquantile(mc[:,i],.05)),'median':float(np.nanmedian(mc[:,i])),
                           'q95':float(np.nanquantile(mc[:,i],.95))} for i,k in enumerate(keys)}}}


def validation(model, run_dir, cfg, split='validation', final=False, output_dir=None,
               deadline=None, progress=None):
    bankpath, bank = _bank(run_dir,'objective',split)
    identity=_identity(model,cfg,bank_sha256=sha256(bankpath),kind='frozen_objective')
    out=_claim(output_dir or Path(run_dir)/'diagnostics'/f'objective_{identity["model_sha256"][:16]}',identity)
    if (out/'summary.json').exists(): return read_json(out/'summary.json')
    kinds=np.asarray(bank['task_kind']).astype(str)
    if len(kinds)!=65 or np.sum(kinds=='ordinary')!=52 or np.sum(kinds=='early')!=13:
        raise ValueError('Objective bank must contain exactly52 ordinary and13 early tasks')
    if not np.isin(bank['clean_tokens'],[0,1]).all() or not np.isin(bank['masks'],[False,True]).all():
        raise ValueError('Illegal objective tokens or MASK values')
    if not np.all((bank['times'][kinds=='ordinary']>=.2)&(bank['times'][kinds=='ordinary']<=1)) or not np.allclose(
            np.sort(bank['times'][kinds=='early']),np.sort(np.cos(np.pi*np.arange(13)/128)),atol=1e-14,rtol=0):
        raise ValueError('Objective bank violates frozen ordinary/early time distribution')
    with evaluation_context(model):
        for i in range(len(kinds)):
            dest=out/f'task_{i:03d}.json'
            if dest.exists(): continue
            if _expired(deadline): return {'complete':False,'reason':'deadline','directory':str(out)}
            clean=bank['clean_tokens'][i:i+1]; masked=bank['masked_tokens'][i:i+1]
            mask=bank['masks'][i:i+1]
            if not np.array_equal(masked==2,mask) or not np.array_equal(masked[~mask],clean[~mask]):
                raise ValueError('Frozen objective mask/content mismatch')
            logits=_forward(model,masked,[bank['times'][i]])
            y=torch.as_tensor(clean,device=logits.device,dtype=torch.long)
            hidden=torch.as_tensor(mask,device=logits.device)
            loss,acc=nelbo_loss_and_accuracy(logits.float(),y,hidden,float(bank['times'][i]))
            atomic_json(dest,{'task':i,'task_kind':kinds[i],'sampled_t':float(bank['times'][i]),
                             'n_hidden':int(mask.sum()),'loss':float(loss),'accuracy':float(acc)},exclusive=True)
            _emit(progress,'objective_validation',completed=i+1,total=len(kinds))
    rows=[read_json(out/f'task_{i:03d}.json') for i in range(len(kinds))]
    ordinary=float(np.mean([r['loss'] for r in rows if r['task_kind']=='ordinary']))
    early=float(np.mean([r['loss'] for r in rows if r['task_kind']=='early']))
    result={'complete':True,'directory':str(out),'ordinary_loss':ordinary,'early_loss':early,
            'mixture_loss':.8*ordinary+.2*early,'counts':{'ordinary':52,'early':13},
            'weighting':'0.8*ordinary task mean+0.2*early task mean; fixed-site 1/t NELBO',
            'zero_mask_tasks':sum(r['n_hidden']==0 for r in rows)}
    atomic_json(out/'summary.json',result,exclusive=True);return result


def _gibbs(clean, mask, logits, beta):
    spins=2*np.asarray(clean,dtype=np.int8)-1; hidden=np.asarray(mask,dtype=bool)
    eligible=hidden[1:-1,1:-1] & ~hidden[:-2,1:-1] & ~hidden[2:,1:-1] & ~hidden[1:-1,:-2] & ~hidden[1:-1,2:]
    sums=spins[:-2,1:-1]+spins[2:,1:-1]+spins[1:-1,:-2]+spins[1:-1,2:]
    truth=1/(1+np.exp(-2*beta*sums.astype(float)))
    pred=torch.as_tensor(logits).float().softmax(-1)[1:-1,1:-1,1].cpu().numpy()
    result={}
    for n in (-4,-2,0,2,4):
        pick=eligible & (sums==n);count=int(pick.sum())
        result[str(n)]={'n':count,'absolute_error_sum':float(np.abs(pred[pick]-truth[pick]).sum()),
                        'MAE':float(np.abs(pred[pick]-truth[pick]).mean()) if count else None}
    return result


def _radial_probe_geometry(width, center):
    yy,xx=np.indices((width,width)); dy=yy-center[0];dx=xx-center[1]
    bins=np.rint(np.sqrt(dy*dy+dx*dx)).astype(int)
    valid=(bins>=1)&(bins<=width//2)
    counts=np.bincount(bins[valid],minlength=width//2+1)
    return dy,dx,bins,valid,counts


def _matched_mc_cache(out, bank, cfg, deadline, progress):
    """Exact integer displacement correlations, never radial interpolation.

    Reference curves use the same fixed-target geometry weights as the response
    map. The three correlations in every two-spin ratio share one field index.
    """
    cache=Path(out)/'matched_mc';cache.mkdir(exist_ok=True)
    width=bank['spins'].shape[1];center=cfg['diagnostics']['single_visible_position']
    dy,dx,bins,valid,counts=_radial_probe_geometry(width,center)
    geoms=np.array(cfg['diagnostics']['double_visible_geometries'],dtype=int)
    offsets=np.arange(-(width-1),width); ix=offsets%(2*width)
    pair_count=np.outer(width-np.abs(offsets),width-np.abs(offsets))
    files=[]
    for start in range(0,len(bank['spins']),32):
        path=cache/f'chunk_{start:06d}.npz';files.append(path)
        if path.exists():continue
        if _expired(deadline):return None
        curves=[];triplets=[];map_sum=np.zeros((width,width))
        for spins in bank['spins'][start:start+32]:
            ft=np.fft.fft2(spins.astype(float),s=(2*width,2*width))
            corr=np.fft.ifft2(np.abs(ft)**2).real[np.ix_(ix,ix)]/pair_count
            gmap=corr[dy+width-1,dx+width-1];map_sum+=gmap
            curve=np.zeros(width//2+1)
            np.divide(np.bincount(bins[valid],weights=gmap[valid],minlength=len(counts)),counts,out=curve,where=counts>0)
            curves.append(curve)
            triples=[]
            for j,k in geoms:
                delta=[np.array(center)-j,np.array(center)-k,j-k]
                triples.append([corr[d[0]+width-1,d[1]+width-1] for d in delta])
            triplets.append(triples)
        _save_npz(path,curves=np.array(curves),triplets=np.array(triplets),map_sum=map_sum)
        _emit(progress,'matched_displacement_reference',completed=min(start+32,len(bank['spins'])),total=len(bank['spins']))
    pieces=[_load_npz(p) for p in files]
    return {'curves':np.concatenate([v['curves'] for v in pieces]),'triplets':np.concatenate([v['triplets'] for v in pieces]),
            'mean_map':sum(v['map_sum'] for v in pieces)/len(bank['spins']),
            'r':np.arange(width//2+1),'target_counts':counts,'dy':dy,'dx':dx}


def _two_spin_values(triplets):
    values=[];denominators=[]
    for geom in triplets:
        gv=[];gd=[]
        for a,b in itertools.product((-1,1),repeat=2):
            denominator=1+a*b*geom[2]
            # Preserve anomalous finite ratios; never clip to[-1,1].
            gv.append((a*geom[0]+b*geom[1])/denominator if denominator!=0 else np.nan)
            gd.append(denominator)
        values.append(gv);denominators.append(gd)
    return np.array(values),np.array(denominators)


def _probes(model, run_dir, cfg, split, out, final, deadline, progress):
    width=cfg['diagnostics']['width'];center=cfg['diagnostics']['single_visible_position']
    times=[1-1/(width*width),math.cos(math.pi/128)]
    pp=Path(out)/'probes';pp.mkdir(exist_ok=True)
    if (pp/'summary.json').exists():return read_json(pp/'summary.json')
    with evaluation_context(model):
        for ti,t in enumerate(times):
            for spin in (-1,1):
                path=pp/f'single_t{ti}_s{spin:+d}.npz'
                if path.exists():continue
                if _expired(deadline):return None
                x=np.full((1,width,width),2,dtype=np.int64);x[(0,)+tuple(center)]=(spin+1)//2
                _save_npz(path,logits=_forward(model,x,[t])[0].cpu().numpy(),sampled_t=np.array(t))
                _emit(progress,'single_spin_probe',time_index=ti,spin=spin)
        if final:
            for geom,positions in enumerate(cfg['diagnostics']['double_visible_geometries']):
                for a,b in itertools.product((-1,1),repeat=2):
                    path=pp/f'double_g{geom}_a{a:+d}_b{b:+d}.npz'
                    if path.exists():continue
                    if _expired(deadline):return None
                    x=np.full((1,width,width),2,dtype=np.int64)
                    for pos,spin in zip(positions,(a,b)):x[(0,)+tuple(pos)]=(spin+1)//2
                    _save_npz(path,logits=_forward(model,x,[times[1]])[0].cpu().numpy(),sampled_t=np.array(times[1]))
                    _emit(progress,'double_spin_probe',geometry=geom,signs=[a,b])
    bankpath,bank=_bank(run_dir,'reference',split)
    matched=_matched_mc_cache(pp,bank,cfg,deadline,progress)
    if matched is None:return None
    dy,dx,bins,valid,counts=_radial_probe_geometry(width,center)
    responses=[];curves=[]
    for ti in range(2):
        pos=torch.from_numpy(_load_npz(pp/f'single_t{ti}_s+1.npz')['logits']).softmax(-1)[...,1].numpy()
        neg=torch.from_numpy(_load_npz(pp/f'single_t{ti}_s-1.npz')['logits']).softmax(-1)[...,1].numpy()
        response=pos-neg;responses.append(response)
        curve=np.full(len(counts),np.nan)
        np.divide(np.bincount(bins[valid],weights=response[valid],minlength=len(counts)),counts,out=curve,where=counts>0)
        curves.append(curve)
    rule=block_rule(bank,cfg);seeds=read_json(Path(run_dir)/'manifests/seed_manifest.json')
    repeats=cfg['statistics']['bootstrap_final' if final else 'bootstrap_intermediate']
    boot=pp/'bootstrap';boot.mkdir(exist_ok=True)
    for start in range(0,repeats,100):
        dest=boot/f'draws_{start:05d}.npz'
        if dest.exists():continue
        if _expired(deadline):return None
        cc=[];dd=[]
        for d in range(start,min(start+100,repeats)):
            rng=np.random.default_rng(np.random.SeedSequence([seeds['streams']['bootstrap'],77,d]))
            indices=chain_block_indices(bank,rng,rule['block_length'])
            cc.append(matched['curves'][indices].mean(0))
            if final:dd.append(_two_spin_values(matched['triplets'][indices].mean(0))[0])
        _save_npz(dest,curves=np.array(cc),double_values=np.array(dd))
        _emit(progress,'probe_bootstrap',completed=min(start+100,repeats),total=repeats)
    parts=[_load_npz(p) for p in sorted(boot.glob('draws_*.npz'))]
    bcurves=np.concatenate([p['curves'] for p in parts]);mc=matched['curves'].mean(0)
    result={'complete':True,'reference_bank_sha256':sha256(bankpath),'block_rule':rule,'interval_note':UNCERTAINTY_NOTE,
            'single_times':times,'single_center':center,'curve_geometry':'Equal weight per target pixel around fixed visible point, with identical exact-displacement MC weights; visible point excluded.',
            'single_relative_errors':[], 'double':None}
    for t,curve in zip(times,curves):
        item={'sampled_t':t}
        for name,limits in [('main',cfg['statistics']['r_main']),('far',cfg['statistics']['r_far'])]:
            selection=(matched['r']>=limits[0])&(matched['r']<=limits[1])
            item[name]=_relative(curve,mc,selection)
            item[name+'_reference_uncertainty']=_interval([_relative(curve,c,selection) for c in bcurves])
        result['single_relative_errors'].append(item)
    arrays={'single_response_maps':np.array(responses),'single_curves':np.array(curves),'reference_mean_map':matched['mean_map'],
            'reference_curve':mc,'reference_curve_interval':np.quantile(bcurves,[.025,.975],axis=0),
            'r':matched['r'],'target_counts':counts,'dy':dy,'dx':dx}
    if final:
        reference,den=_two_spin_values(matched['triplets'].mean(0))
        draws=np.concatenate([p['double_values'] for p in parts])
        predicted=[]
        for geom in range(len(cfg['diagnostics']['double_visible_geometries'])):
            vals=[]
            for a,b in itertools.product((-1,1),repeat=2):
                z=torch.from_numpy(_load_npz(pp/f'double_g{geom}_a{a:+d}_b{b:+d}.npz')['logits'])
                vals.append(float(2*z.softmax(-1)[tuple(center)+(1,)]-1))
            predicted.append(vals)
        result['double']={'target':center,'geometries':cfg['diagnostics']['double_visible_geometries'],
                          'sign_order':list(itertools.product((-1,1),repeat=2)),'predicted_spin_mean':predicted,
                          'matched_MC_reference':reference.tolist(),'reference_denominators':den.tolist(),
                          'reference_intervals':[[_interval(draws[:,g,k]) for k in range(4)] for g in range(len(reference))],
                          'out_of_range_reference':bool(np.any(np.abs(reference)>1)),
                          'nonpositive_reference_denominator':bool(np.any(den<=0)),
                          'reference_note':'All three exact-displacement MC correlations are jointly resampled; anomalous ratios are retained, never clipped.'}
        arrays.update(double_reference_triplets_per_field=matched['triplets'],double_reference_bootstrap=draws)
    prediction_file=pp/'probe_predictions.npz'
    if prediction_file.exists():
        saved=_load_npz(prediction_file)
        if set(saved)!=set(arrays) or any(not np.array_equal(saved[k],np.asarray(arrays[k]),equal_nan=True) for k in arrays):
            raise ValueError('Existing probe predictions disagree with resumed calculation')
    else:
        _save_npz(prediction_file,**arrays)
    atomic_json(pp/'summary.json',result,exclusive=True);return json_safe(result)


def conditional(model, run_dir, cfg, split='validation', final=False, output_dir=None,
                deadline=None, progress=None):
    bankpath,bank=_bank(run_dir,'conditional',split)
    refpath,_=_bank(run_dir,'reference',split)
    ident=_identity(model,cfg,bank_sha256=sha256(bankpath),reference_sha256=sha256(refpath),kind='conditional',final=bool(final),
                    seed_manifest_sha256=sha256(Path(run_dir)/'manifests/seed_manifest.json'))
    out=_claim(output_dir or Path(run_dir)/'diagnostics'/f'conditional_{split}_{ident["model_sha256"][:16]}',ident)
    if (out/'summary.json').exists():return read_json(out/'summary.json')
    clean=bank['clean_tokens'];times=bank['times'];masks=bank['masks']
    if masks.shape != (len(clean),len(times),*clean.shape[1:]) or not np.isin(clean,[0,1]).all():
        raise ValueError('Illegal frozen conditional bank')
    expected_crops=cfg['diagnostics']['test_crops' if split=='test' else 'validation_crops']
    if len(clean)!=expected_crops or not np.array_equal(times,np.asarray(cfg['diagnostics']['t_grid'])) or not np.isin(masks,[False,True]).all():
        raise ValueError('Conditional crop count/time grid/MASK differs from fixed configuration')
    rows=[];flip_pools={j:[] for j in range(len(times))}
    with evaluation_context(model):
        for i in range(len(clean)):
            for j,t in enumerate(times):
                path=out/f'crop_{i:03d}_t{j:02d}.npz'
                mask=masks[i,j].astype(bool)
                if not path.exists():
                    if _expired(deadline):return {'complete':False,'reason':'deadline','directory':str(out)}
                    tokens=np.where(mask,2,clean[i])[None]
                    z=_forward(model,tokens,[t])[0].cpu().numpy()
                    zf=_forward(model,flip_tokens(tokens),[t])[0].cpu().numpy()
                    _save_npz(path,logits=z,flipped_logits=zf,crop_index=np.array(i),time_index=np.array(j))
                    _emit(progress,'conditional_forward_pair',completed=i*len(times)+j+1,total=len(clean)*len(times))
                saved=_load_npz(path)
                metrics=flip_jensen_metrics(torch.from_numpy(saved['logits']),torch.from_numpy(saved['flipped_logits']),clean[i],mask)
                p1=torch.from_numpy(saved['logits']).double().softmax(-1)[...,1].numpy()
                pf=torch.from_numpy(saved['flipped_logits']).double().softmax(-1)[...,1].numpy()
                flip_pools[j].append(((p1+pf-1)/2)[mask])
                row={'crop':i,'chain_id':int(bank['chain_ids'][i]),'time_index':j,'sampled_t':float(t),**metrics}
                if t<=cfg['diagnostics']['gibbs_max_t']:
                    row['gibbs']=_gibbs(clean[i],mask,saved['logits'],cfg['data']['beta'])
                rows.append(row)
    grouped=[]
    for j,t in enumerate(times):
        selected=[r for r in rows if r['time_index']==j]
        keys=['ce_original','ce_flipped','ce_pair','ce_sym','jensen_gap','flip_mean','flip_abs_mean','flip_abs_q95']
        means={k:float(np.mean([r[k] for r in selected if r.get(k) is not None])) if any(r.get(k) is not None for r in selected) else None for k in keys}
        pool=np.concatenate(flip_pools[j])
        means['flip_abs_q95_mean_per_crop']=means['flip_abs_q95']
        means['flip_abs_q95']=float(np.quantile(np.abs(pool),.95)) if len(pool) else None
        means['flip_signed_q95']=float(np.quantile(pool,.95)) if len(pool) else None
        grouped.append({'sampled_t':float(t),'n_crops':len(selected),'n_hidden':sum(r['n_hidden'] for r in selected),**means})
    gibbs={}
    for n in (-4,-2,0,2,4):
        cases=[r['gibbs'][str(n)] for r in rows if 'gibbs' in r]
        count=sum(r['n'] for r in cases);error=sum(r['absolute_error_sum'] for r in cases)
        gibbs[str(n)]={'n':count,'MAE':error/count if count else None}
    probes=_probes(model,run_dir,cfg,split,out,final,deadline,progress)
    if probes is None:return {'complete':False,'reason':'deadline','directory':str(out)}
    result={'complete':True,'directory':str(out),'split':split,'n_crops':len(clean),'per_time':grouped,
            'aggregation':'Means average hidden sites within each crop then crops equally; flip95th percentiles pool all hidden-site biases at that time. Mean of crop-specific95th percentiles is separately labelled.',
            'per_crop':rows,'gibbs_by_neighbor_sum':gibbs,'gibbs_selection':'Hidden internal target with all4 neighbors visible; t<=0.2.',
            'probes':probes,'allmask':allmask(model,cfg)}
    atomic_json(out/'summary.json',result,exclusive=True);return json_safe(result)


def generate_evaluate(model, run_dir, cfg, step, final=False, deadline=None, progress=None, output_dir=None):
    sampling=cfg['sampling']
    required={'steps':64,'schedule':'cosine','temperature':1.0,'width':96,'rope_scale':1.0,'batch_size':1}
    if any(sampling.get(k)!=v for k,v in required.items()):
        raise ValueError('Formal Q0 generation requires unchanged W96/S64/cosine/temperature1/rope1/batch1 protocol')
    root=Path(run_dir);split='test' if final else 'val'
    refpath,bank=_bank(root,'reference',split)
    seeds=read_json(root/'manifests/seed_manifest.json')
    allseeds=seeds['generation_seeds']
    if len(allseeds)!=128 or len(set(allseeds))!=128:raise ValueError('Expected128 unique frozen generation seeds')
    count=int(sampling['final_count' if final else 'intermediate_count'])
    if count!=(128 if final else 32):raise ValueError('Formal generation count must be128 final or32 intermediate')
    ident=_identity(model,cfg,step=int(step),final=bool(final),reference_sha256=sha256(refpath),
                    seeds_sha256=canonical_hash(allseeds),source_seed_manifest_sha256=sha256(root/'manifests/seed_manifest.json'))
    out=_claim(output_dir or root/'evaluation'/('final' if final else f'step_{step:06d}'),ident,
               allowed_existing=('objective','conditional_test') if final else ())
    if (out/'summary.json').exists():return read_json(out/'summary.json')
    sampledir=out/'samples';sampledir.mkdir(exist_ok=True)
    with evaluation_context(model):
        for i,seed in enumerate(allseeds[:count]):
            path=sampledir/f'sample_{i:03d}.npz'
            if path.exists():
                saved=_load_npz(path)
                if int(saved['seed'])!=seed or not np.isin(saved['spins'],[-1,1]).all():
                    raise ValueError(f'Cached generation identity/content mismatch: {path}')
                continue
            if _expired(deadline):return {'complete':False,'reason':'deadline','generated':i,'expected':count,'directory':str(out)}
            try:
                spins,trace=sample_with_trajectory(model,width=96,seed=seed,steps=64,progress=progress,deadline=deadline)
            except TimeoutError:
                return {'complete':False,'reason':'deadline','generated':i,'expected':count,'directory':str(out)}
            arrays={k:np.array([row[k] for row in trace]) for k in trace[0]}
            _save_npz(path,spins=spins,seed=np.array(seed,dtype=np.int64),generation_id=np.array(i),**arrays)
            _emit(progress,'generation_complete',completed=i+1,total=count,checkpoint_step=int(step),final=final)
    samples=np.stack([_load_npz(sampledir/f'sample_{i:03d}.npz')['spins'] for i in range(count)])
    generated=_cached_statistics(out/'statistics',samples,deadline=deadline,progress=progress)
    if generated is None:return {'complete':False,'reason':'deadline','generated':count,'directory':str(out)}
    reference_dir=_claim(root/'banks'/'evaluation_cache'/f'reference_{split}',
                         {'bank_sha256':sha256(refpath),'definition':'upstream open_window_correlation and open_boundary_energy',
                          'evaluator_source_sha256':sha256(Path(__file__))})
    reference=_cached_statistics(reference_dir/'statistics',bank['spins'],deadline=deadline,progress=progress)
    if reference is None:return {'complete':False,'reason':'deadline','generated':count,'directory':str(out)}
    bs=bootstrap_statistics(generated,reference,bank,cfg,final=final,seed=seeds['streams']['bootstrap'],
                            output_dir=out/'bootstrap',deadline=deadline,progress=progress)
    if bs is None:return {'complete':False,'reason':'deadline','generated':count,'directory':str(out)}
    ge=ensemble_statistics(generated);re=ensemble_statistics(reference)
    result={'complete':True,'step':int(step),'final':bool(final),'split':split,'directory':str(out),
            'generation_count':count,'generation_seeds':allseeds[:count],'reference_count':len(bank['spins']),
            'reference_bank_sha256':sha256(refpath),'metrics':compare_statistics(generated,reference,cfg),
            'generated_ensemble':ge,'reference_ensemble':re,'uncertainty':bs,
            'physical_definition':{'energy':'-(mean horizontal nearest bonds+mean vertical nearest bonds); all-aligned=-2; open boundaries',
                'G':'upstream zero-padded FFT, nearest-integer Euclidean radial bins, valid-pair weighted, nonperiodic',
                'G_connected':'G_raw - ensemble_mean_M**2, recomputed in every bootstrap draw',
                'Binder':'1-mean(M**4)/(3*mean(M**2)**2); finite-crop statistic, no comparison to universal periodic Binder'},
            'interpretation':'Fixed-model screening;128 samples do not establish |E[M]|<0.05 merely because a mean-M interval contains zero.'}
    if not (out/'per_configuration_statistics.npz').exists():_save_npz(out/'per_configuration_statistics.npz',**generated)
    if not (out/'reference_statistics.npz').exists():_save_npz(out/'reference_statistics.npz',**reference)
    atomic_json(out/'summary.json',result,exclusive=True)
    _emit(progress,'generation_evaluation_complete',step=int(step),final=final,directory=str(out))
    return json_safe(result)


def _plot_evaluation(directory, summary, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(directory);plots=out/'figures';plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'legend.frameon':False,'pdf.fonttype':42})
    gs=_load_npz(out/'per_configuration_statistics.npz');rs=_load_npz(out/'reference_statistics.npz')
    r=np.asarray(summary['generated_ensemble']['r']);ci=summary['uncertainty']['curve_intervals']
    def save(fig,name):
        for ext in ('png','pdf'):
            dest=plots/f'{name}.{ext}'
            if not dest.exists():fig.savefig(dest,dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,typ in zip(axes,('raw','connected')):
        key=f'G_{typ}'
        for label,color,curve,interval in [('Model','#b65322',summary['generated_ensemble'][key],ci[key]),
                                         ('MC','#263e41',summary['reference_ensemble'][key],ci['reference_'+key])]:
            ax.plot(r,curve,label=label,color=color);ax.fill_between(r,*interval,color=color,alpha=.15)
        ax.set(xlabel='Nonperiodic radial displacement r',ylabel=key,xlim=(0,int(r[-1])))
        ax.axvspan(2,24,color='#cccccc',alpha=.12);ax.axvspan(25,48,color='#c3d2bb',alpha=.15);ax.legend()
    save(fig,'correlations')
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
    for ax,key,bounds in zip(axes,('M','abs_M','energy'),((-1,1),(0,1),(-2,2))):
        for label,color,stats in [('Model','#b65322',gs),('MC','#263e41',rs)]:
            values=np.sort(stats[key]);ax.step(np.r_[bounds[0],values,bounds[1]],np.r_[0,np.arange(1,len(values)+1)/len(values),1],where='post',label=label,color=color)
        ax.set(xlabel=key,ylabel='ECDF',xlim=bounds,ylim=(0,1));ax.legend()
    save(fig,'distributions')
    paths=sorted((out/'samples').glob('sample_*.npz'))[:8]
    fig,axes=plt.subplots(2,4,figsize=(10,5),layout='constrained')
    for ax,path in zip(axes.flat,paths):
        z=_load_npz(path);ax.imshow(z['spins'],vmin=-1,vmax=1,cmap='BrBG',interpolation='nearest')
        ax.set(title=f"ID {int(z['generation_id'])}, m={z['spins'].mean():+.3f}",xticks=[],yticks=[])
    save(fig,'fixed_first8_samples')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for path in paths[:4]:
        z=_load_npz(path);x=np.arange(len(z['current_t']))
        axes[0].plot(x,z['mask_mean_p_plus'],label=f"ID {int(z['generation_id'])}")
        visible=np.asarray(z['visible_count']);mag=np.full(len(visible),np.nan)
        np.divide(z['visible_spin_sum'],visible,out=mag,where=visible>0)
        axes[1].plot(x,mag,label=f"ID {int(z['generation_id'])}")
    axes[0].axhline(.5,color='black',ls=':');axes[0].set(ylabel='Mean p(+) over MASK sites',ylim=(0,1))
    axes[1].set(ylabel='Visible-spin magnetization',ylim=(-1,1))
    for ax in axes:ax.set_xlabel('Original sampler prediction step');ax.legend()
    save(fig,'generation_trajectories')
    # Engineering lines are shown only on error panels, not used as a universal acceptance gate.
    keys=['G_raw_main_relative_error','G_raw_far_relative_error']
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    values=[summary['metrics'][k] for k in keys]
    for i,(key,value) in enumerate(zip(keys,values)):
        interval=summary['uncertainty']['scalar_intervals'][key]
        ax.plot([i,i],[interval['lower'],interval['upper']],color='#b65322',lw=2)
        ax.scatter(i,value,color='#b65322');ax.plot([i-.2,i+.2],[.05 if i==0 else .10]*2,'k--')
    ax.set(xticks=[0,1],xticklabels=['r=2–24','r=25–48'],ylabel='Relative raw-G error',ylim=(0,None))
    save(fig,'engineering_G_lines')


def _condition_label(path):
    match=re.search(r'step_(\d+)',str(path))
    if match:return f"update {int(match[1])}"
    if 'final' in Path(path).parts:return 'final / test'
    return Path(path).parent.name


def _condition_order(item):
    p=item[0]
    if 'final' in p.parts:return (1,0,str(p))
    match=re.search(r'step_(\d+)',str(p))
    return (0,int(match[1]) if match else -1,str(p))


def _plot_conditionals(root, conditions, cfg):
    if not conditions:return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);folder=root/'figures';folder.mkdir(exist_ok=True)
    fingerprint=canonical_hash([{'path':str(p.relative_to(root)),'sha256':sha256(p)} for p,s in conditions])[:12]
    names=[]
    def save(fig,stem):
        name=f'{stem}_{fingerprint}'
        for ext in ('png','pdf'):
            p=folder/f'{name}.{ext}'
            if not p.exists():fig.savefig(p,dpi=180,bbox_inches='tight')
        names.append((folder/f'{name}.png').relative_to(root).as_posix());plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    x=np.arange(len(conditions));labels=[_condition_label(p) for p,s in conditions]
    axes[0,0].plot(x,[s['allmask']['mean_abs_p_minus_half'] for p,s in conditions],marker='o',color='#b65322')
    axes[0,0].axhline(.005,color='black',ls=':')
    axes[0,0].set(xticks=x,xticklabels=labels,ylabel='All-MASK mean |p(+)-0.5|',ylim=(0,None));axes[0,0].tick_params(axis='x',rotation=30)
    lastpath,last=conditions[-1]
    for p,s in conditions:
        axes[0,1].plot([r['sampled_t'] for r in s['per_time']],[r['flip_abs_mean'] for r in s['per_time']],label=_condition_label(p))
    axes[0,1].axhline(.01,color='black',ls=':');axes[0,1].set(xlabel='Sampled t',ylabel='Mean absolute flip bias',ylim=(0,None));axes[0,1].legend(fontsize=7)
    neighbors=[-4,-2,0,2,4];g=last['gibbs_by_neighbor_sum']
    axes[1,0].plot(neighbors,[np.nan if g[str(n)]['MAE'] is None else g[str(n)]['MAE'] for n in neighbors],marker='o')
    for n in neighbors:
        if g[str(n)]['MAE'] is not None:axes[1,0].annotate(f"n={g[str(n)]['n']}",(n,g[str(n)]['MAE']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    axes[1,0].axhline(.02,color='black',ls=':');axes[1,0].set(xticks=neighbors,xlabel='Visible-neighbor spin sum',ylabel='Local Gibbs MAE',ylim=(0,None))
    probes=last['probes']['single_relative_errors']
    axes[1,1].scatter([0,1],[p['main'] for p in probes],color='#b65322')
    for i,p in enumerate(probes):
        c=p['main_reference_uncertainty']
        if c['lower'] is not None:axes[1,1].plot([i,i],[c['lower'],c['upper']],color='#b65322')
    axes[1,1].axhline(.1,color='black',ls=':');axes[1,1].set(xticks=[0,1],xticklabels=['Natural t','Schedule t'],ylabel='Single-spin main-range relative error',ylim=(0,None))
    save(fig,'conditional_engineering_lines')
    z=_load_npz(lastpath.parent/'probes/probe_predictions.npz')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    r=z['r'];keep=r>=1
    axes[0].plot(r[keep],z['reference_curve'][keep],label='Matched-displacement MC',color='#263e41')
    axes[0].fill_between(r[keep],z['reference_curve_interval'][0,keep],z['reference_curve_interval'][1,keep],color='#263e41',alpha=.15)
    for i,label in enumerate(('Natural t','Schedule t')):axes[0].plot(r[keep],z['single_curves'][i,keep],label=label)
    axes[0].set(xlabel='Fixed-center target displacement bin',ylabel='Response / matched MC correlation');axes[0].legend()
    im=axes[1].imshow(last['allmask']['raw_logit_difference_map'],cmap='coolwarm')
    axes[1].set(xlabel='Column',ylabel='Row');fig.colorbar(im,ax=axes[1],label='All-MASK raw logit(+) - logit(-)')
    save(fig,'single_response_and_allmask_logits')
    return names


def _summarize_impl(run_dir, cfg, progress=None):
    """Regenerate readable figures from persisted statistics; preserve older report snapshots."""
    root=Path(run_dir);completed=[]
    for path in sorted((root/'evaluation').glob('*/summary.json')):
        value=read_json(path)
        if value.get('complete') and 'generated_ensemble' in value:
            _plot_evaluation(path.parent,value,cfg);completed.append((path,value))
    conditions=[]
    conditional_paths=list((root/'diagnostics').rglob('summary.json'))
    conditional_paths+=list((root/'evaluation'/'final'/'conditional_test').glob('summary.json'))
    for path in sorted(set(conditional_paths)):
        value=read_json(path)
        if value.get('complete') and 'per_time' in value:conditions.append((path,value))
    conditions.sort(key=_condition_order)
    diagnostic_figures=_plot_conditionals(root,conditions,cfg)
    final=next(((p,s) for p,s in completed if s.get('final')),None)
    status_path=root/'status.json';runstatus=read_json(status_path) if status_path.exists() else {}
    evidence_path=root/'evaluation/final_status.json'
    evidence=read_json(evidence_path) if evidence_path.exists() else {}
    lock_path=root/'configs/budget_lock.json';lock=read_json(lock_path) if lock_path.exists() else {}
    actual=evidence.get('update',final[1]['step'] if final else runstatus.get('update',runstatus.get('actual_update')))
    locked=evidence.get('locked_updates',lock.get('locked_updates'))
    endpoint_reached=actual is not None and locked is not None and actual>=locked
    final_condition=any('final' in p.parts and s.get('split')=='test' for p,s in conditions)
    protocol_complete=bool(final and final_condition and evidence.get('complete') and endpoint_reached)
    reason=evidence.get('training_stop_reason') or runstatus.get('training_stop_reason') or runstatus.get('stop_reason') or runstatus.get('reason') or runstatus.get('state','未记录')
    lines=['# Q0 固定 W96／λ=1 Medium baseline 诊断报告','',
           '本实验同时改变了容量、训练宽度与任务分布，属于探索性 baseline 修复，不能解释为单因素容量消融。每个生成 seed 代表同一训练模型的一个构型，不是独立训练复现。','',
           f'完整生成评价：{len(completed)} 个已完成节点；最终 128 图评价：{"已完成" if final else "未完成"}。',
           '未完成的任务文件保留供恢复；不从中期 32 图结果选择 best checkpoint，也不因其波动提前判定失败。','',
           '## 1. 全 MASK 与高 MASK 的方向偏差','',
           '| 诊断节点 | 裁剪数 | 全 MASK 平均正概率 | 位置平均绝对偏差 | 高 MASK 平均绝对翻转偏差 |','|---|---:|---:|---:|---:|']
    for p,s in conditions:
        high=[r['flip_abs_mean'] for r in s['per_time'] if r['sampled_t']>=.95 and r['flip_abs_mean'] is not None]
        a=s['allmask'];lines.append(f"| {_condition_label(p)} | {s['n_crops']} | {a['mean_p_plus']:.6f} | {a['mean_abs_p_minus_half']:.6f} | {np.mean(high):.6f} |")
    lines+=['','工程参考线：全 MASK 正概率偏差 0.005，高 MASK 平均绝对翻转偏差约 0.01；它们不是统一科学验收标准。全 MASK 原始 logit 差图保存在对应 JSON，未从舍入后的概率反推。','',
            '## 2. 单自旋响应与局部条件能力','',
            '单自旋图使用相同的整数位移和固定可见点几何权重与 MC 比较；自然时间与首个非全 MASK 日程时间分别保留。双自旋仅在最终诊断执行，三项 MC 关联共同重采样，异常比值不裁剪。','']
    for image in diagnostic_figures:lines.extend([f'![条件诊断与工程参考线]({image})',''])
    for p,s in conditions:
        lines.append(f"- [{_condition_label(p)} 条件诊断]({p.relative_to(root).as_posix()})：按时间先在构型内汇总，再跨构型等权；Gibbs 按邻居和分组并给出实际样本数。")
        lines.append(f"  单自旋主区间误差（两种时间）：{[r['main'] for r in s['probes']['single_relative_errors']]}。局部 Gibbs MAE：{s['gibbs_by_neighbor_sum']}。")
    lines+=['','单自旋主区间约 10% 与 Gibbs MAE 约 0.02 仅为工程目标；不能用低 MASK 的局部准确代替联合分布评价。','',
            '## 3. 磁化、涨落、能量与完整关联','',
            '| 节点 | 图数 | mean M | mean abs M | mean M² | 能量 | Binder | G主误差 | G远距误差 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p,s in completed:
        m=s['metrics'];lines.append(f"| {p.parent.name} | {s['generation_count']} | {m['mean_M']:.5f} | {m['mean_abs_M']:.5f} | {m['mean_M2']:.5f} | {m['energy_mean']:.5f} | {m['Binder']:.5f} | {m['G_raw_main_relative_error']:.5f} | {m['G_raw_far_relative_error']:.5f} |")
    for p,s in completed:
        rel=p.parent.relative_to(root).as_posix()
        lines+=['',f'### {p.parent.name}：{s["split"]} 参考', '',f'![原始与连通关联]({rel}/figures/correlations.png)',
                '',f'![磁化及能量经验分布]({rel}/figures/distributions.png)','',f'![固定前八个构型]({rel}/figures/fixed_first8_samples.png)',
                '',f'![生成过程]({rel}/figures/generation_trajectories.png)','',f'![工程目标线]({rel}/figures/engineering_G_lines.png)','',
                f'生成 {s["generation_count"]} 图，参考 {s["reference_count"]} 图。原始关联使用上游开放窗口、有效点对加权的径向分箱。能量全同号为 −2；不跨裁剪边界。',
                f'95% 区间使用 {s["uncertainty"]["repeats"]} 次重抽样；MC 块长 {s["uncertainty"]["block_rule"]["block_length"]}，区间可靠性标记：{s["uncertainty"]["block_rule"]["interval_reliable"]}。',
                f'[完整标量、分布距离、区间和 MC–MC({s["generation_count"]},{s["generation_count"]}) 校准]({rel}/summary.json)。MC–MC(n,n) 不是模型对全部 2,048 参考比较的精确零假设分布。']
    lines+=['','所有区间反映当前固定训练模型的生成变动及 MC 参考不确定性，不包含重新训练模型的变动。均值磁化区间包含零不证明 |E[M]|<0.05；有限裁剪 Binder 不与周期晶格普适值直接等同。','',
            '## 4. 条件诊断与联合生成是否脱节','',
            '需并列比较前述条件诊断和完整物理统计：若方向偏差下降而磁化幅度、二阶矩、能量或关联仍异常，应归为部分修复；只有条件能力与多项联合统计同步改善，才构成有希望的 baseline 候选。关键条件或联合统计仍有大偏差时属于明显失败。','',
            (f'当前结果类型：**预算内未完成**（规格中的未完成类别）；实际更新 {actual}／锁定更新 {locked}，最终评价完整性 {bool(evidence.get("complete"))}。真实停止或当前状态原因：`{reason}`。此类别不自动意味着计算预算耗尽；数据质量失败、数值错误或人工中断必须按记录的真实原因解释。不能据已完成子集宣告整体成功。' if not protocol_complete else
             '最终固定模型的结果已保存。结论须据方向偏差、条件响应及多项联合统计共同判读为“有希望的 baseline 候选”“部分修复”或“明显失败”，不能由单一工程目标线自动替代科学判断。'),'',
            f'运行状态记录：`{runstatus.get("state","未提供")}`；实际更新数和锁定更新数应结合 [运行状态](status.json) 与 [预算锁定](configs/budget_lock.json) 核对。若实际未达到锁定更新数，最终报告类型应保留“预算内未完成”。','']
    content='\n'.join(lines);report=root/'REPORT_ZH.md';previous=None
    if report.exists() and report.read_text(encoding='utf8')!=content:
        previous=root/'reports'/f'REPORT_ZH.{sha256(report)[:16]}.md';previous.parent.mkdir(exist_ok=True)
        if not previous.exists():previous.write_bytes(report.read_bytes())
    if not report.exists() or report.read_text(encoding='utf8')!=content:
        temp=report.with_suffix('.md.tmp');temp.write_text(content,encoding='utf8');os.replace(temp,report)
    result={'report':str(report),'complete_generation_nodes':len(completed),'final_generation_complete':final is not None,
            'conditional_nodes':len(conditions),'protocol_complete':protocol_complete,'actual_updates':actual,'locked_updates':locked,
            'stop_reason':reason,'previous_report_preserved':str(previous) if previous else None}
    _emit(progress,'summary_written',**result);return result


def summarize(run_dir,cfg,progress=None):
    with preserve_rng():
        return _summarize_impl(run_dir,cfg,progress)
