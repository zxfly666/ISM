"""Fixed Stage-0 parent pools, strict quality gates, and frozen Q0 banks.

Independent chains run in separate processes. Each process calls the original
Wolff sampler unchanged, including its fixed production cluster-step interval.
Completed chain directories and banks are immutable. A deadline can interrupt an
unfinished chain, but never replaces a completed chain or silently changes seeds.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import uuid
from typing import Any

import numpy as np

from critical_ising.diagnostics import (
    build_validation_report, integrated_autocorrelation_time, split_rhat,
    summarize_independent_chains,
)
from critical_ising.observables import (
    correlation_and_structure, energy_per_spin, fit_eta,
    local_gibbs_calibration, low_mode_structure_series, radial_average,
)
from critical_ising.stage1_data import (
    ParentPool, ParentSource, assert_disjoint_splits, inspect_parent_source,
)
from critical_ising.wolff import simulate_wolff_chain

from .common import atomic_json, canonical_hash, json_safe, read_json, sha256

BETA = 0.44068679350977147
WIDTH = 96
SPLITS = ('train', 'val', 'test')
SPLIT_SPECS = {'train': (8, 2026080101), 'val': (4, 2026080102), 'test': (4, 2026080103)}
SLOW = ('energy', 'abs_m', 'm2', 'm4', 's_min')
T_GRID = np.asarray([.025, .05, .1, .2, .5, .9, .95, .99, .995, .999])
BANK_STREAMS = {
    'objective_parents': 101, 'objective_times': 102, 'objective_masks': 103,
    'conditional_val_crops': 201, 'conditional_val_masks': 202,
    'conditional_test_crops': 301, 'conditional_test_masks': 302,
    'reference_val': 401, 'reference_test': 501,
}


class DataQualityError(RuntimeError):
    """Saved evidence did not satisfy the fixed quality policy."""


class PreparationDeadlineExceeded(TimeoutError):
    """Preparation stopped at its wall-clock deadline; evidence is retained."""


def _deadline(deadline: float | None) -> None:
    if deadline is not None and time.time() >= float(deadline):
        raise PreparationDeadlineExceeded('Data preparation deadline reached; completed chains are retained.')


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Artifact path escapes run directory: {relative}')
    return path


def _publish_bytes(path: Path, value: bytes) -> None:
    """Publish atomically without replacing an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != value:
            raise FileExistsError(f'Refusing to overwrite completed artifact: {path}')
        return
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with temporary.open('xb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == 'nt':
            # Windows rename is atomic and refuses an existing destination.
            # It also works where creating hard links is not permitted.
            os.rename(temporary, path)
        else:
            os.link(temporary, path)  # Existing destination causes an error.
    finally:
        if temporary.exists():
            temporary.unlink()


def _json_once(path: Path, value: Any) -> None:
    raw = json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False,
                     indent=2, allow_nan=False).encode('utf8') + b'\n'
    _publish_bytes(path, raw)


def _csv_once(path: Path, rows: list[dict]) -> None:
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _publish_bytes(path, output.getvalue().encode('utf8'))


def _npz_once(path: Path, **arrays: Any) -> None:
    # A saved NPZ's byte timestamp is not its content identity. On resume compare
    # the arrays, then retain the existing file and its original hash unchanged.
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(arrays):
                raise FileExistsError(f'Existing NPZ schema differs: {path}')
            for name, value in arrays.items():
                previous, expected = old[name], np.asarray(value)
                if previous.dtype != expected.dtype or not np.array_equal(previous, expected):
                    raise FileExistsError(f'Existing NPZ contents differ: {path}:{name}')
        return
    output = io.BytesIO()
    np.savez_compressed(output, **arrays)
    _publish_bytes(path, output.getvalue())


def _chain_seed(base_seed: int, length: int, chain: int) -> int:
    # Exactly critical_ising.pipeline._seed_for(base_seed, beta_index=0, ...).
    return int(np.random.SeedSequence([base_seed, 0, length, chain]).generate_state(1, dtype=np.uint32)[0])


def _stage0_configs(cfg: dict, repo_root: Path) -> dict[str, dict]:
    data = cfg['data']
    if float(data['minimum_train_slow_ess']) != 1000:
        raise ValueError('The fixed train ESS gate is 1000 and cannot be lowered or changed.')
    if data['length'] != 512 or not math.isclose(float(data['beta']), BETA, abs_tol=1e-14):
        raise ValueError('Q0 requires critical L512 parents.')
    diagnostics=cfg['diagnostics']
    expected_diagnostics=dict(width=96,objective_ordinary=52,objective_early=13,
                              validation_crops=16,test_crops=32,t_grid=T_GRID.tolist())
    for name,value in expected_diagnostics.items():
        if diagnostics.get(name)!=value:
            raise ValueError(f'Frozen bank configuration mismatch: diagnostics.{name}')
    result = {}
    fixed = dict(sizes=[512], n_samples_per_chain=512, adaptation_sweeps=5.0,
                 pilot_cluster_steps=256, pilot_rounds=5, burnin_sweeps=50.0,
                 sweeps_between_samples=2.0, save_samples=True)
    for split, (chains, seed) in SPLIT_SPECS.items():
        path = _inside(repo_root, data['stage0_configs'][split])
        config = read_json(path)
        expected = dict(fixed, n_chains=chains, base_seed=seed,
                        run_name=f'stage0_l512_{split}_expanded',
                        output_dir=f'outputs/stage0_l512_{split}_expanded')
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f'Fixed Stage-0 config mismatch: {split}.{key}')
        if config['betas'] != [{'label': 'critical', 'value': BETA}]:
            raise ValueError(f'Fixed Stage-0 beta mismatch: {split}')
        result[split] = config
    return result


def _source_files(repo_root: Path, cfg: dict) -> dict[str, str]:
    paths = ['wolff.py', 'diagnostics.py', 'observables.py', 'pipeline.py',
             'stage1_data.py', 'masked_generation.py']
    names = [f'src/critical_ising/{name}' for name in paths]
    names += list(cfg['data']['stage0_configs'].values())
    names += ['q0_w96_l1_medium_early20/src/q0/data.py']
    return {name: sha256(_inside(repo_root, name)) for name in sorted(names)}


def _slow_series(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Reject degeneracy BEFORE the upstream constant-series IAT fallback."""
    samples = np.asarray(samples)
    if samples.ndim != 3 or samples.shape[1] != samples.shape[2] or len(samples) < 8:
        raise DataQualityError('A chain must contain >=8 square configurations.')
    if not np.issubdtype(samples.dtype, np.signedinteger):
        raise DataQualityError('Parent spins must have a signed integer dtype.')
    if not np.all((samples == -1) | (samples == 1)):
        raise DataQualityError('Illegal parent spins: only -1 and +1 are valid.')
    if all(np.array_equal(frame, samples[0]) for frame in samples[1:]):
        raise DataQualityError('Degenerate chain: all configurations are identical.')
    magnetization = samples.mean(axis=(1, 2), dtype=np.float64)
    series = dict(energy=energy_per_spin(samples), magnetization=magnetization,
                  abs_m=np.abs(magnetization), m2=magnetization**2,
                  m4=magnetization**4)
    # Batch to avoid the original function's float64 copy of a full L512 chain.
    series['s_min'] = np.concatenate([low_mode_structure_series(samples[i:i+16])
                                      for i in range(0, len(samples), 16)])
    for name in SLOW:
        if not np.isfinite(series[name]).all():
            raise DataQualityError(f'Nonfinite slow-variable series: {name}')
        if np.ptp(series[name]) == 0:
            raise DataQualityError(f'Degenerate constant slow-variable series: {name}')
    return series


def _chain_statistics(samples: np.ndarray, config: dict, chain: int,
                      seed: int, sampler: dict) -> tuple[dict, dict, dict, list]:
    series = _slow_series(samples)
    m = series['magnetization']
    length = int(config['sizes'][0])
    row = dict(beta_label='critical', beta=BETA, length=length, chain=chain,
               seed=seed, n_samples=len(samples), energy_mean=float(series['energy'].mean()),
               energy_sd=float(series['energy'].std(ddof=1)),
               magnetization_mean=float(m.mean()), abs_magnetization_mean=float(abs(m).mean()),
               binder_u4=float(1-(m**4).mean()/(3*(m**2).mean()**2)),
               susceptibility=float(BETA*length**2*((m*m).mean()-m.mean()**2)))
    diagnostics = {}
    for name in SLOW:
        diagnostic = integrated_autocorrelation_time(series[name])
        if not all(np.isfinite(diagnostic[k]) and diagnostic[k] > 0
                   for k in ('ess', 'statistical_inefficiency', 'tau_int')):
            raise DataQualityError(f'Invalid IAT/ESS estimate: chain {chain}, {name}')
        diagnostics[name] = diagnostic
        row[f'{name}_ess'] = diagnostic['ess']
        row[f'{name}_tau_int'] = diagnostic['tau_int']
        row[f'{name}_statistical_inefficiency'] = diagnostic['statistical_inefficiency']
    row['conservative_slow_ess'] = min(row[f'{name}_ess'] for name in SLOW)
    row['g_max'] = max(row[f'{name}_statistical_inefficiency'] for name in SLOW)
    row.update(sampler)
    if int(sampler['production_cluster_flips']) != int(sampler['fixed_cluster_steps_per_gap'])*len(samples):
        raise DataQualityError('Sampler did not preserve its fixed production interval.')
    correlation = correlation_and_structure(samples, batch_size=int(config['fft_batch_size']))
    calibration = local_gibbs_calibration(samples, BETA)
    return row, series, correlation, calibration


def _chain_worker(job: dict) -> None:
    """Process entrypoint; a whole chain directory is the publication unit."""
    final = Path(job['final_dir'])
    staging = Path(job['staging_dir'])
    if final.exists():
        raise FileExistsError(f'Completed chain already exists: {final}')
    staging.mkdir(parents=True, exist_ok=False)
    atomic_json(staging/'attempt.json', dict(job, pid=os.getpid(), started_unix=time.time()))
    try:
        config = job['config']; chain = int(job['chain']); seed = int(job['seed'])
        _deadline(job['deadline'])
        samples, sampler = simulate_wolff_chain(
            length=int(config['sizes'][0]), beta=BETA,
            burnin_sweeps=float(config['burnin_sweeps']),
            sweeps_between_samples=float(config['sweeps_between_samples']),
            n_samples=int(config['n_samples_per_chain']), seed=seed,
            adaptation_sweeps=float(config['adaptation_sweeps']),
            pilot_cluster_steps=int(config['pilot_cluster_steps']),
            pilot_rounds=int(config['pilot_rounds']),
            initial_state=('plus', 'minus', 'random', 'random')[chain % 4])
        # Save completed sampler evidence before any quality gate can reject it.
        np.savez_compressed(staging/'parents.npz', spins=samples, beta=np.array(BETA),
                            length=np.array(config['sizes'][0]), chain=np.array(chain),
                            seed=np.array(seed, dtype=np.uint32))
        atomic_json(staging/'sampler.json', sampler)
        _deadline(job['deadline'])
        row, series, corr, calibration = _chain_statistics(samples, config, chain, seed, sampler)
        np.savez_compressed(staging/'series.npz', ordinal=np.arange(len(samples)), **series)
        np.savez_compressed(staging/'observables.npz', **corr)
        atomic_json(staging/'metrics.json', row)
        atomic_json(staging/'local_gibbs.json', calibration)
        _csv_once(staging/'series.csv', [dict(ordinal=i, **{k:float(v[i]) for k,v in series.items()})
                                       for i in range(len(samples))])
        files = {p.name:sha256(p) for p in sorted(staging.iterdir()) if p.name != 'attempt.json'}
        atomic_json(staging/'complete.json', dict(status='complete', split=job['split'],
                    chain=chain, seed=seed, config_sha256=canonical_hash(config), files=files,
                    spins_sha256=hashlib.sha256(memoryview(samples).cast('B')).hexdigest()))
        _deadline(job['deadline'])
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(f'Completed chain already exists: {final}')
        os.rename(staging, final)
    except BaseException as error:
        atomic_json(staging/'failure.json', dict(error=type(error).__name__, message=str(error),
                    traceback=traceback.format_exc(), failed_unix=time.time()))
        raise


def _verify_chain(path: Path, config: dict, split: str, chain: int, seed: int) -> dict:
    record = read_json(path/'complete.json')
    expected = (split, chain, seed, canonical_hash(config))
    actual = tuple(record.get(k) for k in ('split', 'chain', 'seed', 'config_sha256'))
    if record.get('status') != 'complete' or actual != expected:
        raise ValueError(f'Completed chain identity mismatch: {path}')
    for name, digest in record['files'].items():
        if sha256(_inside(path, name)) != digest:
            raise ValueError(f'Completed chain file hash mismatch: {path/name}')
    return record


def _run_jobs(jobs: list[dict], workers: int, deadline: float | None,
              progress_path: Path, *, target=_chain_worker) -> None:
    """Bounded scheduler that does not wait indefinitely for running futures."""
    context = mp.get_context('spawn')
    waiting = list(jobs); active: list[tuple[Any, dict]] = []; completed = []
    try:
        while waiting or active:
            _deadline(deadline)
            while waiting and len(active) < workers:
                job = waiting.pop(0)
                process = context.Process(target=target, args=(job,))
                process.start(); active.append((process, job))
            still_running = []
            for process, job in active:
                if process.is_alive():
                    still_running.append((process, job))
                else:
                    process.join(timeout=1)
                    if process.exitcode != 0:
                        raise DataQualityError(f'Chain worker failed ({job["split"]}/{job["chain"]}); '
                                               f'evidence retained in {job["staging_dir"]}')
                    completed.append({'split':job['split'], 'chain':job['chain'], 'seed':job['seed']})
            active = still_running
            atomic_json(progress_path, dict(status='generating', completed=completed,
                        active=[dict(split=j['split'], chain=j['chain'], seed=j['seed']) for _,j in active],
                        waiting=len(waiting)))
            if active:
                time.sleep(min(.25, max(0., deadline-time.time())) if deadline else .25)
    except BaseException as error:
        interrupted = []
        for process, job in active:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive() and hasattr(process, 'kill'):
                process.kill(); process.join(timeout=2)
            interrupted.append(dict(split=job['split'], chain=job['chain'], seed=job['seed'],
                                    staging_dir=job['staging_dir'], exitcode=process.exitcode))
        atomic_json(progress_path, dict(status='interrupted', error=type(error).__name__,
                    message=str(error), completed=completed, interrupted=interrupted,
                    waiting=[dict(split=j['split'], chain=j['chain'], seed=j['seed']) for j in waiting]))
        raise


def _aggregate_split(run_dir: Path, config: dict, chain_dirs: list[Path],
                     deadline: float | None) -> dict:
    """Same Stage-0 pool observables, computed from complete chain statistics."""
    _deadline(deadline)
    rows = [read_json(path/'metrics.json') for path in chain_dirs]
    series = []
    for path in chain_dirs:
        _deadline(deadline)
        with np.load(path/'series.npz', allow_pickle=False) as z:
            series.append({name:z[name] for name in (*SLOW, 'magnetization')})
    length = int(config['sizes'][0]); n = sum(int(row['n_samples']) for row in rows)
    structure = np.zeros((length, length), np.float64)
    for path, row in zip(chain_dirs, rows):
        _deadline(deadline)
        with np.load(path/'observables.npz', allow_pickle=False) as z:
            structure += z['structure_factor'] * (int(row['n_samples'])/n)
    corr2 = np.fft.ifft2(structure).real
    radii, raw, radial_counts = radial_average(corr2)
    m = np.concatenate([s['magnetization'] for s in series]); e = np.concatenate([s['energy'] for s in series])
    s_zero = float(structure[0,0]); s_min = float(np.mean([structure[1,0],structure[-1,0],structure[0,1],structure[0,-1]]))
    ratio = s_zero/s_min-1 if s_min > 0 else float('nan')
    xi = math.sqrt(ratio)/(2*math.sin(math.pi/length)) if np.isfinite(ratio) and ratio > 0 else float('nan')
    total_clusters = sum(int(row['production_cluster_flips']) for row in rows)
    mean_cluster = sum(row['mean_cluster_size']*row['production_cluster_flips'] for row in rows)/total_clusters
    summary = dict(condition_key=f'critical_L{length}', beta_label='critical', beta=BETA,
                   length=length, n_chains=len(rows), n_samples_total=n, energy_mean=float(e.mean()),
                   energy_chain_se=summarize_independent_chains([r['energy_mean'] for r in rows])['se'],
                   magnetization_mean=float(m.mean()), abs_magnetization_mean=float(abs(m).mean()),
                   abs_magnetization_chain_se=summarize_independent_chains([r['abs_magnetization_mean'] for r in rows])['se'],
                   binder_u4=float(1-(m**4).mean()/(3*(m*m).mean()**2)),
                   susceptibility=float(BETA*length**2*((m*m).mean()-m.mean()**2)),
                   xi_second_moment=xi, xi_over_l=xi/length, s_zero=s_zero, s_min=s_min,
                   structure_sum_rule=float(structure.sum()/length**2),
                   energy_correlation_error=abs(float(e.mean()+corr2[1,0]+corr2[0,1])),
                   s_zero_identity_error=abs(float(s_zero-length**2*(m*m).mean())),
                   g_zero=float(raw[0]), min_chain_ess=min(r['conservative_slow_ess'] for r in rows),
                   energy_split_rhat=split_rhat([s['energy'] for s in series]),
                   abs_m_split_rhat=split_rhat([s['abs_m'] for s in series]),
                   mean_cluster_size=mean_cluster,
                   cluster_s_zero_relative_error=abs(mean_cluster-s_zero)/max(abs(s_zero),np.finfo(float).tiny))
    summary.update(fit_eta(radii, raw, int(config['eta_fit_r_min']),
                          max(int(config['eta_fit_r_min'])+2, int(length*config['eta_fit_r_max_fraction']))))
    calibrations = [read_json(path/'local_gibbs.json') for path in chain_dirs]
    calibration = []
    for index in range(5):
        count = sum(int(c[index]['count']) for c in calibrations)
        positive = sum(round(c[index]['count']*c[index]['empirical_p_plus']) for c in calibrations if c[index]['count'])
        exact = float(calibrations[0][index]['exact_p_plus'])
        empirical = positive/count if count else float('nan')
        calibration.append(dict(neighbor_sum=calibrations[0][index]['neighbor_sum'], count=float(count),
                                empirical_p_plus=empirical, exact_p_plus=exact,
                                absolute_error=abs(empirical-exact),
                                binomial_se=math.sqrt(empirical*(1-empirical)/count) if count else float('nan')))
    validation = build_validation_report([summary], {summary['condition_key']:calibration})
    validation['policy'] = 'Every original hard check and warning must pass; no automatic warning waiver.'
    validation['passed'] = bool(validation['hard_checks_passed'] and validation['research_quality_warnings_passed'])
    validation['constant_series_rejected_before_IAT'] = True
    base = run_dir/config['output_dir']
    _csv_once(base/'tables/chain_metrics.csv', rows)
    _csv_once(base/'tables/condition_summary.csv', [summary])
    _csv_once(base/f'tables/local_gibbs_critical_L{length}.csv', calibration)
    _npz_once(base/f'observables/critical_L{length}.npz', r=radii, correlation_raw=raw,
              correlation_connected=raw-m.mean()**2, radial_counts=radial_counts,
              structure_factor=structure, correlation_2d=corr2)
    _json_once(base/'validation_report.json', validation)
    return dict(summary=json_safe(summary), validation=validation,
                conservative_slow_ess=float(sum(r['conservative_slow_ess'] for r in rows)),
                chain_g_max=[float(r['g_max']) for r in rows])


def _bank_seeds(seed_manifest: dict) -> dict[str, int]:
    root = int(seed_manifest['streams']['validation'])
    return {name:int(np.random.SeedSequence([root, sid]).generate_state(1,dtype=np.uint32)[0])
            for name,sid in BANK_STREAMS.items()}


def _crop_metadata(batch, sources: list[ParentSource]) -> dict[str, np.ndarray]:
    by_key = {source.source_key:source for source in sources}
    return dict(chain_ids=np.asarray([by_key[key].chain for key in batch.source_keys]),
                parent_ids=batch.parent_indices, ordinals=batch.parent_indices,
                crop_xy=np.stack([batch.top,batch.left],axis=1),
                d4_index=batch.d4_index, spin_flipped=batch.spin_flipped,
                source_keys=np.asarray(batch.source_keys), split_keys=np.asarray(batch.split_keys))


def _corrupt(clean: np.ndarray, times: np.ndarray, seed: int) -> tuple[np.ndarray,np.ndarray]:
    import torch
    from critical_ising.masked_generation import corrupt_tokens
    generator = torch.Generator(device='cpu').manual_seed(seed)
    masked, masks = corrupt_tokens(torch.as_tensor(clean.astype(np.int64)),
                                  torch.as_tensor(times,dtype=torch.float32),
                                  force_all_mask_probability=0., ensure_at_least_one=False,
                                  generator=generator)
    return masked.numpy().astype(np.uint8), masks.numpy()


def freeze_banks(run_dir: Path, sources: dict[str,list[ParentSource]],
                 seed_manifest: dict, quality: dict, *, width: int = WIDTH,
                 deadline: float | None = None) -> dict:
    """Freeze all evaluation inputs using private RNGs, never the train pool."""
    run_dir=Path(run_dir); seeds=_bank_seeds(seed_manifest); banks={}
    def save(name, **arrays):
        _deadline(deadline)
        path=run_dir/'banks'/f'{name}.npz'; _npz_once(path,**arrays)
        banks[name]=dict(path=path.relative_to(run_dir).as_posix(),sha256=sha256(path))
    pool=ParentPool(sources['val'],seed=seeds['objective_parents'],augment_d4=True,global_spin_flip=True)
    batch=pool.sample_batch(batch_size=65,crop_size=width)
    times=np.concatenate([np.random.default_rng(seeds['objective_times']).uniform(.2,1.,52),
                          np.cos(np.pi*np.arange(13)/128)])
    times[52]=1.0
    masked,masks=_corrupt(batch.tokens,times,seeds['objective_masks'])
    save('objective_val',clean_tokens=batch.tokens.astype(np.uint8),masked_tokens=masked,masks=masks,times=times,
         task_kind=np.asarray(['ordinary']*52+['early']*13),early_index=np.r_[np.full(52,-1),np.arange(13)],
         **_crop_metadata(batch,sources['val']))
    pool.clear_cache()
    for split,count in (('val',16),('test',32)):
        _deadline(deadline)
        pool=ParentPool(sources[split],seed=seeds[f'conditional_{split}_crops'])
        batch=pool.fixed_evaluation_crops(crop_size=width,seed=seeds[f'conditional_{split}_crops'],
                                         max_parents=count,augment_d4=False,global_spin_flip=False)
        if len(batch)!=count or not np.all(np.unique(_crop_metadata(batch,sources[split])['chain_ids'],return_counts=True)[1] == count//len(sources[split])):
            raise ValueError('Conditional bank cannot supply the required balanced crop count.')
        clean=np.repeat(batch.tokens,len(T_GRID),axis=0)
        _,masks=_corrupt(clean,np.tile(T_GRID,count),seeds[f'conditional_{split}_masks'])
        save(f'conditional_{split}',clean_tokens=batch.tokens.astype(np.uint8),
             masks=masks.reshape(count,len(T_GRID),width,width),times=T_GRID,
             **_crop_metadata(batch,sources[split]))
        pool.clear_cache()
        pool=ParentPool(sources[split],seed=seeds[f'reference_{split}'])
        batch=pool.fixed_evaluation_crops(crop_size=width,seed=seeds[f'reference_{split}'],
                                         augment_d4=False,global_spin_flip=False)
        save(f'reference_{split}',spins=2*batch.tokens.astype(np.int8)-1,
             g_max=np.asarray(quality[split]['chain_g_max'],np.float64),
             g_chain_ids=np.asarray([s.chain for s in sources[split]]),
             g_provenance=np.asarray('Complete L512 parent-chain maximum over energy, abs_m, m2, m4, Smin'),
             **_crop_metadata(batch,sources[split]))
        pool.clear_cache()
    _json_once(run_dir/'banks/seed_manifest.json',dict(parent_stream='validation',streams=seeds,
                derivation='SeedSequence([streams.validation, stable bank stream ID])',stream_ids=BANK_STREAMS))
    banks['seed_manifest']=dict(path='banks/seed_manifest.json',sha256=sha256(run_dir/'banks/seed_manifest.json'))
    return banks


def _sources_from_manifest(run_dir: Path, manifest: dict) -> dict[str,list[ParentSource]]:
    sources={split:[] for split in SPLITS}
    seen_runs=set()
    for split in SPLITS:
        split_runs={record['source_run'] for record in manifest['sources'][split]}
        if len(split_runs)!=1 or seen_runs & split_runs:
            raise ValueError('Each split must have one distinct source run.')
        seen_runs.update(split_runs)
        for record in manifest['sources'][split]:
            path=_inside(run_dir,record['path'])
            if sha256(path)!=record['sha256']:
                raise ValueError(f'Parent file hash mismatch: {path}')
            source=inspect_parent_source(path,source_run=record['source_run'],split=split)
            if (source.chain,source.seed,source.n_samples,source.length)!=(record['chain'],record['seed'],record['n_samples'],record['length']):
                raise ValueError('Parent metadata disagrees with manifest.')
            sources[split].append(source)
    assert_disjoint_splits(sources)
    return sources


def load_sources(run_dir: str | Path) -> dict[str,list[ParentSource]]:
    """Load only completed, strictly audited, hash-verified parent pools."""
    run_dir=Path(run_dir).resolve(); manifest=read_json(run_dir/'manifests/data_manifest.json')
    if manifest.get('status')!='complete' or not manifest.get('quality_passed'):
        raise DataQualityError('Training requires a complete passed data manifest.')
    if manifest.get('minimum_train_slow_ess')!=1000 or manifest.get('training_conservative_slow_ess',0)<1000:
        raise DataQualityError('Training pool does not meet the fixed ESS gate.')
    for relative,digest in manifest['files'].items():
        if sha256(_inside(run_dir,relative))!=digest:
            raise ValueError(f'Data/evaluation artifact hash mismatch: {relative}')
    expected_banks={name:f'banks/{name}.npz' for name in
                    ('objective_val','conditional_val','conditional_test','reference_val','reference_test')}
    expected_banks['seed_manifest']='banks/seed_manifest.json'
    if set(manifest.get('banks',{}))!=set(expected_banks):
        raise ValueError('Complete data manifest is missing frozen evaluation banks.')
    for name,relative in expected_banks.items():
        bank=manifest['banks'][name]
        if bank.get('path')!=relative or manifest['files'].get(relative)!=bank.get('sha256'):
            raise ValueError(f'Frozen bank identity mismatch: {name}')
    if 'manifests/data_quality.json' not in manifest['files']:
        raise ValueError('Missing hashed data quality evidence.')
    quality=read_json(run_dir/'manifests/data_quality.json')
    if quality.get('status')!='passed' or not all(quality['splits'][s]['validation']['passed'] for s in SPLITS):
        raise DataQualityError('Persisted data quality evidence is not passed.')
    if manifest.get('full_training_parent_count')!=4096:
        raise ValueError('The complete 4096-parent training pool is required.')
    sources=_sources_from_manifest(run_dir,manifest)
    for split,(nchains,base_seed) in SPLIT_SPECS.items():
        if len(sources[split])!=nchains:
            raise ValueError(f'Wrong number of {split} chains.')
        for chain,source in enumerate(sources[split]):
            if source.chain!=chain or source.seed!=_chain_seed(base_seed,512,chain) or source.n_samples!=512 or source.length!=512:
                raise ValueError(f'Unexpected fixed parent identity in {split}.')
    return sources


def prepare(run_dir: str | Path, cfg: dict, repo_root: str | Path,
            seed_manifest: dict, *, deadline: float | None = None) -> dict:
    """Prepare the fixed Q0 pools and banks; deadline is Unix wall-clock seconds.

    Completed data are reused only after config, code, seed and content checks.
    No warning is automatically waived. Failed and interrupted chain evidence is
    preserved under each run's .partial directory. No model is initialized here.
    """
    run_dir=Path(run_dir).resolve(); repo_root=Path(repo_root).resolve()
    configs=_stage0_configs(cfg,repo_root)
    identity=dict(configs=configs,validation_seed=int(seed_manifest['streams']['validation']),
                  source_files=_source_files(repo_root,cfg),width=WIDTH,minimum_train_slow_ess=1000)
    identity_hash=canonical_hash(identity)
    manifest_path=run_dir/'manifests/data_manifest.json'
    if manifest_path.exists():
        manifest=read_json(manifest_path)
        if manifest.get('identity_sha256')!=identity_hash:
            raise ValueError('Completed data config/source/seed identity changed.')
        load_sources(run_dir)
        return manifest
    _json_once(run_dir/'manifests/data_plan.json',dict(identity,identity_sha256=identity_hash))
    _deadline(deadline)
    workers=int(cfg['data'].get('workers',4))
    if workers<1:
        raise ValueError('data.workers must be positive.')
    jobs=[]; directories={split:[] for split in SPLITS}
    for split in SPLITS:
        config=configs[split]
        _json_once(run_dir/config['output_dir']/'run_config.json',config)
        for chain in range(config['n_chains']):
            seed=_chain_seed(config['base_seed'],512,chain)
            final=run_dir/config['output_dir']/'samples'/f'chain_{chain:03d}'
            directories[split].append(final)
            if final.exists():
                _verify_chain(final,config,split,chain,seed)
            else:
                staging=run_dir/config['output_dir']/'.partial'/f'chain_{chain:03d}_{uuid.uuid4().hex}'
                jobs.append(dict(config=config,split=split,chain=chain,seed=seed,
                                 final_dir=str(final),staging_dir=str(staging),deadline=deadline))
    _run_jobs(jobs,workers,deadline,run_dir/'manifests/data_progress.json')
    quality={}; sources={split:[] for split in SPLITS}; records={split:[] for split in SPLITS}; spin_hashes={}
    for split in SPLITS:
        config=configs[split]
        for chain,path in enumerate(directories[split]):
            _deadline(deadline)
            seed=_chain_seed(config['base_seed'],512,chain)
            chain_record=_verify_chain(path,config,split,chain,seed)
            spins_digest=chain_record['spins_sha256']
            if spins_digest in spin_hashes:
                raise DataQualityError(f'Duplicate chain configurations: {split}/{chain} and {spin_hashes[spins_digest]}')
            spin_hashes[spins_digest]=f'{split}/{chain}'
            source=inspect_parent_source(path/'parents.npz',source_run=config['run_name'],split=split)
            sources[split].append(source)
            records[split].append(dict(source_run=source.source_run,split=split,chain=chain,seed=seed,
                        n_samples=source.n_samples,length=source.length,
                        path=source.path.relative_to(run_dir).as_posix(),sha256=sha256(source.path)))
        quality[split]=_aggregate_split(run_dir,config,directories[split],deadline)
    assert_disjoint_splits(sources)
    train_ess=quality['train']['conservative_slow_ess']
    passed=all(q['validation']['passed'] for q in quality.values()) and train_ess>=1000
    quality_report=dict(status='passed' if passed else 'rejected',splits=quality,
                        minimum_train_slow_ess=1000,training_conservative_slow_ess=train_ess,
                        source_isolation_passed=True,full_parent_pool_used=True,
                        warning_policy='All original warnings block; no automatic seed changes, extensions, or waivers.')
    _json_once(run_dir/'manifests/data_quality.json',quality_report)
    if not passed:
        atomic_json(run_dir/'manifests/data_progress.json',dict(status='quality_rejected',
                    quality_report='manifests/data_quality.json',training_conservative_slow_ess=train_ess))
        raise DataQualityError('Data quality rejected; see manifests/data_quality.json. No automatic override.')
    banks=freeze_banks(run_dir,sources,seed_manifest,quality,deadline=deadline)
    _deadline(deadline)
    artifact_paths=[]
    for config in configs.values():
        base=run_dir/config['output_dir']
        artifact_paths.extend(p for p in base.rglob('*') if p.is_file() and '.partial' not in p.relative_to(base).parts)
    artifact_paths.extend(run_dir/record['path'] for record in banks.values())
    artifact_paths += [run_dir/'manifests/data_quality.json',run_dir/'manifests/data_plan.json']
    files={}
    for path in sorted(artifact_paths):
        _deadline(deadline)
        files[path.relative_to(run_dir).as_posix()]=sha256(path)
    manifest=dict(status='complete',quality_passed=True,identity_sha256=identity_hash,
                  sources=records,banks=banks,files=files,minimum_train_slow_ess=1000,
                  training_conservative_slow_ess=train_ess,full_training_parent_count=4096,
                  preparation='unchanged upstream Wolff; independent chain processes; fixed production intervals',
                  source_isolation='distinct source runs and independently derived unique seeds; local chain IDs may repeat across runs')
    _json_once(manifest_path,manifest)
    load_sources(run_dir)
    atomic_json(run_dir/'manifests/data_progress.json',dict(status='complete',quality_passed=True))
    return manifest
