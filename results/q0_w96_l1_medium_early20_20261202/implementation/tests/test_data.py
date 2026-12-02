"""Data-contract tests use synthetic tiny arrays, never the formal L512 run."""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pytest

from critical_ising.diagnostics import integrated_autocorrelation_time, split_rhat
from critical_ising.observables import correlation_and_structure, thermodynamic_summary
from critical_ising.stage1_data import inspect_parent_source
from q0 import data
from q0.common import atomic_json, canonical_hash, sha256

REPO = Path(__file__).resolve().parents[2]


def _config():
    return json.loads((REPO/'q0_w96_l1_medium_early20/configs/q0.json').read_text())


def _synthetic_samples(seed=1, n=24, width=16):
    return (2*np.random.default_rng(seed).integers(0,2,size=(n,width,width))-1).astype(np.int8)


def _sampler(n):
    return dict(fixed_cluster_steps_per_gap=3, production_cluster_flips=3*n,
                mean_cluster_size=2.0, initial_state='random')


def _sleep_worker(job):
    Path(job['staging_dir']).mkdir(parents=True,exist_ok=True)
    (Path(job['staging_dir'])/'started.txt').write_text('synthetic worker; no MC')
    time.sleep(30)


def test_expanded_configs_and_chain_seeds_are_fixed_and_disjoint():
    cfg=_config(); configs=data._stage0_configs(cfg,REPO)
    seeds=[]
    for split,(nchains,base) in data.SPLIT_SPECS.items():
        assert configs[split]['n_chains']==nchains
        assert configs[split]['n_samples_per_chain']==512
        for chain in range(nchains):
            expected=int(np.random.SeedSequence([base,0,512,chain]).generate_state(1,dtype=np.uint32)[0])
            assert data._chain_seed(base,512,chain)==expected
            seeds.append(expected)
    assert len(seeds)==16 and len(set(seeds))==16
    cfg['data']['minimum_train_slow_ess']=999
    with pytest.raises(ValueError,match='cannot be lowered'):
        data._stage0_configs(cfg,REPO)


@pytest.mark.parametrize('kind',['illegal','identical','constant_energy'])
def test_degenerate_or_illegal_chains_rejected_before_iat(kind):
    samples=_synthetic_samples()
    if kind=='illegal':
        samples[0,0,0]=0
    elif kind=='identical':
        samples[:]=samples[0]
    else:
        # Different configurations can still have completely constant slow
        # variables: global flips alone are not evidence of mixing.
        samples[:]=samples[0]
        samples[1::2]*=-1
    assert integrated_autocorrelation_time(np.ones(24))['ess']==24
    with pytest.raises(data.DataQualityError,match='Illegal|Degenerate'):
        data._slow_series(samples)


def test_all_five_slow_variables_use_original_iat_and_fixed_gap_gate():
    samples=_synthetic_samples(); config={'sizes':[16],'fft_batch_size':8}
    row,series,_,_=data._chain_statistics(samples,config,0,11,_sampler(len(samples)))
    for name in data.SLOW:
        expected=integrated_autocorrelation_time(series[name])
        assert row[name+'_ess']==expected['ess']
        assert row[name+'_statistical_inefficiency']==expected['statistical_inefficiency']
    assert row['conservative_slow_ess']==min(row[name+'_ess'] for name in data.SLOW)
    broken=_sampler(len(samples)); broken['production_cluster_flips']+=1
    with pytest.raises(data.DataQualityError,match='fixed production interval'):
        data._chain_statistics(samples,config,0,11,broken)


def test_streaming_pool_aggregation_preserves_stage0_identities_and_warnings(tmp_path):
    config=dict(sizes=[16],fft_batch_size=8,output_dir='outputs/synthetic',
                eta_fit_r_min=2,eta_fit_r_max_fraction=.25)
    arrays=[_synthetic_samples(seed) for seed in (11,12)]
    dirs=[]; series=[]
    for chain,samples in enumerate(arrays):
        folder=tmp_path/f'chain{chain}'; folder.mkdir(); dirs.append(folder)
        row,values,corr,cal=data._chain_statistics(samples,config,chain,chain+10,_sampler(len(samples)))
        atomic_json(folder/'metrics.json',row); atomic_json(folder/'local_gibbs.json',cal)
        np.savez(folder/'series.npz',**values); np.savez(folder/'observables.npz',**corr)
        series.append(values)
    result=data._aggregate_split(tmp_path,config,dirs,None)
    pooled=np.concatenate(arrays); expected=thermodynamic_summary(pooled,data.BETA)
    summary=result['summary']; corr=correlation_and_structure(pooled,batch_size=8)
    for key in ('energy_mean','magnetization_mean','abs_magnetization_mean','binder_u4','susceptibility'):
        assert summary[key]==pytest.approx(expected[key],abs=1e-13)
    assert summary['s_zero']==pytest.approx(corr['s_zero'],abs=1e-13)
    assert summary['structure_sum_rule']==pytest.approx(1.,abs=1e-13)
    assert summary['energy_correlation_error']<1e-13
    assert summary['energy_split_rhat']==split_rhat([s['energy'] for s in series])
    # Random independent spins are not critical Ising data. Original physics
    # warnings must block even when the implementation identities all pass.
    assert result['validation']['hard_checks_passed']
    assert not result['validation']['research_quality_warnings_passed']
    assert not result['validation']['passed']
    assert any(not c['passed'] and c['level']=='warning' for c in result['validation']['checks'])


def test_published_artifacts_are_immutable_and_chain_tamper_is_detected(tmp_path):
    artifact=tmp_path/'immutable.json'
    data._json_once(artifact,{'answer':1}); before=sha256(artifact)
    data._json_once(artifact,{'answer':1})
    with pytest.raises(FileExistsError,match='overwrite'):
        data._json_once(artifact,{'answer':2})
    assert sha256(artifact)==before
    bank=tmp_path/'immutable.npz'
    data._npz_once(bank,spins=np.array([-1,1],dtype=np.int8))
    bank_hash=sha256(bank)
    data._npz_once(bank,spins=np.array([-1,1],dtype=np.int8))
    with pytest.raises(FileExistsError,match='contents differ'):
        data._npz_once(bank,spins=np.array([-1,1],dtype=np.int16))
    assert sha256(bank)==bank_hash
    config={'fixed':'yes'}; complete=dict(status='complete',split='train',chain=0,seed=12,
        config_sha256=canonical_hash(config),files={'immutable.json':before})
    atomic_json(tmp_path/'complete.json',complete)
    data._verify_chain(tmp_path,config,'train',0,12)
    artifact.write_text('tampered')
    with pytest.raises(ValueError,match='hash mismatch'):
        data._verify_chain(tmp_path,config,'train',0,12)


def test_deadline_stops_workers_and_preserves_completed_evidence(tmp_path):
    completed=tmp_path/'completed'; completed.mkdir(); (completed/'evidence').write_text('keep')
    original_pids={p.pid for p in mp.active_children()}
    job=dict(split='train',chain=0,seed=123,staging_dir=str(tmp_path/'partial'))
    started=time.time()
    with pytest.raises(data.PreparationDeadlineExceeded):
        data._run_jobs([job],1,started+.25,tmp_path/'progress.json',target=_sleep_worker)
    assert time.time()-started<6
    assert (completed/'evidence').read_text()=='keep'
    progress=json.loads((tmp_path/'progress.json').read_text())
    assert progress['status']=='interrupted'
    assert progress['interrupted'][0]['seed']==123
    assert {p.pid for p in mp.active_children()} <= original_pids


def test_load_refuses_unpassed_or_tampered_manifest(tmp_path):
    path=tmp_path/'manifests/data_manifest.json'
    atomic_json(path,{'status':'rejected','quality_passed':False})
    with pytest.raises(data.DataQualityError):
        data.load_sources(tmp_path)
    (tmp_path/'artifact').write_text('wrong')
    atomic_json(path,dict(status='complete',quality_passed=True,minimum_train_slow_ess=1000,
                         training_conservative_slow_ess=1001,files={'artifact':'0'*64}))
    with pytest.raises(ValueError,match='hash mismatch'):
        data.load_sources(tmp_path)


def test_path_escape_is_rejected(tmp_path):
    with pytest.raises(ValueError,match='escapes'):
        data._inside(tmp_path,'../outside')


def test_tiny_original_sampler_worker_publishes_complete_chain_without_overwrite(tmp_path):
    # This tiny L8 unit instance is not a formal parent-data run.
    config=dict(sizes=[8],n_samples_per_chain=16,adaptation_sweeps=1.,
                pilot_cluster_steps=16,pilot_rounds=1,burnin_sweeps=1.,
                sweeps_between_samples=1.,fft_batch_size=4)
    final=tmp_path/'complete'; pending=tmp_path/'partial'
    job=dict(config=config,split='train',chain=0,seed=17,final_dir=str(final),
             staging_dir=str(pending),deadline=time.time()+30)
    data._chain_worker(job)
    assert final.is_dir() and not pending.exists()
    record=data._verify_chain(final,config,'train',0,17)
    assert len(record['spins_sha256'])==64
    sampler=json.loads((final/'sampler.json').read_text())
    assert sampler['production_cluster_flips']==16*sampler['fixed_cluster_steps_per_gap']
    with np.load(final/'parents.npz') as z:
        assert z['spins'].shape==(16,8,8)
        assert set(np.unique(z['spins']))=={-1,1}
    original_hash=sha256(final/'parents.npz')
    # Attempting to republish the same chain cannot silently replace its data.
    job['staging_dir']=str(tmp_path/'retry')
    with pytest.raises(FileExistsError,match='Completed chain already exists'):
        data._chain_worker(job)
    assert sha256(final/'parents.npz')==original_hash


def test_frozen_banks_balance_counts_full_masks_provenance_and_private_rngs(tmp_path):
    torch=pytest.importorskip('torch')
    sources={}
    for split,seedbase in (('val',100),('test',200)):
        sources[split]=[]
        for chain in range(4):
            path=tmp_path/f'{split}_{chain}.npz'
            np.savez(path,spins=_synthetic_samples(seedbase+chain,n=16),
                     beta=data.BETA,length=16,chain=chain,seed=seedbase+chain)
            sources[split].append(inspect_parent_source(path,source_run=split,split=split))
    quality={split:{'chain_g_max':[1.,2.,3.,4.]} for split in sources}
    seeds={'streams':{'validation':1234}}
    torch_state=torch.get_rng_state().clone()
    np_state=np.random.get_state()
    banks=data.freeze_banks(tmp_path,sources,seeds,quality,width=8)
    assert torch.equal(torch_state,torch.get_rng_state())
    assert np.array_equal(np_state[1],np.random.get_state()[1])
    with np.load(tmp_path/banks['objective_val']['path'],allow_pickle=False) as z:
        assert z['clean_tokens'].shape==(65,8,8)
        assert (z['task_kind']=='ordinary').sum()==52
        assert (z['task_kind']=='early').sum()==13
        assert np.array_equal(z['early_index'][52:],np.arange(13))
        assert z['times'][52]==1.
        assert z['masks'][52].all() and (z['masked_tokens'][52]==2).all()
        assert (z['times'][:52]>=.2).all() and (z['times'][:52]<1).all()
    for split,count in (('val',16),('test',32)):
        with np.load(tmp_path/banks[f'conditional_{split}']['path']) as z:
            assert z['masks'].shape==(count,10,8,8)
            assert np.array_equal(z['times'],data.T_GRID)
            assert np.array_equal(np.unique(z['chain_ids'],return_counts=True)[1],np.full(4,count//4))
        with np.load(tmp_path/banks[f'reference_{split}']['path']) as z:
            assert z['spins'].shape==(64,8,8)
            assert not z['spin_flipped'].any() and not z['d4_index'].any()
            assert np.array_equal(z['g_chain_ids'],np.arange(4))
            for chain in range(4):
                assert np.array_equal(z['ordinals'][z['chain_ids']==chain],np.arange(16))
    # A repeat checks the actual existing arrays rather than regenerating or
    # replacing an NPZ whose ZIP metadata might have another timestamp.
    again=data.freeze_banks(tmp_path,sources,seeds,quality,width=8)
    assert banks==again
