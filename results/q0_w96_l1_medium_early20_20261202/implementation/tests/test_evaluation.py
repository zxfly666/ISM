"""Scientific and non-interference constraints for the fixed Q0 evaluator."""
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import pytest
torch = pytest.importorskip('torch')
from critical_ising.crops import open_window_correlation
from critical_ising.masked_generation import absorbing_diffusion_sample
from q0.common import atomic_json, seed_manifest, sha256
from q0.evaluation import (
    allmask, block_rule, bootstrap_statistics, chain_block_indices, conditional,
    ensemble_statistics, flip_jensen_metrics, flip_tokens, per_configuration_statistics,
    sample_with_trace, sample_with_trajectory, validation, _matched_mc_cache, _two_spin_values,
    _claim, _identity, summarize,
)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([-.3, .4]))
        self.dropout = torch.nn.Dropout(.3)
        self.calls = 0
        self.ropes = []

    def forward(self, tokens, mask_ratio, rope_scale=1.0):
        self.calls += 1; self.ropes.append(rope_scale)
        assert rope_scale == 1.0
        x = self.dropout(tokens.float())
        t = torch.as_tensor(mask_ratio, device=x.device).reshape(-1, 1, 1)
        signal = .02*x + .1*t
        return self.bias + torch.stack((-signal, signal), dim=-1)


def small_cfg():
    path = Path(__file__).resolve().parents[1]/'configs/q0.json'
    c = json.loads(path.read_text())
    c['diagnostics'].update(width=4, validation_crops=2, test_crops=2,
        t_grid=[.1,.99],single_visible_position=[2,2],
        double_visible_geometries=[[[2,1],[2,3]],[[1,2],[2,3]]])
    c['sampling']['width']=4
    c['statistics'].update(bootstrap_final=30,bootstrap_intermediate=25,r_main=[1,1],r_far=[2,2])
    return c


def snapshot(model):
    return (random.getstate(),copy.deepcopy(np.random.get_state()),torch.get_rng_state().clone(),
            [m.training for m in model.modules()],
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def assert_snapshot(before, model):
    after=snapshot(model)
    assert before[0]==after[0]
    assert before[1][0]==after[1][0] and np.array_equal(before[1][1],after[1][1])
    assert before[1][2:]==after[1][2:]
    assert torch.equal(before[2],after[2])
    assert before[3]==after[3]
    assert all(torch.equal(a,b) for a,b in zip(before[4],after[4]))


def make_banks(tmp_path):
    banks=tmp_path/'banks';banks.mkdir()
    rng=np.random.default_rng(193)
    clean=rng.integers(0,2,(65,4,4),dtype=np.uint8)
    times=np.r_[np.full(52,.5),np.cos(np.pi*np.arange(13)/128)]
    masks=rng.random(clean.shape)<times[:,None,None]
    np.savez(banks/'objective_val.npz',clean_tokens=clean,masked_tokens=np.where(masks,2,clean),
             masks=masks,times=times,task_kind=np.array(['ordinary']*52+['early']*13))
    cclean=rng.integers(0,2,(2,4,4),dtype=np.uint8)
    cmask=rng.random((2,2,4,4))<np.array([.1,.99])[None,:,None,None]
    cmask[:,0,1,1]=True
    for split in ['val','test']:
        np.savez(banks/f'conditional_{split}.npz',clean_tokens=cclean,masks=cmask,
                 times=np.array([.1,.99]),chain_ids=np.array([0,1]))
        np.savez(banks/f'reference_{split}.npz',spins=2*rng.integers(0,2,(16,4,4),dtype=np.int8)-1,
                 chain_ids=np.repeat(np.arange(4),4),parent_ids=np.tile(np.arange(4),4),
                 g_max=np.ones(4),g_chain_ids=np.arange(4))
    atomic_json(tmp_path/'manifests/seed_manifest.json',seed_manifest())
    atomic_json(tmp_path/'manifests/data_manifest.json',{'banks':{p.stem:{'path':f'banks/{p.name}','sha256':sha256(p)} for p in banks.glob('*.npz')}})
    return tmp_path


def test_flip_only_spin_tokens():
    a=np.array([[0,1,2],[2,0,1]])
    np.testing.assert_array_equal(flip_tokens(a),[[1,0,2],[2,1,0]])
    assert torch.equal(flip_tokens(torch.tensor(a)),torch.tensor([[1,0,2],[2,1,0]]))
    with pytest.raises(ValueError):flip_tokens(np.array([3]))


def test_jensen_convexity_and_complementary_zero():
    rng=np.random.default_rng(9)
    z=torch.tensor(rng.normal(size=(4,4,2)),dtype=torch.float32)
    target=torch.tensor(rng.integers(0,2,(4,4)))
    mask=torch.ones((4,4),dtype=torch.bool)
    exact=flip_jensen_metrics(z,z.flip(-1),target,mask)
    assert abs(exact['jensen_gap'])<2e-7
    assert exact['flip_abs_mean']==0
    other=flip_jensen_metrics(z,torch.zeros_like(z),target,mask)
    assert other['jensen_gap']>=-2e-7
    assert other['ce_pair']>=other['ce_sym']-2e-7
    # Extreme logits test log-space stability, avoiding probability clamping.
    extreme=flip_jensen_metrics(z*1000,-z*1000,target,mask)
    assert np.isfinite(extreme['ce_pair']) and np.isfinite(extreme['ce_sym'])


def test_trace_matches_upstream_without_extra_forward_or_randomness():
    m=TinyModel();m.train();m.dropout.eval()
    before=snapshot(m)
    spins,trace=sample_with_trajectory(m,width=4,seed=472,steps=64,record=True)
    count=m.calls
    assert count==len(trace) and 1<=count<=64
    assert_snapshot(before,m)
    m.calls=0
    no_trace,rows=sample_with_trajectory(m,width=4,seed=472,steps=64,record=False)
    np.testing.assert_array_equal(spins,no_trace)
    assert rows==[] and m.calls==count
    assert_snapshot(before,m)
    m.eval();m.calls=0
    baseline=absorbing_diffusion_sample(m,(1,4,4),steps=64,temperature=1,schedule='cosine',seed=472)
    np.testing.assert_array_equal(spins,2*baseline[0].numpy()-1)
    assert m.calls==count
    assert trace[0]['current_t']==1 and trace[0]['visible_count']==0
    assert trace[0]['mask_count']==16
    assert all(a['mask_count']>=b['mask_count'] for a,b in zip(trace,trace[1:]))


def test_allmask_raw_logits_and_rng_mode_protection():
    m=TinyModel();m.train();m.dropout.eval();cfg=small_cfg()
    before=snapshot(m)
    out=allmask(m,cfg)
    # Bias difference .7 plus2*(.02*MASK+.1*t)=.98.
    np.testing.assert_allclose(out['raw_logit_difference_map'],.98,atol=1e-6)
    assert_snapshot(before,m)
    tokens,trace=sample_with_trace(m,52,cfg)
    assert tokens.shape==(1,4,4) and torch.all(tokens<2)
    assert trace and all(r==1 for r in m.ropes)
    assert_snapshot(before,m)


def test_open_energy_binder_and_ensemble_connected_correlation():
    x=np.stack([np.ones((4,4),np.int8),-np.ones((4,4),np.int8)])
    stats=per_configuration_statistics(x);ens=ensemble_statistics(stats)
    np.testing.assert_allclose(stats['energy'],-2)
    np.testing.assert_allclose(ens['G_raw'],1)
    np.testing.assert_allclose(ens['G_connected'],1)
    assert ens['mean_M']==0 and ens['Binder']==pytest.approx(2/3)
    allplus=ensemble_statistics(per_configuration_statistics(x[:1]))
    np.testing.assert_allclose(allplus['G_connected'],0)
    checker=(2*(np.indices((4,4)).sum(0)%2)-1).astype(np.int8)
    assert per_configuration_statistics(checker[None])['energy'][0]==2
    rng=np.random.default_rng(4);rand=2*rng.integers(0,2,(5,4,4))-1
    cached=per_configuration_statistics(rand);original=open_window_correlation(rand)
    np.testing.assert_allclose(cached['G_raw'].mean(0),original['correlation_raw'],atol=1e-14)
    np.testing.assert_allclose(cached['pair_count_per_configuration']*len(rand),original['pair_count'])


def test_invalid_spins_rejected():
    with pytest.raises(ValueError):per_configuration_statistics(np.zeros((2,4,4)))


def test_block_rule_does_not_clamp_or_hide_insufficient_blocks():
    cfg=small_cfg();bank={'chain_ids':np.repeat(np.arange(4),8),'parent_ids':np.tile(np.arange(8),4),'g_max':np.array([20]*4)}
    rule=block_rule(bank,cfg)
    assert rule['block_length']==40 and not rule['interval_reliable']
    i=chain_block_indices(bank,np.random.default_rng(11),4)
    j=chain_block_indices(bank,np.random.default_rng(11),4)
    np.testing.assert_array_equal(i,j)
    assert len(i)==32
    for start in range(0,32,4):
        block=i[start:start+4]
        assert len(set(bank['chain_ids'][block]))==1
        np.testing.assert_array_equal(np.diff(bank['parent_ids'][block])%8,1)


def test_objective_validation_resumes_without_requery_and_preserves_rng(tmp_path):
    make_banks(tmp_path);cfg=small_cfg();m=TinyModel();m.train();m.dropout.eval();before=snapshot(m)
    out=tmp_path/'preflight'/'objective'
    stopped=validation(m,tmp_path,cfg,output_dir=out,deadline=time.time()-1)
    assert not stopped['complete'] and m.calls==0
    result=validation(m,tmp_path,cfg,output_dir=out)
    assert result['complete'] and m.calls==65
    assert result['mixture_loss']==pytest.approx(.8*result['ordinary_loss']+.2*result['early_loss'])
    validation(m,tmp_path,cfg,output_dir=out)
    assert m.calls==65
    assert_snapshot(before,m)
    with torch.no_grad():m.bias.add_(.1)
    with pytest.raises(ValueError,match='identity'):validation(m,tmp_path,cfg,output_dir=out)


def test_matched_displacement_reference_and_anomalies_not_clipped(tmp_path):
    make_banks(tmp_path);cfg=small_cfg()
    with np.load(tmp_path/'banks/reference_val.npz') as z:bank={k:z[k] for k in z.files}
    out=tmp_path/'match';out.mkdir()
    matched=_matched_mc_cache(out,bank,cfg,None,None)
    x=bank['spins'].astype(float)
    expected=np.mean(x[:,:,:-1]*x[:,:,1:])
    assert matched['mean_map'][2,3]==pytest.approx(expected,abs=1e-12)
    values,den=_two_spin_values(np.array([[1.,1.,.2]]))
    assert values[0,3]>1  # Do not hide noisy/invalid reference ratios with clipping.
    assert den[0,3]==pytest.approx(1.2)


def test_conditional_final_resumable_paired_diagnostics(tmp_path):
    make_banks(tmp_path);cfg=small_cfg();m=TinyModel();m.train();m.dropout.eval();before=snapshot(m)
    result=conditional(m,tmp_path,cfg,split='test',final=True,output_dir=tmp_path/'final_diagnostic')
    assert result['complete'] and len(result['per_time'])==2
    assert m.calls==2*2*2+4+8+1
    assert result['probes']['double'] is not None
    assert len(result['probes']['double']['reference_intervals'])==2
    calls=m.calls
    conditional(m,tmp_path,cfg,split='test',final=True,output_dir=tmp_path/'final_diagnostic')
    assert m.calls==calls
    assert_snapshot(before,m)


def test_bootstrap_uses_saved_statistics_and_resume_identical(tmp_path):
    make_banks(tmp_path);cfg=small_cfg()
    with np.load(tmp_path/'banks/reference_val.npz') as z:bank={k:z[k] for k in z.files}
    reference=per_configuration_statistics(bank['spins']);generated=per_configuration_statistics(bank['spins'][:4])
    args=dict(final=True,seed=912,output_dir=tmp_path/'bootstrap')
    a=bootstrap_statistics(generated,reference,bank,cfg,**args)
    b=bootstrap_statistics(generated,reference,bank,cfg,**args)
    assert a==b and a['repeats']==30
    assert a['MC_MC_nn']['n']==4
    assert a['scalar_intervals']['delta_energy_mean']['total_replicates']==30
    assert np.asarray(a['curve_intervals']['G_connected']).shape==(2,3)


def test_final_generation_can_claim_preexisting_matching_diagnostics(tmp_path):
    model=TinyModel();cfg=small_cfg();identity=_identity(model,cfg,kind='generation')
    _claim(tmp_path/'final'/'objective',_identity(model,cfg,kind='objective'))
    _claim(tmp_path/'final'/'conditional_test',_identity(model,cfg,kind='conditional'))
    _claim(tmp_path/'final',identity,allowed_existing=('objective','conditional_test'))
    assert (tmp_path/'final/identity.json').exists()
    other=tmp_path/'wrong'
    _claim(other/'objective',dict(identity,model_sha256='wrong'))
    with pytest.raises(ValueError,match='another evaluation'):
        _claim(other,identity,allowed_existing=('objective',))


def test_sampler_deadline_does_not_query_model_or_change_training_rng():
    m=TinyModel();m.train();before=snapshot(m)
    with pytest.raises(TimeoutError):sample_with_trajectory(m,width=4,seed=8,deadline=time.time()-1)
    assert m.calls==0
    assert_snapshot(before,m)


def test_final_test_conditions_and_short_training_are_reported(tmp_path,monkeypatch):
    import q0.evaluation as ev
    cfg=small_cfg()
    monkeypatch.setattr(ev,'_plot_evaluation',lambda *args:None)
    seen=[]
    monkeypatch.setattr(ev,'_plot_conditionals',lambda root,conditions,cfg:seen.extend(conditions) or [])
    stats=per_configuration_statistics(np.stack([np.ones((4,4),np.int8),-np.ones((4,4),np.int8)]))
    ens=ensemble_statistics(stats);metrics=ev.compare_statistics(stats,stats,cfg)
    final={'complete':True,'final':True,'step':5000,'split':'test','generated_ensemble':ens,
           'reference_ensemble':ens,'metrics':metrics,'generation_count':128,'reference_count':2048,
           'uncertainty':{'repeats':2000,'block_rule':{'block_length':4,'interval_reliable':True}}}
    atomic_json(tmp_path/'evaluation/final/summary.json',final)
    cond={'complete':True,'split':'test','n_crops':32,'per_time':[{'sampled_t':.99,'flip_abs_mean':.02}],
          'allmask':{'mean_p_plus':.51,'mean_abs_p_minus_half':.01},'gibbs_by_neighbor_sum':{},
          'probes':{'single_relative_errors':[{'main':.2},{'main':.3}]}}
    atomic_json(tmp_path/'evaluation/final/conditional_test/summary.json',cond)
    atomic_json(tmp_path/'evaluation/final_status.json',{'complete':True,'update':5000,'locked_updates':10000,
                'reached_locked_endpoint':False,'training_stop_reason':'preserve_final_evaluation_budget'})
    result=summarize(tmp_path,cfg)
    text=(tmp_path/'REPORT_ZH.md').read_text(encoding='utf8')
    assert len(seen)==1 and 'final / test' in text
    assert not result['protocol_complete']
    assert '预算内未完成' in text and 'preserve_final_evaluation_budget' in text
    assert result['actual_updates']==5000 and result['locked_updates']==10000
