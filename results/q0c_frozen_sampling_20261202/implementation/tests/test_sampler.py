"""Small deterministic models exercise the unchanged stochastic sampler."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO=Path(__file__).resolve().parents[2]
for folder in (REPO/"src",REPO/"q0_w96_l1_medium_early20/src",REPO/"q0c/src"):
    if str(folder) not in sys.path: sys.path.insert(0,str(folder))
from q0c.sampler import (RawModel,SymmetrizedModel,flip_tokens,paired_probabilities,
    sample_with_trajectory,validate_trajectory,audit_same_step_reveals,
    check_sampler_equivalence,check_common_reveals,check_symmetry_invariants)


class BiasedModel(torch.nn.Module):
    def __init__(self,scale=1.):
        super().__init__()
        self.bias=torch.nn.Parameter(torch.tensor(.8),requires_grad=False)
        self.scale=scale; self.calls=0
    def forward(self,x,mask_ratio,rope_scale=1.):
        assert rope_scale==1.
        self.calls+=1
        spins=torch.where(x==2,torch.zeros_like(x),2*x-1).float()
        field=spins+spins.mean((1,2),keepdim=True)
        value=self.scale*(self.bias+1.5*field)+.2*mask_ratio[:,None,None]
        return torch.stack((torch.zeros_like(value),value),dim=-1)


@pytest.fixture(autouse=True)
def one_thread():
    old=torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_probability_projection_removes_B_and_preserves_nonzero_D():
    model=BiasedModel()
    x=np.full((1,4,4),2,dtype=np.int64); x[0,1,1]=1
    before=torch.get_rng_state().clone()
    values=paired_probabilities(model,x,[1-1/16])
    assert values["network_forwards"]==2
    assert torch.allclose(values["p_plus"].double(),.5+.5*values["D_raw"].double(),atol=2e-7,rtol=0)
    assert float(values["B_raw"].abs().max())>.05 and float(values["D_raw"].abs().max())>.1
    assert float(values["B_sym"].abs().max())<=2e-7
    assert torch.allclose(values["D_sym"],values["D_raw"],atol=2e-7,rtol=0)
    assert torch.equal(before,torch.get_rng_state())
    assert check_symmetry_invariants(model,x,[1-1/16])["passed"]


def test_allmask_is_exact_half_and_skips_second_network_forward():
    model=BiasedModel(); wrapper=SymmetrizedModel(model)
    x=torch.full((1,4,4),2)
    out=wrapper(x,mask_ratio=1.).softmax(-1)
    assert model.calls==wrapper.actual_network_forwards==wrapper.last_network_forwards==1
    assert torch.equal(out,torch.full_like(out,.5))
    values=paired_probabilities(model,x,1.)
    assert values["network_forwards"]==1 and torch.equal(values["D_sym"],torch.zeros_like(values["D_sym"]))
    assert check_symmetry_invariants(model,x,[1.])["allmask_exact_half"]


def test_extreme_finite_logits_remain_finite_without_clipping():
    model=BiasedModel(scale=10000.)
    x=torch.tensor([[[1,0],[2,2]]])
    wrapped=SymmetrizedModel(model)
    logits=wrapped(x,mask_ratio=.5)
    assert torch.isfinite(logits).all()
    p=logits.softmax(-1)
    assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones_like(p[...,0]))
    assert check_symmetry_invariants(model,x,[.5])["passed"]


def test_flip_preserves_mask_and_does_not_mutate_input():
    x=torch.tensor([[[0,1,2]]]); before=x.clone()
    assert torch.equal(flip_tokens(x),torch.tensor([[[1,0,2]]]))
    assert torch.equal(flip_tokens(flip_tokens(x)),x) and torch.equal(x,before)
    with pytest.raises(ValueError): flip_tokens(torch.tensor([[[-1]]]))


def test_R64_is_identical_to_original_and_recording_draws_nothing():
    model=BiasedModel()
    result=check_sampler_equivalence(model,seed=721,width=4)
    assert result["passed"] and result["recorded_equals_original"]
    assert result["random_call_and_state_transitions_identical"] and result["extra_random_draws"]==0


@pytest.mark.parametrize("steps",[64,256])
def test_shared_seed_R_S_reveal_paths_and_rng_transitions(steps):
    result=check_common_reveals(BiasedModel(),seed=923,width=4,steps=steps)
    assert result["passed"] and result["all_reveal_steps_equal"]
    assert result["symmetric_network_forwards"]>=result["raw_network_forwards"]
    assert result["random_call_and_state_transitions_identical"]


@pytest.mark.parametrize("steps",[64,256])
def test_S_recording_is_inert_and_counts_real_forward_calls(steps):
    model=BiasedModel()
    spins,trace=sample_with_trajectory(model,seed=118,width=4,steps=steps,symmetrize=True)
    first_calls=model.calls; model.calls=0
    again,metadata=sample_with_trajectory(model,seed=118,width=4,steps=steps,symmetrize=True,record=False)
    assert np.array_equal(spins,again)
    assert first_calls==model.calls==int(trace["actual_network_forwards"])==int(metadata["actual_network_forwards"])
    assert validate_trajectory(spins,trace,steps)["reconstructable"]


def test_reconstructable_trace_rejects_tampered_hash_and_cross_schedule_pairing():
    model=BiasedModel()
    r,rt=sample_with_trajectory(model,seed=299,width=4)
    broken=deepcopy(rt); broken["reveal_sha256"][0]="broken"
    with pytest.raises(ValueError,match="hash"): validate_trajectory(r,broken,64)
    s,st=sample_with_trajectory(model,seed=299,width=4,steps=256,symmetrize=True)
    with pytest.raises(ValueError,match="different step counts"): audit_same_step_reveals(r,rt,s,st)
    _r,changed=sample_with_trajectory(model,seed=300,width=4,symmetrize=True)
    with pytest.raises(ValueError,match="seed identity"): audit_same_step_reveals(r,rt,_r,changed)


def test_sampling_restores_model_modes_and_caller_rng():
    model=BiasedModel(); model.train()
    before=torch.get_rng_state().clone()
    sample_with_trajectory(model,seed=123,width=4,symmetrize=True)
    assert model.training and torch.equal(before,torch.get_rng_state())
    model.eval()
    sample_with_trajectory(model,seed=123,width=4)
    assert not model.training


def test_archive_reference_must_match_and_protocol_steps_are_fixed():
    model=BiasedModel()
    sample,_=sample_with_trajectory(model,seed=117,width=4)
    assert check_sampler_equivalence(model,seed=117,width=4,archived_spins=sample)["archived_spins_equal"]
    with pytest.raises(ValueError,match="supplied frozen"):
        check_sampler_equivalence(model,seed=117,width=4,archived_spins=-sample)
    with pytest.raises(ValueError,match="64/256"):
        sample_with_trajectory(model,seed=117,width=4,steps=32)
