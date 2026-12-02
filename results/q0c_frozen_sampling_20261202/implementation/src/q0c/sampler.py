"""Frozen Q0-A sampler with optional probability-level Z2 symmetrization.

The upstream sampler owns every random draw, reverse-time transition and reveal.
The observer and symmetry wrapper do not draw randomness or change revealed spins.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
import time
from unittest.mock import patch

import numpy as np
import torch

from critical_ising.masked_generation import absorbing_diffusion_sample
from q0 import evaluation as q0e

SYMMETRY_ATOL = 2e-7


def _require(value,message):
    if not value: raise ValueError(message)


def _hash(mask):
    return hashlib.sha256(np.ascontiguousarray(mask,dtype=np.uint8).tobytes()).hexdigest()


def _state_hash(state):
    return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()


def flip_tokens(tokens):
    _require(bool(((tokens >= 0)&(tokens <= 2)).all()),"Invalid spin/MASK tokens")
    return torch.where(tokens == 2,tokens,1-tokens)


def _inputs(model,tokens,times):
    device=q0e._device(model)
    x=torch.as_tensor(tokens,dtype=torch.long,device=device)
    if x.ndim == 2: x=x.unsqueeze(0)
    _require(x.ndim == 3 and bool(((x >= 0)&(x <= 2)).all()),"Tokens must be binary spins or MASK in [B,H,W]")
    t=torch.as_tensor(times,dtype=torch.float32,device=device).reshape(-1)
    if t.numel() == 1: t=t.expand(x.shape[0])
    _require(t.shape == (x.shape[0],) and bool(torch.isfinite(t).all()) and bool(((t > 0)&(t <= 1)).all()),
             "Invalid sampled-time conditioning")
    return x,t


def _mixed_logits(logits,flipped_logits,*,allmask=False):
    # log((q(x)+F q(Fx))/2), calculated before probability underflow.
    # This retains finite log probabilities for finite model logits, even when
    # FP32 softmax rounds an individual class to zero. No clipping or epsilon.
    if allmask: return torch.zeros_like(logits,dtype=torch.float32)
    logq=logits.double().log_softmax(-1)
    logqf=flipped_logits.double().log_softmax(-1).flip(-1)
    return (torch.logaddexp(logq,logqf)-math.log(2.)).float()


class RawModel(torch.nn.Module):
    """Original BF16-forward/FP32-logit model at fixed RoPE scale one."""
    def __init__(self,model,deadline=None):
        super().__init__()
        self.inner=model; self.deadline=deadline
        self.actual_network_forwards=0; self.last_network_forwards=0

    def _network(self,tokens,times):
        if self.deadline is not None and time.time() >= self.deadline:
            raise TimeoutError("Q0-C deadline before network forward")
        # Reuse the successful Q0-A inference precision and shape validation.
        value=q0e._forward(self.inner,tokens,times)
        self.actual_network_forwards+=1
        return value

    def forward(self,tokens,mask_ratio,rope_scale=1.0):
        _require(rope_scale == 1.0,"Q0-C RoPE scale is frozen at one")
        x,t=_inputs(self.inner,tokens,mask_ratio)
        self.last_network_forwards=1
        return self._network(x,t)


class SymmetrizedModel(RawModel):
    """Return log probabilities of (q(x)+F q(Fx))/2, without inference sampling."""
    def forward(self,tokens,mask_ratio,rope_scale=1.0):
        _require(rope_scale == 1.0,"Q0-C RoPE scale is frozen at one")
        x,t=_inputs(self.inner,tokens,mask_ratio)
        z=self._network(x,t)
        if bool(x.eq(2).all()):
            # F(x)=x: one real network call is counted, but no duplicate call.
            z_flip=z; self.last_network_forwards=1
        else:
            z_flip=self._network(flip_tokens(x),t)
            self.last_network_forwards=2
        return _mixed_logits(z,z_flip,allmask=bool(x.eq(2).all()))


def paired_probabilities(model,tokens,mask_ratio):
    """Evaluate raw/symmetric B,D with at most two real model forwards.

    B=(q(x)+q(Fx)-1)/2 is the spin-flip-even direction error;
    D=q(x)-q(Fx) is preserved algebraically by this symmetrization.
    Returned p values include the same FP32 logit/softmax roundtrip as sampling.
    """
    x,t=_inputs(model,tokens,mask_ratio)
    wrapper=RawModel(model)
    with q0e.evaluation_context(model):
        z=wrapper(x,mask_ratio=t); allmask=bool(x.eq(2).all())
        zf=z if allmask else wrapper(flip_tokens(x),mask_ratio=t)
        q= z.softmax(-1)[...,1]; qf=zf.softmax(-1)[...,1]
        p=_mixed_logits(z,zf,allmask=allmask).softmax(-1)[...,1]
        pf=_mixed_logits(zf,z,allmask=allmask).softmax(-1)[...,1]
        return dict(q_plus=q,q_flip_plus=qf,p_plus=p,p_flip_plus=pf,
                    B_raw=(q+qf-1)/2,D_raw=q-qf,B_sym=(p+pf-1)/2,D_sym=p-pf,
                    network_forwards=wrapper.actual_network_forwards)


def validate_trajectory(spins,trace,steps=64):
    """Rebuild each pre-reveal state, including upstream early-termination tails."""
    x,reveal=np.asarray(spins),np.asarray(trace["reveal_step"])
    _require(x.ndim == 2 and x.shape == reveal.shape and np.isin(x,[-1,1]).all(),"Invalid spins/reveal_step")
    _require(np.issubdtype(reveal.dtype,np.integer) and np.all((reveal >= 0)&(reveal < steps)),
             "Every position needs one valid first reveal")
    keys=("current_t","visible_count","mask_count","visible_spin_sum","visible_magnetization",
          "mask_mean_p_plus","mask_sha256","reveal_sha256","model_called","network_forwards")
    for key in keys: _require(np.asarray(trace[key]).shape == (steps,),f"Wrong trajectory length: {key}")
    symmetric=bool(np.asarray(trace["symmetrized"]).item())
    for j in range(steps):
        masked,newly=reveal >= j,reveal == j; visible=~masked
        n,total=int(visible.sum()),int(x[visible].sum())
        _require(str(trace["mask_sha256"][j]) == _hash(masked) and str(trace["reveal_sha256"][j]) == _hash(newly),
                 f"MASK/reveal hash mismatch at step {j}")
        _require(int(trace["visible_count"][j]) == n and int(trace["mask_count"][j]) == int(masked.sum()) and
                 int(trace["visible_spin_sum"][j]) == total,f"Reconstructed counts differ at {j}")
        _require(float(trace["current_t"][j]) == float(np.float32(math.cos(math.pi*j/(2*steps)))),
                 "Prediction time differs from upstream cosine schedule")
        m,p=float(trace["visible_magnetization"][j]),float(trace["mask_mean_p_plus"][j])
        _require((n > 0 and math.isclose(m,total/n,rel_tol=0,abs_tol=1e-12)) or (n == 0 and math.isnan(m)),
                 "Visible magnetization differs")
        expected_calls=(1 if not symmetric or not visible.any() else 2) if masked.any() else 0
        _require(int(trace["network_forwards"][j]) == expected_calls,"Actual network count differs from symmetry rule")
        _require(bool(trace["model_called"][j]) == bool(masked.any()),"Sampler prediction/idle flag differs")
        if masked.any():
            _require(math.isfinite(p) and 0 <= p <= 1,"Invalid MASK probability trajectory")
            if symmetric and not visible.any(): _require(p == .5,"Symmetric all-MASK probability must be exactly 0.5")
        else: _require(math.isnan(p),"Idle tail must have undefined MASK probability")
    total_forwards=int(np.asarray(trace["network_forwards"]).sum())
    _require(int(trace["actual_network_forwards"]) == total_forwards,"Total network count differs")
    if "steps" in trace: _require(int(trace["steps"]) == steps,"Step identity differs")
    return dict(passed=True,steps=steps,reconstructable=True,sampler_prediction_steps=int(np.sum(trace["model_called"])),
                actual_network_forwards=total_forwards,symmetrized=symmetric)


def sample_with_trajectory(model,*,seed,steps=64,symmetrize=False,width=96,record=True,deadline=None,progress=None):
    """Call the unchanged absorbing sampler, observing only its model calls."""
    _require(type(seed) is int and 0 <= seed < 2**63,"Seed must be a nonnegative int64")
    _require(steps in (64,256),"Q0-C permits only the frozen 64/256-step schedules")
    _require(type(width) is int and width > 0,"Invalid width")
    rows=[]; previous=[None]
    reveal_step=np.full((width,width),-1,dtype=np.int16)
    wrapper=(SymmetrizedModel if symmetrize else RawModel)(model,deadline)
    def finish_previous(tokens):
        before=previous[0]; visible=before != 2
        _require(np.array_equal(tokens[visible],before[visible]),"Absorbing sampler changed a revealed spin")
        newly=(before == 2)&(tokens != 2)
        _require(np.all(reveal_step[newly] == -1),"A site was revealed twice")
        reveal_step[newly]=len(rows)-1; rows[-1]["reveal_sha256"]=_hash(newly)
    def observe(module,args,kwargs,logits):
        tokens=args[0][0].detach().cpu().numpy().copy()
        if rows: finish_previous(tokens)
        masked=tokens == 2; visible=~masked; count=int(visible.sum())
        spin_sum=int((2*tokens[visible]-1).sum())
        probabilities=logits.float().softmax(-1)[0,...,1]
        rows.append(dict(current_t=float(kwargs["mask_ratio"][0]),visible_count=count,mask_count=int(masked.sum()),
                         visible_spin_sum=spin_sum,visible_magnetization=spin_sum/count if count else np.nan,
                         mask_mean_p_plus=float(probabilities[torch.as_tensor(masked,device=probabilities.device)].mean()),
                         mask_sha256=_hash(masked),model_called=True,network_forwards=module.last_network_forwards))
        previous[0]=tokens
        if progress is not None:
            progress(dict(event="sampling_step",seed=seed,step=len(rows)-1,steps=steps,symmetrized=bool(symmetrize),
                          actual_network_forwards=module.actual_network_forwards))
    with q0e.evaluation_context(model):
        wrapper.eval()
        handle=wrapper.register_forward_hook(observe,with_kwargs=True) if record else None
        try:
            result=absorbing_diffusion_sample(wrapper,(1,width,width),steps=steps,temperature=1.,schedule="cosine",
                                               seed=seed,device=q0e._device(model))
        finally:
            if handle is not None: handle.remove()
        tokens=result[0].detach().cpu().numpy()
        spins=tokens.astype(np.int8)*2-1
    metadata=dict(seed=np.array(seed,dtype=np.int64),steps=np.array(steps),symmetrized=np.array(bool(symmetrize)),
                  actual_network_forwards=np.array(wrapper.actual_network_forwards))
    if not record: return spins,metadata
    finish_previous(tokens)
    while len(rows) < steps:
        j=len(rows); empty=np.zeros((width,width),dtype=bool)
        rows.append(dict(current_t=float(np.float32(math.cos(math.pi*j/(2*steps)))),visible_count=width*width,mask_count=0,
                         visible_spin_sum=int(spins.sum()),visible_magnetization=float(spins.mean()),mask_mean_p_plus=np.nan,
                         mask_sha256=_hash(empty),reveal_sha256=_hash(empty),model_called=False,network_forwards=0))
    trace={key:np.asarray([row[key] for row in rows]) for key in rows[0]}
    trace.update(metadata,reveal_step=reveal_step)
    validate_trajectory(spins,trace,steps)
    return spins,trace


def audit_same_step_reveals(raw_spins,raw_trace,sym_spins,sym_trace):
    """Strong R/S pairing audit at one step count; cross-schedule paths are distinct."""
    _require(int(raw_trace["seed"]) == int(sym_trace["seed"]),"R/S seed identity/order mismatch")
    steps=int(raw_trace["steps"])
    _require(steps == int(sym_trace["steps"]),"Cannot assert common reveals across different step counts")
    _require(not bool(raw_trace["symmetrized"]) and bool(sym_trace["symmetrized"]),"Expected R then S traces")
    validate_trajectory(raw_spins,raw_trace,steps); validate_trajectory(sym_spins,sym_trace,steps)
    for key in ("mask_sha256","reveal_sha256","reveal_step","current_t","model_called"):
        _require(np.array_equal(raw_trace[key],sym_trace[key]),f"R/S reveal coupling mismatch: {key}")
    return dict(passed=True,seed=int(raw_trace["seed"]),steps=steps,all_mask_hashes_equal=True,
                all_reveal_hashes_equal=True,all_reveal_steps_equal=True,
                raw_network_forwards=int(raw_trace["actual_network_forwards"]),
                symmetric_network_forwards=int(sym_trace["actual_network_forwards"]))


@contextmanager
def _record_random_calls():
    """Preflight-only observer: record calls and generator transitions, draw nothing."""
    rows=[]; old_rand=torch.rand; old_multinomial=torch.multinomial
    def wrapped(name,function,*args,**kwargs):
        generator=kwargs.get("generator")
        before=_state_hash(generator.get_state()) if generator is not None else None
        result=function(*args,**kwargs)
        after=_state_hash(generator.get_state()) if generator is not None else None
        rows.append(dict(kind=name,shape=list(result.shape),generator_before=before,generator_after=after))
        return result
    with patch.object(torch,"rand",lambda *a,**kw:wrapped("rand",old_rand,*a,**kw)), \
         patch.object(torch,"multinomial",lambda *a,**kw:wrapped("multinomial",old_multinomial,*a,**kw)):
        yield rows


def check_sampler_equivalence(model,*,seed,width=96,steps=64,archived_spins=None,
                              paired_seed=None,paired_steps=(),deadline=None):
    """Compare recorded/unrecorded R with Q0-A, including actual RNG transitions."""
    calls=[0]; counts=[]; sequences=[]
    hook=model.register_forward_hook(lambda *_:calls.__setitem__(0,calls[0]+1))
    try:
        with _record_random_calls() as draws:
            a,trace=sample_with_trajectory(model,seed=seed,width=width,steps=steps,record=True,deadline=deadline)
        sequences.append(draws); counts.append(calls[0]); calls[0]=0
        with _record_random_calls() as draws:
            b,_=sample_with_trajectory(model,seed=seed,width=width,steps=steps,record=False,deadline=deadline)
        sequences.append(draws); counts.append(calls[0]); calls[0]=0
        with _record_random_calls() as draws:
            c,_=q0e.sample_with_trajectory(model,seed=seed,width=width,steps=steps,record=False,deadline=deadline)
        sequences.append(draws); counts.append(calls[0])
    finally: hook.remove()
    _require(np.array_equal(a,b) and np.array_equal(a,c),"R sampler differs from original or recording changes output")
    _require(len(set(counts)) == 1 and counts[0] == int(trace["actual_network_forwards"]),"Recording changes actual network calls")
    _require(sequences[0] == sequences[1] == sequences[2],"Recording/wrapper changes sampler random draws")
    archive_equal=None
    if archived_spins is not None:
        archive_equal=bool(np.array_equal(a,np.asarray(archived_spins)))
        _require(archive_equal,"R sample differs from the supplied frozen Q0-A sample")
    paired=[]
    for n in paired_steps:
        paired.append(check_common_reveals(model,seed=(seed ^ 0x515343) if paired_seed is None else paired_seed,
                                          width=width,steps=n,deadline=deadline))
    return dict(passed=True,seed=seed,steps=steps,forward_counts=counts,recorded_equals_unrecorded=True,
                recorded_equals_original=True,archived_spins_equal=archive_equal,random_calls=len(sequences[0]),
                random_call_and_state_transitions_identical=True,extra_random_draws=0,
                trajectory=validate_trajectory(a,trace,steps),same_step_pair_audits=paired)


def check_common_reveals(model,*,seed,width=96,steps=64,deadline=None):
    with _record_random_calls() as raw_draws:
        r,rt=sample_with_trajectory(model,seed=seed,width=width,steps=steps,deadline=deadline)
    with _record_random_calls() as sym_draws:
        s,st=sample_with_trajectory(model,seed=seed,width=width,steps=steps,symmetrize=True,deadline=deadline)
    result=audit_same_step_reveals(r,rt,s,st)
    _require(raw_draws == sym_draws,"Symmetrization changes sampler RNG calls/state transitions")
    result.update(random_call_and_state_transitions_identical=True,extra_random_draws=0)
    return result


def check_symmetry_invariants(model,tokens,mask_ratio,*,atol=SYMMETRY_ATOL):
    """Independent wrapper forwards certify equivariance and the D invariant."""
    x,t=_inputs(model,tokens,mask_ratio)
    with q0e.evaluation_context(model):
        raw,sym=RawModel(model),SymmetrizedModel(model)
        q=raw(x,mask_ratio=t).softmax(-1)[...,1]
        qf=raw(flip_tokens(x),mask_ratio=t).softmax(-1)[...,1]
        p=sym(x,mask_ratio=t).softmax(-1)[...,1]
        pf=sym(flip_tokens(x),mask_ratio=t).softmax(-1)[...,1]
        expected=.5+.5*(q.double()-qf.double())
        formula_error=float((p.double()-expected).abs().max())
        symmetry_error=float((p.double()+pf.double()-1.).abs().max())
        d_error=float(((p.double()-pf.double())-(q.double()-qf.double())).abs().max())
        allmask=bool(x.eq(2).all())
        exact_half=bool(torch.equal(p,torch.full_like(p,.5))) if allmask else None
        passed=formula_error <= atol and symmetry_error <= atol and d_error <= atol and (exact_half is not False)
        result=dict(passed=passed,atol=atol,probability_formula_max_absolute_error=formula_error,
                    symmetry_sum_max_absolute_error=symmetry_error,D_invariant_max_absolute_error=d_error,
                    B_raw_max_absolute=float(((q.double()+qf.double()-1)/2).abs().max()),
                    B_sym_max_absolute=float(((p.double()+pf.double()-1)/2).abs().max()),
                    D_raw_max_absolute=float((q.double()-qf.double()).abs().max()),allmask=allmask,
                    allmask_exact_half=exact_half,raw_network_forwards=raw.actual_network_forwards,
                    symmetric_network_forwards=sym.actual_network_forwards)
    _require(passed,f"Symmetry or D invariant gate failed: {result}")
    return result
