"""Frozen Q0-B training correctness gates on disposable branched state."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import gc
import math
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from critical_ising.masked_generation import nelbo_loss_and_accuracy
from q0.common import atomic_json
from .checkpoint import _same, assert_independent_arms, capture_rng, cpu_copy, require
from .training import TrainingCoordinator, dropout_states, replay_dropout_rng


def tensor_difference(left, right):
    """Aggregate tensor errors; scalars/metadata must match exactly."""
    counts=dict(max_absolute=0.,difference_squared=0.,reference_squared=0.,tensor_elements=0,bitwise_equal=True)
    def visit(a,b):
        if isinstance(a,torch.Tensor):
            require(isinstance(b,torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype,"Tensor structure differs")
            a,b=a.detach().cpu(),b.detach().cpu()
            counts["bitwise_equal"] &= torch.equal(a,b)
            d=(a.double()-b.double()).reshape(-1)
            if d.numel(): counts["max_absolute"]=max(counts["max_absolute"],float(d.abs().max()))
            counts["difference_squared"] += float((d*d).sum())
            counts["reference_squared"] += float((b.double()*b.double()).sum())
            counts["tensor_elements"] += a.numel()
        elif isinstance(a,dict):
            require(a.keys() == b.keys(),"State mapping keys differ")
            for k in a: visit(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            require(type(a) is type(b) and len(a)==len(b),"State sequence differs")
            for x,y in zip(a,b,strict=True): visit(x,y)
        else: require(a == b,"Nontensor state differs")
    visit(left,right)
    counts["relative_l2"]=math.sqrt(counts["difference_squared"])/max(math.sqrt(counts["reference_squared"]),1e-30)
    return counts


def fp32_allmask_check(cfg):
    """Original NELBO versus exact 0.5 soft labels; gradients are with respect to logits."""
    logits=torch.linspace(-2.,3.,98,dtype=torch.float32).reshape(1,7,7,2).requires_grad_()
    labels=(torch.arange(49).reshape(1,7,7)%2).long(); mask=torch.ones_like(labels,dtype=torch.bool)
    first,_=nelbo_loss_and_accuracy(logits,labels,mask,1.)
    second,_=nelbo_loss_and_accuracy(logits,1-labels,mask,1.)
    hard=(first+second)/2.; hard.backward(); hard_grad=logits.grad.detach().clone()
    z=logits.detach().clone().requires_grad_(); soft=-.5*F.log_softmax(z,dim=-1).sum(-1).mean()
    soft.backward()
    atol,rtol=cfg["preflight"]["fp32_atol"],cfg["preflight"]["fp32_rtol"]
    result=dict(hard_loss=float(hard.detach()),soft_loss=float(soft.detach()),loss_absolute_error=abs(float(hard.detach()-soft.detach())),
                gradient=tensor_difference(hard_grad,z.grad),atol=atol,rtol=rtol,
                passed=bool(torch.allclose(hard.detach(),soft.detach(),atol=atol,rtol=rtol) and
                            torch.allclose(hard_grad,z.grad,atol=atol,rtol=rtol)))
    return result


def parameter_allmask_check(engine):
    """Actual model backward gate; never optimizer.step and never used for formal training."""
    arm=engine.arms["P"]; model=arm.model; spec=engine.plan[1]
    prepared=engine.prepare_update(spec); target=prepared["A"]
    tokens=torch.full_like(target,2); mask=torch.ones_like(target,dtype=torch.bool)
    t=torch.ones((1,),device=engine.device,dtype=torch.float32)
    modes=[(m,m.training) for m in model.modules()]; rng=capture_rng()
    model.train(); arm.optimizer.zero_grad(set_to_none=True)
    losses=[]
    try:
        for labels in (target,1-target):
            with replay_dropout_rng(spec["dropout_seed"],engine.device):
                autocast=torch.autocast("cuda",dtype=torch.bfloat16) if engine.device.type == "cuda" else nullcontext()
                with autocast: logits=model(tokens,mask_ratio=t,rope_scale=1.)
                loss,_=nelbo_loss_and_accuracy(logits.float(),labels,mask,t)
                (loss/2.).backward(); losses.append(float(loss.detach()))
        hard={name:param.grad.detach().cpu().clone() for name,param in model.named_parameters()}
        arm.optimizer.zero_grad(set_to_none=True)
        with replay_dropout_rng(spec["dropout_seed"],engine.device):
            autocast=torch.autocast("cuda",dtype=torch.bfloat16) if engine.device.type == "cuda" else nullcontext()
            with autocast: logits=model(tokens,mask_ratio=t,rope_scale=1.)
            soft=-.5*F.log_softmax(logits.float(),dim=-1).sum(-1).mean(); soft.backward()
        reference={name:param.grad.detach().cpu().clone() for name,param in model.named_parameters()}
        difference=tensor_difference(hard,reference)
        require(all(bool(torch.isfinite(x).all()) for x in list(hard.values())+list(reference.values())), "Nonfinite preflight gradient")
        limits=engine.cfg["preflight"]
        if engine.device.type == "cuda":
            passed=(difference["max_absolute"] <= limits["bf16_gradient_max_absolute"] and
                    difference["relative_l2"] <= limits["bf16_gradient_relative_l2"])
            tolerance=dict(max_absolute=limits["bf16_gradient_max_absolute"],relative_l2=limits["bf16_gradient_relative_l2"])
        else:
            passed=all(torch.allclose(hard[k],reference[k],atol=limits["fp32_atol"],rtol=limits["fp32_rtol"]) for k in hard)
            tolerance=dict(atol=limits["fp32_atol"],rtol=limits["fp32_rtol"])
        return dict(passed=bool(passed),precision="BF16 forward/FP32 parameter gradients" if engine.device.type == "cuda" else "FP32 CPU",
                    hard_loss=sum(losses)/2.,soft_loss=float(soft.detach()),gradient=difference,tolerance=tolerance,
                    forwards=3,backwards=3,optimizer_steps=0)
    finally:
        arm.optimizer.zero_grad(set_to_none=True)
        for module,mode in modes: module.training=mode
        require(_same(capture_rng(),rng),"All-MASK check changed process RNG")


def snapshot(engine):
    return {name:dict(model_state=cpu_copy(arm.model.state_dict()),optimizer_state=cpu_copy(arm.optimizer.state_dict()))
            for name,arm in engine.arms.items()}


def training_row(row):
    copy=deepcopy(row)
    for key in ("step_elapsed_seconds","paired_updates_per_second","memory"): copy.pop(key,None)
    copy["counters"].pop("active_seconds",None)
    return copy


def run_training_preflight(cfg,sources,device,seed_manifest,identity,*,plan,source_bundle=None,
                           source_checkpoint=None,output_dir,evaluation_callback=None,_test_only=False):
    """Return a persistable gate summary; all updates use disposable source branches.

    The caller separately times the full workload and must create a fresh formal
    coordinator after this returns. This function does not launch the formal run.
    """
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    checks={}; started=time.perf_counter()
    kwargs=dict(cfg=cfg,sources=sources,device=device,seed_manifest=seed_manifest,identity=identity,
                plan=plan,source_bundle=source_bundle,source_checkpoint=source_checkpoint,
                preflight=True,_test_only=_test_only)
    lock=dict(purpose="temporary Q0-B training preflight only",identity=deepcopy(identity),local_updates=cfg["local_updates"])
    def create(checkpoint=None): return TrainingCoordinator(**kwargs,checkpoint=checkpoint,budget_lock=lock)
    def checked(name,operation):
        try:
            result=operation(); require(isinstance(result,dict),"Preflight result must be a dictionary")
            checks[name]=result
        except Exception as exc:
            checks[name]=dict(passed=False,error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
        atomic_json(out / f"{name}.json",checks[name])

    checked("fp32_allmask_mathematics",lambda:fp32_allmask_check(cfg))

    def initialization_pairing_dropout():
        engine=create()
        initial=snapshot(engine)
        same=tensor_difference(initial["C"],initial["P"])
        require(same["bitwise_equal"],"Branches differ at initialization")
        assert_independent_arms(engine.arms)
        spec=plan[1]; p=engine.prepare_update(spec)
        require(torch.equal(p["minus_A"],1-p["A"]) and torch.equal(p["noisy_minus_A"]==2,p["mask"]),"Incorrect paired targets/MASK")
        arm=engine.arms["C"]; arm.model.train(); before=capture_rng(); logits=[]
        with torch.no_grad():
            for _ in range(2):
                with replay_dropout_rng(spec["dropout_seed"],engine.device):
                    autocast=torch.autocast("cuda",dtype=torch.bfloat16) if engine.device.type == "cuda" else nullcontext()
                    with autocast: logits.append(arm.model(p["noisy_A"],mask_ratio=p["times"],rope_scale=1.).clone())
        require(torch.equal(logits[0],logits[1]),"Dropout replay changed identical-input outputs")
        require(_same(capture_rng(),before),"Dropout replay changed outer RNG")
        first=dropout_states(spec["dropout_seed"],engine.device); second=dropout_states(plan[2]["dropout_seed"],engine.device)
        require(not torch.equal(first[0],second[0]) and (first[1] is None or not torch.equal(first[1],second[1])),"Dropout state reused across updates")
        # Deliberately update only C in disposable state, then certify P unchanged.
        engine.update_arm(arm,[(p["noisy_A"],p["A"]),(p["noisy_B"],p["B"])],p,spec["dropout_seed"])
        afterP=dict(model_state=engine.arms["P"].model.state_dict(),optimizer_state=engine.arms["P"].optimizer.state_dict())
        require(tensor_difference(afterP,initial["P"])["bitwise_equal"],"Updating C changed P")
        return dict(passed=True,initial_model_optimizer_bitwise_equal=True,no_mutable_storage_sharing=True,
                    exact_P_flip=True,shared_mask=True,dropout_repeat_bitwise_equal=True,
                    next_update_dropout_state_differs=True,update_C_leaves_P_unchanged=True)
    checked("initialization_pairing_and_dropout",initialization_pairing_dropout)

    def parameter_math():
        engine=create()
        return parameter_allmask_check(engine)
    checked("model_allmask_parameter_gradients",parameter_math)

    def restoration_and_isolation():
        continuous=create(); continuous.step()
        boundary=continuous.save(out / "restore_pair",lock,tag="latest")
        expected_row=continuous.step(); expected=snapshot(continuous)
        resumed=create(checkpoint=boundary)
        actual_row=resumed.step(); actual=snapshot(resumed)
        require(training_row(expected_row)==training_row(actual_row),"Restored task/loss/counter record differs")
        differences={name:tensor_difference(actual[name],expected[name]) for name in ("C","P")}
        if cfg["preflight"]["restore_requires_bitwise_identity"]:
            require(all(d["bitwise_equal"] for d in differences.values()),"Restored model/AdamW is not bitwise identical")
        else:
            # The shipped configuration requires bitwise identity; no implicit relaxed fallback.
            raise ValueError("Q0-B restore gate must require bitwise identity")
        boundary=resumed.save(out / "isolation_pair",lock,tag="latest")
        next_row=resumed.step(); next_state=snapshot(resumed)
        isolated=create(checkpoint=boundary); rng=capture_rng()
        old_modes=[m.training for m in isolated.arms["C"].model.modules()]
        with isolated.evaluation_context("C") as model:
            random.random(); np.random.random(5); torch.rand(7,device=isolated.device)
            if evaluation_callback is not None: evaluation_callback(model)
            else:
                model(torch.full((1,isolated.width,isolated.width),2,device=isolated.device,dtype=torch.long),mask_ratio=1.,rope_scale=1.)
        require(_same(rng,capture_rng()),"Evaluation consumed training/caller RNG")
        require(old_modes==[m.training for m in isolated.arms["C"].model.modules()],"Evaluation changed module modes")
        isolation_row=isolated.step(); isolation_state=snapshot(isolated)
        require(training_row(next_row)==training_row(isolation_row),"Evaluation changed subsequent common update")
        isolation_diff={name:tensor_difference(isolation_state[name],next_state[name]) for name in ("C","P")}
        require(all(d["bitwise_equal"] for d in isolation_diff.values()),"Evaluation changed subsequent model/AdamW trajectory")
        return dict(passed=True,restore_differences=differences,evaluation_isolation_differences=isolation_diff,
                    task_loss_and_counter_records_identical=True,caller_rng_restored=True,module_modes_restored=True,
                    restore_requires_bitwise_identity=True,save_restore_pair_verified=True)
    checked("complete_restore_and_evaluation_isolation",restoration_and_isolation)
    gc.collect()
    if torch.device(device).type == "cuda": torch.cuda.empty_cache()
    result=dict(passed=all(item.get("passed") is True for item in checks.values()),checks=checks,
                elapsed_seconds=time.perf_counter()-started,formal_updates_consumed=0,
                formal_initialization_required="Create a fresh TrainingCoordinator from the verified Q0-A source after preflight.",
                tolerances=deepcopy(cfg["preflight"]))
    atomic_json(out / "summary.json",result)
    return result
