"""CPU transaction/pairing checks; actual W96 CUDA gates run separately."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

REPO=Path(__file__).resolve().parents[2]
for folder in (REPO/"src",REPO/"q0_w96_l1_medium_early20/src",REPO/"q0b/src"):
    if str(folder) not in sys.path: sys.path.insert(0,str(folder))
from q0.common import canonical_hash,read_json,seed_manifest
from q0.training import TrainingEngine
from critical_ising.stage1_data import inspect_parent_source
from q0b import checkpoint as CP
from q0b.training import TrainingCoordinator,flip_visible_tokens,replay_dropout_rng
from q0b.preflight_training import fp32_allmask_check,run_training_preflight,snapshot,training_row


class FakePlan:
    def __init__(self,n=10,width=4):
        rng=np.random.default_rng(618); self.arrays={}; self.rows={}
        for u in range(1,n+1):
            self.arrays[u]=(rng.integers(0,2,(1,width,width),dtype=np.uint8),rng.integers(0,2,(1,width,width),dtype=np.uint8))
            early=u%5==0; j=(u//5-1)%13 if early else -1
            self.rows[u]=dict(update_id=u,task_role="early" if early else "ordinary",early_index=j,
                              sampled_t=float(np.float32(np.cos(np.pi*j/128))) if early else .5,
                              A=dict(identity=f"A{u}"),B=dict(identity=f"B{u}"),mask_seed=100+u,dropout_seed=300+u)
        self.sha256=canonical_hash(self.rows); self.manifest=dict(test_only=True)
    def __len__(self): return len(self.rows)
    def __getitem__(self,u): return deepcopy(self.rows[u])
    def materialize(self,spec):
        assert spec==self.rows[spec["update_id"]]
        return tuple(x.copy() for x in self.arrays[spec["update_id"]])


@pytest.fixture(autouse=True)
def one_thread():
    before=torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def setup(tmp_path):
    cfg=read_json(REPO/"q0b/configs/q0b.json")
    cfg.update(parent_update=1,local_updates=10)
    cfg["model"].update(n_layer=1,n_embd=16,n_head=2); cfg["training"]["width"]=4
    old=read_json(REPO/"q0_w96_l1_medium_early20/configs/q0.json")
    old["model"]=deepcopy(cfg["model"]); old["training"].update(width=4,warmup_updates=2)
    path=tmp_path/"parents.npz"
    np.savez(path,spins=np.random.default_rng(90).choice([-1,1],size=(7,8,8)).astype(np.int8),
             beta=np.log1p(np.sqrt(2))/2,length=8,chain=0,seed=482)
    source=inspect_parent_source(path,source_run="test",split="train")
    parent=TrainingEngine(old,{"train":[source]},"cpu",seed_manifest(),{"fixture":"parent"},locked_updates=1,_test_only=True)
    parent.step(); state=parent.state_dict(dict(locked_updates=1))
    args=dict(cfg=cfg,sources={"train":[source]},device="cpu",seed_manifest={"fixture_seed":271830},
              identity={"fixture":"q0b"},plan=FakePlan(),source_checkpoint=state,_test_only=True)
    return args,dict(fixture="budget",started_unix=1,deadline_unix=5401)


def test_branch_retains_moments_and_has_no_storage_aliases(setup):
    args,_=setup; parent=deepcopy(args["source_checkpoint"]); engine=TrainingCoordinator(**args)
    assert CP.assert_independent_arms(engine.arms)
    for arm in engine.arms.values():
        assert CP._same(arm.model.state_dict(),parent["model_state"])
        opt=arm.optimizer.state_dict()
        assert CP._same(opt["state"],parent["optimizer_state"]["state"])
        assert opt["param_groups"][0]["lr"]==1e-5
        assert all(float(s["step"])==1 for s in opt["state"].values())
    before=snapshot(engine)["P"]
    with torch.no_grad(): next(engine.arms["C"].model.parameters()).add_(1.)
    assert CP._same(snapshot(engine)["P"],before) and CP._same(args["source_checkpoint"],parent)


def test_four_calls_share_mask_and_dropout_and_exact_flip(setup):
    args,_=setup; engine=TrainingCoordinator(**args); calls=[]; handles=[]
    for name,arm in engine.arms.items():
        def hook(module,arguments,kwargs,name=name):
            calls.append((name,arguments[0].detach().clone(),kwargs["mask_ratio"].clone(),torch.get_rng_state().clone()))
        handles.append(arm.model.register_forward_pre_hook(hook,with_kwargs=True))
    try: row=engine.step()
    finally:
        for h in handles: h.remove()
    assert len(calls)==4 and [c[0] for c in calls]==["C","C","P","P"]
    assert all(torch.equal(c[1]==2,calls[0][1]==2) and torch.equal(c[3],calls[0][3]) for c in calls)
    assert torch.equal(calls[0][1],calls[2][1]) and torch.equal(calls[3][1],flip_visible_tokens(calls[2][1]))
    assert row["local_update"]==1 and row["lineage_update"]==2
    assert row["counters"]["base_crops"]=={"C":2,"P":1}
    assert all(r["optimizer_step"]==2 for r in row["arms"].values())


def test_manual_gradient_accumulation_matches_coordinator(setup):
    from critical_ising.masked_generation import nelbo_loss_and_accuracy
    args,_=setup; engine=TrainingCoordinator(**args); manual=TrainingCoordinator(**args)
    engine.step(); spec=manual.plan[1]; p=manual.prepare_update(spec)
    for name,batches in (("C",[(p["noisy_A"],p["A"]),(p["noisy_B"],p["B"])]),
                         ("P",[(p["noisy_A"],p["A"]),(p["noisy_minus_A"],p["minus_A"])])):
        arm=manual.arms[name]; arm.model.train(); arm.optimizer.zero_grad(set_to_none=True)
        for x,y in batches:
            with replay_dropout_rng(spec["dropout_seed"],manual.device):
                logits=arm.model(x,mask_ratio=p["times"],rope_scale=1.)
                loss,_=nelbo_loss_and_accuracy(logits,y,p["mask"],p["times"]); (loss/2.).backward()
        torch.nn.utils.clip_grad_norm_(arm.model.parameters(),1.,error_if_nonfinite=True); arm.optimizer.step()
    assert CP._same(snapshot(engine),snapshot(manual))


def test_pair_checkpoint_exact_resume_and_latest_pointer(setup,tmp_path):
    args,lock=setup; first=TrainingCoordinator(**args); first.step(); first.step()
    path=first.save(tmp_path/"checkpoint",lock,tag="step_000002",evaluation_completed={"0":"done"})
    assert path.name=="step_000002.json" and read_json(path)==read_json(path.with_name("latest.json"))
    second=TrainingCoordinator(**args,checkpoint=path,budget_lock=lock)
    assert second.local_update==2 and second.evaluation_completed=={"0":"done"}
    for _ in range(4):
        assert training_row(first.step())==training_row(second.step())
        assert CP._same(snapshot(first),snapshot(second))


def test_P_failure_prohibits_commit_then_previous_pair_restores(setup,tmp_path,monkeypatch):
    args,lock=setup; engine=TrainingCoordinator(**args); engine.step()
    path=engine.save(tmp_path/"checkpoint",lock); before=snapshot(engine)
    def failed(*args,**kwargs): raise RuntimeError("injected P failure")
    monkeypatch.setattr(engine.arms["P"].optimizer,"step",failed)
    with pytest.raises(RuntimeError,match="injected"): engine.step()
    assert engine.local_update==1 and engine.failure_info["completed_arms"]==["C"]
    with pytest.raises(RuntimeError,match="partial or failed"): engine.save(tmp_path/"bad",lock)
    restored=TrainingCoordinator(**args,checkpoint=path,budget_lock=lock)
    assert CP._same(snapshot(restored),before) and not (tmp_path/"bad").exists()


def test_partial_disk_write_does_not_publish_pair(setup,tmp_path,monkeypatch):
    args,lock=setup; engine=TrainingCoordinator(**args); engine.step(); original=CP._write_tensor_file
    def failed(path,state):
        if path.name=="P.pt": raise OSError("injected disk failure")
        return original(path,state)
    monkeypatch.setattr(CP,"_write_tensor_file",failed)
    with pytest.raises(OSError): engine.save(tmp_path/"checkpoint",lock)
    assert not (tmp_path/"checkpoint/latest.json").exists()


def test_restore_rejects_budget_plan_and_payload_changes(setup,tmp_path):
    args,lock=setup; engine=TrainingCoordinator(**args); engine.step(); path=engine.save(tmp_path/"checkpoint",lock)
    with pytest.raises(ValueError,match="budget_lock"): engine.restore(path,budget_lock=dict(lock,deadline_unix=6401))
    changed=dict(args,plan=deepcopy(args["plan"])); changed["plan"].sha256="changed"
    with pytest.raises(ValueError,match="plan_sha256"): TrainingCoordinator(**changed,checkpoint=path,budget_lock=lock)
    manifest=read_json(path); p=path.parent/manifest["arms"]["P"]["path"]
    with p.open("ab") as f: f.write(b"corruption")
    with pytest.raises(ValueError,match="hash mismatch"): engine.restore(path,budget_lock=lock)


def test_allmask_still_runs_four_hard_label_forwards(setup):
    args,_=setup; engine=TrainingCoordinator(**args)
    for _ in range(4): engine.step()
    calls=[]; handles=[a.model.register_forward_hook(lambda *_: calls.append(1)) for a in engine.arms.values()]
    try: row=engine.step()
    finally:
        for h in handles: h.remove()
    assert row["sampled_t"]==1. and row["pairing"]["mask_count"]==16 and len(calls)==4
    assert row["counters"]["allmask_updates"]==1


def test_training_preflight_cpu_logic(setup,tmp_path):
    args,_=setup
    assert fp32_allmask_check(args["cfg"])["passed"]
    result=run_training_preflight(**args,output_dir=tmp_path/"preflight")
    assert result["passed"],json.dumps(result,indent=2)
    assert result["formal_updates_consumed"]==0
