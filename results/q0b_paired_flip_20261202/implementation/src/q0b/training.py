"""One common Q0-B update: four forwards/backwards, two AdamW steps."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import math
import time

import numpy as np
import torch

from critical_ising.masked_generation import corrupt_tokens, nelbo_loss_and_accuracy
from q0.common import canonical_hash
from .checkpoint import (assert_independent_arms, branch_from_q0a, capture_rng, cpu_copy,
                         install_rng, require, resume_q0b, save_pair, validate_arm_payload)


def flip_clean_tokens(tokens):
    require(bool(((tokens == 0) | (tokens == 1)).all()), "Clean tokens must be binary")
    return 1-tokens


def flip_visible_tokens(tokens):
    require(bool(((tokens >= 0) & (tokens <= 2)).all()), "Invalid corrupted token")
    return torch.where(tokens == 2, tokens, 1-tokens)


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def dropout_states(seed, device):
    cpu = torch.Generator(device="cpu").manual_seed(int(seed)).get_state()
    cuda = torch.Generator(device=device).manual_seed(int(seed)).get_state() if device.type == "cuda" else None
    return cpu, cuda


@contextmanager
def replay_dropout_rng(seed, device, *, states=None):
    """Replay the same CPU/CUDA states, restoring the caller stream on exit."""
    device = torch.device(device)
    states = dropout_states(seed, device) if states is None else states
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(states[0])
        if states[1] is not None: torch.cuda.set_rng_state(states[1], device)
        yield


class TrainingCoordinator:
    def __init__(self, cfg, sources, device, seed_manifest, identity, *, plan, source_checkpoint=None,
                 source_bundle=None, checkpoint=None, budget_lock=None, preflight=False, _test_only=False):
        self.cfg, self.seed_manifest, self.identity = deepcopy(cfg), deepcopy(seed_manifest), deepcopy(identity)
        self.sources, self.plan = sources, plan
        self.plan_sha256 = getattr(plan, "sha256", getattr(plan, "identity_sha256", None))
        require(isinstance(self.plan_sha256, str) and bool(self.plan_sha256), "Frozen plan hash required")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None: self.device = torch.device("cuda:0")
        self.test_only, self.preflight = bool(_test_only), bool(preflight)
        self.parent_update, self.local_updates = cfg["parent_update"], cfg["local_updates"]
        self.width = cfg["training"]["width"]
        self._validate_config()
        require(len(plan) == self.local_updates, "Frozen plan length differs from protocol")
        require(hasattr(plan, "materialize"), "Plan must provide audited crop materialization")
        if not self.test_only:
            require(not plan.manifest.get("test_only",False), "Formal training cannot use a test-only plan")
        self.source_identity = dict(checkpoint_sha256=cfg["source"]["q0a_checkpoint_sha256"],
                                    q0a_source_sha256=cfg["source"].get("q0a_source_sha256"))
        if source_bundle is not None:
            require(source_checkpoint is None, "Specify either source_bundle or source_checkpoint")
            source_checkpoint = source_bundle.checkpoint
            self.source_identity.update(source_manifest_sha256=source_bundle.manifest["identity_sha256"],
                                        config_sha256=source_bundle.manifest["config_sha256"])
            verified = source_bundle.manifest["checkpoint_sha256"]
        else:
            verified = None
        require(source_checkpoint is not None, "Q0-A source checkpoint is required even on Q0-B resume")
        self.arms = branch_from_q0a(source_checkpoint, cfg, device=self.device,
                                   verified_sha256=verified, _test_only=self.test_only)
        self.local_update = 0
        self.budget_lock = deepcopy(budget_lock)
        self.evaluation_completed = {}
        self.counters = dict(task_counts={"ordinary":0,"early":0}, early_counts=[0]*13,
                             allmask_updates=0, zero_hidden_updates=0, allmask_t_counts={},
                             clipped_updates={"C":0,"P":0}, base_crops={"C":0,"P":0},
                             supervised_terms={"C":0,"P":0}, active_seconds=0.)
        self._at_boundary, self._failed, self.failure_info = True, False, None
        if checkpoint is not None: self.restore(checkpoint, budget_lock=budget_lock)

    @property
    def lineage_update(self): return self.parent_update+self.local_update

    def _validate_config(self):
        t = self.cfg["training"]
        fixed = dict(microbatch_size=1, gradient_accumulation_steps=2, learning_rate=1e-5,
                     betas=[.9,.95], eps=1e-8, weight_decay=.01, gradient_clip_norm=1., rope_scale=1.,
                     force_all_mask_probability=0., ensure_at_least_one=False, mask_conditioning="sampled_t", ema=False,
                     ordinary_per_block=4, early_per_block=1, ordinary_time_min=.2, ordinary_time_max=1.,
                     early_indices=list(range(13)), arms={"C":["A","B"],"P":["A","-A"]})
        for key, expected in fixed.items(): require(t.get(key) == expected, f"Fixed Q0-B training option differs: {key}")
        require(self.device.type in ("cpu","cuda"), "Unsupported training device")
        if self.test_only:
            require(self.device.type == "cpu", "Small test fixtures must use CPU")
        else:
            require(self.parent_update == 15000 and self.local_updates == 5000 and self.width == 96,
                    "Fixed Q0-B endpoint or width differs")
            require(t["precision"] == "bf16" and self.cfg["model"]["dropout"] == .05, "Precision/dropout differs")
            require(self.device.type == "cuda" and torch.cuda.is_bf16_supported(), "Formal/preflight Q0-B requires BF16 CUDA")
            require(torch.are_deterministic_algorithms_enabled(), "Deterministic algorithms must be configured before training")

    def _sync(self):
        if self.device.type == "cuda": torch.cuda.synchronize(self.device)

    def _memory(self):
        if self.device.type != "cuda": return {}
        free,total = torch.cuda.mem_get_info(self.device)
        return dict(allocated_bytes=torch.cuda.memory_allocated(self.device), reserved_bytes=torch.cuda.memory_reserved(self.device),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device), peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                    free_bytes=free,total_bytes=total)

    def prepare_update(self, spec):
        """Materialize the frozen A/B pair and one independent Bernoulli mask."""
        role,j,t = spec["task_role"],spec["early_index"],spec["sampled_t"]
        require(role in ("ordinary","early"), "Unknown task role")
        if role == "ordinary": require(j in (-1,None) and .2 <= t < 1., "Invalid ordinary task")
        else: require(type(j) is int and 0 <= j <= 12 and t == float(np.float32(math.cos(math.pi*j/128))), "Invalid early task")
        a,b = self.plan.materialize(spec)
        for name,x in (("A",a),("B",b)):
            require(np.asarray(x).shape == (1,self.width,self.width) and np.isin(x,[0,1]).all(), f"Illegal {name} crop")
        a = torch.as_tensor(a,dtype=torch.long,device=self.device)
        b = torch.as_tensor(b,dtype=torch.long,device=self.device)
        times = torch.tensor([t],dtype=torch.float32,device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(int(spec["mask_seed"]))
        noisy_a,mask = corrupt_tokens(a,times,ensure_at_least_one=False,force_all_mask_probability=0.,generator=generator)
        noisy_b = torch.where(mask,2,b)
        minus_a = flip_clean_tokens(a); noisy_minus_a = flip_visible_tokens(noisy_a)
        require(torch.equal(noisy_minus_a == 2,mask) and torch.equal(noisy_b == 2,mask), "MASK pairing failed")
        require(torch.equal(noisy_minus_a[~mask],minus_a[~mask]), "Visible-spin pairing failed")
        states = dropout_states(spec["dropout_seed"],self.device)
        dropout_hash = hashlib.sha256(states[0].numpy().tobytes()+(states[1].numpy().tobytes() if states[1] is not None else b"")).hexdigest()
        return dict(A=a,B=b,minus_A=minus_a,noisy_A=noisy_a,noisy_B=noisy_b,noisy_minus_A=noisy_minus_a,
                    mask=mask,times=times,dropout_states=states,dropout_state_sha256=dropout_hash,
                    mask_sha256=tensor_sha256(mask))

    def update_arm(self, arm, microbatches, prepared, dropout_seed):
        """Two hard-label backward passes; do not collapse all-MASK P to soft labels."""
        arm.optimizer.zero_grad(set_to_none=True); arm.model.train()
        for group in arm.optimizer.param_groups: group["lr"] = self.cfg["training"]["learning_rate"]
        losses,accuracies = [],[]
        for corrupted,target in microbatches:
            with replay_dropout_rng(dropout_seed,self.device,states=prepared["dropout_states"]):
                context = torch.autocast("cuda",dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
                with context: logits = arm.model(corrupted,mask_ratio=prepared["times"],rope_scale=1.)
                loss,accuracy = nelbo_loss_and_accuracy(logits.float(),target,prepared["mask"],prepared["times"])
                if not bool(torch.isfinite(loss)): raise FloatingPointError("Nonfinite paired hard-label loss")
                (loss/2.).backward()
            losses.append(float(loss.detach())); accuracies.append(float(accuracy) if bool(torch.isfinite(accuracy)) else None)
        before = float(torch.nn.utils.clip_grad_norm_(arm.model.parameters(),1.,error_if_nonfinite=True))
        arm.optimizer.step()
        if not all(bool(torch.isfinite(p).all()) for p in arm.model.parameters()): raise FloatingPointError("Nonfinite updated parameter")
        # This fixed model uses every parameter on every forward, including t=1.
        expected_step = self.parent_update+self.local_update+1
        steps = {float(item["step"]) for item in arm.optimizer.state.values()}
        require(steps == {expected_step}, "AdamW step drift")
        arm.optimizer.zero_grad(set_to_none=True)
        clipped = before > 1.
        return dict(loss=sum(losses)/2.,losses=losses,accuracies=accuracies,
                    gradient_norm_before_clip=before,clipped=clipped,
                    clipped_fraction=(self.counters["clipped_updates"][arm.name]+int(clipped))/(self.local_update+1),
                    clipping_scale=min(1.,1./(before+1e-6)),learning_rate=1e-5,optimizer_step=expected_step)

    def step(self, spec=None):
        if self._failed or not self._at_boundary: raise RuntimeError("Partial/failed common update; restore the previous complete pair")
        if self.local_update >= self.local_updates: raise StopIteration("Frozen Q0-B endpoint reached")
        expected = self.plan[self.local_update+1]
        if spec is not None: require(canonical_hash(spec) == canonical_hash(expected), "Caller spec differs from frozen shared plan")
        spec = expected
        require(spec["update_id"] == self.local_update+1, "Shared plan cursor differs")
        self._sync(); started = time.perf_counter(); self._at_boundary=False
        completed = []
        try:
            p = self.prepare_update(spec)
            results = {}
            for name,batches in (("C",[(p["noisy_A"],p["A"]),(p["noisy_B"],p["B"])]),
                                 ("P",[(p["noisy_A"],p["A"]),(p["noisy_minus_A"],p["minus_A"])])):
                results[name] = self.update_arm(self.arms[name],batches,p,spec["dropout_seed"])
                completed.append(name)
            self._sync(); duration = time.perf_counter()-started
            self.local_update += 1
            c = self.counters; c["task_counts"][spec["task_role"]] += 1
            if spec["task_role"] == "early": c["early_counts"][spec["early_index"]] += 1
            hidden = int(p["mask"].sum()); visible = self.width**2-hidden
            c["allmask_updates"] += int(visible == 0); c["zero_hidden_updates"] += int(hidden == 0)
            if visible == 0:
                key = format(spec["sampled_t"],".9g"); c["allmask_t_counts"][key] = c["allmask_t_counts"].get(key,0)+1
            for name in ("C","P"):
                c["clipped_updates"][name] += int(results[name]["clipped"])
                c["base_crops"][name] += 2 if name == "C" else 1
                c["supervised_terms"][name] += 2
            c["active_seconds"] += duration; self._at_boundary=True
            return dict(parent_update=self.parent_update,local_update=self.local_update,lineage_update=self.lineage_update,
                        global_microstep_per_arm=2*self.local_update,task_role=spec["task_role"],early_index=spec["early_index"],
                        sampled_t=spec["sampled_t"],A=deepcopy(spec["A"]),B=deepcopy(spec["B"]),
                        mask_seed=int(spec["mask_seed"]),dropout_seed=int(spec["dropout_seed"]),
                        pairing=dict(plan_sha256=self.plan_sha256,update_spec_sha256=canonical_hash(spec),
                                     mask_sha256=p["mask_sha256"],dropout_state_sha256=p["dropout_state_sha256"],
                                     visible_count=visible,mask_count=hidden,shared_mask=True,shared_dropout=True,
                                     P_second_target_exact_flip=True,forwards=4,backwards=4,optimizer_steps=2),
                        arms=results,counters=deepcopy(c),step_elapsed_seconds=duration,
                        paired_updates_per_second=1./duration,memory=self._memory(),preflight=self.preflight,test_only=self.test_only)
        except BaseException as exc:
            self._failed=True
            self.failure_info=dict(last_complete_local_update=self.local_update,attempted_update=spec["update_id"],
                                   completed_arms=completed,error_type=type(exc).__name__,error=str(exc))
            raise

    @contextmanager
    def evaluation_context(self, arm="C"):
        model = self.arms[arm].model
        rng = capture_rng(); modes=[(m,m.training) for m in model.modules()]
        try:
            model.eval()
            with torch.inference_mode(): yield model
        finally:
            for module,mode in modes: module.training=mode
            install_rng(rng)

    def _common_state(self, budget_lock, evaluation_completed):
        if self._failed or not self._at_boundary: raise RuntimeError("Cannot checkpoint a partial or failed paired update")
        require(isinstance(budget_lock,dict) and bool(budget_lock), "A fixed budget lock is required")
        if self.budget_lock is not None: require(self.budget_lock == budget_lock, "Budget lock cannot be rewritten")
        self.budget_lock=deepcopy(budget_lock)
        self.evaluation_completed=deepcopy(evaluation_completed)
        return dict(config=deepcopy(self.cfg),identity=deepcopy(self.identity),seed_manifest=deepcopy(self.seed_manifest),
                    source_q0a=deepcopy(self.source_identity),parent_update=self.parent_update,local_update=self.local_update,
                    lineage_update=self.lineage_update,global_microstep_per_arm=2*self.local_update,
                    plan_sha256=self.plan_sha256,plan_next_update=self.local_update+1,
                    rng_state=capture_rng(),rng_policy="Stateless per-update MASK/dropout seeds; frozen crop/role plan; process RNG preserved",
                    counters=deepcopy(self.counters),budget_lock=deepcopy(budget_lock),evaluation_completed=deepcopy(evaluation_completed),
                    preflight=self.preflight,test_only=self.test_only,device_type=self.device.type,
                    runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,parameter_dtype="float32",optimizer_dtype="float32",
                                 autocast="bfloat16" if self.device.type == "cuda" else "CPU_test",
                                 deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))

    def save(self, directory, budget_lock, *, evaluation_completed=None, tag="latest"):
        self._sync()
        common=self._common_state(budget_lock,self.evaluation_completed if evaluation_completed is None else evaluation_completed)
        for arm in self.arms.values():
            validate_arm_payload(arm,dict(model_state=arm.model.state_dict(),optimizer_state=arm.optimizer.state_dict()),self.cfg,self.lineage_update)
        return save_pair(directory,self.arms,common,tag=tag)

    def restore(self, checkpoint, *, budget_lock=None):
        frozen=dict(config=self.cfg,identity=self.identity,seed_manifest=self.seed_manifest,source_q0a=self.source_identity,
                    parent_update=self.parent_update,plan_sha256=self.plan_sha256,preflight=self.preflight,test_only=self.test_only,
                    device_type=self.device.type)
        wanted=budget_lock if budget_lock is not None else self.budget_lock
        if wanted is not None: frozen["budget_lock"]=wanted
        saved=resume_q0b(checkpoint,frozen); common=saved["common"]; n=common["local_update"]
        require(type(n) is int and 0 <= n <= self.local_updates and common["lineage_update"] == self.parent_update+n and
                common["plan_next_update"] == n+1 and common["global_microstep_per_arm"] == 2*n, "Invalid common update boundary")
        c=common["counters"]; roles={"ordinary":0,"early":0}; early=[0]*13
        for u in range(1,n+1):
            spec=self.plan[u]; roles[spec["task_role"]]+=1
            if spec["task_role"] == "early": early[spec["early_index"]]+=1
        require(c["task_counts"] == roles and c["early_counts"] == early, "Checkpoint task counters disagree with frozen plan")
        require(c["base_crops"] == {"C":2*n,"P":n} and c["supervised_terms"] == {"C":2*n,"P":2*n}, "Crop/term counters disagree")
        require(0 <= c["allmask_updates"] <= n and sum(c["allmask_t_counts"].values()) == c["allmask_updates"] and
                0 <= c["zero_hidden_updates"] <= n and math.isfinite(c["active_seconds"]) and c["active_seconds"] >= 0 and
                all(0 <= c["clipped_updates"][a] <= n for a in ("C","P")), "Invalid checkpoint counters")
        for name in ("C","P"): validate_arm_payload(self.arms[name],saved["arms"][name],self.cfg,self.parent_update+n)
        for name in ("C","P"):
            self.arms[name].model.load_state_dict(saved["arms"][name]["model_state"],strict=True)
            self.arms[name].optimizer.load_state_dict(saved["arms"][name]["optimizer_state"])
            self.arms[name].optimizer.zero_grad(set_to_none=True)
        assert_independent_arms(self.arms)
        install_rng(common["rng_state"])
        self.local_update=n; self.counters=deepcopy(c); self.budget_lock=deepcopy(common["budget_lock"])
        self.evaluation_completed=deepcopy(common["evaluation_completed"])
        self._at_boundary,self._failed,self.failure_info=True,False,None
        return dict(local_update=n,lineage_update=self.lineage_update,checkpoint=str(checkpoint),rollback_logs_after_local_update=n)
