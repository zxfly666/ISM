"""Read-only verification of the single published Q0-A lineage.

No missing parent, bank, checkpoint, or generated sample is regenerated. Paths
are runtime locations; portable identity is derived only from pinned content.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from q0.common import canonical_hash, read_json, sha256

PUBLICATION_COMMIT = 'c0693904a9859b072c4c4c7fdb07793abc0867bf'
PUBLICATION_SHA256 = '0622b969b9a189ed3e69c286128d000aea560350a3d691cfd2eff262c5e9e2f4'
SOURCE_SHA256 = '432b4128826814b459ae60cc536da540618091df3662efcbbb7b27ad0f358221'
CHECKPOINT_SHA256 = '2c77fda2358c0e7558da97e584107adb09557f98e52a8efeb7c65d106240de2a'
PINNED_METADATA = (
    'EXPORT_MANIFEST.json', 'manifests/source.json', 'manifests/seed_manifest.json',
    'manifests/data_manifest.json', 'manifests/data_quality.json', 'manifests/data_plan.json',
    'configs/effective_config.json', 'configs/budget_lock.json', 'checkpoints/final.json',
    'evaluation/final/identity.json', 'evaluation/final/summary.json', 'evaluation/final_status.json',
)


class SourceVerificationError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__('Q0-A source verification failed:\n' + '\n'.join(f'- {e}' for e in self.errors))


def _inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise SourceVerificationError([f'Path escapes source root: {relative}'])
    return path


def _verify_files(root, records):
    errors = []
    for name, record in records.items():
        path = _inside(root, name)
        digest = record['sha256'] if isinstance(record, dict) else record
        if not path.is_file():
            errors.append(f'Missing: {path}')
        elif sha256(path) != digest:
            errors.append(f'SHA256 mismatch: {path}')
        elif isinstance(record, dict) and 'bytes' in record and path.stat().st_size != record['bytes']:
            errors.append(f'Byte length mismatch: {path}')
    if errors:
        raise SourceVerificationError(errors)


def _state_hash(state):
    import torch
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _verify_checkpoint(state, config, identity, seed_manifest, budget, sources, model_hash):
    import torch
    from q0.training import CHECKPOINT_SCHEMA, MODEL_CONFIG, make_model, TaskSchedule
    expected = dict(schema=CHECKPOINT_SCHEMA, config=config, identity=identity,
                    seed_manifest=seed_manifest, locked_updates=15000, budget_lock=budget,
                    update=15000, global_microstep=30000, preflight=False, test_only=False,
                    device_type='cuda')
    errors = [f'Checkpoint {key} differs from pinned completed Q0-A'
              for key, value in expected.items() if state.get(key) != value]
    required = ('model_state', 'optimizer_state', 'parent_manifest', 'selected_parent_indices',
                'task_schedule', 'parent_rng', 'model_cpu_rng', 'model_cuda_rng', 'corruption_rng', 'counters')
    errors.extend(f'Checkpoint missing {key}' for key in required if key not in state)
    if errors:
        raise SourceVerificationError(errors)
    if config['model'] != MODEL_CONFIG:
        raise SourceVerificationError(['Q0-A Medium architecture changed'])
    # Initialization must not perturb the caller's model/dropout random streams.
    with torch.random.fork_rng(devices=[]):
        model = make_model(config['model'], 'cpu')
    if sum(p.numel() for p in model.parameters()) != 1603840:
        raise SourceVerificationError(['Q0-A parameter count differs'])
    saved = state['model_state']; template = model.state_dict()
    if set(saved) != set(template):
        raise SourceVerificationError(['Model state keys differ'])
    for key, value in saved.items():
        if value.shape != template[key].shape or value.dtype != template[key].dtype:
            errors.append(f'Model shape/dtype mismatch: {key}')
        elif value.is_floating_point() and not bool(torch.isfinite(value).all()):
            errors.append(f'Nonfinite model tensor: {key}')
    if _state_hash(saved) != model_hash:
        errors.append('Checkpoint model hash differs from pinned final generated model')
    optimizer = state['optimizer_state']; groups = optimizer.get('param_groups', [])
    parameters = list(model.parameters())
    if len(groups) != 1 or groups[0].get('params') != list(range(len(parameters))):
        errors.append('AdamW parameter order/grouping differs')
    else:
        group = groups[0]
        for key, expected_value in dict(lr=1e-5, betas=(.9,.95), eps=1e-8, weight_decay=.01).items():
            if group.get(key) != expected_value:
                errors.append(f'AdamW hyperparameter differs: {key}')
        moments = optimizer.get('state', {})
        if set(moments) != set(group['params']):
            errors.append('AdamW per-parameter states incomplete')
        else:
            for pid, parameter in zip(group['params'], parameters, strict=True):
                item = moments[pid]
                step = item.get('step')
                if not isinstance(step,torch.Tensor) or step.numel()!=1 or step.dtype!=torch.float32 or float(step)!=15000:
                    errors.append(f'AdamW step is not FP32 15000: {pid}')
                for name in ('exp_avg','exp_avg_sq'):
                    value = item.get(name)
                    if not isinstance(value,torch.Tensor) or value.shape!=parameter.shape or value.dtype!=torch.float32:
                        errors.append(f'AdamW moment shape/dtype differs: {pid}/{name}')
                    elif not bool(torch.isfinite(value).all()):
                        errors.append(f'Nonfinite AdamW moment: {pid}/{name}')
                    elif name=='exp_avg_sq' and bool((value<0).any()):
                        errors.append(f'Negative AdamW second moment: {pid}')
    parent_records = [dict(source_run=s.source_run, split=s.split, chain=s.chain, seed=s.seed,
                           n_samples=s.n_samples, length=s.length, file=s.path.name, sha256=sha256(s.path))
                      for s in sources['train']]
    if state['parent_manifest'] != parent_records:
        errors.append('Checkpoint training parents differ from verified complete source pool')
    if len(sources['train'])!=8 or any(s.n_samples!=512 or s.length!=512 for s in sources['train']):
        errors.append('Q0-A must contain exactly eight L512 training chains of 512 parents')
    # Q0-A serializes ParentPool's tuple-valued property into JSON-like lists.
    wanted_indices = {s.source_key:list(range(s.n_samples)) for s in sources['train']}
    if state['selected_parent_indices'] != wanted_indices:
        errors.append('Checkpoint did not use all 4096 training parents')
    schedule = TaskSchedule(1,2,3)
    try:
        schedule.load_state_dict(state['task_schedule'])
        if schedule.microsteps!=30000:
            errors.append('Checkpoint task clock differs from 30000 microsteps')
        probe=np.random.default_rng(); probe.bit_generator.state=state['parent_rng']
        torch.Generator(device='cpu').set_state(state['model_cpu_rng'].cpu())
        for name in ('model_cuda_rng','corruption_rng'):
            value=state[name]
            if not isinstance(value,torch.Tensor) or value.dtype!=torch.uint8 or value.ndim!=1 or not value.numel():
                errors.append(f'Invalid saved CUDA RNG payload: {name}')
    except (ValueError,TypeError,KeyError,RuntimeError) as exc:
        errors.append(f'Invalid complete source RNG/task payload: {exc}')
    if errors:
        raise SourceVerificationError(errors)


@dataclass(frozen=True)
class SourceBundle:
    source_run: Path
    checkpoint_path: Path
    checkpoint: dict[str,Any]
    sources: dict
    manifest: dict
    generation_seeds: tuple[int,...]
    generated_spins: np.ndarray
    bank_paths: dict[str,Path]

    @property
    def identity_sha256(self):
        return self.manifest['identity_sha256']


def verify_source(source_run, *, repo_root, pinned_archive, checkpoint_path=None):
    """Verify pinned publication and live data without changing either location."""
    root=Path(source_run).resolve(); repo=Path(repo_root).resolve(); pinned=Path(pinned_archive).resolve()
    publication=pinned/'PUBLICATION_MANIFEST.json'
    if not publication.is_file():
        raise SourceVerificationError([f'Missing pinned publication manifest: {publication}'])
    if sha256(publication)!=PUBLICATION_SHA256:
        raise SourceVerificationError(['Publication manifest is not the pinned c0693904 version'])
    pub=read_json(publication)
    _verify_files(pinned,{name:pub['files'][name] for name in PINNED_METADATA})
    metadata={name:read_json(pinned/name) for name in PINNED_METADATA}
    source=metadata['manifests/source.json']
    if source['aggregate_sha256']!=SOURCE_SHA256 or canonical_hash(source['files'])!=SOURCE_SHA256:
        raise SourceVerificationError(['Pinned Q0-A source aggregate differs'])
    # Verify all original .py/config files; new q0b files are a separate source identity.
    _verify_files(repo,source['files'])
    implementation={name:record for name,record in pub['files'].items()
                    if name.startswith('implementation/') and (name.endswith('.py') or name.endswith('.json'))}
    _verify_files(pinned,implementation)
    live_metadata={name:pub['files'][name] for name in PINNED_METADATA if name!='EXPORT_MANIFEST.json'}
    _verify_files(root,live_metadata)
    data_manifest=metadata['manifests/data_manifest.json']; exports=metadata['EXPORT_MANIFEST.json']
    checkpoint=Path(checkpoint_path).resolve() if checkpoint_path is not None else root/'checkpoints/final.pt'
    required=dict(data_manifest['files'])
    for i in range(128):
        name=f'evaluation/final/samples/sample_{i:03d}.npz'
        required[name]=exports['files'][name]
    missing=[f'Missing: {checkpoint}'] if not checkpoint.is_file() else []
    try:
        _verify_files(root,required)
    except SourceVerificationError as exc:
        missing.extend(exc.errors)
    if missing:
        raise SourceVerificationError(missing)
    if sha256(checkpoint)!=CHECKPOINT_SHA256:
        raise SourceVerificationError(['Final checkpoint SHA256 differs from pinned Q0-A'])
    final_meta=metadata['checkpoints/final.json']; final_status=metadata['evaluation/final_status.json']
    if final_meta['sha256']!=CHECKPOINT_SHA256 or final_meta['update']!=15000 or not final_meta['reached_locked_endpoint']:
        raise SourceVerificationError(['Q0-A is not the completed 15000-update endpoint'])
    if not final_status['complete'] or not final_status['reached_locked_endpoint']:
        raise SourceVerificationError(['Q0-A evaluation is incomplete'])
    from q0.data import load_sources
    sources=load_sources(root)
    config=metadata['configs/effective_config.json']; seeds=metadata['manifests/seed_manifest.json']
    identity=dict(config_sha256=canonical_hash(config),source_sha256=SOURCE_SHA256,
        data_manifest_sha256=sha256(root/'manifests/data_manifest.json'),
        seed_manifest_sha256=sha256(root/'manifests/seed_manifest.json'))
    budget=metadata['configs/budget_lock.json']
    if budget['identity']!=identity or budget['locked_updates']!=15000:
        raise SourceVerificationError(['Source budget identity/endpoint differs'])
    gen_seeds=tuple(seeds['generation_seeds']); summary=metadata['evaluation/final/summary.json']
    gen_id=metadata['evaluation/final/identity.json']
    if len(gen_seeds)!=128 or len(set(gen_seeds))!=128 or summary['generation_seeds']!=list(gen_seeds):
        raise SourceVerificationError(['Source 128 generated seed identities differ'])
    if summary['generation_count']!=128 or not summary['complete'] or gen_id['seeds_sha256']!=canonical_hash(list(gen_seeds)):
        raise SourceVerificationError(['Source 128-sample evaluation identity differs'])
    arrays=[]
    for i,seed in enumerate(gen_seeds):
        with np.load(root/f'evaluation/final/samples/sample_{i:03d}.npz',allow_pickle=False) as z:
            spins=z['spins']
            if int(z['generation_id'])!=i or int(z['seed'])!=seed or spins.shape!=(96,96) or not np.isin(spins,[-1,1]).all():
                raise SourceVerificationError([f'Invalid Q0-A generated sample identity/content: {i}'])
            arrays.append(np.asarray(spins,dtype=np.int8))
    import torch
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    _verify_checkpoint(state,config,identity,seeds,budget,sources,gen_id['model_sha256'])
    core=dict(schema='q0b-source-v1',publication_repository='zxfly666/ISM',publication_commit=PUBLICATION_COMMIT,
        publication_manifest_sha256=PUBLICATION_SHA256,q0a_source_sha256=SOURCE_SHA256,
        checkpoint_sha256=CHECKPOINT_SHA256,model_sha256=gen_id['model_sha256'],
        config_sha256=identity['config_sha256'],q0a_config=config,q0a_identity=identity,parent_update=15000,
        data_manifest_sha256=identity['data_manifest_sha256'],generation_seeds=list(gen_seeds),
        generated_files={f'sample_{i:03d}.npz':exports['files'][f'evaluation/final/samples/sample_{i:03d}.npz']['sha256'] for i in range(128)},
        banks=data_manifest['banks'],all_parent_files_verified=True,all_quality_evidence_verified=True)
    manifest=dict(core,identity_sha256=canonical_hash(core))
    bank_paths={name:_inside(root,record['path']) for name,record in data_manifest['banks'].items()}
    generated=np.stack(arrays); generated.setflags(write=False)
    return SourceBundle(root,checkpoint,state,sources,manifest,gen_seeds,generated,bank_paths)
