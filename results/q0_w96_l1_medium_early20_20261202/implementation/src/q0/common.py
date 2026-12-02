"""Immutable run identity, bounded runtime and reproducible independent seeds."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import numpy as np

BASE_COMMIT = '75294f8e5c29f882c718e4f6d2bb69db34c305cf'
STREAM_IDS = {'model':1,'parent':2,'task':3,'early':4,'ordinary_time':5,'corruption':6,
              'validation':7,'generation':8,'bootstrap':9,'preflight':10}
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def json_safe(value):
    if isinstance(value,dict): return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [json_safe(v) for v in value]
    if isinstance(value,Path): return str(value)
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return json_safe(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    return value

def atomic_json(path,value,*,exclusive=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    encoded=json.dumps(json_safe(value),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n'
    temp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        with temp.open('x',encoding='utf8') as f: f.write(encoded); f.flush(); os.fsync(f.fileno())
        if exclusive:
            # A hard link publishes a complete file atomically and refuses to
            # replace an existing immutable destination, even after a crash.
            os.link(temp,path)
        else:
            os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)

def read_json(path): return json.loads(Path(path).read_text(encoding='utf8'))

def append_jsonl(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(json_safe(value),ensure_ascii=False,allow_nan=False)+'\n'); f.flush()

def event(run_dir,name,**payload):
    record={'event':name,'unix_time':time.time(),'utc':datetime.now(timezone.utc).isoformat(),**payload}
    append_jsonl(Path(run_dir)/'logs/events.jsonl',record)
    print(json.dumps(json_safe(record),ensure_ascii=False),flush=True)

def seed_manifest(master=271829,*,preflight=False):
    root=[int(master),10] if preflight else [int(master)]
    streams={name:int(np.random.SeedSequence(root+[sid]).generate_state(1,dtype=np.uint32)[0]) for name,sid in STREAM_IDS.items()}
    rng=np.random.default_rng(streams['generation'])
    seeds=[int(x) for x in rng.integers(0,2**63-1,size=128,dtype=np.int64)]
    assert len(set(seeds))==128
    return {'master_seed':int(master),'preflight':preflight,'derivation':'NumPy SeedSequence; stable numerical stream IDs','stream_ids':STREAM_IDS,'streams':streams,'generation_seeds':seeds}

def source_manifest(repo_root=REPO_ROOT):
    repo_root=Path(repo_root)
    candidates=list((repo_root/'src/critical_ising').rglob('*.py'))
    candidates+=list((repo_root/'q0_w96_l1_medium_early20').rglob('*.py'))
    candidates+=list((repo_root/'q0_w96_l1_medium_early20/configs').glob('*.json'))
    candidates+=list((repo_root/'configs').glob('stage0_l512_*_expanded.json'))
    files={p.relative_to(repo_root).as_posix():sha256(p) for p in sorted(candidates) if 'runs' not in p.relative_to(repo_root).parts}
    return {'base_commit':BASE_COMMIT,'files':files,'aggregate_sha256':canonical_hash(files)}

def validate_config(cfg):
    expected=read_json(PACKAGE_ROOT/'configs/q0.json')
    if cfg != expected: raise ValueError('This fixed training group requires the exact checked-in q0.json; no silent hyperparameter changes.')
    if cfg['base_commit']!=BASE_COMMIT: raise ValueError('Wrong upstream commit')

def environment_report():
    import torch
    import scipy
    import numba
    value={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
           'cuda_version':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
           'numpy':np.__version__,'scipy':scipy.__version__,'numba':numba.__version__,
           'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
           'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
           'utc':datetime.now(timezone.utc).isoformat()}
    if torch.cuda.is_available():
        value.update(gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                     total_memory=torch.cuda.get_device_properties(0).total_memory,
                     flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
                     mem_efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled())
    return value

def initialize_run(run_dir,cfg,*,resume=False):
    run_dir=Path(run_dir).resolve(); validate_config(cfg)
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError('Existing run requires explicit --resume; no output will be overwritten')
    run_dir.mkdir(parents=True,exist_ok=True)
    for name in ('configs','manifests','logs','diagnostics','checkpoints','evaluation','figures','banks'):
        (run_dir/name).mkdir(exist_ok=True)
    source=source_manifest()
    initial={'configs/effective_config.json':cfg,'manifests/seed_manifest.json':seed_manifest(cfg['seed']),
             'manifests/source.json':source}
    for rel,content in initial.items():
        dest=run_dir/rel
        if dest.exists():
            if read_json(dest)!=content: raise ValueError(f'Run identity mismatch: {rel}')
        else:
            if resume: raise ValueError(f'Resume state missing: {rel}')
            atomic_json(dest,content,exclusive=True)
    if not (run_dir/'manifests/environment.json').exists():
        atomic_json(run_dir/'manifests/environment.json',environment_report(),exclusive=True)
    clock=run_dir/'manifests/runtime_budget.json'
    if not clock.exists():
        if resume: raise ValueError('Missing original runtime budget')
        started=time.time()
        atomic_json(clock,{'started_unix':started,'deadline_unix':started+cfg['budget']['total_seconds'],
                           'total_seconds':cfg['budget']['total_seconds'],'scope':'Server experiment wall time, including prepare/preflight/train/evaluation; implementation and unit-test authoring precede this clock.'},exclusive=True)
    return run_dir

def identity(run_dir,cfg):
    run_dir=Path(run_dir)
    src=read_json(run_dir/'manifests/source.json')
    if source_manifest()['aggregate_sha256']!=src['aggregate_sha256']:
        raise ValueError('Experiment source changed since run creation')
    data=run_dir/'manifests/data_manifest.json'
    if not data.exists(): raise ValueError('Missing audited data manifest')
    return {'config_sha256':canonical_hash(cfg),'source_sha256':src['aggregate_sha256'],
            'data_manifest_sha256':sha256(data),'seed_manifest_sha256':sha256(run_dir/'manifests/seed_manifest.json')}

def remaining(run_dir):
    return read_json(Path(run_dir)/'manifests/runtime_budget.json')['deadline_unix']-time.time()

def status(run_dir,state,**payload):
    clock=read_json(Path(run_dir)/'manifests/runtime_budget.json')
    record={'state':state,'updated_unix':time.time(),'elapsed_seconds':time.time()-clock['started_unix'],
            'remaining_seconds':clock['deadline_unix']-time.time(),**payload}
    atomic_json(Path(run_dir)/'status.json',record); return record

@contextmanager
def preserve_rng(model=None):
    import torch
    py=random.getstate(); npstate=np.random.get_state(); cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes=[(m,m.training) for m in model.modules()] if model is not None else []
    try: yield
    finally:
        random.setstate(py); np.random.set_state(npstate); torch.set_rng_state(cpu)
        if cuda is not None: torch.cuda.set_rng_state_all(cuda)
        for m,mode in modes: m.training=mode

def sync(device='cuda'):
    import torch
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)
