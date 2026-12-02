"""Immutable, one-based shared updates and exact upstream ParentPool replay."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from critical_ising.stage1_data import ParentPool, assert_disjoint_splits
from q0.common import canonical_hash, read_json, sha256

MASTER_SEED = 271830
STREAM_IDS = {'task':1,'early':2,'ordinary_time':3,'parent_A':4,'parent_B':5,
              'mask':6,'dropout':7,'bootstrap':8,'evaluation':9,'preflight':10}
EARLY_TIMES = tuple(math.cos(math.pi*j/128.) for j in range(13))


def seed_manifest(master_seed=MASTER_SEED):
    if master_seed!=MASTER_SEED:
        raise ValueError('Q0-B fixed master seed is 271830')
    streams={name:int(np.random.SeedSequence([master_seed,sid]).generate_state(1,dtype=np.uint32)[0])
             for name,sid in STREAM_IDS.items()}
    return dict(master_seed=master_seed,stream_ids=STREAM_IDS,streams=streams,
                derivation='NumPy SeedSequence([271830, stable integer stream ID]); no Python hash()',
                generation='Reuse the 128 Q0-A generation seeds without alteration')


def _tokens_hash(tokens):
    array=np.ascontiguousarray(tokens,dtype=np.uint8)
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def _publish(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=content:
            raise FileExistsError(f'Refusing to alter frozen plan artifact: {path}')
        return
    temp=path.with_name(path.name+'.'+uuid4().hex+'.partial')
    try:
        with temp.open('xb') as handle:
            handle.write(content);handle.flush();os.fsync(handle.fileno())
        if os.name=='nt':os.rename(temp,path)
        else:os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def _encode(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')


def _train_sources(sources,*,test_only):
    if isinstance(sources,dict):
        assert_disjoint_splits(sources);sources=sources['train']
    sources=tuple(sources)
    if not sources or any(s.split!='train' for s in sources):
        raise ValueError('Shared plan accepts only training parent sources')
    assert_disjoint_splits({'train':sources})
    if not test_only and (len(sources)!=8 or any(s.n_samples!=512 or s.length!=512 for s in sources)):
        raise ValueError('Formal Q0-B uses all 8 x 512 L512 training parents')
    return sources


def _parent_manifest(sources):
    return [dict(source_key=s.source_key,split_key=s.split_key,source_run=s.source_run,
                 split=s.split,chain=s.chain,seed=s.seed,n_samples=s.n_samples,length=s.length,
                 sha256=sha256(s.path)) for s in sources]


class _ReplayDraws:
    """Only supplies the four already-frozen draws to the ORIGINAL crop routine."""
    def __init__(self,record):
        self.values=iter((record['top'],record['left'],record['d4_index'],int(record['spin_flipped'])))
        self.calls=0

    def integers(self,low,high=None,**kwargs):
        if kwargs or high is None:
            raise ValueError('Unexpected upstream crop RNG contract')
        value=next(self.values);self.calls+=1
        if not low<=value<high:
            raise ValueError('Frozen crop draw lies outside upstream range')
        return value


class CropMaterializer:
    def __init__(self,sources,*,_test_only=False):
        self.sources=_train_sources(sources,test_only=_test_only)
        self.by_key={s.source_key:s for s in self.sources}
        self.pool=ParentPool(self.sources,seed=0,augment_d4=True,global_spin_flip=True,parent_limit=None)

    def one(self,record):
        source=self.by_key.get(record['source_key'])
        if source is None:
            raise ValueError('Frozen crop source is absent from verified training pool')
        fixed=dict(split_key=source.split_key,source_run=source.source_run,split=source.split,
                   chain=source.chain,seed=source.seed)
        if any(record.get(key)!=value for key,value in fixed.items()):
            raise ValueError('Frozen crop parent identity differs')
        parent=record['parent_index'];width=record['crop_size']
        if type(parent)!=int or not 0<=parent<source.n_samples or record['ordinal']!=parent:
            raise ValueError('Frozen parent ordinal is out of range or inconsistent')
        rng=_ReplayDraws(record)
        crop,top,left,d4,flip=self.pool._make_crop(source,parent,width,rng,
                                                 augment_d4=True,global_spin_flip=True)
        if rng.calls!=4:
            raise ValueError('Original ParentPool crop RNG contract changed')
        batch=ParentPool._assemble([(source,parent,crop,top,left,d4,flip)],width)
        tokens=np.asarray(batch.tokens,dtype=np.uint8)
        if _tokens_hash(tokens)!=record['tokens_sha256']:
            raise ValueError('Replayed crop differs elementwise from original ParentPool output')
        return tokens

    def __call__(self,spec):
        return self.one(spec['A']),self.one(spec['B'])

    def clear_cache(self):
        self.pool.clear_cache()


def materialize_crops(spec,sources,*,_test_only=False):
    """Convenience single replay. Use FrozenPlan.materialize to retain parent cache."""
    return CropMaterializer(sources,_test_only=_test_only)(spec)


def _provenance(batch,by_key):
    source=by_key[batch.source_keys[0]];parent=int(batch.parent_indices[0])
    return dict(source_key=source.source_key,split_key=source.split_key,source_run=source.source_run,
                split=source.split,chain=source.chain,seed=source.seed,parent_index=parent,ordinal=parent,
                top=int(batch.top[0]),left=int(batch.left[0]),crop_xy=[int(batch.top[0]),int(batch.left[0])],
                d4_index=int(batch.d4_index[0]),spin_flipped=bool(batch.spin_flipped[0]),
                crop_size=batch.crop_size,tokens_sha256=_tokens_hash(batch.tokens))


def _build_records(sources,n_updates,width,seeds):
    streams=seeds['streams'];rngs={key:np.random.default_rng(value) for key,value in streams.items()}
    pools={name:ParentPool(sources,seed=streams['parent_'+name],augment_d4=True,
                           global_spin_flip=True,parent_limit=None) for name in ('A','B')}
    # Storage cache sharing consumes no RNG and avoids two L512 parent copies.
    pools['B']._cache=pools['A']._cache
    materializer=CropMaterializer(sources,_test_only=True)
    materializer.pool._cache=pools['A']._cache
    by_key={s.source_key:s for s in sources};early=[];records=[]
    roles=[]
    for update in range(1,n_updates+1):
        if not roles:
            roles=list(rngs['task'].permutation(['ordinary']*4+['early']))
        role=str(roles.pop(0));early_index=-1
        if role=='early':
            if not early:early=list(rngs['early'].permutation(13))
            early_index=int(early.pop(0));requested=EARLY_TIMES[early_index]
        else:
            requested=float(rngs['ordinary_time'].uniform(.2,1.))
        actual=float(np.float32(requested))
        if role=='ordinary' and actual>=1.:
            actual=float(np.nextafter(np.float32(1.),np.float32(0.)))
        crops={name:pools[name].sample_batch(batch_size=1,crop_size=width) for name in ('A','B')}
        spec=dict(update_id=update,task_role=role,early_index=early_index,
                  sampled_t=actual,sampled_t_requested=requested,
                  A=_provenance(crops['A'],by_key),B=_provenance(crops['B'],by_key),
                  mask_seed=int(rngs['mask'].integers(0,2**63-1,dtype=np.int64)),
                  dropout_seed=int(rngs['dropout'].integers(0,2**63-1,dtype=np.int64)))
        a,b=materializer(spec)
        if not np.array_equal(a,crops['A'].tokens) or not np.array_equal(b,crops['B'].tokens):
            raise AssertionError('Original/replay crop mismatch while freezing shared plan')
        spec['record_sha256']=canonical_hash(spec);records.append(spec)
    pools['A'].clear_cache();pools['B'].clear_cache();materializer.clear_cache()
    return records


def _validate_records(records,n_updates,width):
    if len(records)!=n_updates or n_updates%5:
        raise ValueError('Frozen plan must contain complete five-update blocks')
    early=[];counts={'ordinary':0,'early':0};mask_seeds=set();dropout_seeds=set()
    for update,spec in enumerate(records,1):
        core={k:v for k,v in spec.items() if k!='record_sha256'}
        if spec.get('record_sha256')!=canonical_hash(core) or spec['update_id']!=update:
            raise ValueError('Shared update identity/hash mismatch')
        role=spec['task_role'];requested=spec['sampled_t_requested'];actual=spec['sampled_t']
        if role not in counts or not math.isfinite(actual):raise ValueError('Invalid task/time')
        expected=float(np.float32(requested))
        if role=='ordinary':
            if spec['early_index']!=-1 or not .2<=requested<1.:
                raise ValueError('Invalid ordinary update')
            expected=min(expected,float(np.nextafter(np.float32(1.),np.float32(0.))))
        else:
            index=spec['early_index']
            if type(index)!=int or not 0<=index<13 or requested!=EARLY_TIMES[index]:
                raise ValueError('Invalid early update')
            early.append(index)
        if actual!=expected:raise ValueError('Actual sampled_t differs from frozen FP32 conversion')
        for name in ('A','B'):
            if spec[name]['crop_size']!=width or spec[name]['crop_xy']!=[spec[name]['top'],spec[name]['left']]:
                raise ValueError('Frozen crop width/coordinate identity mismatch')
        for key,seen in (('mask_seed',mask_seeds),('dropout_seed',dropout_seeds)):
            seed=spec[key]
            if type(seed)!=int or not 0<=seed<2**63 or seed in seen:
                raise ValueError('Repeated or invalid per-update random seed')
            seen.add(seed)
        counts[role]+=1
        if update%5==0:
            roles=[s['task_role'] for s in records[update-5:update]]
            if roles.count('ordinary')!=4 or roles.count('early')!=1:
                raise ValueError('Every five updates must contain four ordinary and one early')
    for start in range(0,len(early),13):
        cycle=early[start:start+13]
        if len(set(cycle))!=len(cycle):raise ValueError('Early permutation cycle repeats an index')
    return counts


class FrozenPlan:
    """Integer indexing is deliberately 1..N, matching logged optimizer updates."""
    def __init__(self,directory,manifest,records,sources):
        self.directory=Path(directory);self.manifest=deepcopy(manifest)
        self.sha256=manifest['identity_sha256'];self.identity_sha256=self.sha256
        self._records=records
        self._materializer=CropMaterializer(sources,_test_only=manifest['test_only'])

    def __len__(self):return len(self._records)

    def __getitem__(self,update_id):
        if type(update_id)!=int or not 1<=update_id<=len(self):
            raise IndexError('Shared plan update IDs are one-based, 1..N')
        return deepcopy(self._records[update_id-1])

    def materialize(self,update_or_spec):
        spec=self[update_or_spec] if isinstance(update_or_spec,int) else update_or_spec
        update=spec['update_id']
        if spec!=self[update]:raise ValueError('Supplied update differs from immutable shared plan')
        return self._materializer(spec)

    def clear_cache(self):self._materializer.clear_cache()


def load_plan(output_dir,sources,*,expected_source_identity):
    directory=Path(output_dir);manifest=read_json(directory/'shared_update_plan_manifest.json')
    core={k:v for k,v in manifest.items() if k!='identity_sha256'}
    if canonical_hash(core)!=manifest['identity_sha256']:
        raise ValueError('Frozen plan manifest hash mismatch')
    if manifest['source_identity_sha256']!=expected_source_identity:
        raise ValueError('Frozen plan source identity mismatch')
    source_list=_train_sources(sources,test_only=manifest['test_only'])
    if _parent_manifest(source_list)!=manifest['parents']:
        raise ValueError('Frozen plan parent files/identities differ')
    path=directory/'shared_update_plan.jsonl'
    if sha256(path)!=manifest['plan_file_sha256']:
        raise ValueError('Frozen plan file hash mismatch')
    records=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    counts=_validate_records(records,manifest['n_updates'],manifest['width'])
    if counts!=manifest['task_counts'] or manifest['seeds']!=seed_manifest():
        raise ValueError('Frozen plan seed/task manifest differs')
    if not manifest['test_only'] and (len(records)!=5000 or manifest['width']!=96):
        raise ValueError('Formal Q0-B requires exactly 5000 W96 shared updates')
    return FrozenPlan(directory,manifest,records,source_list)


def freeze_plan(output_dir,sources,*,source_identity,master_seed=MASTER_SEED,
                _test_only=False,n_updates=5000,width=96):
    if not isinstance(source_identity,str) or len(source_identity)!=64:
        raise ValueError('source_identity must be the verified SourceBundle identity SHA256')
    if not _test_only and (n_updates!=5000 or width!=96):
        raise ValueError('Formal Q0-B freezes exactly 5000 W96 updates')
    if n_updates<5 or n_updates%5:raise ValueError('Complete five-update blocks required')
    seeds=seed_manifest(master_seed);directory=Path(output_dir)
    if (directory/'shared_update_plan_manifest.json').exists():
        plan=load_plan(directory,sources,expected_source_identity=source_identity)
        if (plan.manifest['test_only'],len(plan),plan.manifest['width'])!=(_test_only,n_updates,width):
            raise ValueError('Existing shared plan belongs to another protocol')
        return plan
    source_list=_train_sources(sources,test_only=_test_only)
    parents=_parent_manifest(source_list)
    records=_build_records(source_list,n_updates,width,seeds)
    counts=_validate_records(records,n_updates,width)
    content=b''.join(_encode(record)+b'\n' for record in records)
    core=dict(schema='q0b-shared-update-plan-v1',source_identity_sha256=source_identity,
        n_updates=n_updates,width=width,test_only=bool(_test_only),seeds=seeds,parents=parents,
        plan_file_sha256=hashlib.sha256(content).hexdigest(),task_counts=counts,
        per_arm_microbatches=2*n_updates,total_microbatches=4*n_updates,
        crops='A/B independent original ParentPool draws with D4/global flip; P second is exact post-augmentation -A',
        replay='Original ParentPool._make_crop and _assemble; all frozen crops checked elementwise',
        parent_pool='All source parents; no subset; normal coincidental A/B repeats allowed')
    manifest=dict(core,identity_sha256=canonical_hash(core))
    _publish(directory/'shared_update_plan.jsonl',content)
    _publish(directory/'shared_update_plan_manifest.json',_encode(manifest)+b'\n')
    return FrozenPlan(directory,manifest,records,source_list)
