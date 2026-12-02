"""Plan tests replay synthetic crops; never generate formal Monte Carlo data."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO=Path(__file__).resolve().parents[2]
for path in (REPO/'src',REPO/'q0_w96_l1_medium_early20/src',REPO/'q0b/src'):
    sys.path.insert(0,str(path))

from critical_ising.stage1_data import inspect_parent_source
from q0.common import canonical_hash,sha256
from q0b import plan,source


def _parents(root):
    result=[]
    for chain in range(2):
        path=root/f'parents_{chain}.npz'
        spins=(2*np.random.default_rng(20+chain).integers(0,2,size=(16,12,12))-1).astype(np.int8)
        np.savez(path,spins=spins,beta=.44068679350977147,length=12,chain=chain,seed=100+chain)
        result.append(inspect_parent_source(path,source_run='synthetic_train',split='train'))
    return result


def test_all_5000_updates_fixed_blocks_cycles_private_rng_and_replay(tmp_path):
    parents=_parents(tmp_path);before=np.random.get_state()
    frozen=plan.freeze_plan(tmp_path/'plan',parents,source_identity='a'*64,
                            _test_only=True,n_updates=5000,width=8)
    after=np.random.get_state()
    assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]
    assert len(frozen)==5000
    assert frozen.manifest['task_counts']=={'ordinary':4000,'early':1000}
    assert frozen.manifest['per_arm_microbatches']==10000
    assert frozen.manifest['total_microbatches']==20000
    early=[]
    for start in range(1,5001,5):
        block=[frozen[i] for i in range(start,start+5)]
        assert [s['task_role'] for s in block].count('ordinary')==4
        assert [s['task_role'] for s in block].count('early')==1
        for spec in block:
            if spec['task_role']=='early':early.append(spec['early_index'])
    for start in range(0,988,13):assert set(early[start:start+13])==set(range(13))
    for update in (1,13,2500,5000):
        spec=frozen[update];a,b=frozen.materialize(spec)
        assert a.shape==b.shape==(1,8,8) and a.dtype==b.dtype==np.uint8
        assert plan._tokens_hash(a)==spec['A']['tokens_sha256']
        assert plan._tokens_hash(b)==spec['B']['tokens_sha256']
        assert np.array_equal(a,1-(1-a))
    for bad in (0,5001,-1):
        with pytest.raises(IndexError):frozen[bad]
    spec=frozen[1];spec['mask_seed']+=1
    assert frozen[1]['mask_seed']!=spec['mask_seed']
    with pytest.raises(ValueError,match='immutable'):frozen.materialize(spec)
    # Repeat is immutable and derives the same identity without sampling again.
    again=plan.freeze_plan(tmp_path/'plan',parents,source_identity='a'*64,
                           _test_only=True,n_updates=5000,width=8)
    assert again.sha256==frozen.sha256==frozen.identity_sha256
    assert again[5000]==frozen[5000]
    assert np.array_equal(again.materialize(1)[0],frozen.materialize(1)[0])


def test_crop_replay_uses_original_transform_and_rejects_tamper(tmp_path):
    parents=_parents(tmp_path)
    pool=plan.ParentPool(parents,seed=321,augment_d4=True,global_spin_flip=True)
    by_key={s.source_key:s for s in parents};replay=plan.CropMaterializer(parents,_test_only=True)
    transforms=set();flips=set()
    for _ in range(128):
        original=pool.sample_batch(batch_size=1,crop_size=8)
        record=plan._provenance(original,by_key)
        transforms.add(record['d4_index']);flips.add(record['spin_flipped'])
        assert np.array_equal(original.tokens,replay.one(record))
    assert transforms==set(range(8)) and flips=={False,True}
    record['spin_flipped']=not record['spin_flipped']
    with pytest.raises(ValueError,match='differs elementwise'):replay.one(record)


def test_plan_wrong_identity_artifact_and_parent_changes_rejected(tmp_path):
    parents=_parents(tmp_path)
    directory=tmp_path/'plan'
    frozen=plan.freeze_plan(directory,parents,source_identity='b'*64,_test_only=True,n_updates=65,width=8)
    with pytest.raises(ValueError,match='source identity'):
        plan.load_plan(directory,parents,expected_source_identity='c'*64)
    path=directory/'shared_update_plan.jsonl';raw=path.read_bytes()
    path.write_bytes(raw+b'\n')
    with pytest.raises(ValueError,match='file hash'):
        plan.load_plan(directory,parents,expected_source_identity='b'*64)
    path.write_bytes(raw)
    parents[0].path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='parent files'):
        plan.load_plan(directory,parents,expected_source_identity='b'*64)
    with pytest.raises(ValueError,match='5000 W96'):
        plan.freeze_plan(tmp_path/'wrong',parents,source_identity='b'*64,n_updates=65,width=8)


def test_schedule_detects_invalid_time_and_early_cycle(tmp_path):
    parents=_parents(tmp_path)
    records=plan._build_records(parents,65,8,plan.seed_manifest())
    assert plan._validate_records(records,65,8)=={'ordinary':52,'early':13}
    early=[s for s in records if s['task_role']=='early']
    assert len({s['early_index'] for s in early})==13
    allmask=next(s for s in early if s['early_index']==0)
    assert allmask['sampled_t']==allmask['sampled_t_requested']==1.
    early[1]['early_index']=early[0]['early_index']
    early[1]['sampled_t_requested']=early[0]['sampled_t_requested']
    early[1]['sampled_t']=early[0]['sampled_t']
    early[1]['record_sha256']=canonical_hash({k:v for k,v in early[1].items() if k!='record_sha256'})
    with pytest.raises(ValueError,match='permutation cycle'):
        plan._validate_records(records,65,8)


def test_source_lists_all_missing_or_corrupt_files_and_rejects_escape(tmp_path):
    artifact=tmp_path/'bad';artifact.write_bytes(b'wrong')
    with pytest.raises(source.SourceVerificationError) as error:
        source._verify_files(tmp_path,{'missing1':'0'*64,'missing2':'0'*64,'bad':'0'*64})
    assert len(error.value.errors)==3
    with pytest.raises(source.SourceVerificationError,match='escapes'):
        source._verify_files(tmp_path,{'../outside':'0'*64})
    with pytest.raises(source.SourceVerificationError,match='Missing pinned publication'):
        source.verify_source(tmp_path,repo_root=tmp_path,pinned_archive=tmp_path/'absent')
    (tmp_path/'PUBLICATION_MANIFEST.json').write_text('{}')
    with pytest.raises(source.SourceVerificationError,match='not the pinned'):
        source.verify_source(tmp_path,repo_root=tmp_path,pinned_archive=tmp_path)
