"""Recovery contracts and failure labels; no server or GPU is used here."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

PACKAGE=Path(__file__).resolve().parents[1]
for path in (PACKAGE/'src',PACKAGE.parent/'src'):
    if str(path) not in sys.path: sys.path.insert(0,str(path))

from q0 import runner
from q0.budget import BudgetInfeasible


def test_gpu_task_identity_excludes_numerical_predictions():
    micro=dict(role='early',early_index=0,sampled_t=1.,sampled_t_float64=1.,global_microstep=7,
               K=0,mask_count=9216,spin_flipped=True,d4_index=3,source_key='train:c0',
               split_key='train',parent_index=2,top=7,left=3,width=96,rope_scale=1.,
               clean_sha256='clean',mask_sha256='mask',loss=.692,accuracy=.51)
    expected=[dict(learning_rate=1e-5,microsteps=[micro])]
    actual=deepcopy(expected); actual[0]['microsteps'][0].update(loss=.6920001,accuracy=.5100001)
    assert runner._same_training_tasks(expected,actual)
    actual[0]['microsteps'][0]['mask_sha256']='different'
    assert not runner._same_training_tasks(expected,actual)


def test_completed_final_checkpoint_recovers_missing_metadata(tmp_path,monkeypatch):
    folder=tmp_path/'checkpoints'; folder.mkdir()
    (folder/'final.pt').write_bytes(b'trusted checkpoint already restored by engine')
    monkeypatch.setattr(runner.C,'event',lambda *a,**k:None)
    engine=SimpleNamespace(update=5000,global_microstep=10000)
    metadata=runner._recover_final_metadata(engine,tmp_path,{'locked_updates':5000})
    assert metadata['reached_locked_endpoint'] and metadata['stop_reason'] is None
    assert (folder/'final.json').is_file()
    assert runner._recover_final_metadata(engine,tmp_path,{'locked_updates':5000})==metadata
    (folder/'final.pt').write_bytes(b'changed checkpoint bytes')
    with pytest.raises(ValueError,match='metadata'):
        runner._recover_final_metadata(engine,tmp_path,{'locked_updates':5000})


def test_budget_and_scientific_failures_have_distinct_states():
    assert runner._failure_state(runner.RunInterrupted('signal'))=='interrupted'
    assert runner._failure_state(BudgetInfeasible('deadline'))=='budget_incomplete'
    assert runner._failure_state(FloatingPointError('invalid logits'))=='numerical_failure'
    assert runner._failure_state(RuntimeError('gradient norm is non-finite'))=='numerical_failure'
    DataQualityError=type('DataQualityError',(RuntimeError,),{})
    assert runner._failure_state(DataQualityError('ESS below gate'))=='data_quality_failed'
    assert runner._failure_state(ValueError('source identity changed'))=='validation_failed'


def test_summary_and_raw_logs_both_rollback(tmp_path,monkeypatch):
    logs=tmp_path/'logs'; logs.mkdir()
    monkeypatch.setattr(runner.C,'event',lambda *a,**k:None)
    for name in ('training.jsonl','training_summary.jsonl'):
        rows=[{'update':u,'global_microstep':u*2,'identity':i} for i,u in enumerate([100,200,300,200])]
        (logs/name).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    runner._reconcile_logs(tmp_path,200)
    for name in ('training.jsonl','training_summary.jsonl'):
        rows=[json.loads(x) for x in (logs/name).read_text().splitlines()]
        assert [r['update'] for r in rows]==[100,200]
        assert rows[-1]['identity']==3
    assert len(list((logs/'rolled_back').glob('*.jsonl')))==2


def test_intermediate_boundary_replayed_but_final_not_duplicated(tmp_path,monkeypatch):
    # Resume re-enters the same 5k boundary; the evaluator owns its artifact cache.
    evaluation=SimpleNamespace()
    calls=[]
    evaluation.generate_evaluate=lambda *a,**k: calls.append(k['step']) or {'complete':True}
    monkeypatch.setitem(sys.modules,'q0.evaluation',evaluation)
    monkeypatch.setattr(runner,'STOP_REQUESTED',False)
    monkeypatch.setattr(runner,'_deadline',lambda run:time.time()+100000)
    monkeypatch.setattr(runner,'_scalar_allmask',lambda *a,**k:None)
    monkeypatch.setattr(runner,'_diagnostic_event',lambda *a,**k:{'complete':True})
    (tmp_path/'checkpoints').mkdir()
    def save(path,lock):
        Path(path).write_bytes(b'checkpoint'); return {'update':5000}
    engine=SimpleNamespace(update=5000,model=object(),save=save)
    cfg={'training':{'checkpoint_interval':500,'diagnostic_interval':2500,'intermediate_updates':[5000,10000]}}
    lock={'locked_updates':15000,'final_evaluation_reserve_seconds':5000,'runtime_checkpoint_margin_seconds':120}
    assert runner._events_at_boundary(engine,tmp_path,cfg,lock)
    assert calls==[5000]
    assert runner._events_at_boundary(engine,tmp_path,cfg,dict(lock,locked_updates=5000))
    assert calls==[5000]
