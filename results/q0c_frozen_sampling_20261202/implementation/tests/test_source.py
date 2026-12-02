"""Read-only source interfaces and immutable manifest tests; no GPU or sampling."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO=Path(__file__).resolve().parents[2]
for directory in (REPO/'src',REPO/'q0_w96_l1_medium_early20/src',REPO/'q0b/src',REPO/'q0c/src'):
    sys.path.insert(0,str(directory))

from q0.common import read_json,sha256
from q0c import source


def _bundle():
    original=SimpleNamespace(identity_sha256='a'*64,generation_seeds=tuple(range(1000,1128)),
        source_run=Path('/synthetic/q0a'),checkpoint_path=Path('/synthetic/q0a/final.pt'),
        checkpoint={'update':15000},sources={},generated_spins=np.empty((0,96,96),np.int8),bank_paths={})
    manifest={'identity_sha256':'b'*64,'checkpoint_sha256':source.q0a_reader.CHECKPOINT_SHA256,
              'model_sha256':'c'*64,'final_reference':{'split':'test','width':96,'reference_count':2048}}
    probe={'single_relative_errors':[{'sampled_t':.999,'main':.45,'far':.63}]}
    return source.Q0CSourceBundle(original,manifest,probe)


def _config():
    return {'parent_update':15000,'training_updates':0,'arms':deepcopy(source.ARMS),
            'sampling':{'reference_split':'test','common_candidates':[128,64]}}


def test_seed_prefix_never_regenerates_or_extends_source():
    bundle=_bundle()
    assert bundle.seed_prefix(64)==bundle.generation_seeds[:64]
    assert bundle.seed_prefix(128)==bundle.generation_seeds
    for n in (0,-1,129,True,64.):
        with pytest.raises(ValueError,match='prefix'):bundle.seed_prefix(n)
    copied=bundle.single_spin_relative_errors
    copied[0]['far']=0.
    assert bundle.single_spin_relative_errors[0]['far']==.63


def test_manifests_bind_test_and_original_seeds_without_overwrite(tmp_path):
    bundle=_bundle();code={'aggregate_sha256':'d'*64,'files':{}}
    records=source.freeze_manifests(tmp_path,bundle,config=_config(),code_manifest=code)
    assert set(records)=={'q0a_source.json','source.json','seeds.json','reference.json',
                          'single_spin_probe.json','protocol_binding.json'}
    before={name:sha256(tmp_path/name) for name in records}
    assert read_json(tmp_path/'reference.json')['split']=='test'
    assert read_json(tmp_path/'seeds.json')['generation_seeds']==list(range(1000,1128))
    assert read_json(tmp_path/'protocol_binding.json')['training_updates']==0
    source.freeze_manifests(tmp_path,bundle,config=_config(),code_manifest=code)
    assert before=={name:sha256(tmp_path/name) for name in records}
    with pytest.raises(ValueError,match='identity differs'):
        source.freeze_manifests(tmp_path,bundle,config=_config(),
                                code_manifest={'aggregate_sha256':'e'*64,'files':{}})
    assert before=={name:sha256(tmp_path/name) for name in records}


@pytest.mark.parametrize('change',['training','reference','arms'])
def test_manifest_rejects_protocol_drift(tmp_path,change):
    cfg=_config()
    if change=='training':cfg['training_updates']=5000
    elif change=='reference':cfg['sampling']['reference_split']='val'
    else:cfg['arms']['S256']['steps']=128
    with pytest.raises(ValueError,match='fixed four-arm'):
        source.freeze_manifests(tmp_path,_bundle(),config=cfg,code_manifest={'aggregate_sha256':'d'*64})
    assert not list(tmp_path.iterdir())


def test_original_q0a_check_rejects_other_lineage_before_reference_access(tmp_path,monkeypatch):
    wrong=SimpleNamespace(manifest={'checkpoint_sha256':'0'*64,'publication_commit':source.q0a_reader.PUBLICATION_COMMIT},
                          checkpoint={'update':20000})
    monkeypatch.setattr(source.q0a_reader,'verify_source',lambda *args,**kwargs:wrong)
    with pytest.raises(ValueError,match='never Q0-B weights'):
        source.verify_source(tmp_path,repo_root=tmp_path,pinned_archive=tmp_path)
