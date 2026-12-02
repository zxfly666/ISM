"""Read-only Q0-C lineage: original Q0-A 15k weights and frozen test reference.

Q0-B supplies a verified reader only. Its trained C/P weights are never accepted
as Q0-C source states. This module neither constructs an optimizer nor updates a
model, and never regenerates parents, reference crops, probes, or seeds.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from q0.common import atomic_json, canonical_hash, read_json, sha256
from q0b import source as q0a_reader

ARMS = {'R64':{'steps':64,'symmetric':False},'R256':{'steps':256,'symmetric':False},
        'S64':{'steps':64,'symmetric':True},'S256':{'steps':256,'symmetric':True}}
SINGLE_SUMMARY = 'evaluation/final/conditional_test/summary.json'
SINGLE_ARRAYS = 'evaluation/final/conditional_test/probes/probe_predictions.npz'


@dataclass(frozen=True)
class Q0CSourceBundle:
    q0a: q0a_reader.SourceBundle
    manifest: dict
    single_spin_probe: dict

    @property
    def source_run(self): return self.q0a.source_run
    @property
    def checkpoint_path(self): return self.q0a.checkpoint_path
    @property
    def checkpoint(self): return self.q0a.checkpoint
    @property
    def sources(self): return self.q0a.sources
    @property
    def generation_seeds(self): return self.q0a.generation_seeds
    @property
    def generated_spins(self): return self.q0a.generated_spins
    @property
    def bank_paths(self): return self.q0a.bank_paths
    @property
    def identity_sha256(self): return self.manifest['identity_sha256']
    @property
    def single_spin_relative_errors(self):
        return deepcopy(self.single_spin_probe['single_relative_errors'])

    def seed_prefix(self,count):
        if type(count) is not int or not 1<=count<=128:
            raise ValueError('Q0-C uses only a prefix of the 128 original Q0-A generation seeds')
        return tuple(self.generation_seeds[:count])


def _freeze(path,record):
    path=Path(path)
    if path.exists():
        if canonical_hash(read_json(path))!=canonical_hash(record):
            raise ValueError(f'Frozen Q0-C manifest identity differs: {path}')
    else:
        atomic_json(path,record,exclusive=True)
    return record


def _verify_test_banks(bundle):
    reference=bundle.bank_paths['reference_test']
    conditional=bundle.bank_paths['conditional_test']
    with np.load(reference,allow_pickle=False) as z:
        if z['spins'].shape!=(2048,96,96) or not np.isin(z['spins'],[-1,1]).all():
            raise ValueError('Q0-C requires the original 2048 W96 test-reference crops')
        chains,counts=np.unique(z['chain_ids'],return_counts=True)
        if not np.array_equal(chains,np.arange(4)) or not np.array_equal(counts,np.full(4,512)):
            raise ValueError('Q0-C test-reference independent parent-chain composition changed')
        if z['spin_flipped'].any() or z['d4_index'].any():
            raise ValueError('Q0-C test reference must retain original unaugmented fixed crops')
        if z['g_max'].shape!=(4,) or not np.isfinite(z['g_max']).all() or (z['g_max']<1).any():
            raise ValueError('Missing valid parent-chain dependence evidence for test reference')
        g_max=z['g_max'].tolist()
    with np.load(conditional,allow_pickle=False) as z:
        if z['clean_tokens'].shape!=(32,96,96) or z['masks'].shape!=(32,10,96,96):
            raise ValueError('Q0-C final conditional reference is not the original test bank')
    return dict(split='test',width=96,reference_count=2048,independent_parent_chains=4,
                reference_test=dict(path='banks/reference_test.npz',sha256=sha256(reference)),
                conditional_test=dict(path='banks/conditional_test.npz',sha256=sha256(conditional)),
                g_max=g_max,definition='Original Q0-A fixed test crops; no resampling or augmentation')


def verify_source(source_run,*,repo_root,pinned_archive):
    """Run the already-validated full Q0-A audit and bind Q0-C-specific evidence."""
    original=q0a_reader.verify_source(source_run,repo_root=repo_root,pinned_archive=pinned_archive)
    if (original.manifest['checkpoint_sha256']!=q0a_reader.CHECKPOINT_SHA256
            or original.manifest['publication_commit']!=q0a_reader.PUBLICATION_COMMIT
            or original.checkpoint['update']!=15000):
        raise ValueError('Q0-C must use the original published Q0-A 15k checkpoint, never Q0-B weights')
    reference=_verify_test_banks(original)
    pub=read_json(Path(pinned_archive)/'PUBLICATION_MANIFEST.json')
    # The parent reader has already authenticated PUBLICATION_MANIFEST's bytes.
    q0a_reader._verify_files(original.source_run,{SINGLE_SUMMARY:pub['files'][SINGLE_SUMMARY]})
    summary=read_json(original.source_run/SINGLE_SUMMARY)
    errors=summary['probes']['single_relative_errors']
    if (summary['split'] not in ('test',) or summary.get('complete') is not True
            or summary['n_crops']!=32 or len(errors)!=2
            or not all(np.isfinite(float(row[k])) for row in errors for k in ('sampled_t','main','far'))):
        raise ValueError('Pinned Q0-A final single-spin test summary has unexpected schema')
    probe=dict(reference_split='test',width=96,summary_path=SINGLE_SUMMARY,
               summary_sha256=pub['files'][SINGLE_SUMMARY]['sha256'],
               single_relative_errors=deepcopy(errors),
               interpretation='Original raw Q0-A single-spin response; mathematical symmetrization preserves D at fixed inputs')
    arrays=original.source_run/SINGLE_ARRAYS
    if arrays.is_file():
        q0a_reader._verify_files(original.source_run,{SINGLE_ARRAYS:pub['files'][SINGLE_ARRAYS]})
        probe['arrays']=dict(path=SINGLE_ARRAYS,sha256=pub['files'][SINGLE_ARRAYS]['sha256'],available=True)
    else:
        probe['arrays']=dict(path=SINGLE_ARRAYS,sha256=pub['files'][SINGLE_ARRAYS]['sha256'],available=False,
                             note='Optional prediction arrays absent; pinned summary remains verified')
    core=dict(schema='q0c-original-q0a-source-v1',publication_commit=q0a_reader.PUBLICATION_COMMIT,
        publication_manifest_sha256=q0a_reader.PUBLICATION_SHA256,
        q0a_source_identity_sha256=original.identity_sha256,
        checkpoint_sha256=original.manifest['checkpoint_sha256'],model_sha256=original.manifest['model_sha256'],
        config_sha256=original.manifest['config_sha256'],q0a_config=original.manifest['q0a_config'],
        parent_update=15000,training_updates=0,model_frozen=True,q0b_weights_used=False,
        original_q0a_manifest=original.manifest,final_reference=reference,single_spin_probe=probe,
        generation_seeds=list(original.generation_seeds),generation_seed_sha256=canonical_hash(list(original.generation_seeds)),
        seed_rule='Common original Q0-A ordered prefix; one sample per seed in each arm; no seed generation',
        allowed_formal_counts=[128,64],arms=ARMS)
    manifest=dict(core,identity_sha256=canonical_hash(core))
    return Q0CSourceBundle(original,manifest,probe)


def freeze_manifests(output_dir,bundle,*,config,code_manifest):
    """Freeze provenance before preflight; runner separately locks 64 or 128 seeds."""
    if (config.get('parent_update')!=15000 or config.get('training_updates')!=0
            or config.get('arms')!=ARMS or config['sampling']['reference_split']!='test'
            or config['sampling']['common_candidates']!=[128,64]):
        raise ValueError('Q0-C source manifests require the fixed four-arm frozen-weight protocol')
    directory=Path(output_dir)
    records={
        'q0a_source.json':bundle.manifest,
        'source.json':code_manifest,
        'seeds.json':dict(schema='q0c-original-generation-seeds-v1',generation_seeds=list(bundle.generation_seeds),
            generation_seed_sha256=canonical_hash(list(bundle.generation_seeds)),
            source_identity_sha256=bundle.identity_sha256,allowed_formal_counts=[128,64],
            formal_rule='Use the first n seeds with the same order and IDs in R64/R256/S64/S256',
            preflight='Separate timing-only seeds may be used; never extend the formal seed list'),
        'reference.json':dict(schema='q0c-frozen-test-reference-v1',**bundle.manifest['final_reference'],
            source_identity_sha256=bundle.identity_sha256),
        'single_spin_probe.json':bundle.single_spin_probe,
        'protocol_binding.json':dict(schema='q0c-protocol-source-binding-v1',
            config_sha256=canonical_hash(config),source_sha256=code_manifest['aggregate_sha256'],
            q0a_source_identity_sha256=bundle.q0a.identity_sha256,q0c_source_identity_sha256=bundle.identity_sha256,
            checkpoint_sha256=bundle.manifest['checkpoint_sha256'],model_sha256=bundle.manifest['model_sha256'],
            training_updates=0,final_reference_split='test'),
    }
    for name,record in records.items():_freeze(directory/name,record)
    return {name:dict(path=name,sha256=sha256(directory/name)) for name in records}
