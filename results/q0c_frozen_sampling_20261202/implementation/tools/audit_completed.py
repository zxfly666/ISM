"""Read-only persisted Q0-C audit. No model forward, optimizer, or sampling.

Usage: python q0c/tools/audit_completed.py --run-dir /absolute/run
Optionally provide --source-run and --pinned-archive for a fresh Q0-A file audit.
Results go to stdout unless an explicit --output path is supplied.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[2]
for directory in (REPO/'src',REPO/'q0_w96_l1_medium_early20/src',REPO/'q0b/src',REPO/'q0c/src'):
    sys.path.insert(0,str(directory))

from q0.common import atomic_json,canonical_hash,read_json,sha256
from q0c.source import ARMS,verify_source
from q0b.source import CHECKPOINT_SHA256,PUBLICATION_COMMIT,PUBLICATION_SHA256


def require(condition,message):
    if not condition:raise ValueError(message)


def _bound(root,relative):
    path=(root/relative).resolve()
    require(path.is_relative_to(root.resolve()),f'Artifact path escapes root: {relative}')
    return path


def audit(root,*,source_run=None,pinned_archive=None):
    from q0c.sampler import validate_trajectory
    root=Path(root).resolve();files={}
    def record(relative):
        path=_bound(root,relative);files[relative]=sha256(path);return path
    def document(relative):return read_json(record(relative))
    status=document('status.json');end=document('evaluation_status.json')
    identity=document('manifests/identity.json');lock=document('configs/budget_lock.json')
    cfg=document('configs/effective_config.json');clock=document('manifests/runtime_budget.json')
    preflight=document('preflight/result.json');locked=document('manifests/locked_seeds.json')
    src=document('manifests/q0a_source.json');seeds=document('manifests/seeds.json')
    reference=document('manifests/reference.json');code=document('manifests/source.json')
    binding=document('manifests/protocol_binding.json');probe=document('manifests/single_spin_probe.json')
    env=document('manifests/environment.json');crn=document('manifests/common_random_numbers.json')
    n=lock['sample_count_per_arm'];chosen=locked['generation_seeds']
    require(n in (64,128) and locked['sample_count_per_arm']==n,'Formal count must be a common 64 or 128')
    require(status.get('complete') is True and status['state']=='complete' and end['complete'],
            'Q0-C did not complete its locked protocol')
    require(status['training_updates']==end['training_updates']==cfg['training_updates']==0,
            'Q0-C must have zero optimization updates')
    require(status['parent_update']==cfg['parent_update']==15000 and cfg['arms']==ARMS,'Wrong source endpoint/matrix')
    require(end['sample_count_per_arm']==n and end['total_samples']==4*n,'Completed sample count differs')
    require(preflight['passed'] and lock['feasible'] and lock['identity']==identity and lock['wall_clock']==clock,
            'Preflight/budget/identity gate differs')
    require(status['updated_unix']<=clock['deadline_unix'] and clock['total_seconds']==cfg['budget']['total_seconds'],
            'Completed endpoint is outside its original runtime budget')
    require(identity['clock_sha256']==files['manifests/runtime_budget.json'] and
            identity['config_sha256']==canonical_hash(cfg),'Clock/config checksum differs')
    require(src['publication_commit']==PUBLICATION_COMMIT and src['publication_manifest_sha256']==PUBLICATION_SHA256
            and src['checkpoint_sha256']==CHECKPOINT_SHA256 and src['q0b_weights_used'] is False,
            'Source is not pinned original Q0-A')
    require(src['identity_sha256']==canonical_hash({k:v for k,v in src.items() if k!='identity_sha256'}),
            'Source manifest hash differs')
    model_hash=src['model_sha256']
    require(identity['model_sha256']==model_hash and identity['q0a_checkpoint_sha256']==CHECKPOINT_SHA256,
            'Formal model identity differs')
    require(binding['model_sha256']==model_hash and binding['q0c_source_identity_sha256']==src['identity_sha256']
            and binding['training_updates']==0,'Protocol/source binding differs')
    require(env['model_frozen'] and env['optimizer_constructed'] is False,'Frozen-model execution evidence missing')
    original=src['generation_seeds']
    require(len(original)==len(set(original))==128 and seeds['generation_seeds']==original
            and chosen==original[:n],'Final common seeds are not the exact original Q0-A prefix')
    require(reference['split']=='test' and reference['reference_count']==2048
            and reference['reference_test']==src['final_reference']['reference_test'],
            'Final reference is not the frozen Q0-A test bank')
    require(probe==src['single_spin_probe'],'Pinned original single-spin evidence differs')
    aggregate=canonical_hash({'files':code['files'],'dependency_files':code['dependency_files']})
    require(aggregate==code['aggregate_sha256']==identity['source_sha256'],'Executable source identity differs')
    for relative,digest in code['files'].items():
        require(sha256(_bound(REPO/'q0c',relative))==digest,f'Q0-C executable changed: {relative}')
    for relative,digest in code['dependency_files'].items():
        require(sha256(_bound(REPO,relative))==digest,f'Q0-C dependency changed: {relative}')
    verified=None
    require((source_run is None)==(pinned_archive is None),'Provide both source-run and pinned-archive, or neither')
    if source_run is not None:
        verified=verify_source(source_run,repo_root=REPO,pinned_archive=pinned_archive)
        require(verified.manifest==src,'Fresh verified source disagrees with persisted source manifest')
    all_traces={};total_forwards=0;arm_totals={}
    for arm,settings in ARMS.items():
        prefix=f'generation/{arm}'
        arm_identity=document(prefix+'/identity.json');summary=document(prefix+'/summary.json')
        arm_hash=canonical_hash(arm_identity)
        require(arm_identity=={**identity,'arm':arm,**settings,'generation_count':n,'generation_seeds':chosen},
                f'{arm} immutable generation identity differs')
        require(summary['complete'] and summary['generation_seeds']==chosen and summary['count']==n
                and summary['reference_split']=='test' and summary['model_sha256']==model_hash,
                f'{arm} summary identity/count/reference differs')
        expected={f'sample_{i:03d}.npz' for i in range(n)}
        require({p.name for p in (root/prefix/'samples').glob('sample_*.npz')}==expected,
                f'{arm} contains missing or extra generated samples')
        traces=[];count_forwards=0
        for i,seed in enumerate(chosen):
            path=record(f'{prefix}/samples/sample_{i:03d}.npz')
            with np.load(path,allow_pickle=False) as z:
                sample={key:z[key] for key in z.files}
            require(int(sample['seed'])==seed and int(sample['generation_id'])==i and str(sample['arm'])==arm,
                    f'{arm}/{i} seed/ordinal/arm differs')
            require(str(sample['model_sha256'])==model_hash and str(sample['arm_identity_sha256'])==arm_hash,
                    f'{arm}/{i} model/config identity differs')
            require(sample['spins'].shape==(96,96) and bool(sample['symmetrized'])==settings['symmetric'],
                    f'{arm}/{i} width/predictor differs')
            checked=validate_trajectory(sample['spins'],sample,steps=settings['steps'])
            count_forwards+=checked['actual_network_forwards']
            if arm=='R64' and verified is not None:
                require(np.array_equal(sample['spins'],verified.generated_spins[i]),f'R64/{i} differs from archived Q0-A')
            traces.append({key:sample[key] for key in ('mask_sha256','reveal_sha256','reveal_step','current_t')})
        require(count_forwards==summary['total_network_forwards'] and count_forwards<=summary['network_forwards_upper_bound'],
                f'{arm} recorded network-forward totals differ')
        if arm=='R64':require(summary['old_q0a_fields_bitwise_equal']==n,'R64 archive reproduction incomplete')
        all_traces[arm]=traces;arm_totals[arm]=count_forwards;total_forwards+=count_forwards
    for steps in (64,256):
        for i in range(n):
            a,b=all_traces[f'R{steps}'][i],all_traces[f'S{steps}'][i]
            require(all(np.array_equal(a[key],b[key]) for key in a),f'Same-schedule CRN reveal mismatch: {steps}/{i}')
    require(crn['passed'] and crn['generation_seeds_aligned_across_four_arms']
            and crn['strict_same_step_reveal_pairs']=={'R64_vs_S64':n,'R256_vs_S256':n},'CRN manifest differs')
    require(total_forwards==end['total_network_forwards'],'Final network-forward total differs')
    stats=document('statistics/summary.json')
    require(stats['complete'] and stats['reference_split']=='test' and stats['reference_count']==2048
            and stats['generation_count']==stats['sample_count_per_arm']==n and stats['generation_seeds']==chosen
            and stats['arm_order']==list(ARMS) and set(stats['arms'])==set(ARMS),'Statistics input identity differs')
    uncertainty=stats['uncertainty']
    require(uncertainty['repeats']==2000 and uncertainty['generation_seed_pairing'] and uncertainty['shared_MC_draw']
            and not uncertainty.get('preflight',False),'Formal paired bootstrap policy differs')
    require(set(stats['posthoc'])==set(stats['CPU_even_invariance'])=={'R64'},
            'Post-hoc diagnostic must use only R64, without an additional experiment arm')
    for arm in ('R64',):
        check=stats['CPU_even_invariance'][arm]
        require(check['passed'] and check['effective_generation_count']==n and check['new_GPU_samples']==0,
                f'{arm} post-hoc sign-pairing is not an n-unit CPU diagnostic')
    contrasts={'S64-R64':('S64','R64'),'R256-R64':('R256','R64'),
               'S256-S64':('S256','S64'),'S256-R256':('S256','R256')}
    for start in range(0,2000,25):
        path=record(f'statistics/bootstrap/draws_{start:05d}.npz')
        with np.load(path,allow_pickle=False) as z:
            require(np.array_equal(z['draw_ids'],np.arange(start,start+25)) and list(z['arms'])==list(ARMS),
                    f'Bootstrap draw/arm identities differ: {start}')
            require(z['seed_indices'].shape==(25,n) and np.all((z['seed_indices']>=0)&(z['seed_indices']<n))
                    and z['reference_indices'].shape[0]==25
                    and np.all((z['reference_indices']>=0)&(z['reference_indices']<2048)),
                    f'Bootstrap sample index identities differ: {start}')
            values={name:z['arm_metrics'][:,j] for j,name in enumerate(ARMS)}
            require(list(z['contrasts'])==list(contrasts),'Bootstrap contrast order differs')
            require(list(z['posthoc_arms'])==['R64'] and z['posthoc_metrics'].shape[1]==1,
                    'Bootstrap post-hoc diagnostic must retain only the original R64 sample identities')
            for j,(name,(left,right)) in enumerate(contrasts.items()):
                require(np.array_equal(z['contrast_metrics'][:,j],values[left]-values[right],equal_nan=True),
                        f'Bootstrap contrast is not a difference of shared draws: {start}/{name}')
            interaction=(values['S256']-values['R256'])-(values['S64']-values['R64'])
            require(np.array_equal(z['interaction_metrics'],interaction,equal_nan=True),
                    f'Bootstrap interaction differs from shared four-arm draw: {start}')
    record('REPORT_ZH.md')
    return dict(schema='q0c-completed-artifact-audit-v1',passed=True,training_updates=0,
        checkpoint_sha256=CHECKPOINT_SHA256,model_sha256=model_hash,sample_count_per_arm=n,total_samples=4*n,
        reference_split='test',bootstrap_repeats=2000,network_forwards=arm_totals,total_network_forwards=total_forwards,
        source_files_freshly_reverified=verified is not None,same_schedule_reveals_verified=True,
        test_reference_interval_reliable=uncertainty['block_rule'].get('interval_reliable'),
        artifact_sha256=files,auditor_sha256=sha256(Path(__file__)),
        scope='Persisted artifacts and declared model identities; no additional model execution or optimization')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--source-run',type=Path)
    parser.add_argument('--pinned-archive',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit(args.run_dir,source_run=args.source_run,pinned_archive=args.pinned_archive)
    if args.output is not None:atomic_json(args.output,result,exclusive=True)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
