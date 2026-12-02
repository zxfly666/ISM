"""Stage orchestration, synchronized preflight, immutable budget and safe resume."""
from __future__ import annotations
from copy import deepcopy
import csv
import gc
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import time
import traceback
import numpy as np
import torch

from . import common as C
from .budget import lock_budget, BudgetInfeasible
from .training import TrainingEngine, rollback_log_records

STOP_REQUESTED=False

class RunInterrupted(RuntimeError): pass

def _signal(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True

def _clock(run): return C.read_json(run/'manifests/runtime_budget.json')
def _deadline(run): return _clock(run)['deadline_unix']
def _elapsed(run): return time.time()-_clock(run)['started_unix']
def _progress(run,stage):
    def progress(payload):
        C.event(run,stage,**payload)
        C.status(run,stage,**payload)
    return progress

def _timed(fn):
    C.sync(); start=time.perf_counter(); result=fn(); C.sync()
    return result,max(1e-6,time.perf_counter()-start)

def _save_csv(path,row):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    existed=path.exists()
    with path.open('a',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not existed: writer.writeheader()
        writer.writerow(C.json_safe(row))

def _scalar_allmask(engine,run,cfg,directory):
    from .evaluation import allmask
    directory=Path(directory); marker=directory/'allmask.json'
    if marker.exists(): return C.read_json(marker)
    with C.preserve_rng(engine.model): result=allmask(engine.model,cfg)
    C.atomic_json(marker,result)
    row={'update':engine.update,'elapsed_seconds':_elapsed(run)}
    row.update({k:v for k,v in result.items() if isinstance(v,(str,int,float,bool)) or v is None})
    _save_csv(run/'logs/allmask.csv',row)
    return result

def prepare(run,cfg):
    from .data import prepare as prepare_data
    C.status(run,'preparing_data'); C.event(run,'prepare_started')
    # Initial allocation is descriptive. Preserve preflight, final-evaluation and
    # safety reserves; measured throughput will subsequently determine feasibility.
    deadline=_deadline(run)-cfg['budget']['preflight_seconds']-cfg['budget']['evaluation_nominal_seconds']-cfg['budget']['safety_seconds']
    result=prepare_data(run,cfg,C.REPO_ROOT,C.read_json(run/'manifests/seed_manifest.json'),deadline=deadline)
    C.event(run,'prepare_complete',elapsed_seconds=_elapsed(run))
    C.status(run,'prepared',data_manifest_sha256=C.sha256(run/'manifests/data_manifest.json'))
    return result

def _compare_trees(a,b,path='root'):
    if isinstance(a,torch.Tensor):
        if a.shape!=b.shape or a.dtype!=b.dtype: raise AssertionError(f'GPU restore shape/type mismatch at {path}')
        if a.is_floating_point():
            d=float((a.detach().cpu().double()-b.detach().cpu().double()).abs().max()) if a.numel() else 0.
            return d,bool(torch.allclose(a.detach().cpu(),b.detach().cpu(),rtol=1e-5,atol=1e-6))
        return 0.,torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):
        if a.keys()!=b.keys(): raise AssertionError(f'GPU restore keys mismatch at {path}')
        values=[_compare_trees(a[k],b[k],path+'.'+str(k)) for k in a]
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b): raise AssertionError(f'GPU restore length mismatch at {path}')
        values=[_compare_trees(x,y,path+f'[{i}]') for i,(x,y) in enumerate(zip(a,b))]
    else:
        return 0.,a==b
    return max([0.]+[v[0] for v in values]),all(v[1] for v in values)

def _same_training_tasks(expected,actual):
    # Loss and accuracy are numerical outputs, not random task identities.
    keys=('role','early_index','sampled_t','sampled_t_float64','global_microstep',
          'K','mask_count','spin_flipped','d4_index','source_key','split_key',
          'parent_index','top','left','width','rope_scale','clean_sha256','mask_sha256')
    if len(expected)!=len(actual): return False
    for a,b in zip(expected,actual):
        if a['learning_rate']!=b['learning_rate'] or len(a['microsteps'])!=len(b['microsteps']): return False
        if any(any(x[k]!=y[k] for k in keys) for x,y in zip(a['microsteps'],b['microsteps'])): return False
    return True

def _training_rng_snapshot(engine):
    return deepcopy({'schedule':engine.schedule.state_dict(),
                     'parent':engine.pool.rng.bit_generator.state,
                     'corruption':engine.corruption_rng.get_state(),
                     'model_cpu':engine.model_cpu_rng,'model_cuda':engine.model_cuda_rng})

def _failure_state(exc):
    if isinstance(exc,RunInterrupted): return 'interrupted'
    if isinstance(exc,(BudgetInfeasible,TimeoutError)): return 'budget_incomplete'
    if type(exc).__name__=='DataQualityError': return 'data_quality_failed'
    if isinstance(exc,FloatingPointError) or 'non-finite' in str(exc).lower(): return 'numerical_failure'
    if isinstance(exc,AssertionError): return 'implementation_verification_failed'
    if isinstance(exc,(ValueError,FileNotFoundError,FileExistsError)): return 'validation_failed'
    return 'runtime_failure'

def _recover_final_metadata(engine,run,lock):
    """Called only after the final checkpoint passed strict engine restoration."""
    path=run/'checkpoints/final.pt'; meta=run/'checkpoints/final.json'
    digest=C.sha256(path)
    if meta.exists():
        saved=C.read_json(meta)
        if (saved.get('sha256')!=digest or saved.get('update')!=engine.update or
                saved.get('global_microstep')!=engine.global_microstep or saved.get('locked_updates')!=lock['locked_updates'] or
                saved.get('reached_locked_endpoint')!=(engine.update==lock['locked_updates'])):
            raise ValueError('Final checkpoint metadata does not match the validated checkpoint')
        return saved
    saved={'path':str(path),'sha256':digest,'update':engine.update,
           'global_microstep':engine.global_microstep,'locked_updates':lock['locked_updates'],
           'reached_locked_endpoint':engine.update==lock['locked_updates'],
           'stop_reason':None if engine.update==lock['locked_updates'] else 'recovered_interrupted_finalization',
           'metadata_recovered_after_atomic_checkpoint':True}
    C.atomic_json(meta,saved)
    C.event(run,'final_metadata_recovered',update=engine.update)
    return saved

def preflight(run,cfg):
    from .data import load_sources
    from .evaluation import sample_with_trace,allmask,validation,conditional
    ident=C.identity(run,cfg)
    lock_path=run/'configs/budget_lock.json'
    if lock_path.exists():
        lock=C.read_json(lock_path)
        if lock['identity']!=ident: raise ValueError('Existing budget lock identity mismatch')
        C.event(run,'existing_budget_lock_reused',locked_updates=lock['locked_updates'])
        return lock
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The fixed group needs CUDA BF16; no CPU or FP16 fallback')
    if '4090' not in torch.cuda.get_device_name():
        raise RuntimeError('Unexpected GPU: this run was budgeted and authorized for the specified RTX 4090')
    sources=load_sources(run)
    attempts=run/'preflight'; attempts.mkdir(exist_ok=True)
    attempt=attempts/f'attempt_{len(list(attempts.glob("attempt_*")))+1:03d}'
    attempt.mkdir(exist_ok=False)
    C.status(run,'preflight',attempt=attempt.name)
    C.event(run,'preflight_started',attempt=attempt.name)
    seeds=C.seed_manifest(cfg['seed'],preflight=True)
    C.atomic_json(attempt/'seeds.json',seeds)
    temp_lock={'locked_updates':15000,'preflight_only':True,'warmup_updates':1000,'cosine_endpoint':15000}
    engine=TrainingEngine(cfg,sources,'cuda',seeds,ident,locked_updates=15000,preflight=True)
    torch.cuda.reset_peak_memory_stats()
    warm=int(cfg['budget']['preflight_warmup_updates']); measured=int(cfg['budget']['preflight_measured_updates'])
    for i in range(warm):
        if STOP_REQUESTED: raise RunInterrupted('Termination requested during preflight warmup')
        if C.remaining(run)<cfg['budget']['evaluation_nominal_seconds']+1800:
            raise BudgetInfeasible('Insufficient budget during preflight warmup')
        row=engine.step(); C.append_jsonl(attempt/'updates.jsonl',row)
    C.sync(); begin=time.perf_counter(); durations=[]
    for i in range(measured):
        row=engine.step(); C.append_jsonl(attempt/'updates.jsonl',row); durations.append(row['step_elapsed_seconds'])
        if (i+1)%50==0: C.event(run,'preflight_updates',measured_updates=i+1,total=measured)
        if STOP_REQUESTED: raise RunInterrupted('Termination requested during preflight measurement')
        if C.remaining(run)<cfg['budget']['evaluation_nominal_seconds']+1200:
            raise BudgetInfeasible('Insufficient budget for preflight completion')
    C.sync(); update_seconds=(time.perf_counter()-begin)/measured
    memory=engine._memory()
    save,save_seconds=_timed(lambda:engine.save(attempt/'resume_boundary.pt',temp_lock))
    expected=[]
    for _ in range(2): expected.append(engine.step())
    target_model=deepcopy(engine.model.state_dict()); target_opt=deepcopy(engine.optimizer.state_dict())
    target_rng=_training_rng_snapshot(engine)
    def restore_once():
        restored=TrainingEngine(cfg,sources,'cuda',seeds,ident,locked_updates=15000,preflight=True)
        restored.restore(attempt/'resume_boundary.pt',budget_lock=temp_lock)
        return restored
    restored,restore_seconds=_timed(restore_once)
    actual=[restored.step(),restored.step()]
    same_tasks=_same_training_tasks(expected,actual)
    md,mp=_compare_trees(target_model,restored.model.state_dict())
    od,op=_compare_trees(target_opt,restored.optimizer.state_dict())
    _,same_rng=_compare_trees(target_rng,_training_rng_snapshot(restored))
    restore_report={'same_tasks_and_lr':same_tasks,'model_max_absolute_difference':md,
                    'all_training_rng_states_identical':same_rng,
                    'optimizer_max_absolute_difference':od,'within_tolerance':mp and op,
                    'atol':1e-6,'rtol':1e-5,'bitwise_equal':md==0 and od==0,
                    'update':restored.update,'torch':str(torch.__version__),'cuda':torch.version.cuda}
    C.atomic_json(attempt/'gpu_restore.json',restore_report)
    if not(same_tasks and same_rng and mp and op): raise AssertionError('GPU full restoration failed; evidence saved')
    del restored,target_model,target_opt; gc.collect(); torch.cuda.empty_cache()
    # Every diagnostic uses an isolated preflight directory and preserves training RNG.
    _,allmask_seconds=_timed(lambda:allmask(engine.model,cfg))
    val_result,validation_seconds=_timed(lambda:validation(engine.model,run,cfg,split='validation',output_dir=attempt/'objective',deadline=_deadline(run)-600,progress=_progress(run,'preflight_validation')))
    if val_result.get('complete') is not True:
        C.atomic_json(attempt/'incomplete_validation.json',val_result)
        raise BudgetInfeasible('Preflight objective validation did not complete; partial timing cannot lock the budget')
    conditional_result,diagnostic_seconds=_timed(lambda:conditional(engine.model,run,cfg,split='validation',final=False,output_dir=attempt/'conditional',deadline=_deadline(run)-600,progress=_progress(run,'preflight_conditional')))
    if conditional_result.get('complete') is not True:
        C.atomic_json(attempt/'incomplete_conditional.json',conditional_result)
        raise BudgetInfeasible('Preflight conditional diagnostic did not complete; partial timing cannot lock the budget')
    gen_times=[]
    for i in range(cfg['budget']['preflight_generation_samples']):
        if STOP_REQUESTED: raise RunInterrupted('Termination requested during preflight generation')
        if C.remaining(run)<600:
            raise BudgetInfeasible('Insufficient time to finish preflight generation; no budget was locked')
        (tokens,trace),seconds=_timed(lambda:sample_with_trace(engine.model,seeds['generation_seeds'][i],cfg,record=True))
        gen_times.append(seconds)
        np.savez_compressed(attempt/f'sample_{i:03d}.npz',tokens=tokens.numpy())
        C.atomic_json(attempt/f'trace_{i:03d}.json',trace)
        if i==0:
            (plain,_),_plain_seconds=_timed(lambda:sample_with_trace(engine.model,seeds['generation_seeds'][i],cfg,record=False))
            identical=torch.equal(tokens,plain)
            C.atomic_json(attempt/'gpu_trace_equivalence.json',{'identical':identical,'seed':seeds['generation_seeds'][i],'extra_model_forwards':0,'extra_random_draws':0})
            if not identical: raise AssertionError('Trajectory recording changed original sampler output')
        C.event(run,'preflight_generation',sample=i+1,seconds=seconds)
    measurements={'update_seconds':update_seconds,'update_median_seconds':statistics.median(durations),
                  'update_p95_seconds':float(np.quantile(durations,.95)),
                  'generation_seconds_per_sample':statistics.mean(gen_times),'generation_timings':gen_times,
                  'diagnostic_seconds':diagnostic_seconds,'validation_seconds':validation_seconds,
                  'allmask_seconds':allmask_seconds,'checkpoint_seconds':save_seconds,'restore_seconds':restore_seconds,
                  'training_peak_memory':memory,'warmup_updates':warm,'measured_updates':measured,
                  'torch_cuda_synchronized':True,'preflight_updates_not_formal':True}
    C.atomic_json(attempt/'measurements.json',measurements)
    del engine; gc.collect(); torch.cuda.empty_cache()
    lock=lock_budget(cfg,measurements,_elapsed(run))
    lock.update(identity=ident,created_unix=time.time(),runtime_deadline_unix=_deadline(run),preflight_directory=str(attempt.relative_to(run)))
    C.atomic_json(lock_path,lock,exclusive=True)
    C.event(run,'budget_locked',locked_updates=lock['locked_updates'],measurements=measurements,predicted_costs=lock['predicted_costs_seconds'])
    C.status(run,'preflight_passed',locked_updates=lock['locked_updates'])
    return lock

def _reconcile_logs(run,update):
    for name in ('training.jsonl','training_summary.jsonl'):
        path=run/'logs'/name
        if not path.exists(): continue
        lines=path.read_text(encoding='utf8').splitlines(); rows=[]; malformed=[]
        for i,line in enumerate(lines):
            try: rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i!=len(lines)-1: raise ValueError('Corrupt training log before final line')
                malformed.append(i)
        valid,rollback=rollback_log_records(rows,update)
        if rollback['discarded'] or malformed:
            archive=run/'logs/rolled_back'; archive.mkdir(exist_ok=True)
            dest=archive/f'{path.stem}_before_resume_{time.time_ns()}.jsonl'
            shutil.copyfile(path,dest)
            tmp=path.with_suffix('.rewrite.tmp')
            with tmp.open('w',encoding='utf8') as f:
                for r in valid: f.write(json.dumps(r,ensure_ascii=False)+'\n')
            os.replace(tmp,path)
            C.event(run,'training_log_rollback',log_file=name,checkpoint_update=update,discarded=rollback['discarded'],incomplete_tail_lines=malformed,archive=str(dest.relative_to(run)))

def _diagnostic_event(engine,run,cfg,deadline):
    from .evaluation import validation,conditional
    directory=run/'diagnostics'/f'step_{engine.update:06d}'
    marker=directory/'complete.json'
    if marker.exists(): return C.read_json(marker)
    directory.mkdir(parents=True,exist_ok=True)
    _scalar_allmask(engine,run,cfg,directory)
    val=validation(engine.model,run,cfg,split='validation',output_dir=directory/'objective',deadline=deadline,progress=_progress(run,'validation'))
    cond=conditional(engine.model,run,cfg,split='validation',final=False,output_dir=directory/'conditional',deadline=deadline,progress=_progress(run,'conditional'))
    if val.get('complete',True) is False or cond.get('complete',True) is False:
        return {'complete':False,'reason':'deadline'}
    result={'complete':True,'update':engine.update,'validation':val,'conditional':cond}
    C.atomic_json(marker,result)
    C.event(run,'diagnostics_complete',update=engine.update)
    return result

def _events_at_boundary(engine,run,cfg,lock):
    from .evaluation import generate_evaluate
    n=engine.update
    if n==lock['locked_updates']: return True
    cutoff=_deadline(run)-lock['final_evaluation_reserve_seconds']-lock['runtime_checkpoint_margin_seconds']
    if time.time()>=cutoff or STOP_REQUESTED: return False
    if n%cfg['training']['checkpoint_interval']==0:
        _scalar_allmask(engine,run,cfg,run/'diagnostics'/f'step_{n:06d}')
        record=engine.save(run/'checkpoints/latest.pt',lock)
        C.atomic_json(run/'checkpoints/latest.json',record)
    if n%cfg['training']['diagnostic_interval']==0:
        checkpoint=run/'checkpoints'/f'step_{n:06d}.pt'
        if not checkpoint.exists(): engine.save(checkpoint,lock)
        if not _diagnostic_event(engine,run,cfg,cutoff).get('complete',False): return False
    if n in cfg['training']['intermediate_updates']:
        result=generate_evaluate(engine.model,run,cfg,step=n,final=False,deadline=cutoff,progress=_progress(run,'intermediate_evaluation'))
        if result.get('complete',True) is False: return False
    return time.time()<cutoff and not STOP_REQUESTED

def _aggregate_training(rows):
    micros=[m for r in rows for m in r['microsteps']]
    result={'update':rows[-1]['update'],'global_microstep':rows[-1]['global_microstep'],
            'first_update':rows[0]['update'],'updates':len(rows),'loss':float(np.mean([m['loss'] for m in micros])),
            'learning_rate':rows[-1]['learning_rate'],'gradient_norm_mean':float(np.mean([r['gradient_norm_before_clip'] for r in rows])),
            'clip_fraction':float(np.mean([r['clipped'] for r in rows])),
            'seconds':sum(r['step_elapsed_seconds'] for r in rows),'task_counts':rows[-1]['task_counts'],
            'early_time_counts':rows[-1]['early_time_counts'],'k_zero_count':rows[-1]['k_zero_count'],
            'elapsed_seconds':rows[-1]['elapsed_seconds'],'memory':rows[-1]['memory']}
    for role in ('ordinary','early'):
        subset=[m for m in micros if m['role']==role]
        result[role+'_count']=len(subset); result[role+'_loss']=float(np.mean([m['loss'] for m in subset])) if subset else None
    return result

def train(run,cfg):
    from .data import load_sources
    lock=C.read_json(run/'configs/budget_lock.json'); ident=C.identity(run,cfg)
    if lock['identity']!=ident: raise ValueError('Training budget identity mismatch')
    sources=load_sources(run)
    final=run/'checkpoints/final.pt'
    engine=TrainingEngine(cfg,sources,'cuda',C.read_json(run/'manifests/seed_manifest.json'),ident,locked_updates=lock['locked_updates'])
    if final.exists():
        try:
            engine.restore(final,budget_lock=lock)
            _reconcile_logs(run,engine.update)
            saved=_recover_final_metadata(engine,run,lock)
            C.event(run,'existing_final_checkpoint_verified_reused',update=engine.update)
            return saved
        finally:
            del engine; gc.collect(); torch.cuda.empty_cache()
    latest=run/'checkpoints/latest.pt'
    if latest.exists():
        engine.restore(latest,budget_lock=lock); _reconcile_logs(run,engine.update)
        C.event(run,'training_resumed',update=engine.update,global_microstep=engine.global_microstep)
    else:
        C.event(run,'formal_training_initialized',update=0,preflight_reinitialized=True,parameter_count=sum(p.numel() for p in engine.model.parameters()))
    pending=[]; stop_reason=None
    try:
        # Replay any unfinished checkpoint-aligned diagnostics before consuming a
        # new task, so a crash during intermediate generation does not skip it.
        can_continue=_events_at_boundary(engine,run,cfg,lock)
        while engine.update<lock['locked_updates'] and can_continue:
            if STOP_REQUESTED:
                stop_reason='termination_requested'; break
            if C.remaining(run)<=lock['final_evaluation_reserve_seconds']+lock['runtime_checkpoint_margin_seconds']:
                stop_reason='preserve_final_evaluation_budget'; break
            row=engine.step(); row['elapsed_seconds']=_elapsed(run)
            C.append_jsonl(run/'logs/training.jsonl',row); pending.append(row)
            if engine.update%cfg['training']['log_interval']==0:
                summary=_aggregate_training(pending); pending=[]
                C.append_jsonl(run/'logs/training_summary.jsonl',summary)
                C.event(run,'training_progress',**{k:v for k,v in summary.items() if k not in ('memory','early_time_counts')})
                C.status(run,'training',update=engine.update,locked_updates=lock['locked_updates'],learning_rate=row['learning_rate'],loss=row['loss'],memory=row['memory'])
            can_continue=_events_at_boundary(engine,run,cfg,lock)
        if pending: C.append_jsonl(run/'logs/training_summary.jsonl',_aggregate_training(pending))
        if engine.update<lock['locked_updates']:
            stop_reason=stop_reason or ('termination_requested' if STOP_REQUESTED else 'preserve_final_evaluation_budget')
        saved=engine.save(final,lock); engine.save(latest,lock)
        saved.update(locked_updates=lock['locked_updates'],reached_locked_endpoint=engine.update==lock['locked_updates'],stop_reason=stop_reason)
        C.atomic_json(run/'checkpoints/final.json',saved)
        training_state=('trained' if saved['reached_locked_endpoint'] else
                        'training_budget_shortfall' if stop_reason=='preserve_final_evaluation_budget' else
                        'training_interrupted' if stop_reason=='termination_requested' else 'training_incomplete')
        C.status(run,training_state,**saved)
        C.event(run,'formal_training_finished',**saved)
        return saved
    except BaseException:
        if engine.failure_info is not None: C.atomic_json(run/'logs/training_failure.json',engine.failure_info)
        raise
    finally:
        del engine; gc.collect(); torch.cuda.empty_cache()

def evaluate(run,cfg):
    from .data import load_sources
    from .evaluation import validation,conditional,generate_evaluate
    lock=C.read_json(run/'configs/budget_lock.json'); ident=C.identity(run,cfg)
    final=run/'checkpoints/final.pt'
    if not final.exists(): raise FileNotFoundError('Final checkpoint required; best checkpoint selection is forbidden')
    engine=TrainingEngine(cfg,load_sources(run),'cuda',C.read_json(run/'manifests/seed_manifest.json'),ident,locked_updates=lock['locked_updates'])
    engine.restore(final,budget_lock=lock)
    final_metadata=_recover_final_metadata(engine,run,lock)
    deadline=_deadline(run)-120
    directory=run/'evaluation/final'; directory.mkdir(parents=True,exist_ok=True)
    C.status(run,'final_evaluation',actual_update=engine.update)
    _scalar_allmask(engine,run,cfg,run/'diagnostics'/f'step_{engine.update:06d}')
    objective=validation(engine.model,run,cfg,split='validation',output_dir=directory/'objective',deadline=deadline,progress=_progress(run,'final_validation'))
    condition=conditional(engine.model,run,cfg,split='test',final=True,output_dir=directory/'conditional_test',deadline=deadline,progress=_progress(run,'final_conditional'))
    generated=generate_evaluate(engine.model,run,cfg,step=engine.update,final=True,deadline=deadline,progress=_progress(run,'final_generation'))
    complete=all(v.get('complete',True) is not False for v in (objective,condition,generated))
    result={'complete':complete,'update':engine.update,'locked_updates':lock['locked_updates'],
            'reached_locked_endpoint':engine.update==lock['locked_updates'],
            'training_stop_reason':final_metadata.get('stop_reason'),
            'objective_complete':objective.get('complete',True),'conditional_complete':condition.get('complete',True),
            'generation_complete':generated.get('complete',True)}
    C.atomic_json(run/'evaluation/final_status.json',result)
    C.status(run,'evaluation_complete' if complete else 'budget_incomplete',**result)
    del engine; gc.collect(); torch.cuda.empty_cache()
    return result

def summarize(run,cfg):
    from .evaluation import summarize as summarize_results
    result=summarize_results(run,cfg)
    final_status=run/'evaluation/final_status.json'
    if final_status.exists():
        evidence=C.read_json(final_status)
        state=('complete' if evidence['complete'] and evidence['reached_locked_endpoint'] else
               'budget_incomplete' if not evidence['complete'] or evidence.get('training_stop_reason')=='preserve_final_evaluation_budget' else
               'interrupted' if evidence.get('training_stop_reason')=='termination_requested' else 'incomplete')
        C.status(run,state,**evidence,report='REPORT_ZH.md')
    return result

def dispatch(phase,run_dir,config_path,*,resume=False):
    # The server's default SDPA backward produced different AdamW moments from
    # identical restored states. Deterministic kernels passed the unchanged
    # GPU restoration check; this setting changes no task or model protocol.
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    signal.signal(signal.SIGTERM,_signal); signal.signal(signal.SIGINT,_signal)
    cfg=C.read_json(config_path); run=Path(run_dir).resolve()
    try:
        if phase in ('run','prepare'): C.initialize_run(run,cfg,resume=resume)
        else:
            C.validate_config(cfg)
            if not (run/'configs/effective_config.json').exists(): raise FileNotFoundError('Run must be prepared first')
            if C.read_json(run/'configs/effective_config.json')!=cfg: raise ValueError('Effective configuration mismatch')
        if phase=='run':
            old=run/'status.json'
            if old.exists() and C.read_json(old).get('state')=='complete':
                C.event(run,'complete_run_verified_no_reexecution'); return 0
            if C.remaining(run)<=0: raise BudgetInfeasible('Original 10h deadline has expired; refusing to reset it')
            prepare(run,cfg); preflight(run,cfg); train(run,cfg)
            if STOP_REQUESTED:
                raise RunInterrupted('Termination requested; complete-update state saved, final evaluation remains resumable')
            evaluate(run,cfg); summarize(run,cfg)
        else:
            if phase!='summarize' and C.remaining(run)<=0: raise BudgetInfeasible('Original 10h deadline has expired')
            globals()[phase](run,cfg)
        return 0
    except Exception as exc:
        if run.exists() and (run/'manifests/runtime_budget.json').exists():
            C.atomic_json(run/'failure.json',{'phase':phase,'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'elapsed_seconds':_elapsed(run)})
            failure_state=_failure_state(exc)
            C.status(run,failure_state,reason=type(exc).__name__,detail=str(exc))
            C.event(run,failure_state,phase=phase,reason=type(exc).__name__,detail=str(exc))
            try:
                from .evaluation import summarize as summarize_results
                summarize_results(run,cfg)
            except Exception as report_exc: C.event(run,'incomplete_report_error',detail=str(report_exc))
        traceback.print_exc(); return 2
