"""Predeclared wall-time arithmetic; update clock never compressed on resume."""
from __future__ import annotations
import math

class BudgetInfeasible(RuntimeError): pass

def lock_budget(cfg, measurements, elapsed_seconds):
    b=cfg['budget']; t=cfg['training']; s=cfg['sampling']
    required=('update_seconds','generation_seconds_per_sample','diagnostic_seconds','validation_seconds','allmask_seconds','checkpoint_seconds')
    if any(not math.isfinite(float(measurements[k])) or float(measurements[k])<=0 for k in required):
        raise ValueError('All synchronized timing measurements must be finite and positive')
    f=float(b['timing_safety_factor']); u=measurements['update_seconds']*f
    g=measurements['generation_seconds_per_sample']*f
    diag=(measurements['diagnostic_seconds']+measurements['validation_seconds'])*f
    allmask=measurements['allmask_seconds']*f
    ckpt=measurements['checkpoint_seconds']*f
    # Fixed 2k bootstrap, reference matching and reporting have a conservative CPU reserve.
    analysis_reserve=900.0
    final_reserve=max(float(b['evaluation_nominal_seconds']),
                      s['final_count']*g + 2*measurements['diagnostic_seconds']*f + diag + 2*ckpt + analysis_reserve)
    available=float(b['total_seconds'])-float(elapsed_seconds)
    candidates=[]
    for updates in range(int(t['max_updates'])//b['round_updates']*b['round_updates'],int(b['minimum_updates'])-1,-int(b['round_updates'])):
        mid=[n for n in t['intermediate_updates'] if n<updates]
        # Every boundary strictly below the final update, including the initial
        # bank baseline, has one diagnostic and one separate retained checkpoint.
        full_count=(updates-1)//t['diagnostic_interval']+1
        save_count=updates//t['checkpoint_interval']+2
        costs={'training':updates*u,'allmask_and_checkpoints':save_count*(allmask+ckpt),
               'retained_checkpoints':full_count*ckpt,
               'conditional_and_validation':full_count*diag,
               'intermediate_generation':len(mid)*s['intermediate_count']*g,
               'intermediate_analysis':len(mid)*300.0,
               'final_evaluation_reserve':final_reserve,'safety':float(b['safety_seconds'])}
        total=sum(costs.values())
        candidates.append({'updates':updates,'predicted_remaining_seconds':total})
        if total<=available:
            return {'locked_updates':updates,'warmup_updates':t['warmup_updates'],'cosine_endpoint':updates,
                    'learning_rate':t['learning_rate'],'min_learning_rate':t['min_learning_rate'],
                    'elapsed_seconds_at_lock':float(elapsed_seconds),'available_seconds_at_lock':available,
                    'measurements':measurements,'timing_safety_factor':f,
                    'predicted_costs_seconds':costs,'predicted_remaining_seconds':total,
                    'final_evaluation_reserve_seconds':final_reserve,
                    'runtime_checkpoint_margin_seconds':max(120.0,3*ckpt),
                    'adjustment_reason':('15k fits the measured total wall-time budget' if updates==15000 else 'Rounded down in units of 500 to retain required diagnostics, intermediate generation, 128 final samples and safety margin'),
                    'initial_allocations_are_planning_not_hyperparameter_changes':True,
                    'candidate_costs':candidates,'immutable':True}
    raise BudgetInfeasible(f'Cannot fit 5000 updates plus required final evaluation in remaining {available:.1f}s; measured candidates={candidates}')
