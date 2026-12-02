import json
from pathlib import Path
import pytest
from q0.budget import lock_budget, BudgetInfeasible

CFG=json.loads((Path(__file__).resolve().parents[1]/'configs/q0.json').read_text())

def timings(update=0.5):
    return dict(update_seconds=update,generation_seconds_per_sample=2.,diagnostic_seconds=20.,validation_seconds=5.,allmask_seconds=.05,checkpoint_seconds=.5)

def test_lock_fits_without_compressing_clock():
    a=lock_budget(CFG,timings(),1000.)
    assert a['locked_updates']==15000 and a['cosine_endpoint']==15000
    assert a['predicted_remaining_seconds']<=35000
    assert a['final_evaluation_reserve_seconds']>=5400
    b=lock_budget(CFG,timings(2.),6000.)
    assert 5000<=b['locked_updates']<15000 and b['locked_updates']%500==0
    assert b['cosine_endpoint']==b['locked_updates']

def test_no_silent_width_or_model_fallback():
    with pytest.raises(BudgetInfeasible): lock_budget(CFG,timings(10.),18000.)
    with pytest.raises(ValueError): lock_budget(CFG,timings(float('nan')),1000.)
