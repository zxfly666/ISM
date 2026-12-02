"""Q0-B inference isolation, reconstructable CRN, and paired statistical identity."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from q0 import evaluation as qa
from q0b import evaluation as ev
from q0b.statistics import paired_statistics, compare_statistics


class TinyModel(torch.nn.Module):
    def __init__(self, bias=.3):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(float(bias)))
        self.drop = torch.nn.Dropout(.4)

    def forward(self, x, mask_ratio, rope_scale=1.):
        assert rope_scale == 1.
        signal = self.bias + .02*self.drop(x.float())
        return torch.stack((-signal, signal), -1)


def config():
    return {'sampling': {'width': 8, 'steps': 8},
            'statistics': {'r_main': [1, 2], 'r_far': [3, 4], 'minimum_block_length': 4,
                           'minimum_effective_blocks': 2}}


def rng_snapshot(model):
    return random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state().clone(), [m.training for m in model.modules()]


def test_sampler_observer_reconstructs_and_does_not_change_draws(monkeypatch):
    model = TinyModel().train()
    model.drop.eval()
    before = rng_snapshot(model)
    counts = {'rand': 0, 'multinomial': 0}
    old_rand, old_multi = torch.rand, torch.multinomial
    def rand(*args, **kwargs):
        counts['rand'] += 1
        return old_rand(*args, **kwargs)
    def multinomial(*args, **kwargs):
        counts['multinomial'] += 1
        return old_multi(*args, **kwargs)
    monkeypatch.setattr(torch, 'rand', rand)
    monkeypatch.setattr(torch, 'multinomial', multinomial)
    a, trace = ev.sample_with_trajectory(model, width=8, steps=8, seed=615, record=True)
    first = dict(counts)
    counts.update(rand=0, multinomial=0)
    b, _ = ev.sample_with_trajectory(model, width=8, steps=8, seed=615, record=False)
    assert counts == first
    np.testing.assert_array_equal(a, b)
    assert ev.validate_trajectory(a, trace, 8)['passed']
    after = rng_snapshot(model)
    assert before[0] == after[0]
    assert before[1][0] == after[1][0] and np.array_equal(before[1][1], after[1][1])
    assert before[1][2:] == after[1][2:]
    assert torch.equal(before[2], after[2]) and before[3] == after[3]
    assert ev.audit_sampler_equivalence(model, config(), seed=615)['passed']


def test_crn_holds_for_different_model_probabilities_and_rejects_corruption():
    samples = []
    for bias in (-.4, .9):
        spins, trace = ev.sample_with_trajectory(TinyModel(bias), seed=78)
        samples.append(dict(spins=spins, seed=np.array(78), generation_id=np.array(0), **trace))
    assert ev.audit_common_random_numbers([samples[0]], [samples[1]])['passed']
    assert not np.array_equal(samples[0]['spins'], samples[1]['spins'])
    bad = copy.deepcopy(samples[1])
    bad['reveal_step'][0, 0] = (int(bad['reveal_step'][0, 0])+1) % 64
    with pytest.raises(ValueError, match='reconstruction'):
        ev.audit_common_random_numbers([samples[0]], [bad])
    bad = copy.deepcopy(samples[1])
    bad['mask_mean_p_plus'][0] = 1.01
    with pytest.raises(ValueError, match='probability'):
        ev.validate_trajectory(bad['spins'], bad)
    bad = copy.deepcopy(samples[1])
    bad['seed'] = np.array(79)
    with pytest.raises(ValueError, match='ordering'):
        ev.audit_common_random_numbers([samples[0]], [bad])


def test_early_absorbing_completion_has_idle_tail_without_extra_forwards():
    spins, trace = ev.sample_with_trajectory(TinyModel(), width=1, steps=64, seed=1)
    assert ev.validate_trajectory(spins, trace)['passed']
    last = int(trace['reveal_step'].max())
    assert np.all(trace['model_called'][:last+1])
    assert not trace['model_called'][last+1:].any()
    assert np.isnan(trace['mask_mean_p_plus'][last+1:]).all()


def test_signed_zero_field_and_rival_contrast_are_not_hidden():
    clean = np.zeros((5, 5), dtype=np.int8)
    clean[1, 2] = clean[3, 2] = 1
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    logits = np.zeros((5, 5, 2), dtype=np.float32)
    logits[..., 1] = np.log(.7/.3)
    groups = ev.gibbs_signed_metrics(clean, mask, logits, .4406867935)
    assert groups['0']['n'] == 1
    assert groups['0']['MAE'] == pytest.approx(.2, abs=1e-7)
    assert groups['0']['signed_error'] == pytest.approx(.2, abs=1e-7)
    assert groups['4']['signed_error'] is None
    anti = ev.rival_decomposition(.65, .35)
    assert anti['b_direction'] == 0 and anti['b_contrast'] == pytest.approx(.15)
    assert ev.rival_decomposition(.70, .71)['b_direction'] == pytest.approx(.205)


def test_late_window_is_fixed_and_spatial_cancellation_is_reported():
    rows = [dict(local_update=u, mean_p_plus=.5, mean_abs_p_minus_half=.2) for u in ev.LATE_UPDATES]
    result = ev.late_allmask_statistics(rows)
    assert result['A_late'] == 0 and result['spatial_mean_abs_bias'] == pytest.approx(.2)
    assert not ev.late_allmask_statistics(rows[:-1])['complete']
    assert ev.late_allmask_statistics(rows[:-1])['missing_updates'] == [5000]
    with pytest.raises(ValueError, match='Duplicate'):
        ev.late_allmask_statistics(rows+rows[-1:])


def fixture_stats():
    rng = np.random.default_rng(15)
    spins = 2*rng.integers(0, 2, (16, 8, 8), dtype=np.int8)-1
    g = qa.per_configuration_statistics(spins[:8])
    p = qa.per_configuration_statistics(spins[8:])
    r = qa.per_configuration_statistics(spins)
    bank = dict(chain_ids=np.repeat(np.arange(4), 4), parent_ids=np.tile(np.arange(4), 4), g_max=np.ones(4))
    return g, p, r, bank


def test_paired_bootstrap_zero_fixture_and_seed_order_rejection(tmp_path):
    g, _, r, bank = fixture_stats()
    seeds = list(range(8))
    result = paired_statistics(g, g, r, bank, config(), generation_seeds_C=seeds, generation_seeds_P=seeds,
                               output_dir=tmp_path/'equal', seed=991, repeats=2000)
    assert result['complete']
    assert all(v == 0 for v in result['P_minus_C'].values() if v is not None)
    for interval in result['uncertainty']['P_minus_C']['scalar_intervals'].values():
        assert interval['lower'] == interval['upper'] == 0
        assert interval['finite_replicates'] == 2000
    assert len(list((tmp_path/'equal').glob('draws_*.npz'))) == 80
    with pytest.raises(ValueError, match='aligned'):
        paired_statistics(g, g, r, bank, config(), generation_seeds_C=seeds, generation_seeds_P=seeds[::-1],
                          output_dir=tmp_path/'bad', seed=991)
    assert not (tmp_path/'bad').exists()
    with pytest.raises(ValueError, match='2000'):
        paired_statistics(g, g, r, bank, config(), generation_seeds_C=seeds, generation_seeds_P=seeds,
                          output_dir=tmp_path/'short', seed=991, repeats=20)


def test_paired_draw_recomputes_nonlinear_statistics_with_shared_reference(tmp_path):
    g, p, r, bank = fixture_stats()
    seeds = list(range(8))
    result = paired_statistics(g, p, r, bank, config(), generation_seeds_C=seeds, generation_seeds_P=seeds,
                               output_dir=tmp_path, seed=17, repeats=25, preflight=True)
    z = qa._load_npz(tmp_path/'draws_00000.npz')
    gi, ri = z['seed_indices'][0], z['reference_indices'][0]
    reference = qa._subset(r, ri)
    C = compare_statistics(qa._subset(g, gi), reference, config())
    P = compare_statistics(qa._subset(p, gi), reference, config())
    np.testing.assert_allclose(z['C_metrics'][0], [C[k] for k in z['keys']], rtol=0, atol=0)
    np.testing.assert_allclose(z['P_metrics'][0], [P[k] for k in z['keys']], rtol=0, atol=0)
    np.testing.assert_allclose(z['P_minus_C_metrics'][0], [P[k]-C[k] for k in z['keys']], rtol=0, atol=0)
    mean = np.mean(g['M'][gi])
    np.testing.assert_allclose(z['C_G_connected'][0], z['C_G_raw'][0]-mean**2)
    assert C['abs_mean_M'] == abs(mean)
    assert result['uncertainty']['shared_MC_draw'] is True
    resumed = paired_statistics(g, p, r, bank, config(), generation_seeds_C=seeds, generation_seeds_P=seeds,
                                 output_dir=tmp_path, seed=17, repeats=25, preflight=True)
    assert result == resumed


def test_explicit_validation_reference_rejects_legacy_final_test_rule(tmp_path):
    with pytest.raises(ValueError, match='validation'):
        ev.generate_evaluate(TinyModel(), tmp_path, config(), output_dir=tmp_path/'out',
                             generation_seed_manifest=list(range(128)), reference_split='test')
