"""Q0-C paired bootstrap, sign-invariant control, and report schema checks."""
import copy
import json
from pathlib import Path
import re
import sys
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for path in (REPO/'src', REPO/'q0_w96_l1_medium_early20/src', REPO/'q0c/src'):
    sys.path.insert(0, str(path))
from q0 import evaluation as qa
from q0.common import json_safe
from q0c import statistics as st
from q0c import report


def fixture(n=8, reference_count=16):
    rng = np.random.default_rng(621)
    spins = 2*rng.integers(0, 2, (max(16, n), 8, 8), dtype=np.int8)-1
    stats = qa.per_configuration_statistics(spins[:n])
    reference = qa.per_configuration_statistics(spins[:16])
    if reference_count != 16:
        reference = {k: v if k in ('r', 'pair_count_per_configuration') else np.tile(v, (reference_count//16,)+(1,)*(v.ndim-1))
                     for k, v in reference.items()}
    bank = dict(chain_ids=np.repeat(np.arange(4), reference_count//4),
                parent_ids=np.tile(np.arange(reference_count//4), 4), g_max=np.ones(4))
    cfg = {'statistics': {'r_main': [1, 2], 'r_far': [3, 4], 'minimum_block_length': 4, 'minimum_effective_blocks': 2}}
    return spins[:n], stats, reference, bank, cfg


def test_sign_pair_is_exact_even_invariance_without_double_effective_count():
    spins, stats, ref, _, cfg = fixture()
    flipped = qa.per_configuration_statistics(-spins)
    for k in ('abs_M', 'M2', 'M4', 'energy', 'G_raw'):
        np.testing.assert_array_equal(stats[k], flipped[k])
    mixture = st.posthoc_sign_pair(stats, ref, cfg)
    baseline = st.compare_statistics(stats, ref, cfg)
    assert mixture['effective_generation_count'] == len(spins)
    assert mixture['represented_spin_fields'] == 2*len(spins)
    assert mixture['is_generation_arm'] is False and mixture['new_GPU_samples'] == 0
    assert mixture['metrics']['mean_M'] == mixture['metrics']['abs_mean_M'] == 0
    for key in st.EVEN_KEYS:
        assert mixture['metrics'][key] == baseline[key]
    np.testing.assert_allclose(mixture['generated_ensemble']['G_connected'], baseline['mean_M']**2+qa.ensemble_statistics(stats)['G_connected'], rtol=0, atol=1e-15)


def test_order_and_common_count_must_match_original_q0a_prefix():
    _, stats, _, _, _ = fixture(n=64)
    origin = list(range(128))
    arms = {a: stats for a in st.ARMS}
    seeds = {a: origin[:64] for a in st.ARMS}
    assert st.validate_alignment(arms, seeds, origin, expected_count=64) == origin[:64]
    with pytest.raises(ValueError, match='ordering'):
        st.validate_alignment(arms, {**seeds, 'S256': origin[:64][::-1]}, origin)
    with pytest.raises(ValueError, match='common frozen'):
        st.validate_alignment(arms, seeds, origin, expected_count=128)
    with pytest.raises(ValueError, match='Exactly'):
        st.validate_alignment({**arms, 'posthoc': stats}, seeds, origin)


def test_all_arm_draws_and_reference_are_shared_and_nonlinear_recomputed(tmp_path):
    _, stats, ref, bank, cfg = fixture()
    variants = {a: copy.deepcopy(stats) for a in st.ARMS}
    variants['S64']['M'] *= -1
    variants['S256']['M'] = np.roll(variants['S256']['M'], 1)
    # Keep each member's moment identities aligned after the synthetic permutation.
    for arm in variants:
        m = variants[arm]['M']
        variants[arm].update(abs_M=np.abs(m), M2=m*m, M4=m**4)
    seeds = list(range(8))
    result = st.four_arm_statistics(variants, ref, bank, cfg,
              generation_seeds_by_arm={a: seeds for a in st.ARMS}, q0a_generation_seeds=seeds,
              output_dir=tmp_path, seed=189, repeats=25, preflight=True)
    assert result['complete'] and result['reference_split'] == 'test'
    assert set(result['posthoc']) == {'R64'}
    z = qa._load_npz(tmp_path/'draws_00000.npz')
    gi, ri = z['seed_indices'][0], z['reference_indices'][0]
    rs = qa._subset(ref, ri)
    values = {}
    for i, arm in enumerate(st.ARMS):
        sample = qa._subset(variants[arm], gi)
        metrics = st.compare_statistics(sample, rs, cfg)
        values[arm] = np.array([metrics[k] for k in z['keys']])
        np.testing.assert_array_equal(z['arm_metrics'][0, i], values[arm])
        np.testing.assert_allclose(z['arm_G_connected'][0, i], z['arm_G_raw'][0, i]-sample['M'].mean()**2, rtol=0, atol=0)
    for i, (name, (a, b)) in enumerate(st.CONTRASTS.items()):
        np.testing.assert_array_equal(z['contrast_metrics'][0, i], values[a]-values[b])
    np.testing.assert_array_equal(z['interaction_metrics'][0], (values['S256']-values['R256'])-(values['S64']-values['R64']))
    assert z['posthoc_metrics'].shape[1] == 1


def test_equal_arm_contrasts_are_zero_and_formal_repeats_cannot_shrink(tmp_path):
    _, stats, ref, bank, cfg = fixture()
    seeds = list(range(8))
    args = dict(generation_seeds_by_arm={a: seeds for a in st.ARMS}, q0a_generation_seeds=seeds,
                output_dir=tmp_path, seed=91, repeats=50, preflight=True)
    result = st.four_arm_statistics({a: stats for a in st.ARMS}, ref, bank, cfg, **args)
    for label in st.CONTRASTS:
        assert all(v == 0 for v in result['contrasts'][label].values() if v is not None)
        for ci in result['uncertainty']['contrasts'][label].values():
            if ci['finite_replicates']:
                assert ci['lower'] == ci['upper'] == 0
    assert result == st.four_arm_statistics({a: stats for a in st.ARMS}, ref, bank, cfg, **args)
    with pytest.raises(ValueError, match='2000'):
        st.four_arm_statistics({a: stats for a in st.ARMS}, ref, bank, cfg, **{**args, 'preflight': False})


def test_report_escapes_cells_and_uses_percentage_points():
    rows = report.table(['metric', 'value'], [['|mean M|', 'a|b']])
    assert r'\|mean M\|' in rows[2] and r'a\|b' in rows[2]
    assert report.format_value(.15, 'G_raw_main_relative_error') == '15.00%'
    assert report.format_value(-.05, 'G_raw_main_relative_error', difference=True) == '-5.00 个百分点'


def test_report_and_figures_consume_actual_statistics_schema(tmp_path):
    _, stats, ref, bank, cfg = fixture(n=64, reference_count=2048)
    seeds = list(range(128))
    sd = tmp_path/'statistics'
    result = st.four_arm_statistics({a: stats for a in st.ARMS}, ref, bank, cfg,
             generation_seeds_by_arm={a: seeds[:64] for a in st.ARMS}, q0a_generation_seeds=seeds,
             output_dir=sd/'bootstrap', seed=29, repeats=2, preflight=True, expected_count=64)
    result['CPU_even_invariance'] = {'R64': {'passed': True}}
    result['frozen_single_response'] = {'single_relative_errors': [
        {'sampled_t': .999, 'main': .4, 'far': .6, 'far_reference_uncertainty': {'lower': .5, 'upper': .7,
         'finite_replicates': 2, 'total_replicates': 2}}]}
    (sd/'summary.json').write_text(json.dumps(json_safe(result)), encoding='utf8')
    qa._save_npz(sd/'distributions.npz', **{f'{name}_{k}': value[k] for name, value in
                 [(a, stats) for a in st.ARMS]+[('reference', ref)] for k in ('M', 'abs_M', 'energy')})
    curves = np.array([ref['G_raw'].mean(0)]*2)
    qa._save_npz(sd/'frozen_single_response.npz', r=ref['r'], single_curves=curves,
                  reference_curve=curves[0], reference_curve_interval=curves)
    (tmp_path/'configs').mkdir()
    config = {'arms': {a: {'steps': int(a[1:]), 'symmetric': a.startswith('S')} for a in st.ARMS},
              'source': {'publication_commit': 'test-fixture', 'checkpoint_sha256': 'test-fixture'}}
    (tmp_path/'configs/effective_config.json').write_text(json.dumps(config))
    lock = {'sample_count_per_arm': 64, 'reserve_seconds': 600,
            'predicted_seconds_by_count': {'64': {'total_projected_seconds': 2000.}, '128': {'total_projected_seconds': 5600.}}}
    (tmp_path/'configs/budget_lock.json').write_text(json.dumps(lock))
    path = report.build_report(tmp_path)
    text = path.read_text(encoding='utf8')
    assert '不是第五臂' in text and '不能据此证明机制可识别' in text
    for relative in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', text):
        assert (tmp_path/relative).is_file(), relative
    for stem in ('raw_correlation', 'even_distributions', 'secondary_statistics', 'paired_effects', 'frozen_single_response'):
        assert (tmp_path/f'figures/{stem}.png').stat().st_size > 1000
        assert (tmp_path/f'figures/{stem}.pdf').stat().st_size > 1000
