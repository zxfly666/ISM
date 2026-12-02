"""Readable Chinese Q0-C report and reproducible figures from saved evidence."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from q0.common import read_json
from .statistics import ARMS, CONTRASTS, EVEN_KEYS, INTERACTION


LABELS = {'mean_M': '平均磁化', 'abs_mean_M': '平均磁化的绝对值', 'mean_abs_M': '平均绝对磁化',
          'mean_M2': '磁化二阶矩', 'variance_M': '磁化方差', 'energy_mean': '平均能量', 'Binder': 'Binder U₄',
          'positive_fraction': '正磁化比例', 'negative_fraction': '负磁化比例', 'zero_fraction': '零磁化比例',
          'W1_M': 'W₁(M)', 'W1_abs_M': 'W₁(绝对磁化)', 'W1_energy': 'W₁(能量)',
          'G_raw_main_relative_error': '原始 G 主区间误差', 'G_raw_far_relative_error': '原始 G 远区间误差',
          'G_connected_main_relative_error': '连通 Gc 主区间误差', 'G_connected_far_relative_error': '连通 Gc 远区间误差'}
PRIMARY = ('G_raw_main_relative_error', 'G_raw_far_relative_error', 'mean_M2', 'mean_abs_M',
           'energy_mean', 'Binder', 'W1_abs_M', 'W1_energy')
SECONDARY = ('mean_M', 'abs_mean_M', 'positive_fraction', 'negative_fraction', 'zero_fraction',
             'variance_M', 'W1_M', 'G_connected_main_relative_error', 'G_connected_far_relative_error')
COLORS = {'R64': '#B64342', 'R256': '#9A4D8E', 'S64': '#0F4D92', 'S256': '#42949E', 'reference': '#272727'}
STYLES = {'R64': '--', 'R256': ':', 'S64': '-', 'S256': '-.', 'reference': '-'}


def number(value, digits=5):
    return f'{float(value):.{digits}f}' if value is not None and math.isfinite(float(value)) else '未定义'


def is_percentage(key):
    return key.endswith('fraction') or key.endswith('relative_error')


def format_value(value, key, *, difference=False):
    if value is None:
        return '未定义'
    if is_percentage(key):
        return number(100*value, 2) + (' 个百分点' if difference else '%')
    return number(value)


def interval(value, key, *, difference=False):
    if not value or value.get('lower') is None or value.get('upper') is None:
        return '未定义'
    text = f"[{format_value(value['lower'], key, difference=difference)}, {format_value(value['upper'], key, difference=difference)}]"
    if value.get('finite_replicates') != value.get('total_replicates'):
        text += f"（有效 {value.get('finite_replicates')}/{value.get('total_replicates')}）"
    return text


def table(headers, rows):
    esc = lambda v: str(v).replace('|', '\\|').replace('\n', '<br>')
    return ['| ' + ' | '.join(map(esc, headers)) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |'] + [
                '| ' + ' | '.join(map(esc, row)) + ' |' for row in rows] + ['']


def _image(stem, caption):
    return [f'![{caption}](figures/{stem}.png)', '', caption + f'。[矢量 PDF](figures/{stem}.pdf)', '']


def _plot(root, stats_dir, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': 15, 'axes.linewidth': 2., 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42})
    folder = root/'figures'
    folder.mkdir(exist_ok=True)
    def save(fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(folder/f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    ensembles = {a: result['arms'][a]['generated_ensemble'] for a in ARMS}
    ensembles['reference'] = result['reference_ensemble']
    fig, ax = plt.subplots(figsize=(10.5, 5), layout='constrained')
    for name in ('reference', *ARMS):
        e = ensembles[name]
        ax.plot(e['r'][1:], e['G_raw'][1:], STYLES[name], color=COLORS[name], lw=2.2,
                label='Test MC' if name == 'reference' else name)
    ci = result['uncertainty']['reference_curve_intervals']['G_raw']
    ax.fill_between(ensembles['reference']['r'][1:], ci[0][1:], ci[1][1:], color=COLORS['reference'], alpha=.12)
    ax.axvline(24.5, color='#767676', lw=1, ls=':')
    ax.set(xlabel='Radial displacement r', ylabel='Raw correlation G(r)', xlim=(1, 48))
    ax.legend(ncol=3)
    save(fig, 'raw_correlation')
    with np.load(stats_dir/'distributions.npz', allow_pickle=False) as saved:
        distributions = {k: saved[k] for k in saved.files}
    def ecdf(ax, metric, names=('reference', *ARMS)):
        for name in names:
            values = np.sort(distributions[f'{name}_{metric}'])
            ax.step(np.r_[values[0], values], np.arange(len(values)+1)/len(values), where='post',
                    linestyle=STYLES[name], color=COLORS[name], lw=2., label='Test MC' if name == 'reference' else name)
        ax.set(ylabel='Empirical CDF', ylim=(0, 1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained')
    for ax, key, label in zip(axes, ('abs_M', 'energy'), ('Absolute magnetization |M|', 'Open-window energy')):
        ecdf(ax, key)
        ax.set_xlabel(label)
    axes[0].legend(fontsize=12)
    save(fig, 'even_distributions')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained')
    ecdf(axes[0], 'M')
    paired = np.sort(np.r_[distributions['R64_M'], -distributions['R64_M']])
    axes[0].step(np.r_[paired[0], paired], np.arange(len(paired)+1)/len(paired), where='post',
                 color='#767676', ls=(0, (5, 2, 1, 2)), lw=1.8, label='R64 post-hoc +/-')
    axes[0].set_xlabel('Signed magnetization M')
    for name in ('reference', *ARMS):
        e = ensembles[name]
        axes[1].plot(e['r'][1:], e['G_connected'][1:], STYLES[name], color=COLORS[name], lw=2.)
    axes[1].set(xlabel='Radial displacement r', ylabel='Connected correlation Gc(r)', xlim=(1, 48))
    axes[0].legend(fontsize=11)
    save(fig, 'secondary_statistics')
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    for ax, key, label in zip(axes.flat,
                            ('G_raw_main_relative_error', 'G_raw_far_relative_error', 'W1_abs_M', 'W1_energy'),
                            ('Difference in main G error (pp)', 'Difference in far G error (pp)',
                             'Difference in W1(|M|)', 'Difference in W1(energy)')):
        for i, contrast in enumerate(CONTRASTS):
            estimate = result['contrasts'][contrast][key]
            ci = result['uncertainty']['contrasts'][contrast][key]
            scale = 100 if is_percentage(key) else 1
            if ci['lower'] is not None and ci['upper'] is not None:
                ax.plot([scale*ci['lower'], scale*ci['upper']], [i, i], color='#767676', lw=2)
            if estimate is not None:
                ax.scatter(scale*estimate, i, color=COLORS[CONTRASTS[contrast][0]], s=45, zorder=3)
        ax.axvline(0, color='#272727', ls=':', lw=1)
        ax.set(yticks=range(4), yticklabels=list(CONTRASTS), xlabel=label)
        ax.invert_yaxis()
    save(fig, 'paired_effects')
    previews = stats_dir/'preview_fields.npz'
    if previews.exists():
        with np.load(previews, allow_pickle=False) as arrays:
            fig, axes = plt.subplots(5, 2, figsize=(8, 16), layout='constrained')
            for row, arm in enumerate(('reference', *ARMS)):
                for col in range(2):
                    x = arrays[arm][col]
                    axes[row, col].imshow(x, cmap=ListedColormap(['#EFEFEF', '#272727']), vmin=-1, vmax=1,
                                          interpolation='nearest', origin='upper')
                    axes[row, col].set(xticks=[], yticks=[], xlabel=f"{'Test MC' if arm == 'reference' else arm}, ID {col}; M={x.mean():.3f}")
            save(fig, 'fixed_samples')
    path = stats_dir/'frozen_single_response.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            fig, ax = plt.subplots(figsize=(10.5, 4.5), layout='constrained')
            mask = z['r'] >= 1
            ax.plot(z['r'][mask], z['reference_curve'][mask], color='#272727', lw=2.2, label='Matched test MC')
            for i, label in enumerate(('Natural t', 'Schedule t')):
                ax.plot(z['r'][mask], z['single_curves'][i, mask], '-' if i == 0 else '--', lw=2.,
                        color='#0F4D92' if i == 0 else '#B64342', label=label)
            ax.fill_between(z['r'][mask], z['reference_curve_interval'][0, mask],
                            z['reference_curve_interval'][1, mask], color='#272727', alpha=.12)
            ax.set(xlabel='Fixed-center displacement r', ylabel='Single-spin response / matched correlation')
            ax.legend()
            save(fig, 'frozen_single_response')


def _contrast_sentence(result, name):
    findings = []
    for key in ('G_raw_main_relative_error', 'G_raw_far_relative_error', 'W1_abs_M', 'W1_energy'):
        ci = result['uncertainty']['contrasts'][name][key]
        if ci['upper'] is not None and ci['upper'] < 0:
            findings.append(LABELS[key]+'下降')
        elif ci['lower'] is not None and ci['lower'] > 0:
            findings.append(LABELS[key]+'上升')
    return f"{name}：" + ('；'.join(findings)+'，对应配对区间未跨零。' if findings else '这四项误差的配对区间均未给出一致方向的明确证据。')


def build_report(run_dir, *, statistics_dir=None, generation_dirs=None):
    root = Path(run_dir)
    sd = Path(statistics_dir) if statistics_dir is not None else root/'statistics'
    result = read_json(sd/'summary.json')
    if not result.get('complete') or result.get('reference_split') != 'test' or result.get('reference_count') != 2048 or tuple(result.get('arm_order', ())) != ARMS:
        raise ValueError('Report requires complete four-arm statistics on frozen test MC')
    cfg = read_json(root/'configs/effective_config.json')
    lock = read_json(root/'configs/budget_lock.json')
    n = result['sample_count_per_arm']
    if n != lock['sample_count_per_arm'] or n not in (64, 128):
        raise ValueError('Report sample count differs from frozen common budget lock')
    if set(result.get('posthoc', {})) != {'R64'}:
        raise ValueError('Only the R64 CPU sign-pair control is in scope')
    _plot(root, sd, result)
    ref = result['reference_ensemble']
    uncertainty = result['uncertainty']
    lines = ['# Q0-C：冻结模型的翻转对称化与采样步数诊断', '',
             f'本轮固定 Q0-A 的 15,000-update 最终 checkpoint，不更新模型参数。四臂各生成 {n} 张 W96 场，'
             f'共同使用原 Q0-A 前 {n} 个有序 seed，并与同一份 2,048 张冻结 test MC 裁剪比较。'
             '主要判读原始关联、磁化幅度与二阶矩、能量和 Binder；有符号磁化及连通关联作为次要诊断。', '',
             '## 1. 四臂分别改变什么？', '']
    lines += table(['臂', '条件概率', '反向步数', '每步网络前向次数'], [
        [arm, '在线翻转对称化' if cfg['arms'][arm]['symmetric'] else '原始模型', cfg['arms'][arm]['steps'],
         2 if cfg['arms'][arm]['symmetric'] else 1] for arm in ARMS])
    lines += ['原始概率记为 p(x)。在线对称化使用 p_sym(x)=[p(x)+1−p(Fx)]/2，其中 F 只翻转已知自旋，保留 MASK。'
              '这是概率混合，不是 logit 平均。每次揭示仍使用原 absorbing 规则，已揭示自旋不再修改。'
              '64 与 256 步均用 cosine 日程；宽度、坐标倍率 λ=1、温度 1、checkpoint 和 MC 参考保持不变。', '',
              '同一步数下 R 与 S 的 MASK/揭示位置须通过共同随机数审计；64 与 256 步的时间网格不同，'
              '不能声称它们在每步揭示相同位置。统计配对始终使用相同生成 seed 身份。'
              'S 每步需要两次网络前向，因此四臂不具有相同推断计算量。', '',
              '## 2. 实际构型与主要偶统计量', '']
    if (root/'figures/fixed_samples.png').exists():
        lines += _image('fixed_samples', '图 1：每臂固定 ID 0、1 与 MC 固定前两张裁剪，未按外观挑选；MC 与模型并非配对物理场')
    lines += _image('raw_correlation', f'图 2：每臂 {n} 张场的完整原始径向关联；竖线分隔 r=2–24 与 25–48，MC 灰带为点态 95% 区间')
    lines += _image('even_distributions', '图 3：绝对磁化与开放窗口能量的完整经验累积分布，保留尾部')
    rows = []
    for key in PRIMARY:
        rows.append([LABELS[key], format_value(ref.get(key), key)] + [format_value(result['arms'][a]['metrics'][key], key) for a in ARMS])
    lines += table(['主要统计量', 'Test MC', *ARMS], rows)
    lines += ['原始 G 使用 Q0-A 的零填充 FFT、最近整数欧氏径向分箱和有效点对加权。'
              '相对 L2 误差分别在 r=2–24、25–48 计算。M 是单张场的平均自旋；Binder=1−E[M⁴]/(3E[M²]²)。'
              '能量是水平、竖直最近邻乘积均值之和的负值，全同号为 −2，不跨越观测窗口边界。'
              '有限 W96 裁剪的 Binder 不直接套用周期整格的普适值。', '',
              '## 3. 四项配对比较与不确定性', '',
              '以下差值严格按名称中的前臂减后臂，全部由每次 bootstrap 的完整重算统计得到。'
              '误差指标的负差表示误差下降；E[M²]、能量均值、Binder 的差值正负本身不代表好坏，须对照 MC。'
              '比例及关联误差的差值统一用百分点，未与相对改善百分比混用。', '']
    for name in CONTRASTS:
        lines += [f'### {name}', '', _contrast_sentence(result, name), '']
        lines += table(['统计量', '配对差', '95% 配对区间'], [
            [LABELS[key], format_value(result['contrasts'][name][key], key, difference=True),
             interval(uncertainty['contrasts'][name][key], key, difference=True)] for key in PRIMARY])
    lines += _image('paired_effects', '图 4：四项对照的主要误差差值及 95% 配对区间；零线只表示无差异，不是等效界限')
    lines += ['### 描述性交互', '',
              f'交互差定义为 `{INTERACTION}`，用于描述对称化效果是否随步数变化。'
              '它不是第五个实验臂，不产生新的独立重复，也不唯一识别底层误差机制。', '']
    lines += table(['统计量', '交互差', '95% 区间'], [
        [LABELS[key], format_value(result['interaction']['estimates'][key], key, difference=True),
         interval(uncertainty['interaction'][key], key, difference=True)] for key in PRIMARY])
    lines += ['## 4. CPU 反号配对：零磁化不能单独证明物理恢复', '',
              f'只对已有 R64 构型做等权 ± 配对，得到 2×{n} 个表示项；原始随机身份仍只有 {n} 个。'
              '这是零 GPU、无需新生成的离线诊断，不是第五臂。bootstrap 仍抽原始 n 个身份，再对每个身份施加 ±，'
              '不把反号副本当作独立样本。', '']
    post = result['posthoc']['R64']
    lines += table(['统计量', 'R64 原始', 'R64 CPU ±', '变化'], [
        [LABELS.get(k, k), format_value(result['arms']['R64']['metrics'][k], k),
         format_value(post['metrics'][k], k), format_value(post['metrics'][k]-result['arms']['R64']['metrics'][k], k, difference=True)]
        for k in ('mean_M', 'mean_abs_M', 'mean_M2', 'energy_mean', 'Binder', 'G_raw_main_relative_error', 'G_raw_far_relative_error')])
    checks = result['CPU_even_invariance']['R64']
    lines += [f"直接对反号场重算的逐构型检查：{'全部通过' if checks['passed'] else '未通过'}。"
              '绝对磁化、M²、M⁴、能量与原始 G 数组逐项不变。平均有符号磁化恰为零是配对操作强制得到的；'
              'Gc 因均值平方项改变而变化，也不能证明原始联合统计恢复。若原始偶统计量有误，事后方向平衡不会修复它们。', '',
              '## 5. 次要方向统计与冻结单自旋证据', '']
    lines += _image('secondary_statistics', '图 5：有符号磁化与系综连通关联；灰色 CPU ± 曲线仅表示 R64 的离线对称混合')
    lines += table(['次要统计量', 'Test MC', *ARMS], [
        [LABELS[key], format_value(ref.get(key) if key != 'abs_mean_M' else abs(ref['mean_M']), key)] +
        [format_value(result['arms'][a]['metrics'][key], key) for a in ARMS] for key in SECONDARY])
    lines += ['Gc(r)=G(r)−E[M]²，不能替换为 G(r)−E[M²]；每次 bootstrap 都重新计算系综均值。', '']
    probe = result['frozen_single_response']
    lines += ['单自旋结果直接引用已冻结的 Q0-A 最终 test 证据，保持固定可见中心、整数位移和对应 MC 权重。'
              '这不是本轮新增模型训练或前向评价，也不能用其他数据划分、几何或历史报表数字替代。', '']
    lines += table(['conditioning t', '主区间误差', '远区间误差', '远区间 MC 参考不确定性 95% 区间'], [
        [number(r['sampled_t'], 12), format_value(r['main'], 'G_raw_main_relative_error'),
         format_value(r['far'], 'G_raw_far_relative_error'), interval(r['far_reference_uncertainty'], 'G_raw_far_relative_error')]
        for r in probe['single_relative_errors']])
    lines += _image('frozen_single_response', '图 6：冻结 Q0-A 的单自旋响应与严格匹配 test MC；灰带只反映 MC 参考不确定性')
    lines += ['## 6. 能够回答什么，仍不能回答什么？', '',
              'S64−R64 与 S256−R256 检验同一步数下在线概率对称化的效果；R256−R64 与 S256−S64 检验同一概率规则下增加采样步数的效果。'
              '这些比较可揭示当前模型与采样器对干预的敏感性，不能把结果唯一归因于某个潜在偏置来源，不能据此证明机制可识别。', '',
              '在线对称化改变整个条件概率场；更多步骤改变揭示批次及生成路径。二者都可能同时作用于方向和空间依赖，'
              '所以方向改善不等于条件空间响应或联合生成恢复。四臂没有重新训练，不能用于容量、训练配方或独立训练 seed 的因果比较。'
              '区间跨零表示当前精度下证据不足，不表示已等效；多个指标的区间也不是统一成功门槛。', '',
              '## 附录：统计、预算与复查', '',
              f"共 {uncertainty['repeats']} 次配对 bootstrap：每次对四臂抽取同一组生成身份，"
              '再按原 MC 链及链内时间块规则抽取一份共同 test 参考。非线性统计包括绝对平均磁化、方差、Binder、Gc、W₁及关联相对误差均重新计算。'
              '区间只涵盖固定模型的生成与 MC 参考不确定性，不涵盖重新训练变异；曲线带是点态而非同时置信带。', '',
              f"MC 块长 {uncertainty['block_rule']['block_length']}；近似有效块数 {number(uncertainty['block_rule']['approximate_effective_blocks'], 2)}；"
              f"可靠性标记 {uncertainty['block_rule']['interval_reliable']}；原质量警告：{uncertainty['block_rule'].get('warning') or '无'}。", '',
              '各臂的绝对统计区间保留如下；它们与前文直接配对差区间用途不同，不能用区间是否重叠代替配对比较。', '']
    lines += table(['臂', '主要统计量', '点估计', '95% 区间'], [
        [arm, LABELS[key], format_value(result['arms'][arm]['metrics'][key], key),
         interval(uncertainty['arms'][arm]['scalar_intervals'][key], key)] for arm in ARMS for key in PRIMARY])
    predicted = lock['predicted_seconds_by_count']
    lines += [f"预算在生成前固定为每臂 {n} 张。实现采用继承 Q0-B 的 90 分钟单卡预算假设，"
              f"保留 {lock['reserve_seconds']/60:g} 分钟余量；没有依据生成结果临时改变样本数量或选择样本。", '']
    lines += table(['候选每臂数量', '预算预估总秒数'], [[k, number(v['total_projected_seconds'], 2)] for k, v in predicted.items()])
    evaluation = root/'evaluation_status.json'
    if evaluation.exists():
        run = read_json(evaluation)
        lines += [f"本轮生成总数 {run['total_samples']}；实际网络前向总数 {run['total_network_forwards']}；"
                  f"报告生成前墙钟 {run['wall_seconds_before_report']/60:.2f} 分钟。", '']
    links = [('完整统计与区间', sd/'summary.json'), ('原始分布数组', sd/'distributions.npz'),
             ('冻结单响应数组', sd/'frozen_single_response.npz'), ('bootstrap 身份', sd/'bootstrap/identity.json'),
             ('配置', root/'configs/effective_config.json'), ('预算锁', root/'configs/budget_lock.json'),
             ('生成完成与共同随机数审计', root/'evaluation_status.json'), ('固定种子', root/'manifests/locked_seeds.json'),
             ('冻结单响应来源', root/'manifests/single_spin_probe.json'), ('GPU 预检', root/'preflight/result.json')]
    lines += ['主要证据入口：', ''] + [f'- [{label}]({path.relative_to(root).as_posix()})' for label, path in links if path.exists()] + ['']
    lines += [f"Q0-A 来源 commit：`{cfg['source']['publication_commit']}`；checkpoint SHA-256：`{cfg['source']['checkpoint_sha256']}`。", '',
              '图版只使用保存的样本和统计数组；PNG 与 PDF 由同一绘图函数生成。原始精度在 NPZ/JSON 中保留。', '']
    report = root/'REPORT_ZH.md'
    temporary = report.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    temporary.replace(report)
    return report
