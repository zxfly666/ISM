"""Render a Chinese report from persisted evidence and fixed decision rules."""

import math
from pathlib import Path

import numpy as np

from q0.common import atomic_json, read_json


def number(value, precision=5):
    return f"{value:.{precision}f}" if value is not None and math.isfinite(value) else "—"


def pct(value):
    return f"{100 * value:.2f}%" if value is not None and math.isfinite(value) else "—"


def table(header, rows):
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
    ]


def allmask_series(root):
    fields = ("mean_p_plus", "mean_abs_p_minus_half", "max_abs_p_minus_half",
              "raw_logit_difference_mean")
    series = {"C": {}, "P": {}}
    for step_dir in sorted((root / "diagnostics").glob("step_*")):
        step = int(step_dir.name.removeprefix("step_"))
        for arm in series:
            folder = "origin" if step == 0 else arm
            path = step_dir / folder / "allmask/summary.json"
            if path.exists():
                row = read_json(path)
                series[arm][step] = {key: row[key] for key in fields}
    return series


def late_diagnostics(series, cfg, *, endpoint):
    steps = cfg["diagnostics"]["late_updates"]
    fixed = cfg["diagnostics"]["late_absolute_threshold"]
    relative = cfg["diagnostics"]["late_relative_threshold"]
    final_threshold = cfg["diagnostics"]["final_allmask_threshold"]
    if not endpoint:
        return {"available": False, "late_updates": steps,
                "verdict": "未完成预定 5k，无法计算预先指定的后期指标。"}
    results = {}
    for arm, values in series.items():
        signed = np.asarray([values[step]["mean_p_plus"] - 0.5 for step in steps])
        spatial = [values[step]["mean_abs_p_minus_half"] for step in steps]
        results[arm] = {
            "A_late": float(np.abs(signed).mean()),
            "rms": float(np.sqrt(np.mean(signed**2))),
            "max_abs": float(np.abs(signed).max()),
            "signed_mean": float(signed.mean()),
            "space_absolute_mean": float(np.mean(spatial)),
            "final_absolute_bias": abs(values[steps[-1]]["mean_p_plus"] - 0.5),
            "final_single_point_pass": abs(values[steps[-1]]["mean_p_plus"] - 0.5) <= final_threshold,
        }
    c, p = results["C"]["A_late"], results["P"]["A_late"]
    if c <= fixed:
        rule = "control_already_stable"
        verdict = f"对照 C 的 A_late 已不高于 {fixed:.2f}。P−C 的绝对差为 {p-c:+.6f}。"
    elif p <= fixed and p <= relative * c:
        rule = "pass"
        verdict = "P 达到预先指定的方向稳定性工程判据。"
    else:
        rule = "fail"
        verdict = "P 未同时达到预先指定的两个方向稳定性门槛。"
    return {"available": True, "late_updates": steps, "verdict": verdict, "rule": rule,
            "P_minus_C": p - c, **results}


def bounds(interval):
    if isinstance(interval, dict):
        return interval.get("lower", interval.get("low")), interval.get("upper", interval.get("high"))
    if isinstance(interval, (list, tuple)) and len(interval) == 2:
        return interval
    return None, None


def interval_text(interval):
    a, b = bounds(interval)
    return f"[{number(a)}, {number(b)}]" if a is not None and b is not None else "—"


def make_figures(root, out, series, stats, late):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 13, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42})
    colors = {"C": "#B64342", "P": "#0F4D92", "baseline": "#767676", "reference": "#272727"}
    styles = {"C": "--", "P": "-", "baseline": ":", "reference": "-."}
    labels = {"C": "C (A, B)", "P": "P (A, −A)", "baseline": "Q0-A", "reference": "Validation MC"}
    figs = root / "figures"
    figs.mkdir(exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(figs / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained")
    for arm in ("C", "P"):
        steps = sorted(series[arm])
        p = np.asarray([series[arm][step]["mean_p_plus"] for step in steps])
        axes[0].plot(steps, p, styles[arm], color=colors[arm], lw=2, label=labels[arm])
        axes[1].plot(steps, np.abs(p - 0.5), styles[arm], color=colors[arm], lw=2)
    axes[0].axhline(0.5, color=colors["reference"], lw=1, ls=":")
    axes[0].set(xlabel="Continuation updates", ylabel="All-MASK positive probability")
    axes[1].axhline(0.02, color=colors["reference"], lw=1, ls=":")
    axes[1].set(xlabel="Continuation updates", ylabel=r"$|\overline{p(+)} - 0.5|$")
    if late["available"]:
        for ax in axes:
            ax.axvspan(3250, 5000, color="#DDF3DE", alpha=.5, zorder=-5)
    axes[0].legend()
    save(fig, "allmask")

    ref = stats["C"]["reference_ensemble"]
    ensembles = {key: stats[key]["generated_ensemble"] for key in ("baseline", "C", "P")}
    ensembles["reference"] = ref
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained")
    for ax, metric, label in zip(axes, ("G_raw", "G_connected"), ("Raw correlation", "Connected correlation")):
        for key in ("reference", "baseline", "C", "P"):
            ensemble = ensembles[key]
            ax.plot(ensemble["r"][1:], ensemble[metric][1:], styles[key], color=colors[key],
                    lw=2, label=labels[key])
        ax.set(xlabel="Radial displacement", ylabel=label, xlim=(1, 48))
    axes[0].legend()
    save(fig, "correlations")

    path = out / "statistics/distributions.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing per-configuration distributions: {path}")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), layout="constrained")
    with np.load(path, allow_pickle=False) as arrays:
        for ax, metric, label in zip(axes, ("M", "abs_M", "energy"), ("Magnetization", "|Magnetization|", "Energy")):
            for key in ("reference", "baseline", "C", "P"):
                values = np.sort(arrays[f"{key}_{metric}"])
                ax.step(np.r_[values[0], values], np.arange(len(values)+1) / len(values), where="post",
                        linestyle=styles[key], color=colors[key], lw=2, label=labels[key])
            ax.set(xlabel=label, ylabel="Empirical CDF")
    axes[0].legend()
    save(fig, "distributions")


def conditional_tables(root, out):
    origin = root / "diagnostics/step_000000/origin"
    cases = {"Q0-A": origin, "C": out / "C", "P": out / "P"}
    objectives = {label: read_json(directory / "objective/summary.json") for label, directory in cases.items()}
    summaries = {label: read_json(directory / "conditional/summary.json") for label, directory in cases.items()}
    rows = []
    for label in cases:
        objective = objectives[label]
        rows.append([label, *[number(objective[key]) for key in ("ordinary_loss", "early_loss", "mixture_loss")]])
    lines = table(["节点", "Ordinary", "Early", "混合 NELBO"], rows)
    lines += table(["节点", "t", "绝对翻转偏差", "P95", "CE_pair", "CE_sym", "Jensen gap"], [
        [label, number(item["sampled_t"], 3),
         *[number(item[key]) for key in ("flip_abs_mean", "flip_abs_q95", "ce_pair", "ce_sym", "jensen_gap")]]
        for label, value in summaries.items() for item in value["per_time"]
    ])
    lines += table(["节点", "邻居和", "样本数", "Gibbs MAE", "有符号概率误差"], [
        [label, h, str(row["n"]), number(row["MAE"]), number(row["signed_error"])]
        for label, summary in summaries.items() for h, row in summary["gibbs_by_neighbor_sum"].items()
    ])
    lines += table(["节点", "反号排列 p₁", "反号排列 p₂", "方向偏差", "空间对比误差"], [
        [label, *[number(summary["rival_decomposition"][key])
                  for key in ("p1", "p2", "b_direction", "b_contrast")]]
        for label, summary in summaries.items()
    ])
    lines += ["等距反号条件的两个目标概率均应为 0.5。方向偏差接近零时，仍需检查空间对比误差。", ""]
    lines += table(["节点", "单自旋 t", "主区间相对误差", "远区间相对误差"], [
        [label, number(record["sampled_t"], 8), pct(record["main"]), pct(record["far"])]
        for label, summary in summaries.items() for record in summary["probes"]["single_relative_errors"]
    ])
    for label, directory in cases.items():
        path = directory / "conditional/summary.json"
        rel = path.relative_to(root).as_posix()
        lines.append(f"- [{label} 条件诊断、单自旋曲线与双自旋分解]({rel})")
    return lines + [""]


METRICS = {
    "mean_M": "平均磁化", "abs_mean_M": "|平均磁化|", "positive_fraction": "正磁化比例",
    "negative_fraction": "负磁化比例", "zero_fraction": "零磁化比例", "mean_abs_M": "平均绝对磁化",
    "mean_M2": "磁化二阶矩", "variance_M": "磁化方差", "energy_mean": "平均能量", "Binder": "Binder",
    "W1_M": "W₁(M)", "W1_abs_M": "W₁(绝对磁化)", "W1_energy": "W₁(能量)",
    "G_raw_main_relative_error": "原始 G 主区间误差", "G_raw_far_relative_error": "原始 G 远区间误差",
    "G_connected_main_relative_error": "连通 Gc 主区间误差", "G_connected_far_relative_error": "连通 Gc 远区间误差",
}


def classify_generation(stats, late):
    intervals = stats["uncertainty"]["P_minus_C"]["scalar_intervals"]
    compared = ("G_raw_main_relative_error", "G_raw_far_relative_error",
                "G_connected_main_relative_error", "G_connected_far_relative_error", "W1_energy")
    worse, better = [], []
    for key in compared:
        lo, hi = bounds(intervals.get(key))
        if lo is not None and lo > 0:
            worse.append(METRICS[key])
        if hi is not None and hi < 0:
            better.append(METRICS[key])
    lo, hi = bounds(intervals.get("abs_mean_M"))
    if hi is not None and hi < 0:
        direction = "自由生成的绝对平均磁化有下降证据，P−C 的配对区间全在零以下。"
    elif lo is not None and lo > 0:
        direction = "自由生成的绝对平均磁化有上升证据，P−C 的配对区间全在零以上。"
    else:
        direction = "自由生成的绝对平均磁化是否改善，配对区间证据不足。"
    c, p = stats["C"]["metrics"], stats["P"]["metrics"]
    print_change = (
        f"相对同一 MC 参考，磁化二阶矩差值为 C {c['delta_mean_M2']:+.5f}、"
        f"P {p['delta_mean_M2']:+.5f}。能量差值为 C {c['delta_energy_mean']:+.5f}、"
        f"P {p['delta_energy_mean']:+.5f}。"
    )
    lines = [late["verdict"], direction, print_change]
    if better:
        lines.append("配对区间显示下列误差缩小：" + "、".join(better) + "。")
    if worse:
        lines.append("配对区间显示下列误差扩大：" + "、".join(worse) + "。联合统计无法判为整体修复。")
    else:
        lines.append("联合统计是否整体修复仍需结合各项对 MC 的残差。配对区间跨零时，保留证据不足。")
    return lines


def build_report(root, out, *, endpoint, local_update):
    root, out = Path(root), Path(out)
    cfg = read_json(root / "configs/effective_config.json")
    stats_path = out / "statistics/summary.json"
    stats = read_json(stats_path)
    if not stats["complete"] or stats["reference_split"] != "val":
        raise ValueError("Report requires completed paired evaluation on the frozen validation reference")
    series = allmask_series(root)
    late = late_diagnostics(series, cfg, endpoint=endpoint)
    atomic_json(out / "direction_stability.json", late)
    make_figures(root, out, series, stats, late)
    lock = read_json(root / "configs/budget_lock.json")
    reference = stats["C"]["reference_ensemble"]
    uncertainty = stats["uncertainty"]
    diff_intervals = uncertainty["P_minus_C"]["scalar_intervals"]
    intro = "预定终点 5,000 次共同更新已完成。" if endpoint else f"本轮停在共同更新 {local_update}，未完成预定 5k。以下评价为截尾进度。"
    lines = [
        "# Q0-B 成对翻转续训结果", "", intro, "",
        *classify_generation(stats, late), "",
        "C 每次更新累积独立抽取的 A、B 两个监督样本项。P 每次累积 A 与其精确反号的两个监督样本项。"
        "两臂继承同一个 Q0-A 模型与 AdamW 状态，使用相同时间、MASK 和 dropout 状态。"
        "不同 checkpoint 的描述性起点通过原 Q0-A 现存 128 张构型重评取得。", "",
        "续训使用恒定学习率 10⁻⁵、BF16 前向及 FP32 参数和 AdamW 状态。每五次共同更新包含四个 ordinary 和一个 early 任务。"
        "完整终点对应每臂 4,000 ordinary、1,000 early 和 10,000 个监督样本项。", "",
        "## 全 MASK 的后期稳定性", "",
    ]
    if late["available"]:
        lines += table(["臂", "A_late", "RMS", "最大绝对偏差", "有符号均值", "逐位置绝对均值", "最终单点偏差", "单点达标"], [
            [arm, *[number(late[arm][key]) for key in ("A_late", "rms", "max_abs", "signed_mean",
                                                     "space_absolute_mean", "final_absolute_bias")],
             "是" if late[arm]["final_single_point_pass"] else "否"]
            for arm in ("C", "P")
        ])
    lines += table(["共同更新", "C 正概率", "P 正概率", "C logit 差", "P logit 差"], [
        [str(step), *[number(series[arm].get(step, {}).get(field))
                      for field in ("mean_p_plus", "raw_logit_difference_mean") for arm in ("C", "P")]]
        for step in sorted(set(series["C"]) | set(series["P"]))
    ])
    lines += [
        "绿色区域是预先固定的 3,250–5,000 更新窗口。虚线为 0.5 或绝对偏差 0.02。", "",
        "![全 MASK 概率轨迹](figures/allmask.png)", "", "[PDF](figures/allmask.pdf)", "",
        "## Validation 条件诊断", "", *conditional_tables(root, out),
        "## 自由生成和物理统计", "",
        f"两臂各 128 张 W96 构型，使用同一组生成 seed，匹配相同的 {stats['reference_count']} 张 validation MC 裁剪。"
        "表中差值用共同 seed 下的 P−C 评价。对照理论零磁化用 |平均磁化|，对照有限 MC 样本用下方的均值残差。", "",
    ]
    rows = []
    for key, label in METRICS.items():
        metric = [stats[node]["metrics"].get(key) for node in ("baseline", "C", "P")]
        use_pct = key.endswith("fraction") or key.endswith("relative_error")
        render = pct if use_pct else number
        refval = abs(reference["mean_M"]) if key == "abs_mean_M" else reference.get(key)
        rows.append([label, *[render(v) for v in metric], render(refval),
                     number(stats["P_minus_C"].get(key)), interval_text(diff_intervals.get(key))])
    for key in ("delta_mean_M", "delta_mean_M2", "delta_energy_mean"):
        label = {"delta_mean_M": "平均磁化−MC", "delta_mean_M2": "磁化二阶矩−MC", "delta_energy_mean": "平均能量−MC"}[key]
        rows.append([label, *[number(stats[node]["metrics"][key]) for node in ("baseline", "C", "P")],
                     "0", number(stats["P_minus_C"].get(key)), interval_text(diff_intervals.get(key))])
    lines += table(["统计量", "Q0-A 起点", "C", "P", "Validation MC", "P−C", "P−C 配对 95% 区间"], rows)
    lines += [
        "![开放窗口径向关联](figures/correlations.png)", "", "[PDF](figures/correlations.pdf)", "",
    ]
    lines += ["![磁化与能量经验分布](figures/distributions.png)", "", "[PDF](figures/distributions.pdf)", ""]
    lines += [
        "连通关联在每次重抽样中使用 Gc(r)=G(r)−平均磁化²。磁化方差、Binder、Wasserstein 距离及相对关联误差随每一次重抽样重新计算。", "",
        f"统计使用 {uncertainty['repeats']} 次配对 bootstrap。每次抽取同一组生成身份，并对两臂使用同一份按链和时间块重抽的 MC 参考。"
        f"块长为 {uncertainty['block_rule']['block_length']}，参考质量提示为 {uncertainty['block_rule'].get('warning') or '无'}。", "",
        "区间量化固定模型的生成变动和 MC 参考的不确定性。两臂属于同一训练谱系，每个策略只有一次续训。"
        "P 同时减少了独立基础裁剪的使用次数，因此实验比较的是整个配对策略，不能把差异唯一归因于梯度方差。", "",
        "## 复查入口", "",
        f"GPU 预检对整个固定流程的保守估计为 {lock['projected_total_seconds']/60:.1f} 分钟，包含 {lock['reserve_seconds']/60:.0f} 分钟安全余量。", "",
        "- [固定配置](configs/effective_config.json) · [预算锁](configs/budget_lock.json) · [GPU 预检](preflight/result.json)",
        "- [Q0-A 来源](manifests/q0a_source.json) · [本轮源码身份](manifests/source.json) · [种子](manifests/seeds.json)",
        "- [逐更新身份与损失](logs/updates.jsonl) · [两臂共同 checkpoint](checkpoints/latest.json)",
        f"- [配对统计、共同揭示审计和各臂区间]({stats_path.relative_to(root).as_posix()})",
        f"- [方向规则原始记录]({(out / 'direction_stability.json').relative_to(root).as_posix()})", "",
    ]
    dest = root / "REPORT_ZH.md"
    temp = dest.with_suffix(".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    temp.replace(dest)
    return dest
