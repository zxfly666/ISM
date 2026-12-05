"""Build the Chinese run report and reproducible publication figures."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from msrope import statistics as io


ENDPOINTS = ("F50", "C0-65k", "C25-65k")
FAR = "G_raw_shared_far_relative_error"
NATURAL = "G_raw_far_relative_error"
GEOMETRIES = {"W64": "W64（原生）", "W128": "W128（原生）", "W128core": "W128 中心 W64"}
TARGETS = {
    "W64_shared": ("W64", FAR, "W64 / 17–32"),
    "W128_shared": ("W128", FAR, "W128 / 17–32"),
    "W128_natural_far": ("W128", NATURAL, "W128 / 33–64"),
}
FACTORS = {
    "continuation": ("C0−F50", "#42949E", "s"),
    "exposure": ("C25−C0", "#0F4D92", "o"),
    "total": ("C25−F50", "#B64342", "^"),
}
METHOD = {
    "F50": ("#767676", "-.", "^"),
    "C0-65k": ("#42949E", "--", "s"),
    "C25-65k": ("#0F4D92", "-", "o"),
    "MC": ("#272727", ":", "D"),
}
DECISIONS = {
    "both_factors_supported": "两个因素均显示退化",
    "exposure_increment_supported": "支持固定尺度曝光的增量退化",
    "common_continuation_supported": "支持共同续训协议引起的退化",
    "historical_material_harm_not_reproduced": "历史实质量级的退化未重现",
    "not_resolved_at_frozen_tolerances": "当前精度下判据未能区分",
}
PATTERNS = {
    "compatible_with_common_additive_change": "与共同加性变化相容",
    "compatible_with_common_multiplicative_change": "与共同乘性变化相容",
    "additional_scale_differential_under_both_scales": "两种口径均显示额外尺度差异",
    "compatible_with_both_small_interactions": "两种尺度交互均在预设界限内",
    "additive_compatible_multiplicative_unresolved": "加性相容，乘性尚未定案",
    "multiplicative_compatible_additive_unresolved": "乘性相容，加性尚未定案",
    "not_resolved_at_frozen_tolerances": "现有区间不足以判断相容性",
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.6, "axes.labelpad": 6, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
}


def _atomic_text(path, text):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False,
                            mode="w", encoding="utf-8", newline="\n") as buffer:
        temporary = Path(buffer.name)
        buffer.write(text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _export(fig, directory, name, payload, deadline):
    try:
        for extension in ("png", "pdf"):
            io.check(deadline)
            output = directory / f"{name}.{extension}"
            with NamedTemporaryFile(dir=directory, suffix=f".{extension}", delete=False) as buffer:
                temporary = Path(buffer.name)
            try:
                fig.savefig(temporary, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
                os.replace(temporary, output)
            finally:
                temporary.unlink(missing_ok=True)
        io.save_json(directory / f"{name}.json", payload)
    finally:
        plt.close(fig)


def _curve(axis, r, record, color, label, line="-", marker=None, log=False):
    r = np.asarray(r, dtype=float)
    estimate = np.asarray(record["estimate"], dtype=float)
    valid = np.isfinite(r) & np.isfinite(estimate)
    if log:
        valid &= (r > 0) & (estimate > 0)
    axis.plot(r, np.where(valid, estimate, np.nan), color=color, label=label, linestyle=line,
              lw=2., marker=marker, markevery=max(1, len(r) // 7), ms=4.)
    if "low" in record:
        lo, hi = (np.asarray(record[key], dtype=float) for key in ("low", "high"))
        band = valid & np.isfinite(lo) & np.isfinite(hi)
        if "available" in record:
            band &= np.asarray(record["available"], dtype=bool)
        if log:
            band &= (lo > 0) & (hi > 0)
        axis.fill_between(r, lo, hi, where=band, color=color, alpha=.13, linewidth=0)
    return bool(valid.any())


def _legend(fig, axis, count):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=count, bbox_to_anchor=(.52, .99))


def _correlation_figures(out, results, deadline):
    index = []
    for geometry, description in GEOMETRIES.items():
        ref_name = "W128" if geometry == "W128" else "W64"
        reference = results["reference"]["MAIN"][ref_name]
        for log in (False, True):
            fig, axes = plt.subplots(len(results["seeds"]), 2, squeeze=False, figsize=(11, 7.6))
            values = {
                "geometry": geometry, "reference": "MAIN", "endpoint_fields": 512,
                "scale": "log-log" if log else "linear",
                "log_nonpositive_policy": "Value preserved in JSON, rendered as gap",
                "seeds": {},
            }
            for i, (seed, data) in enumerate(results["seeds"].items()):
                values["seeds"][seed] = {}
                for j, (observable, ylabel) in enumerate((("G_raw", "$G(r)$"), ("G_connected", "$G_c(r)$"))):
                    ax = axes[i, j]
                    ref = {"estimate": reference[observable]}
                    cell = {"r": reference["r"], "MC": ref}
                    _curve(ax, reference["r"], ref, METHOD["MC"][0], "MC",
                           line=METHOD["MC"][1], marker=METHOD["MC"][2], log=log)
                    for tag in ENDPOINTS:
                        result = data["P3"]["endpoint_512"][tag][geometry]["curves"][observable]
                        cell[tag] = result
                        color, line, marker = METHOD[tag]
                        _curve(ax, reference["r"], result, color, tag, line=line, marker=marker, log=log)
                    values["seeds"][seed][observable] = cell
                    if log:
                        ax.set(xscale="log", yscale="log", xlim=(1, max(reference["r"]) * 1.04))
                    ax.set_xlabel("Distance $r$" if i == len(results["seeds"]) - 1 else "")
                    ax.set_ylabel(f"{seed}\n{ylabel}" if j == 0 else ylabel)
            _legend(fig, axes[0, 0], 4)
            fig.tight_layout(rect=(0, 0, 1, .92), pad=1.4)
            name = f"correlation_{geometry.lower()}_{'loglog' if log else 'linear'}"
            _export(fig, out, name, values, deadline)
            index.append((name, f"{description} 原始与连通关联 · {'双对数' if log else '线性'}"))
    return index


def _effect_mark(ax, x, item, color, marker):
    if item and item.get("available"):
        e, l, h = (100 * item[key] for key in ("estimate", "low", "high"))
        ax.vlines(x, l, h, color=color, lw=1.8)
        ax.scatter([x], [e], color=color, marker=marker, s=31, zorder=3)


def _factor_figure(out, seeds, deadline):
    fig, axes = plt.subplots(1, len(seeds), squeeze=False, figsize=(13, 4.3), sharey=True)
    payload = {}
    for ax, (seed, data) in zip(axes[0], seeds.items(), strict=True):
        payload[seed] = values = {}
        for j, (target, (geometry, metric, _)) in enumerate(TARGETS.items()):
            values[target] = {}
            for i, (factor, (_, color, marker)) in enumerate(FACTORS.items()):
                interval = data["P4"]["factors"][factor]["geometries"][geometry][metric]
                values[target][factor] = interval
                _effect_mark(ax, j + (i - 1) * .17, interval, color, marker)
        ax.axhline(0, color="#767676", lw=1., ls=":")
        ax.axhline(3, color="#B64342", lw=1., ls="--", alpha=.65)
        ax.set_xticks(range(len(TARGETS)), [item[2] for item in TARGETS.values()])
        ax.set_xlabel(f"Lineage {seed}")
    axes[0, 0].set_ylabel(r"$\Delta E_G$ (percentage points)")
    handles = [plt.Line2D([], [], marker=mark, color=color, lw=1.6, label=name)
               for name, color, mark in FACTORS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, .88))
    _export(fig, out, "endpoint_factors", payload, deadline)


def _scale_figure(out, seeds, deadline):
    fig, axes = plt.subplots(len(seeds), 3, squeeze=False, figsize=(15, 7.4))
    payload = {}
    for i, (seed, data) in enumerate(seeds.items()):
        payload[seed] = record = data["P4"]["scale"]
        for ax, field, label in zip(axes[i], ("additive", "log", "common_change"),
                                    ("Additive interaction", "Log-ratio interaction", "Common change")):
            for name, (legend, color, marker) in FACTORS.items():
                item = record[name]
                curve = item[field]["curve"] if field != "common_change" else item[field]
                _curve(ax, item["r"], curve, color, legend, marker=marker)
            ax.axhline(0, color="#767676", lw=1., ls=":")
            if field != "common_change":
                bound = .01 if field == "additive" else np.log(1.05)
                ax.axhline(bound, color="#AAAAAA", lw=1., ls="--")
                ax.axhline(-bound, color="#AAAAAA", lw=1., ls="--")
            ax.set_ylabel(f"{seed}\n{label}")
            if i == len(seeds) - 1:
                ax.set_xlabel("Distance $r$")
    _legend(fig, axes[0, 0], 3)
    fig.tight_layout(rect=(0, 0, 1, .92))
    _export(fig, out, "scale_interactions", payload, deadline)


def _selection_figure(out, seeds, deadline):
    fig, axes = plt.subplots(1, len(seeds), squeeze=False, figsize=(12.5, 4.4), sharey=True)
    payload = {}
    ticks = ("W64 vs V0", "W64 vs F50", "W128 shared", "W128 far")
    for ax, (seed, data) in zip(axes[0], seeds.items(), strict=True):
        payload[seed] = values = {}
        for i, (track, color, marker) in enumerate((("C0", "#42949E", "s"), ("C25", "#0F4D92", "o"))):
            row = data["P5"][track]
            gain = row["comparisons"]["V5-Gated_vs_V0"].get("metrics", {}).get("W64", {}).get(FAR)
            comparisons = {"W64_select": gain, **row.get("retention_checks", {})}
            values[track] = {"comparisons": comparisons, "selection": row["selection"]}
            labels = ("W64_select", *TARGETS)
            for j, key in enumerate(labels):
                _effect_mark(ax, j + (i - .5) * .19, comparisons.get(key), color, marker)
        ax.axhline(0, color="#767676", lw=1., ls=":")
        ax.hlines(3, .5, 3.35, color="#B64342", linewidth=1., linestyle="--")
        ax.set_xticks(range(4), ticks, rotation=12)
        ax.set_xlabel(f"Lineage {seed}")
    axes[0, 0].set_ylabel(r"$\Delta E_G$ (percentage points)")
    fig.legend(handles=[plt.Line2D([], [], marker=marker, color=color, label=track)
                        for track, color, marker in (("C0", "#42949E", "s"), ("C25", "#0F4D92", "o"))],
               loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, .88))
    _export(fig, out, "selection_effects", payload, deadline)


def _validation_figures(out, root, seeds, deadline):
    rows = io.read(root / "validation" / "scores.json")
    stability = io.read(root / "validation" / "selection_stability.json")
    index = []
    for block, rules in (("legacy", ("V0", "V1")), ("path", ("V2", "V3")),
                         ("physical", ("V4", "V5"))):
        fig, axes = plt.subplots(len(seeds), 2, squeeze=False, figsize=(10.6, 6.5))
        for i, seed in enumerate(seeds):
            for ax, rule in zip(axes[i], rules):
                for track, endpoint in (("C0", "C0-65k"), ("C25", "C25-65k")):
                    labels = ("F50", *(f"{track}-{node}k" for node in (55, 60, 65)))
                    color, style, marker = METHOD[endpoint]
                    ax.plot((50, 55, 60, 65), [rows[seed][label][rule] for label in labels],
                            color=color, ls=style, marker=marker, lw=2.2, label=track)
                ax.set_ylabel(f"{seed}\n{rule} score")
                ax.set_xticks((50, 55, 60, 65))
                if i == len(seeds) - 1:
                    ax.set_xlabel("Update (thousands)")
        _legend(fig, axes[0, 0], 2)
        fig.tight_layout(rect=(0, 0, 1, .90))
        name = f"validation_{block}"
        payload = {seed: {label: {rule: row[rule] for rule in rules} for label, row in data.items()}
                   for seed, data in rows.items()}
        _export(fig, out, name, payload, deadline)
        index.append((name, f"验证节点轨迹 · {' / '.join(rules)}"))

    fig, axes = plt.subplots(len(seeds), 2, squeeze=False, figsize=(13, 7.2))
    categories = ("F50", "55k", "60k", "65k", "Abstain")
    palette = ("#CFCECE", "#AADCA9", "#42949E", "#0F4D92", "#B64342")
    rules = ("V0", "V1", "V2", "V3", "V4", "V5", "V0-Gated", "V5-Gated")
    for i, seed in enumerate(seeds):
        for ax, arm in zip(axes[i], ("C0", "C25")):
            values = np.zeros((len(categories), len(rules)))
            candidates = ("F50", f"{arm}-55k", f"{arm}-60k", f"{arm}-65k")
            positions = np.arange(len(rules))
            for j, rule in enumerate(rules):
                datum = stability[seed][arm][rule]
                if not datum["available"]:
                    ax.axvspan(j - .36, j + .36, facecolor="white", hatch="//", edgecolor="#767676")
                    continue
                values[:4, j] = [datum["frequencies"][tag] for tag in candidates]
                values[4, j] = datum["abstention_frequency"]
            bottom = np.zeros(len(rules))
            for name, series, color in zip(categories, values, palette, strict=True):
                ax.bar(positions, series, bottom=bottom, color=color, label=name, width=.72, edgecolor="#333333")
                bottom += series
            ax.set(ylim=(0, 1.02), ylabel=f"{seed} {arm}\nBootstrap frequency")
            ax.set_xticks(positions, rules, rotation=26)
    _legend(fig, axes[0, 0], 5)
    fig.tight_layout(rect=(0, 0, 1, .90))
    _export(fig, out, "validation_selection_stability", stability, deadline)
    index.append(("validation_selection_stability", "验证库重抽后的节点选择与弃选频率"))
    return index


def _exposure_figure(out, root, seeds, deadline):
    paths = {s: root / "audit" / "training" / f"{s}.json" for s in seeds}
    if not all(path.exists() for path in paths.values()):
        return []
    audits = {seed: io.read(path) for seed, path in paths.items()}
    fig, axes = plt.subplots(1, len(seeds), squeeze=False, figsize=(12.4, 4.6), sharey=True)
    scales = np.arange(3, 31) / 10
    for ax, (seed, data) in zip(axes[0], audits.items(), strict=True):
        for i, (arm, tag) in enumerate((("C0", "C0-65k"), ("C25", "C25-65k"))):
            exposures = {float(scale): n for scale, n in data["exposure"][arm]["64"]["scales"].items()}
            ax.bar(scales + (i - .5) * .03, [exposures.get(scale, 0) for scale in scales],
                   color=METHOD[tag][0], width=.027, label=arm, edgecolor="#272727", linewidth=.35)
        ax.set_xlabel(f"RoPE multiplier $\\lambda$ · {seed}")
    axes[0, 0].set_ylabel("W64 microbatches")
    _legend(fig, axes[0, 0], 2)
    fig.tight_layout(rect=(0, 0, 1, .90))
    _export(fig, out, "training_scale_exposure", audits, deadline)
    return [("training_scale_exposure", "实际 W64 尺度曝光，完整训练事件审计")]


def _mechanism_figures(out, mechanism, deadline):
    if not mechanism.get("P6", {}).get("seeds"):
        return []
    seeds = mechanism["P6"]["seeds"]
    fig, axes = plt.subplots(len(seeds), 2, squeeze=False, figsize=(12.4, 7.2))
    payload = {}
    for i, (seed, data) in enumerate(seeds.items()):
        payload[seed] = records = {}
        for tag in ENDPOINTS:
            rec = data[tag]
            records[tag] = {}
            color, line, marker = METHOD[tag]
            probes = rec["single_spin"]["probes"]
            a, b = probes["A64"], probes["M128"]
            signed = (np.asarray(b["D"]) - a["D"]).tolist()
            records[tag]["single_spin"] = {"r": a["r"], "estimate": signed}
            _curve(axes[i, 0], a["r"], {"estimate": signed}, color, tag, line, marker)
            prefix = rec["true_prefix"]
            steps = sorted(prefix, key=int)
            intervals = [prefix[step]["next_reveal"]["E64"]["W128_minus_W64"]["CE"] for step in steps]
            values = {key: [item[key] for item in intervals] for key in ("estimate", "low", "high", "available")}
            records[tag]["true_prefix"] = {"steps": steps, **values}
            _curve(axes[i, 1], list(map(int, steps)), values, color, tag, line, marker)
        for ax in axes[i]:
            ax.axhline(0, color="#767676", lw=1., ls=":")
        axes[i, 0].set_ylabel(f"{seed}\n$D_{{128}}-D_{{64}}$")
        axes[i, 1].set_ylabel(f"{seed}\nCE: W128 − W64")
    axes[-1, 0].set_xlabel("Distance $r$")
    axes[-1, 1].set_xlabel("Reveal step")
    _legend(fig, axes[0, 0], 3)
    fig.tight_layout(rect=(0, 0, 1, .91))
    _export(fig, out, "context_and_true_prefix", payload, deadline)
    index = [("context_and_true_prefix", "同核心 Context 漂移与真实前缀 CE 配对差")]

    present = mechanism.get("P7", {}).get("seeds", {})
    if any("phase_swap" in data for data in present.values()):
        fig, axes = plt.subplots(1, len(present), squeeze=False, figsize=(12, 4.2))
        payload = {}
        for ax, (seed, data) in zip(axes[0], present.items(), strict=True):
            phase = data["phase_swap"]
            payload[seed] = phase
            for (label, values), color, line in zip(phase["points"].items(),
                                                      ("#42949E", "#767676", "#B64342", "#0F4D92"),
                                                      ("--", "-.", ":", "-"), strict=True):
                ensemble = values["ensemble"]
                _curve(ax, ensemble["r"], {"estimate": ensemble["G_raw"]}, color, label, line)
            ax.set(xlabel="Distance $r$", ylabel=f"{seed}\n$G(r)$")
        _legend(fig, axes[0, 0], 4)
        fig.tight_layout(rect=(0, 0, 1, .90))
        _export(fig, out, "phase_swap_w128", payload, deadline)
        index.append(("phase_swap_w128", "W128 C0 与 C25 的早段及后段权重交换"))
    return index


def _number(value, scale=1., signed=False):
    if value is None or not np.isfinite(value):
        return "—"
    return format(value * scale, "+.3f" if signed else ".3f")


def _effect(record, scale=100., signed=True):
    if not record or not record.get("available"):
        return "未确定"
    return (f"{_number(record['estimate'], scale, signed)} "
            f"[{_number(record['low'], scale, signed)}, {_number(record['high'], scale, signed)}]")


def _flag(value):
    return "达标" if value else "未获支持"


def _training_lines(seeds):
    lines = [
        "## 1. 固定终点的训练因素",
        "",
        "表中差值单位为百分点，括号内为配对双侧 95% 区间。每个谱系使用 512 个共同生成身份。",
        "",
        "| 谱系 | 对照 | 原生 W64 · 17–32 | 原生 W128 · 17–32 | 原生 W128 · 33–64 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for seed, data in seeds.items():
        for factor, (label, _, _) in FACTORS.items():
            measures = data["P4"]["factors"][factor]["geometries"]
            effects = [_effect(measures[geometry][metric]) for geometry, metric, _ in TARGETS.values()]
            lines.append(f"| {seed} | {label} | {' | '.join(effects)} |")
    lines.append("")
    for seed, data in seeds.items():
        label = DECISIONS.get(data["P4"]["decision"], data["P4"]["decision"])
        lines.append(f"- **{seed}** {label}。 [完整样本级统计与判定](evaluation/statistics/{seed}/summary.json)")
    lines.extend(["", "## 2. 共同几何下的尺度差异", "",
                  "| 谱系 | 对照 | 平均加性交互 | 平均对数比例交互 | 判读 |",
                  "| --- | --- | ---: | ---: | --- |"])
    for seed, data in seeds.items():
        for factor, (label, _, _) in FACTORS.items():
            scale = data["P4"]["scale"][factor]
            additive = _effect(scale["additive"]["mean"], scale=1.)
            multiply = _effect(scale["log"]["mean"], scale=1.)
            pattern = PATTERNS.get(scale["pattern"], scale["pattern"])
            lines.append(f"| {seed} | {label} | {additive} | {multiply} | {pattern} |")
    lines.extend(["", "原生 W64 和 W128 中心窗口使用共同几何和随机数。加性交互量化绝对关联增量的差异，"
                  "对数比例交互量化相对增量。各半径的曲线和正值有效标志随图归档。"
                  " W128 外围自旋及其与核心的互动包含在这个比较中。"])
    return lines


def _selection_lines(seeds):
    lines = [
        "## 3. 锁定后的 checkpoint 选择",
        "",
        "主规则为 V5-Gated，主比较为 V0；C25 两条轨迹为主要评价，C0 两条轨迹用于迁移诊断。"
        "以下比较使用共同 256 个独立 EVAL 生成身份。",
        "",
        "| 谱系 | 轨迹 | V0 | V5-Gated | W64 选择收益（pp） | 保留 F50 | 绝对保真（上界） |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for seed, data in seeds.items():
        for arm in ("C25", "C0"):
            row = data["P5"][arm]
            v0, v5 = (row["selection"][key] for key in ("V0", "V5-Gated"))
            gain = row["comparisons"]["V5-Gated_vs_V0"].get("metrics", {}).get("W64", {}).get(FAR)
            absolute = row.get("absolute")
            if absolute is None:
                lines.append(f"| {seed} | {arm} | {v0} | 弃选 | — | — | — |")
                continue
            lines.append(f"| {seed} | {arm} | {v0} | {v5} | {_effect(gain)} | "
                         f"{_flag(row['retained_F50'])} | {_flag(absolute['all_one_sided_bounds_pass'])} |")
    lines.extend(["", "### F50 比较的单侧 95% 上界", "",
                  "| 谱系 | 轨迹 | W64 · 17–32 | W128 · 17–32 | W128 · 33–64 |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for seed, data in seeds.items():
        for arm in ("C25", "C0"):
            checks = data["P5"][arm].get("retention_checks", {})
            cells = [_number(checks.get(key, {}).get("upper95"), 100, signed=True) for key in TARGETS]
            lines.append(f"| {seed} | {arm} | {' | '.join(cells)} |")
    lines.extend(["", "三个保留上界以百分点计，均低于 +3 时才满足保留判据。"])
    for seed, data in seeds.items():
        for arm in ("C25", "C0"):
            absolute = data["P5"][arm].get("absolute")
            if absolute is not None:
                missed = [key for key, item in absolute["checks"].items() if not item["interval_pass"]]
                status = "全部通过" if not missed else "、".join(f"`{k}`" for k in missed)
                point_status = "全部通过" if absolute["all_point_estimates_pass"] else "部分未达标"
                lines.append(f"- **{seed} {arm}** 绝对保真点估计 {point_status}；上界判定 {status}。")
    lines.extend(["", "验证重抽频率反映当前验证库上的选择稳定性。独立 EVAL 区间条件于锁定选择。"
                  "两套规则选中相同参数时，直接差值为零。弃选进入主评价覆盖率分母。"
                  " [选择锁](validation/selection_lock.json) · [规则打分](validation/scores.json)"
                  " · [选择稳定性](validation/selection_stability.json)"])
    return lines


def _mechanism_lines(mechanism):
    if not mechanism.get("P6", {}).get("seeds"):
        return []
    lines = [
        "## 4. 固定权重机制",
        "",
        "下表在核心物理观测固定时比较原生 W64 与 W128 的纯 MASK 扩容。"
        "远距漂移为逐点取绝对差后平均。",
        "",
        "| 谱系 | F50 | C0-65k | C25-65k | C25−C0 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for seed, data in mechanism["P6"]["seeds"].items():
        drift = [data[tag]["single_spin"]["target_mean_abs_drift"]["M128"] for tag in ENDPOINTS]
        lines.append(f"| {seed} | {' | '.join(_number(item) for item in drift)} | "
                     f"{_number(drift[2]-drift[1], signed=True)} |")
    lines.extend(["", "真实前缀的 CE、Brier 与概率漂移在四个冻结时间点按同一揭示目标评价。"
                  "纯 MASK 结果与模型自己生成外围自旋时的影响对应不同的干预。"
                  " [条件诊断](mechanism/P6/summary.json)"])
    labels = {"ghost": "Ghost", "phase_swap": "C0↔C25 阶段交换",
              "total_swap": "F50↔C25 阶段交换", "refined": "Early-Refined"}
    entries = {key: name for key, name in labels.items() if mechanism.get("P7", {}).get("flags", {}).get(key)}
    if entries:
        lines.extend(["", "冻结生成干预的配对有符号关联结果如下。变化单位为关联量，区间为双侧 95%。",
                      "", "| 谱系 | 干预 | 对照 | 均值变化 |", "| --- | --- | --- | ---: |"])
        for seed, row in mechanism["P7"]["seeds"].items():
            for key, name in entries.items():
                for test, result in row[key]["contrasts"].items():
                    interval = result["metrics"].get("G_raw_shared_far_signed_error")
                    lines.append(f"| {seed} | {name} | `{test}` | {_effect(interval, scale=1.)} |")
        lines.extend(["", "阶段交换定位于 E64 的第 13 轮切点；交互量随原生两个端点一起解释。"
                      " [机制安排与完整出量](mechanism/summary.json)"])
    else:
        lines.extend(["", "资源锁选择了条件诊断。冻结生成干预档位见 [运行记录](manifests/protocol_lock.json)。"])
    return lines


def build_report(root, results, mechanisms, lock, deadline):
    """Render data-driven Chinese findings and PNG/PDF/JSON figure triplets."""
    root = Path(root)
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    seeds = results["seeds"]
    with plt.rc_context(STYLE):
        index = _correlation_figures(out, results, deadline)
        _factor_figure(out, seeds, deadline)
        _scale_figure(out, seeds, deadline)
        _selection_figure(out, seeds, deadline)
        index += [("endpoint_factors", "固定终点的配对训练因素"),
                  ("scale_interactions", "加性、乘性和共同关联变化"),
                  ("selection_effects", "锁定规则的选择收益及外推保留")]
        index += _validation_figures(out, root, seeds, deadline)
        index += _exposure_figure(out, root, seeds, deadline)
        index += _mechanism_figures(out, mechanisms, deadline)
    io.check(deadline)
    figure_lines = ["# 图表索引", "", "| 内容 | PNG | PDF | 数值 |",
                    "| --- | --- | --- | --- |"]
    figure_lines += [f"| {text} | [PNG]({name}.png) | [PDF]({name}.pdf) | [JSON]({name}.json) |"
                     for name, text in index]
    _atomic_text(out / "INDEX_ZH.md", "\n".join(figure_lines) + "\n")
    decision = results["decision"]
    success = "达到三层联合判据" if decision["complete_success_C25"] else "未达到三层联合判据"
    main = [
        "# MS-Continuation-Validation-01 Revision 2 实验报告",
        "",
        f"**主选择评价 {success}。** V5-Gated 在两条 C25 轨迹的选择覆盖数为 "
        f"**{decision['coverage_C25']}/2**。每个候选使用 {lock['n_val']} 张 VAL-GEN 构型。"
        "选择收益、相对 F50 的保留和绝对物理保真逐项报告。",
        "",
        "[执行规格](SPEC_ZH.md) · [资源和随机数锁](manifests/protocol_lock.json) · "
        "[冻结权重](manifests/candidate_lock.json) · [完整数据摘要](evaluation/summary.json) · "
        "[图表索引](figures/INDEX_ZH.md)",
        "",
    ]
    main.extend(_training_lines(seeds) + [""] + _selection_lines(seeds) + [""] + _mechanism_lines(mechanisms))
    main += [
        "", "## 图与物理参考", "",
        "下图展示原生 W128 的双对数关联。其余几何、线性图、验证轨迹和机制图见 [图表索引](figures/INDEX_ZH.md)。"
        "双对数图对非正数据按半径保留缺口，数值文件保存其原始符号。曲线带为逐半径 95% 区间。",
        "", "![原生 W128 的原始和连通关联双对数图](figures/correlation_w128_loglog.png)",
        "",
        "物理目标是有限 L512 零外场临界 Ising 父场的开放窗口边缘分布。"
        "MAIN 及 CONTROL 来自独立链；正式阈值相对于 MAIN。"
        "两个谱系的区间量化固定权重与选择规则下的生成和 MC 抽样，不确定性在各谱系内解释。"
        " [MC 参考审计](preflight/reference/complete.json)",
    ]
    report = root / "REPORT_ZH.md"
    _atomic_text(report, "\n".join(main) + "\n")
    return {"report": str(report), "figures": len(index)}
