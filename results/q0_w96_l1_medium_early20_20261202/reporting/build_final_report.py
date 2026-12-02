"""Build the reviewed Q0 report from an exported, completed run (stdlib only).

This script never imports Q0, runs a model, chooses a checkpoint, changes source,
or assigns a scientific classification. The reviewer supplies both conclusions.
Usage: python build_final_report.py REVIEW_DIR --classification TEXT --interpretation TEXT
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys


MARKER = "<!-- Q0 reviewed report; generated from saved evidence only. -->"
EXPECTED_UPDATE = 15000


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, digits=5):
    if value is None:
        return "未定义"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{value:.{digits}f}" if math.isfinite(value) else "未定义"


def percent(value):
    return number(None if value is None else float(value) * 100, 2) + "%"


def interval(value, percentage=False):
    if not value:
        return "未提供"
    fmt = percent if percentage else number
    result = f"[{fmt(value.get('lower'))}, {fmt(value.get('upper'))}]"
    finite, total = value.get("finite_replicates"), value.get("total_replicates")
    if finite is not None and total is not None and finite != total:
        result += f"（有效 {finite}/{total}）"
    return result


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def table(headers, rows):
    return ["| " + " | ".join(map(cell, headers)) + " |",
            "| " + " | ".join("---" for _ in headers) + " |"] + [
                "| " + " | ".join(map(cell, row)) + " |" for row in rows] + [""]


def link(path, root, label=None):
    rel = path.relative_to(root).as_posix()
    return f"[{label or rel}]({rel})"


def figure(root, rel, caption):
    path = root / rel
    require(path.is_file(), f"Missing required report figure: {rel}")
    pdf = path.with_suffix(".pdf")
    require(pdf.is_file(), f"Missing vector report figure: {pdf.relative_to(root)}")
    return [f"![{caption}]({rel})", "", caption + "。" + link(pdf, root, "矢量 PDF"), ""]


def load_completed(root):
    status = read(root / "evaluation/final_status.json")
    for key in ("complete", "reached_locked_endpoint", "objective_complete",
                "conditional_complete", "generation_complete"):
        require(status.get(key) is True, f"Final status is not complete: {key}")
    require(status.get("update") == status.get("locked_updates") == EXPECTED_UPDATE,
            "Final report requires the locked 15,000-update endpoint")
    require(status.get("training_stop_reason") is None, "Unexpected training stop reason")
    generation = read(root / "evaluation/final/summary.json")
    require(generation.get("complete") is True and generation.get("final") is True,
            "Final generation summary is incomplete")
    require(generation.get("step") == EXPECTED_UPDATE and generation.get("split") == "test",
            "Wrong final generation step or reference split")
    require(generation.get("generation_count") == 128 and generation.get("reference_count") == 2048,
            "Final report requires 128 generated fields and 2048 test MC fields")
    conditional = read(root / "evaluation/final/conditional_test/summary.json")
    require(conditional.get("complete") is True and conditional.get("split") == "test"
            and conditional.get("n_crops") == 32, "Incomplete final conditional test")
    require(len(conditional["probes"]["single_relative_errors"]) == 2,
            "Both single-spin time probes are required")
    double = conditional["probes"].get("double")
    require(double and len(double["predicted_spin_mean"]) == 2
            and all(len(row) == 4 for row in double["predicted_spin_mean"]),
            "All eight final double-spin probes are required")
    objective = read(root / "evaluation/final/objective/summary.json")
    require(objective.get("complete") is True, "Final objective summary is incomplete")
    checkpoint = read(root / "checkpoints/final.json")
    require(checkpoint.get("update") == EXPECTED_UPDATE
            and checkpoint.get("reached_locked_endpoint") is True,
            "Wrong final checkpoint metadata")
    for key in ("mean_M", "mean_abs_M", "mean_M2", "variance_M", "energy_mean", "Binder"):
        observed = generation["generated_ensemble"][key] - generation["reference_ensemble"][key]
        require(math.isclose(observed, generation["metrics"]["delta_" + key],
                             rel_tol=1e-10, abs_tol=1e-12), f"Inconsistent scalar difference: {key}")
    return status, generation, conditional, objective, checkpoint


def build(root, classification, interpretation):
    final_status, final, condition, objective, checkpoint = load_completed(root)
    cfg = read(root / "configs/effective_config.json")
    lock = read(root / "configs/budget_lock.json")
    env = read(root / "manifests/environment.json")
    quality = read(root / "manifests/data_quality.json")
    provenance = read(root / "manifests/restart_provenance.json")
    clock = read(root / "manifests/runtime_budget.json")
    run_status = read(root / "status.json")
    source = read(root / "manifests/source.json")
    require(cfg["seed"] == 271829 and cfg["expected_parameters"] == 1603840,
            "This report builder is for the fixed Q0 Medium run only")
    require(lock["locked_updates"] == EXPECTED_UPDATE, "Budget lock is not 15,000")
    require(quality.get("status") == "passed", "Data quality evidence is not passed")
    restore = read(root / "preflight/attempt_001/gpu_restore.json")
    trace = read(root / "preflight/attempt_001/gpu_trace_equivalence.json")
    require(restore.get("bitwise_equal") is True and restore.get("within_tolerance") is True,
            "Full GPU bitwise restore evidence is required")
    require(trace.get("identical") is True and trace.get("extra_model_forwards") == 0
            and trace.get("extra_random_draws") == 0, "Sampler trace equivalence is not verified")
    require(provenance.get("formal_updates_before_continuation") == 0
            and provenance.get("same_configuration_seeds_data_and_deadline") is True,
            "Unexpected restart provenance; review the report wording")

    objectives = []
    conditions = []
    for update in range(0, EXPECTED_UPDATE + 1, 2500):
        folder = root / f"diagnostics/step_{update:06d}"
        op, cp = folder / "objective/summary.json", folder / "conditional/summary.json"
        if op.exists():
            obj = read(op)
            require(obj.get("complete") is True, f"Incomplete objective: {op}")
            objectives.append((update, op, obj))
        if cp.exists():
            cond = read(cp)
            require(cond.get("complete") is True, f"Incomplete conditional: {cp}")
            conditions.append((str(update), cp, cond))
    if not any(u == EXPECTED_UPDATE for u, _, _ in objectives):
        objectives.append((EXPECTED_UPDATE, root / "evaluation/final/objective/summary.json", objective))
    missing_objectives = sorted(set(range(0, EXPECTED_UPDATE + 1, 2500)) - {r[0] for r in objectives})
    for _, path, obj in objectives:
        require(math.isclose(obj["mixture_loss"], .8 * obj["ordinary_loss"] + .2 * obj["early_loss"],
                             rel_tol=1e-9, abs_tol=1e-12), f"Wrong 0.8/0.2 objective mixture: {path}")
    conditions.append(("15000 / test", root / "evaluation/final/conditional_test/summary.json", condition))
    require(conditions[0][0] == "0", "Initial conditional diagnosis is required for the trajectory")
    with (root / "logs/allmask.csv").open(encoding="utf-8-sig", newline="") as stream:
        allmask = list(csv.DictReader(stream))
    require(allmask and int(allmask[-1]["update"]) == EXPECTED_UPDATE, "All-MASK trajectory is incomplete")

    lines = [MARKER, "# Q0：固定 W96、λ=1 的 Medium 模型最终诊断", "",
             "本报告评估一个从零训练的固定模型：训练 seed 271829，1,603,840 个参数，15,000 次优化更新。"
             "结果包括预先固定的中期节点及最终节点，未按结果选择 best checkpoint。"
             "128 个生成 seed 是同一模型的构型重复，独立训练重复数仍为 1。", "",
             "本实验同时改变了模型容量、训练宽度与时间任务分布，属于探索性的 baseline 修复尝试；"
             "没有在本轮实施同协议历史小模型对照，因此不能将变化归因于容量这一单一因素。", "",
             f"**审阅后的结果分类：{classification}。** 该分类和下文解释由审阅者显式提供，报告生成器不自动判定。", "",
             "最终完整性：15,000/15,000 更新；固定目标、32 个 test 条件裁剪及 128 张生成场全部完成。"
             "最终生成以 2,048 个独立 test 来源的 MC 裁剪为参考；‘独立来源’指与训练和验证隔离，"
             "同一 MC 链内部仍有自相关。", "",
             "## 1. 全 MASK 与高 MASK 的方向偏差是否减小并稳定？", "",
             "全 MASK 没有可见自旋，在零场 Ising 模型中正确单点正概率为 1/2。"
             "表中位置绝对偏差先对每个位置取绝对值再平均，不能用平均正概率的偏差替代。"
             "完整 500-update 记录如下，保留中途波动而不只展示有利节点。", ""]
    lines += table(["更新", "平均 p(+) ", "平均绝对偏差", "偏差 P95", "最大偏差", "平均原始 logit 差"], [
        [r["update"], number(r["mean_p_plus"]), number(r["mean_abs_p_minus_half"]),
         number(r["p95_abs_p_minus_half"]), number(r["max_abs_p_minus_half"]),
         number(r["raw_logit_difference_mean"])] for r in allmask])
    lines += ["### 固定目标损失与高遮盖条件诊断", "",
              "固定验证目标使用 52 个 ordinary 任务、13 个 early 任务。混合目标按实际训练任务权重"
              " 0.8 × ordinary + 0.2 × early 汇总，按全部位置归一并作 1/t 加权；"
              "它不是只在隐藏位置平均的 CE。最终此表仍使用冻结 validation 目标，"
              "与下文最终 test 条件诊断的来源不同。", ""]
    lines += table(["更新", "ordinary", "early", "0.8/0.2 混合", "证据"], [
        [u, number(v["ordinary_loss"], 6), number(v["early_loss"], 6),
         number(v["mixture_loss"], 6), link(p, root, "JSON")] for u, p, v in objectives])
    if missing_objectives:
        lines += ["本导出缺少以下预期目标节点，未插值或补造数值：" + ", ".join(map(str, missing_objectives)) + "。", ""]
    high_times = sorted({r["sampled_t"] for _, _, s in conditions for r in s["per_time"] if r["sampled_t"] >= .9})
    high_rows = []
    for label, _, s in conditions:
        by_t = {r["sampled_t"]: r for r in s["per_time"]}
        high_rows.append([label, s["split"], s["n_crops"]] + [number(by_t.get(t, {}).get("flip_abs_mean")) for t in high_times])
    lines += ["各时间的平均绝对翻转偏差分别列出，避免跨时间平均掩盖 t 接近 1 的异常。"
              "令 p 是原始条件的正概率，p′ 是将可见自旋全部翻转后的正概率，"
              "翻转偏差定义为 b=(p+p′−1)/2。每个时间先在裁剪内隐藏位置平均，再对裁剪等权。", ""]
    lines += table(["更新", "来源", "裁剪数"] + [f"t={t:g}" for t in high_times], high_rows)
    lines += ["最终 test 的完整时间诊断如下。CE 对称化与 Jensen gap 属于条件预测诊断，不等同于联合生成分布正确。"
              "P95 是该时间全部隐藏位置的绝对翻转偏差分位数；不是逐裁剪 P95 的均值。", ""]
    lines += table(["t", "CE 原始", "CE 翻转", "CE 成对", "CE 对称化", "Jensen gap", "翻转绝对均值", "翻转绝对 P95"], [
        [number(r["sampled_t"], 3)] + [number(r[k]) for k in (
            "ce_original", "ce_flipped", "ce_pair", "ce_sym", "jensen_gap", "flip_abs_mean", "flip_abs_q95")]
        for r in condition["per_time"]])
    fingerprint = canonical([{"path": p.relative_to(root).as_posix(), "sha256": sha(p)} for _, p, _ in conditions])[:12]
    lines += figure(root, f"figures/conditional_engineering_lines_{fingerprint}.png",
                    "图 1：完整条件诊断轨迹、按时间翻转偏差及最终 Gibbs 和单自旋结果；虚线仅为工程参考")

    lines += ["## 2. 单自旋响应与低 MASK 局部条件能力是否改善？", "",
              "### 单自旋：相同位移、两种 conditioning time", "",
              "固定可见点 (48,48)，分别给定 +1 与 −1，其余位置隐藏。单自旋响应使用两次预测自旋均值差的一半。"
              "MC 参考严格匹配每个目标像素相对可见点的整数位移和权重，并排除可见中心。"
              "主区间 r=2–24，远区间 r=25–48；相对误差为响应曲线与匹配 MC 曲线之差的 L2 范数除以 MC 曲线 L2 范数。", ""]
    single_rows = []
    for label, _, s in conditions:
        for index, row in enumerate(s["probes"]["single_relative_errors"]):
            single_rows.append([label, "自然 t" if index == 0 else "首个非全 MASK 日程 t",
                                number(row["sampled_t"], 12), percent(row["main"]), percent(row["far"])])
    lines += table(["节点", "时间定义", "t", "主区间误差", "远区间误差"], single_rows)
    lines += ["最终两次探针的不确定区间只传播 MC 参考的链内自相关和有限样本不确定性。"
              "模型预测本身固定；这些区间不包含重新训练变异，也不是自由生成误差区间。", ""]
    lines += table(["t", "主区间误差", "参考不确定性 95% 区间", "远区间误差", "参考不确定性 95% 区间"], [
        [number(r["sampled_t"], 12), percent(r["main"]), interval(r["main_reference_uncertainty"], True),
         percent(r["far"]), interval(r["far_reference_uncertainty"], True)]
        for r in condition["probes"]["single_relative_errors"]])
    lines += figure(root, f"figures/single_response_and_allmask_logits_{fingerprint}.png",
                    "图 2：最终单自旋响应与匹配 MC 参考，以及直接保存的全 MASK 原始 logit 差")
    lines += ["### 低 MASK：按邻居和分层的 Gibbs 条件误差", "",
              "只纳入 t≤0.2、四个最近邻均可见的内部隐藏目标；对精确概率 "
              "p(+|h)=1/[1+exp(−2βh)] 计算绝对误差。不同邻居和的出现数量差异很大，必须分别报告。", ""]
    lines += table(["邻居和 h", "初始 validation MAE", "最终 test MAE", "最终有效位置数"], [
        [h, number(conditions[0][2]["gibbs_by_neighbor_sum"][str(h)]["MAE"]),
         number(condition["gibbs_by_neighbor_sum"][str(h)]["MAE"]),
         condition["gibbs_by_neighbor_sum"][str(h)]["n"]] for h in (-4, -2, 0, 2, 4)])
    lines += ["初始与最终来自不同冻结数据 split，此表用于描述同次训练的能力变化，不构成独立模型消融。"
              "局部 Gibbs 准确只检验完整四邻域下的单点条件概率，不能代替稀疏条件响应或联合生成检验。", "",
              "### 双自旋：两种几何与四种符号组合", "",
              "目标位于 (48,48)。MC 参考按同一几何共同重采样三个关联量，"
              "使用零场对称性下的比值 [s₁C(y,x₁)+s₂C(y,x₂)]/[1+s₁s₂C(x₁,x₂)]；"
              "不把三个相关估计量当作相互独立，也不裁剪异常比值。", ""]
    double = condition["probes"]["double"]
    rows = []
    for g, geometry in enumerate(double["geometries"]):
        for j, signs in enumerate(double["sign_order"]):
            denom = double["reference_denominators"][g][j]
            ref = double["matched_MC_reference"][g][j]
            flags = []
            if denom is None or denom <= 0:
                flags.append("分母非正/未定义")
            if ref is None:
                flags.append("参考未定义")
            elif abs(ref) > 1:
                flags.append("参考超出 [-1,1]")
            rows.append([f"{g + 1}: {geometry[0]}, {geometry[1]}", f"{signs[0]:+d}, {signs[1]:+d}",
                         number(double["predicted_spin_mean"][g][j]), number(ref),
                         interval(double["reference_intervals"][g][j]), number(denom), "；".join(flags) or "无"])
    lines += table(["可见点几何", "符号", "预测自旋均值", "匹配 MC 参考", "MC 参考 95% 区间", "参考分母", "异常"], rows)
    lines += [f"原始汇总异常标记：参考越界={double['out_of_range_reference']}；"
              f"非正分母={double['nonpositive_reference_denominator']}。", ""]

    lines += ["## 3. 磁化幅度、涨落、能量和关联能否同时匹配 MC？", "",
              "最终自由生成固定为 64 步、128 张 W96 自旋场，使用冻结的生成 seed 列表；"
              "对照为 2,048 张 test MC 裁剪。图中前八张样本按固定身份展示，没有按外观筛选。", ""]
    for stem, caption in (
        ("fixed_first8_samples", "图 3：最终固定前八个生成构型"),
        ("correlations", "图 4：最终原始与系综连通径向关联；主区间 2–24，远区间 25–48"),
        ("distributions", "图 5：最终有符号磁化、绝对磁化与能量的经验分布"),
        ("generation_trajectories", "图 6：最终全 MASK 到完整构型的生成轨迹"),
        ("engineering_G_lines", "图 7：最终原始关联误差与工程参考线")):
        lines += figure(root, f"evaluation/final/figures/{stem}.png", caption)
    metrics, uncertainty = final["metrics"], final["uncertainty"]
    intervals = uncertainty["scalar_intervals"]
    scalar_keys = [("mean_M", "E[M]"), ("mean_abs_M", "E[|M|]"), ("mean_M2", "E[M²]"),
                   ("variance_M", "Var(M)"), ("energy_mean", "平均能量"), ("Binder", "Binder U₄")]
    lines += ["下表差值统一为模型减 MC；差值的 95% 区间联合传播生成构型波动与 MC 参考不确定性。", ""]
    lines += table(["统计量", "生成 128", "test MC 2048", "模型−MC", "差值 95% 区间"], [
        [label, number(final["generated_ensemble"][key]), number(final["reference_ensemble"][key]),
         number(metrics["delta_" + key]), interval(intervals["delta_" + key])] for key, label in scalar_keys])
    lines += table(["方向占比", "生成 128", "test MC 2048"], [
        [label, percent(final["generated_ensemble"][key]), percent(final["reference_ensemble"][key])]
        for key, label in (("positive_fraction", "M>0"), ("negative_fraction", "M<0"), ("zero_fraction", "M=0"))])
    errors = [("W1_M", "W₁(M)", False), ("W1_abs_M", "W₁(|M|)", False), ("W1_energy", "W₁(能量)", False),
              ("G_raw_main_relative_error", "原始 G 主区间", True), ("G_raw_far_relative_error", "原始 G 远区间", True),
              ("G_connected_main_relative_error", "连通 G 主区间", True), ("G_connected_far_relative_error", "连通 G 远区间", True)]
    lines += table(["分布/曲线误差", "点估计", "95% 区间"], [
        [label, percent(metrics[key]) if is_pct else number(metrics[key]), interval(intervals[key], is_pct)]
        for key, label, is_pct in errors])
    lines += ["物理定义：M 是每张图所有自旋的平均；Var(M)=E[M²]−E[M]²；"
              "Binder U₄=1−E[M⁴]/(3E[M²]²)。能量为水平最近邻键均值与竖直最近邻键均值之和的负值，"
              "全同号为 −2，所有观测均不跨越 W96 裁剪边界。", "",
              "G(r) 沿用上游零填充 FFT、最近整数欧氏径向分箱与有效点对加权；"
              "它不是只沿坐标轴计算的关联。Gc(r)=G(r)−E[M]²，在每次 bootstrap 中重新计算系综均值；"
              "不能对每张图减去自身磁化平方来代替。主/远区间误差分别为对应曲线差的相对 L2 范数。"
              "有限 W96 裁剪的 Binder 不能直接套用周期整格的普适值。", "",
              "### 中期节点与最终节点的区别", "",
              "5k、10k 各使用固定前 32 个生成身份和 validation MC；最终使用全部 128 个身份及 test MC。"
              "下表用于完整呈现训练过程，样本量与参考来源同时变化，不用它选择最优中期模型。", ""]
    generation_rows = []
    for rel in ("evaluation/step_005000/summary.json", "evaluation/step_010000/summary.json", "evaluation/final/summary.json"):
        path = root / rel
        require(path.is_file(), f"Missing scheduled generation evidence: {rel}")
        s = read(path)
        require(s.get("complete") is True, f"Incomplete scheduled generation: {rel}")
        m = s["metrics"]
        generation_rows.append([s["step"], f"{s['generation_count']} / {s['reference_count']}", s["split"],
                                number(m["mean_M"]), number(m["mean_abs_M"]), number(m["energy_mean"]),
                                percent(m["G_raw_main_relative_error"]), percent(m["G_raw_far_relative_error"]), link(path, root, "完整结果")])
    lines += table(["更新", "生成/MC 数量", "参考", "E[M]", "E[|M|]", "能量", "G 主误差", "G 远误差", "证据"], generation_rows)
    for step in (5000, 10000):
        folder = root / f"evaluation/step_{step:06d}/figures"
        links = [link(folder / f"{stem}.png", root, label) for stem, label in
                 (("correlations", "关联曲线"), ("distributions", "分布"),
                  ("fixed_first8_samples", "固定样本"), ("generation_trajectories", "生成轨迹"))
                 if (folder / f"{stem}.png").is_file()]
        lines += [f"{step} 更新图版：" + "；".join(links) + "。", ""]

    lines += ["## 4. 条件能力与完整联合生成是否存在脱节？", "", interpretation.strip(), "",
              "上述解释只适用于本次固定模型及其已保存结果。全 MASK 偏差、稀疏条件响应、低 MASK 局部 Gibbs、"
              "磁化幅度和涨落、能量及原始/连通关联必须联合判断；任何单项改善都不能替代其余项目。"
              "工程线不是自动科学分类规则，均值磁化区间含零也不证明 |E[M]|<0.05。"
              "一次训练不能估计训练 seed 变异；本报告不把生成 seed 重抽样当作重新训练的独立重复。", "",
              "## 附录 A：冻结配置、数据与预算", ""]
    model, training, sampling = cfg["model"], cfg["training"], cfg["sampling"]
    lines += table(["项目", "实际配置/记录"], [
        ["上游基准 commit", f"`{cfg['base_commit']}`"], ["训练 seed / 参数量", f"{cfg['seed']} / {cfg['expected_parameters']:,}"],
        ["模型", f"{model['n_layer']} 层；宽度 {model['n_embd']}；{model['n_head']} heads；MLP 比 {model['mlp_ratio']}；dropout {model['dropout']}"],
        ["RoPE", f"base={model['rope_base']}；坐标倍率 λ={model['rope_coordinate_scale']}"],
        ["输入与更新", f"W={training['width']}；microbatch={training['microbatch_size']}；梯度累积 {training['gradient_accumulation_steps']} 次；每次更新 2 个任务"],
        ["任务时间", "每个打乱的 10-microbatch 块含 8 ordinary、2 early；ordinary t~U[0.2,1)；early 按反复打乱的 13 项循环取 cos(πj/128), j=0,…,12"],
        ["损失与增强", "固定位置数归一的 1/t masked CE；D4 与全局自旋翻转；无 EMA、无额外对称损失、无强制至少一个 MASK"],
        ["AdamW", f"LR {training['learning_rate']} → {training['min_learning_rate']}；warmup {training['warmup_updates']}；β=({training['betas'][0]}, {training['betas'][1]})；ε={training['eps']}；weight decay={training['weight_decay']}"],
        ["精度与裁剪", f"BF16 forward、FP32 参数；梯度范数阈值 {training['gradient_clip_norm']}"],
        ["固定终点", f"{lock['locked_updates']} 更新；cosine endpoint={lock['cosine_endpoint']}；最终评价仅使用 final 权重"],
        ["生成", f"W={sampling['width']}；λ={sampling['rope_scale']}；{sampling['steps']} 步；temperature={sampling['temperature']}；batch={sampling['batch_size']}"],
        ["GPU / 框架", f"{env['gpu']}；torch {env['torch']}；CUDA {env['cuda_version']}"],
        ["预算", f"原服务器墙钟 {number(clock['total_seconds'] / 3600, 2)} 小时；结束状态已耗 {number(run_status['elapsed_seconds'] / 3600, 3)} 小时；预留最终评价 {number(lock['final_evaluation_reserve_seconds'] / 3600, 2)} 小时"],
        ["预检速度", f"{number(lock['measurements']['update_seconds'], 6)} 秒/update；测量 {lock['measurements']['measured_updates']} 次，预检更新不计入正式训练"],
        ["配置证据", link(root / "configs/effective_config.json", root, "完整冻结配置") + "；" + link(root / "configs/budget_lock.json", root, "预算锁定")]])
    lines += ["生成调用保留上游 absorbing sampler 的 reveal 与自旋抽样行为；观测钩子未增加模型前向或随机数抽取。"
              "记录的时间为 cos(πj/128), j=0,…,63；已揭示自旋不再修改。", ""]
    lines += table(["父场来源", "L", "链数", "父场数", "保守慢变量 ESS", "质量检查"], [
        [split, q["summary"]["length"], q["summary"]["n_chains"], q["summary"]["n_samples_total"],
         number(q["conservative_slow_ess"], 2), "通过" if q["validation"]["passed"] else "未通过"]
        for split in ("train", "val", "test") for q in [quality["splits"][split]]])
    lines += ["ESS 是父场慢变量的保守估计，不应把 4,096 个训练父场或 2,048 个参考裁剪视为完全独立。"
              "训练 ESS 门槛固定为 1,000，未降低或自动追加 seed。详见 " + link(root / "manifests/data_quality.json", root, "完整数据质量记录") + "。", "",
              "### GPU 预检失败、修复与正式重启", "",
              "首次 GPU 断点恢复预检发现默认后端下 AdamW 状态不能满足原严格容差；当时正式训练尚未开始。"
              "随后启用确定性算法和 CUBLAS_WORKSPACE_CONFIG=:4096:8，完整重跑 GPU 预检，"
              "模型与优化器状态均逐位一致，最大绝对差均为 0；训练随机状态也完全相同。"
              "正式训练从原冻结初始化重新开始，未沿用预检参数。配置、seed、数据及截止时间保持不变，"
              "原 10 小时墙钟继续计时，并未借重启重置预算。", "",
              "证据：" + "；".join(link(root / rel, root, label) for rel, label in (
                  ("manifests/restart_provenance.json", "重启来源"),
                  ("preflight/attempt_001/gpu_restore.json", "完整 GPU 恢复预检"),
                  ("preflight/attempt_001/gpu_trace_equivalence.json", "采样轨迹等价性"),
                  ("manifests/runtime_budget.json", "原始墙钟"))) + "。", "",
              "## 附录 B：不确定性和 MC–MC 校准的解释范围", ""]
    block = uncertainty["block_rule"]
    lines += [f"最终使用 {uncertainty['repeats']} 次 bootstrap；MC 链内时间块长 {block['block_length']}，"
              f"g_max={number(block['g_max'])}，近似有效块数 {number(block['approximate_effective_blocks'], 2)}。"
              f"区间可靠性标记：{block['interval_reliable']}；警示：{block.get('warning') or '无'}。"
              "每次重抽样保留 MC 链与时间块结构，并重新计算所有系综统计。"
              "中期 bootstrap 为 1,000 次，最终为 2,000 次。", ""]
    mc = uncertainty["MC_MC_nn"]
    groups = " 与 ".join(",".join(map(str, group)) for group in mc["chain_groups"])
    lines += [f"MC–MC({mc['n']},{mc['n']}) 将独立 MC 链组（{groups}）置于两侧，"
              f"每侧抽取 {mc['n']} 个构型，用来展示相同有限样本量下的自然波动。"
              "它不是模型 128 图对全部 2,048 MC 参考的精确零假设分布，既不是严格误差下界，"
              "也不是自动显著性阈值。下表给出校准的 5%、50%、95% 分位数。", ""]
    lines += table(["校准误差", "q05", "中位数", "q95"], [
        [label] + [(percent if is_pct else number)(mc["quantiles"][key][q]) for q in ("q05", "median", "q95")]
        for key, label, is_pct in errors])
    lines += ["区间遇到未定义比值时保留 null，并注明有效 bootstrap 次数；双自旋比值异常不截断。"
              "单自旋中心因排除可见点可为 NaN，这不等同于模型 logits 非有限。"
              "所有完整区间、曲线数组和有限重复数保留于 " + link(root / "evaluation/final/summary.json", root, "最终统计 JSON") + "。", "",
              "## 附录 C：来源与可复查性", "",
              "报告只读取已经保存的实验输出并做格式化；没有重新训练、生成构型、重新选择 checkpoint 或改变数值。"
              "自动生成的原报告逐字节保留为 [REPORT_AUTO_ZH.md](REPORT_AUTO_ZH.md)。"
              "本文件为审阅后的主入口，数字的完整精度与原始来源仍以对应 JSON、CSV、NPZ 为准。", ""]
    lines += table(["来源", "身份"], [
        ["源码清单 aggregate SHA-256", f"`{source['aggregate_sha256']}`"],
        ["最终 checkpoint SHA-256", f"`{checkpoint['sha256']}`"],
        ["冻结配置 canonical SHA-256", f"`{canonical(cfg)}`"],
        ["本报告生成器 SHA-256", f"`{sha(Path(__file__))}`"]])
    evidence = ["evaluation/final_status.json", "checkpoints/final.json", "evaluation/final/objective/summary.json",
                "evaluation/final/conditional_test/summary.json", "evaluation/final/conditional_test/probes/probe_predictions.npz",
                "evaluation/final/summary.json", "evaluation/final/per_configuration_statistics.npz",
                "evaluation/final/reference_statistics.npz", "logs/allmask.csv", "logs/training_summary.jsonl",
                "manifests/data_manifest.json", "manifests/seed_manifest.json", "EXPORT_MANIFEST.json"]
    lines += ["主要证据：", ""] + ["- " + link(root / rel, root) for rel in evidence if (root / rel).is_file()] + [""]
    lines += ["逐节点条件诊断：", ""] + ["- " + link(p, root, label) for label, p, _ in conditions] + [""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("--classification", required=True, help="Explicit scientific category from final review")
    parser.add_argument("--interpretation", required=True, help="Explicit reviewed Chinese interpretation; may contain paragraphs")
    args = parser.parse_args()
    try:
        require(args.classification.strip() and args.interpretation.strip(), "Review conclusions cannot be empty")
        root = args.review_dir.resolve()
        content = build(root, args.classification.strip(), args.interpretation)
        report, auto = root / "REPORT_ZH.md", root / "REPORT_AUTO_ZH.md"
        require(report.is_file() or auto.is_file(), "Original automatic report must be present before finalization")
        if not auto.exists():
            require(MARKER not in report.read_text(encoding="utf-8-sig"),
                    "Reviewed report exists but original automatic backup is missing")
            with auto.open("xb") as destination, report.open("rb") as original:
                shutil.copyfileobj(original, destination)
        temp = report.with_name(f".REPORT_ZH.{os.getpid()}.tmp")
        try:
            with temp.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, report)
        finally:
            temp.unlink(missing_ok=True)
        print(json.dumps({"report": str(report), "sha256": sha(report), "auto_preserved": str(auto),
                          "auto_sha256": sha(auto), "classification": args.classification}, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Report not written: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
