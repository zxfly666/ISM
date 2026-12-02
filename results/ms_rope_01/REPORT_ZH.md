# MS-RoPE-01 · 临界 Ising 尺寸外推

**结论符合路线 B。** W96 远区间关联误差有配对改善，完整的收益或训练内门槛未同时满足。F 的验证 Best 为 46,500 步，M 为 49,500 步。主要终点是 W96 上 r=25–48 的原始关联误差。

W96 远区间原始 G 误差在 F 为 **48.78%**，M 为 **2.68%**。M−F 为 **-46.10 个百分点**，95% 配对区间为 **[-52.77, -34.60] 个百分点**。相对改善率为 **+94.51%**。

F 复用已核验的 S1-R 权重。M 从零初始化，继承 W32/48/64、204,672 参数、base 10000、100,000 个 microbatch、sampled-t NELBO 和 50,000 次更新。M 的唯一区别是训练时按独立 seed 调度 0.3–3.0 的 28 档 RoPE 坐标乘数。两组验证和推断使用 λ=1。

两组在独立测试父场上共享裁剪、采样种子、原生 batch 划分和 64 步 cosine sampler。W32/48/64 每组各 1,024 张，W96/128 每组各 512 张。配对 bootstrap 在各采样种子内重抽整批，对共享 MC 按固定链分组、在链内重抽连续块，每次重算关联曲线和误差。区间使用 2,000 次配对重抽样，描述固定权重与现有测试链的抽样波动。

## 训练内与外推结果

| 尺寸 | 模型 | 原始 G 主误差 | 原始 G 远误差 | 连通 Gc 主误差 | 磁化 W₁ | 原版门槛 |
| --- | --- | --- | --- | --- | --- | --- |
| W32 | 固定 | 4.63% | 11.76% | 4.68% | 0.05541 | 通过 |
| W32 | 多尺度 | 1.38% | 0.91% | 1.49% | 0.08210 | 通过 |
| W48 | 固定 | 6.35% | 12.68% | 6.50% | 0.04876 | 通过 |
| W48 | 多尺度 | 0.74% | 2.91% | 2.17% | 0.07022 | 通过 |
| W64 | 固定 | 6.50% | 5.49% | 7.07% | 0.03042 | 通过 |
| W64 | 多尺度 | 2.91% | 2.01% | 6.31% | 0.09807 | 通过 |
| W96 | 固定 | 23.83% | 48.78% | 22.36% | 0.16709 | 未通过 |
| W96 | 多尺度 | 5.63% | 2.68% | 13.03% | 0.16053 | 未通过 |
| W128 | 固定 | 50.40% | 97.34% | 50.46% | 0.23457 | 未通过 |
| W128 | 多尺度 | 7.09% | 2.70% | 20.40% | 0.21372 | 未通过 |

M 的三个训练内尺寸均通过原阈值和 patch-shuffle 条件。W96 的完整准确外推筛查未通过。完整门槛记录、方向关联、固定 r=2–16 区间和偶对称诊断见数值表。 [完整数值](evaluation/statistics_summary.json)

| W96 预定收益条件 | 结果 |
| --- | --- |
| 原始 G 远区间误差相对下降至少 20% | 通过 |
| 原始 G 远区间误差绝对下降至少 2 个百分点 | 通过 |
| 95% 配对区间上界小于零 | 通过 |
| 原始 G 主区间误差增加至多 2 个百分点 | 通过 |
| M 组有符号磁化 W₁ 至多 0.10 | 未通过 |
| 主要 MC 的有效块数达到预定下限 | 通过 |
| M 组通过三个训练内尺寸的物理门槛 | 通过 |

独立 MC 对主参考 MC 的 W96 远区间误差为 4.75%，反映现有参考链之间的差异。W128 的原始 G 远区间误差变化为 -94.64 个百分点，95% 配对区间为 [-101.84, -83.13] 个百分点。

## 关联函数与尺寸趋势

![图 1 展示两组原始与连通径向关联。色带为逐点 95% 区间，竖线位于 W/4。灰线是按主要 MC 定标的四分之一幂参考。](figures/01_correlations_loglog.png)

图 1 展示两组原始与连通径向关联。色带为逐点 95% 区间，竖线位于 W/4。灰线是按主要 MC 定标的四分之一幂参考。 [PDF](figures/01_correlations_loglog.pdf)

![图 2 展示误差随窗口宽度的变化，竖线标记最大训练宽度 W64。](figures/02_errors_by_width.png)

图 2 展示误差随窗口宽度的变化，竖线标记最大训练宽度 W64。 [PDF](figures/02_errors_by_width.pdf)

## 磁化、能量与固定构型

![图 3 比较有符号磁化、绝对磁化和每格点能量的经验分布。](figures/03_distributions.png)

图 3 比较有符号磁化、绝对磁化和每格点能量的经验分布。 [PDF](figures/03_distributions.pdf)

| W96 样本 | 平均磁化 | 正磁化比例 | 磁化二阶矩 | Binder | 绝对磁化 W₁ | 能量 W₁ |
| --- | --- | --- | --- | --- | --- | --- |
| Wolff MC | -0.01276 | 48.05% | 0.28426 | 0.56409 | — | — |
| 固定 | -0.07964 | 43.75% | 0.45743 | 0.61264 | 0.15031 | 0.03808 |
| 多尺度 | -0.17328 | 36.52% | 0.28658 | 0.54492 | 0.01710 | 0.04992 |

在 W96，原始磁化分布距离在 F 与 M 分别为 0.16709 和 0.16053。事后用原样本与全局反号配对后，磁化距离变为 0.15208 和 0.02125。该诊断保留原始 G、能量和磁化二阶矩。

![图 4 · W32 的零基索引 0、1、2、3，按 MC、F、M 排列。](figures/04_configurations_W32.png)

图 4 · W32 的零基索引 0、1、2、3，按 MC、F、M 排列。 [PDF](figures/04_configurations_W32.pdf)

![图 4 · W48 的零基索引 0、1、2、3，按 MC、F、M 排列。](figures/04_configurations_W48.png)

图 4 · W48 的零基索引 0、1、2、3，按 MC、F、M 排列。 [PDF](figures/04_configurations_W48.pdf)

![图 4 · W64 的零基索引 0、1、2、3，按 MC、F、M 排列。](figures/04_configurations_W64.png)

图 4 · W64 的零基索引 0、1、2、3，按 MC、F、M 排列。 [PDF](figures/04_configurations_W64.pdf)

![图 4 · W96 的零基索引 0、1、2、3，按 MC、F、M 排列。](figures/04_configurations_W96.png)

图 4 · W96 的零基索引 0、1、2、3，按 MC、F、M 排列。 [PDF](figures/04_configurations_W96.pdf)

![图 4 · W128 的零基索引 0、1、2、3，按 MC、F、M 排列。](figures/04_configurations_W128.png)

图 4 · W128 的零基索引 0、1、2、3，按 MC、F、M 排列。 [PDF](figures/04_configurations_W128.pdf)

## 条件响应与 Attention

单自旋诊断比较两种中心自旋符号下的目标概率差，以及概率和偏离 1 的程度。MC 用对应中心和相同位移几何计算响应。普通 MASK 诊断在固定验证与测试裁剪上逐时间报告 NELBO、masked CE 和准确率。 [机制数据](diagnostics/mechanisms.json)

| 尺寸 | 模型 | 条件时间 | 响应主误差 | 响应远误差 | 方向偏差绝对均值 |
| --- | --- | --- | --- | --- | --- |
| W64 | 固定 | 0.99975586 | 35.33% | 61.50% | 0.02603 |
| W64 | 固定 | 0.99969882 | 35.33% | 61.50% | 0.02603 |
| W64 | 多尺度 | 0.99975586 | 33.26% | 55.11% | 0.03851 |
| W64 | 多尺度 | 0.99969882 | 33.26% | 55.11% | 0.03851 |
| W96 | 固定 | 0.99989149 | 31.89% | 64.10% | 0.03116 |
| W96 | 固定 | 0.99969882 | 31.89% | 64.10% | 0.03116 |
| W96 | 多尺度 | 0.99989149 | 27.73% | 59.14% | 0.04012 |
| W96 | 多尺度 | 0.99969882 | 27.73% | 59.14% | 0.04012 |
| W128 | 固定 | 0.99993896 | 29.57% | 68.56% | 0.00491 |
| W128 | 固定 | 0.99969882 | 29.57% | 68.56% | 0.00491 |
| W128 | 多尺度 | 0.99993896 | 36.69% | 78.34% | 0.03963 |
| W128 | 多尺度 | 0.99969882 | 36.69% | 78.34% | 0.03963 |

W96 两档条件时间的远程响应误差变化依次为 -4.96、-4.96 个百分点。对应的方向偏差绝对均值变化依次为 +0.00896、+0.00896。

| W96 测试 MASK 时间 | F NELBO | M NELBO | M−F | F masked CE | M masked CE | F 准确率 | M 准确率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.3 | 0.28921 | 0.28429 | -0.00491 | 0.28907 | 0.28415 | 89.09% | 89.33% |
| 0.5 | 0.30479 | 0.30062 | -0.00417 | 0.30502 | 0.30085 | 88.48% | 88.64% |
| 0.7 | 0.33291 | 0.32661 | -0.00630 | 0.33292 | 0.32662 | 87.28% | 87.53% |
| 0.9 | 0.39189 | 0.38014 | -0.01175 | 0.39187 | 0.38013 | 84.43% | 85.14% |
| 0.99 | 0.49717 | 0.47806 | -0.01911 | 0.49717 | 0.47806 | 78.37% | 79.84% |

在 t=0.7、共同物理区间 r=2–16，以下记录各层各头归一化曲线 Na(r) 相对 W64 的相对 L₂ 漂移中位数。幂律指数来自 W96 同一区间的描述性拟合。可见与 MASK 分量及指数、常数模型的拟合记录随数据提供。这些概要用于描述模型内部权重。 [分层拟合表](diagnostics/attention/fits.csv)

| 模型 | W96 相对 W64 漂移 | W128 相对 W64 漂移 | W96 幂律指数中位数 |
| --- | --- | --- | --- |
| 固定 | 11.63% | 11.88% | 2.42641 |
| 多尺度 | 19.56% | 20.15% | 1.37315 |

![图 5 展示单自旋响应与方向偏置。](figures/05_single_spin_response.png)

图 5 展示单自旋响应与方向偏置。 [PDF](figures/05_single_spin_response.pdf)

![图 6 示范按层和头重建 Attention 的距离统计。完整分层结果随数据提供。](figures/06_attention_W64_t070.png)

图 6 示范按层和头重建 Attention 的距离统计。完整分层结果随数据提供。 [PDF](figures/06_attention_W64_t070.pdf)

[05_single_spin_response](figures/05_single_spin_response.png) [06_attention_W128_single_visible](figures/06_attention_W128_single_visible.png) [06_attention_W128_single_visible_mass](figures/06_attention_W128_single_visible_mass.png) [06_attention_W128_t030](figures/06_attention_W128_t030.png) [06_attention_W128_t030_mass](figures/06_attention_W128_t030_mass.png) [06_attention_W128_t070](figures/06_attention_W128_t070.png) [06_attention_W128_t070_mass](figures/06_attention_W128_t070_mass.png) [06_attention_W128_t090](figures/06_attention_W128_t090.png) [06_attention_W128_t090_mass](figures/06_attention_W128_t090_mass.png) [06_attention_W64_single_visible](figures/06_attention_W64_single_visible.png) [06_attention_W64_single_visible_mass](figures/06_attention_W64_single_visible_mass.png) [06_attention_W64_t030](figures/06_attention_W64_t030.png) [06_attention_W64_t030_mass](figures/06_attention_W64_t030_mass.png) [06_attention_W64_t070](figures/06_attention_W64_t070.png) [06_attention_W64_t070_mass](figures/06_attention_W64_t070_mass.png) [06_attention_W64_t090](figures/06_attention_W64_t090.png) [06_attention_W64_t090_mass](figures/06_attention_W64_t090_mass.png) [06_attention_W96_single_visible](figures/06_attention_W96_single_visible.png) [06_attention_W96_single_visible_mass](figures/06_attention_W96_single_visible_mass.png) [06_attention_W96_t030](figures/06_attention_W96_t030.png) [06_attention_W96_t030_mass](figures/06_attention_W96_t030_mass.png) [06_attention_W96_t070](figures/06_attention_W96_t070.png) [06_attention_W96_t070_mass](figures/06_attention_W96_t070_mass.png) [06_attention_W96_t090](figures/06_attention_W96_t090.png) [06_attention_W96_t090_mass](figures/06_attention_W96_t090_mass.png)

## 训练与固定终点

![图 7 汇总 λ=1 验证损失、全 MASK 概率和 Best 前缀与 50k 的匹配比较。](figures/07_training_and_checkpoint_sensitivity.png)

图 7 汇总 λ=1 验证损失、全 MASK 概率和 Best 前缀与 50k 的匹配比较。 [PDF](figures/07_training_and_checkpoint_sensitivity.pdf)

| 尺寸 | 权重 | F 远区间 G 误差 | M 远区间 G 误差 | M−F（百分点） | 95% 配对区间 |
| --- | --- | --- | --- | --- | --- |
| W64 | Best 前缀 | 10.10% | 2.77% | -7.34 | [-11.07, +2.75] |
| W64 | Final 50k | 5.17% | 7.59% | +2.43 | [-10.62, +11.48] |
| W96 | Best 前缀 | 47.33% | 2.68% | -44.65 | [-51.63, -31.70] |
| W96 | Final 50k | 68.22% | 3.16% | -65.06 | [-73.70, -49.66] |
| W128 | Best 前缀 | 99.00% | 4.73% | -94.28 | [-105.38, -80.19] |
| W128 | Final 50k | 112.15% | 2.78% | -109.37 | [-117.47, -94.24] |

固定终点使用预定的 256 张匹配样本和完整 MC 参考。W64 使用首个重复，W96/128 使用四个重复各自的前 64 张。

本轮使用单个训练 seed，测试父场此前已用于项目研究。配对数据与随机流程可核对，结论仍限定于这一个训练实例。W96 和 W128 的证据针对未见窗口尺寸。窗口内的部分点对距离也出现在 W64。

## 下一步

优先复核本轮有改善的指标，并针对对应机制设计消融。

## 复核文件

- [冻结方案](SPEC_ZH.md) · [判定标准](configs/analysis_protocol.json) · [预算锁](configs/budget_lock.json)
- [配对数值表](evaluation/paired_comparison.csv) · [效果量和区间](evaluation/statistics_summary.json)
- [F 权重与来源](manifests/fixed_arm.json) · [M 权重](training/checkpoint_identities.json) · [乘数覆盖](training/rope_scale_group_counts.csv)
- [共享父场](manifests/parents.json) · [测试裁剪](manifests/mc.json)
- [独立复核记录](audit/mechanism_audit.json)
- [独立复核记录](audit/numerical_audit.json)
