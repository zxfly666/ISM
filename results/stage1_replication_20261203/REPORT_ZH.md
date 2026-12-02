# S1-R · Stage 1 原协议复现研究报告

**本轮各训练尺寸均通过原版工程门槛。** 训练从零完成 50,000 次更新，正式主评价使用原生验证 NELBO 选出的 **Best checkpoint（update 46,500）**。W32、W48、W64 各生成 1,024 张，每个尺寸对照完整的 1,024 张 MC 参考。W64 的 46.5k 和 50k 属于预定的权重敏感性诊断。

W64 未通过本轮补充预设的强复现筛查。

本轮复用已通过质量检查的 Q0-A Wolff 父场。合作者历史父场哈希和原始权重仍待核对。本次复现使用一个训练 seed。四个采样 seed 描述固定权重的生成波动，跨初始化稳定性仍待独立训练验证。

W64 原始 G 主区间误差为 6.50151%，连通 Gc 主区间误差为 7.07328%。补充筛查按未四舍五入的数值与 6.5% 上限比较。

权重敏感性符合方案 B。Best 通过三尺寸原版门槛，而 W64 同种子对照的磁化 W₁ 从 0.02461 升至 50k 的 0.25463。

## 1. 协议、数据与权重选择

模型为原版 204,672 参数的 4-layer、4-head、64-dimensional MaskedSpinTransformer，RoPE base=10000，训练、验证与生成 λ=1。临界二维 Ising 的 L512 Wolff 父场分为训练 8 条链、验证和测试各 4 条链。每条链含 512 张构型。训练保留 D4 与随机全局翻转增强。

训练直接调用原始 `_train()` 与 `_masked_validation()`。每次更新累积两个 microbatch，按 W32→W48→W64 循环。100,000 个 microbatch 共从父场抽取 233,335 个窗口。优化使用 sampled-t NELBO、AdamW、1,000 步 warmup 与完整 50k cosine 学习率日程。

| 尺寸 | microbatch 数 | batch size | 累计抽取窗口 |
| --- | --- | --- | --- |
| W32 | 33,334 | 4 | 133,336 |
| W48 | 33,333 | 2 | 66,666 |
| W64 | 33,333 | 1 | 33,333 |

| 固定配置 | 取值 |
| --- | --- |
| 训练 seed | 271829 |
| 模型 MLP 隐层 / Dropout / bias | 256 / 0.05 / True |
| AdamW peak → final learning rate | 10⁻⁴ → 10⁻⁵ |
| AdamW betas / weight decay | (0.9, 0.95) / 0.01 |
| warmup / 总更新 | 1,000 / 50,000 |
| 梯度裁剪 / 累积 | 范数上限 1.0 / 两个 microbatch |
| 训练精度 | BF16 autocast |
| EMA / early stopping | 均不使用 |

每个构型独立抽取 t∼U(0.2,1)，再对各位置独立使用 Bernoulli(t) 遮盖。原生 sampled-t NELBO 目标为

$$\mathcal L=-\frac{1}{BN}\sum_{b=1}^{B}\frac{1}{t_b}\sum_{i=1}^{N}m_{bi}\log p_\theta(s_{bi}\mid X_{t_b},t_b),\qquad N=W^2.$$

式中 m=1 表示被遮盖的位置，归一化分母为全部 batch token 数。

按原方案每 500 步验证。每宽固定 128 张验证裁剪，使用 t∈{0.3,0.5,0.7,0.9}。按原始聚合规则，本轮最低验证 NELBO 为 0.31793，出现在 46,500 步。历史正式结果的最低点在 46,500 步。

原版采样日程为 tⱼ=cos(πj/(2S))，S=64，温度为 1。评价直接统计原始 absorbing sampler 的输出构型。W32/48/64 生成 batch size 分别为 8/4/2，每宽 4 个重复、每重复 256 张。

| 尺寸 | 四个 sampling seeds |
| --- | --- |
| W32 | 281861, 1281864, 2281867, 3281870 |
| W48 | 281877, 1281880, 2281883, 3281886 |
| W64 | 281893, 1281896, 2281899, 3281902 |

测试链 0/1 提供 1,024 张主要 MC 参考，链 2/3 提供 1,024 张独立 MC 对照。两组链相互独立，链内保存构型仍可能自相关。patch-shuffle 负控制每宽 8 次，tile size 依次为 8/12/16。

## 2. 原版门槛与历史结果

以下使用每个尺寸全部 1,024 张 Best 样本计算指标。关联误差以百分数显示。历史值来自上游锁定版本的公开汇总。

| 指标 | 原版上限 | 历史 W32 | S1-R W32 | 历史 W48 | S1-R W48 | 历史 W64 | S1-R W64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 G 主区间相对误差 | 10.00% | 1.94% | 4.63% ✓ | 3.80% | 6.35% ✓ | 4.04% | 6.50% ✓ |
| 连通 Gc 主区间相对误差 | 12.00% | 1.98% | 4.68% ✓ | 3.85% | 6.50% ✓ | 3.93% | 7.07% ✓ |
| 有符号磁化 W₁ | 0.10000 | 0.04552 | 0.05541 ✓ | 0.03842 | 0.04876 ✓ | 0.02016 | 0.03042 ✓ |
| 绝对磁化 W₁ | 0.10000 | 0.04386 | 0.05405 ✓ | 0.03821 | 0.04313 ✓ | 0.00807 | 0.00919 ✓ |
| 能量 W₁ | 0.10000 | 0.01205 | 0.01882 ✓ | 0.01573 | 0.02430 ✓ | 0.02273 | 0.03115 ✓ |
| Binder 绝对误差 | 0.08000 | 0.04402 | 0.04778 ✓ | 0.03883 | 0.03641 ✓ | 0.00616 | 0.00496 ✓ |
| 轴向关联相对误差 | 15.00% | 1.83% | 4.34% ✓ | 3.99% | 6.42% ✓ | 3.90% | 6.26% ✓ |
| 对角关联相对误差 | 15.00% | 3.80% | 7.20% ✓ | 5.35% | 8.20% ✓ | 4.34% | 7.04% ✓ |

| 尺寸 | shuffle 原始 G 中位误差 | shuffle Gc 中位误差 | 模型 G 严格优于 shuffle | 模型 Gc 严格优于 shuffle | 完整原版门槛 |
| --- | --- | --- | --- | --- | --- |
| W32 | 12.51% | 12.56% | 通过 | 通过 | PASS |
| W48 | 9.80% | 9.73% | 通过 | 通过 | PASS |
| W64 | 9.63% | 9.56% | 通过 | 通过 | PASS |

原版判定同时要求达到八项阈值，且原始 G 与 Gc 误差都严格低于 patch-shuffle 中位误差。

| 补充筛查项 | 上限 | 本轮 pooled W64 | 点估计结果 |
| --- | --- | --- | --- |
| 原始 G 主区间相对误差 | 6.50% | 6.50% | 未通过 |
| 连通 Gc 主区间相对误差 | 6.50% | 7.07% | 未通过 |
| 有符号磁化 W₁ | 0.05000 | 0.03042 | 通过 |

## 3. 真实空间关联与分布

![图 1 展示 Best 的原始与连通径向关联。黑线为主要 MC，灰线为独立 MC，蓝线为本轮生成。曲线画至 W/2，竖线位于 W/4。参考线 Ar⁻¹ᐟ⁴ 的幅度按主区间原始 MC 定标。](figures/01_correlations_loglog.png)

图 1 展示 Best 的原始与连通径向关联。黑线为主要 MC，灰线为独立 MC，蓝线为本轮生成。曲线画至 W/2，竖线位于 W/4。参考线 Ar⁻¹ᐟ⁴ 的幅度按主区间原始 MC 定标。 [PDF](figures/01_correlations_loglog.pdf)

主区间依次为 2–8、2–12、2–16。补充远区间依次为 9–16、13–24、17–32。Gc 从原始关联中扣除整个样本集合的平均磁化平方。

| 尺寸 | 远区间 G 误差 | 远区间 Gc 误差 | 主区间 MC–MC G | 主区间 MC–MC Gc |
| --- | --- | --- | --- | --- |
| W32 | 11.76% | 11.83% | 0.16% | 0.12% |
| W48 | 12.68% | 12.90% | 1.70% | 1.77% |
| W64 | 5.49% | 6.22% | 1.64% | 1.73% |

![图 2 展示有符号磁化、绝对磁化、能量的经验密度，以及磁化 ECDF。同一尺寸的三组密度使用相同分箱。](figures/02_distributions.png)

图 2 展示有符号磁化、绝对磁化、能量的经验密度，以及磁化 ECDF。同一尺寸的三组密度使用相同分箱。 [PDF](figures/02_distributions.pdf)

| 尺寸 | 样本 | E[M] | E[M²] | M>0 | M<0 | M=0 |
| --- | --- | --- | --- | --- | --- | --- |
| W32 | MC | -0.01825 | 0.37518 | 49.12% | 50.78% | 0.10% |
| W32 | 独立 MC | -0.02312 | 0.37221 | 48.73% | 51.27% | 0.00% |
| W32 | Best | -0.02370 | 0.32747 | 47.46% | 52.44% | 0.10% |
| W48 | MC | -0.02291 | 0.33475 | 48.24% | 51.76% | 0.00% |
| W48 | 独立 MC | -0.01294 | 0.34710 | 49.41% | 50.59% | 0.00% |
| W48 | Best | -0.03481 | 0.29416 | 46.78% | 53.22% | 0.00% |
| W64 | MC | -0.02818 | 0.31111 | 46.68% | 53.32% | 0.00% |
| W64 | 独立 MC | -0.01975 | 0.32225 | 49.02% | 50.98% | 0.00% |
| W64 | Best | -0.05708 | 0.30832 | 46.19% | 53.81% | 0.00% |

## 4. W64 权重选择敏感性

这里只比较相同首个 sampling repeat 的 256 张生成构型，seed=281893、batch size=2，且三组共享完整 1,024 张 MC 参考。Best 的正式 1,024 张指标见第 2 节。

![图 3 展示三个预定权重的 W64 原始 G、Gc、磁化 ECDF 和全 MASK 正自旋概率。前两栏使用线性纵轴显示关联的符号。](figures/03_checkpoint_sensitivity_W64.png)

图 3 展示三个预定权重的 W64 原始 G、Gc、磁化 ECDF 和全 MASK 正自旋概率。前两栏使用线性纵轴显示关联的符号。 [PDF](figures/03_checkpoint_sensitivity_W64.pdf)

| 权重 | 实际 update | G 主误差 | Gc 主误差 | W₁(M) | 全 MASK p(+1) | 样本复用 |
| --- | --- | --- | --- | --- | --- | --- |
| Best first256 | 46500 | 8.85% | 9.04% | 0.02461 | 0.50976 | Best full1024 first replicate |
| 46.5k | 46500 | 8.85% | 9.04% | 0.02461 | 0.50976 | Best first256 |
| Final 50k | 50000 | 0.47% | 12.07% | 0.25463 | 0.52269 | 独立执行预定采样 |

这是对三个预定权重的描述性比较。主评价权重由验证 NELBO 决定。表中记录相同权重的样本复用情况。

## 5. 固定索引的真实构型

所有尺寸统一展示预定的零基索引 0、1、2、3，顺序来自原数组。

![图 4 · W32。上排为主要 MC，下排为 Best 生成。黑白分别为 −1/+1，M 为所展示构型的磁化。](figures/04_configurations_W32.png)

图 4 · W32。上排为主要 MC，下排为 Best 生成。黑白分别为 −1/+1，M 为所展示构型的磁化。 [PDF](figures/04_configurations_W32.pdf)

![图 4 · W48。上排为主要 MC，下排为 Best 生成。黑白分别为 −1/+1，M 为所展示构型的磁化。](figures/04_configurations_W48.png)

图 4 · W48。上排为主要 MC，下排为 Best 生成。黑白分别为 −1/+1，M 为所展示构型的磁化。 [PDF](figures/04_configurations_W48.pdf)

![图 4 · W64。上排为主要 MC，下排为 Best 生成。黑白分别为 −1/+1，M 为所展示构型的磁化。](figures/04_configurations_W64.png)

图 4 · W64。上排为主要 MC，下排为 Best 生成。黑白分别为 −1/+1，M 为所展示构型的磁化。 [PDF](figures/04_configurations_W64.pdf)

## 6. 条件响应与方向偏置

Dθ(i,j)=q₊(i)−q₋(i)，其中 q₊/q₋ 分别是在中心可见自旋为 +1/−1 时预测目标 +1 的概率。零场真实条件分布满足 D*=G(i,j)。这里 MC 对照采用相同中心位置、位移与径向权重。报告自然单可见时间 t=1−1/W²，以及第一次反向揭示后的 t=cos(π/128)。

![图 5 左列比较 Dθ 与真实 MC 的中心响应，右列为 q₊+q₋−1 的有符号径向均值。表中同时给出方向偏置的绝对均值和最大绝对值。](figures/05_single_spin_response.png)

图 5 左列比较 Dθ 与真实 MC 的中心响应，右列为 q₊+q₋−1 的有符号径向均值。表中同时给出方向偏置的绝对均值和最大绝对值。 [PDF](figures/05_single_spin_response.pdf)

| 尺寸 | t | D 主误差 | D 远误差 | q 和−1均值 | 绝对均值 | 最大绝对值 |
| --- | --- | --- | --- | --- | --- | --- |
| W32 | 0.99902344 | 39.37% | 51.05% | -0.01725 | 0.01728 | 0.03054 |
| W32 | 0.99969882 | 39.37% | 51.05% | -0.01725 | 0.01728 | 0.03054 |
| W48 | 0.99956597 | 36.76% | 56.40% | -0.02309 | 0.02311 | 0.03642 |
| W48 | 0.99969882 | 36.76% | 56.40% | -0.02309 | 0.02311 | 0.03642 |
| W64 | 0.99975586 | 35.33% | 61.50% | -0.02601 | 0.02603 | 0.03759 |
| W64 | 0.99969882 | 35.33% | 61.50% | -0.02601 | 0.02603 | 0.03759 |

## 7. 训练与偏置形成过程

![图 6 展示训练和验证 NELBO、全 MASK 概率、单自旋主区间和远区间误差、梯度范数与学习率。训练损失显示连续 100 次更新的均值。验证损失使用原生值，竖线为本轮 Best。响应曲线颜色对应尺寸，实线为自然单可见时间，虚线为第一次反向揭示后的时间。](figures/06_training_monitoring.png)

图 6 展示训练和验证 NELBO、全 MASK 概率、单自旋主区间和远区间误差、梯度范数与学习率。训练损失显示连续 100 次更新的均值。验证损失使用原生值，竖线为本轮 Best。响应曲线颜色对应尺寸，实线为自然单可见时间，虚线为第一次反向揭示后的时间。 [PDF](figures/06_training_monitoring.pdf)

单自旋时序误差用每 10k 步保存的预测与固定测试 MC 中心响应计算。全 MASK 概率按每 500 步的模型输出记录。图 6 用于描述训练中的变化。

## 8. 结论边界与下一步

原版训练配方在本次初始化上恢复了三个训练尺寸的工程通过结论。验证选出的 Best 可作为后续多 λ 训练的固定 λ=1 对照。图 3 给出固定终点权重的敏感性结果。

原版工程门槛和补充 W64 强筛查均基于点估计。链内相关性、单个训练 seed 和缺失的历史数据身份限制了可比性。

## 9. 可复核产物

- [evaluation/report_data.json](evaluation/report_data.json)
- [evaluation/native_evaluation.json](evaluation/native_evaluation.json)
- [evaluation/baseline_summary.csv](evaluation/baseline_summary.csv)
- [evaluation/sampling_seed_metrics.csv](evaluation/sampling_seed_metrics.csv)
- [evaluation/checkpoint_comparison.csv](evaluation/checkpoint_comparison.csv)
- [training/training_history.csv](training/training_history.csv)
- [training/checkpoint_best.pt](training/checkpoint_best.pt)
- [training/checkpoint_46500.pt](training/checkpoint_46500.pt)
- [training/checkpoint_final.pt](training/checkpoint_final.pt)
- [manifests/source.json](manifests/source.json)
- [manifests/training_code.json](manifests/training_code.json)
- [manifests/evaluation_code.json](manifests/evaluation_code.json)
- [manifests/upstream.json](manifests/upstream.json)
- [configs/effective_config.json](configs/effective_config.json)
- [configs/budget_lock.json](configs/budget_lock.json)
- [独立复核记录](audit/numerical_audit.json)

独立复核记录 `audit/numerical_audit.json` 的 passed 标记为 `True`。该文件逐项列出已复核的样本、指标、权重身份和范围。

正式 Best 权重 SHA256 为 `6a5aca69c9fb7d949949edc474b376db8ddf7481e31a852f86bc6a495fa6c4e3`。

历史上游汇总文件的 SHA256 为 `9c7430fcf3867ccc5f0fa35c41d31d527f852aaed8eb970fa59cc135f0c1fe06`。 [历史汇总 CSV](https://github.com/zdacongming-glitch/Hackathon-3/blob/75294f8e5c29f882c718e4f6d2bb69db34c305cf/results/stage1_baseline_64step/baseline_summary.csv)
