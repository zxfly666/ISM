明白，你要的是**交给另一个 agent 实现的“新代码方案”**。下面给出 Q0-B 的实施规格；本次没有修改代码，也没有启动实验。

我核对了已公开的 Q0-A 报告和实现：最终全 MASK 正概率约为 **0.65445**，生成平均磁化约为 **+0.2131**。因此，成对翻转续训值得做，但它首先检验的是方向偏差能否稳定下来，不能预先认为空间条件响应和完整生成也会随之修复。[Q0-A 实验报告](https://github.com/zxfly666/ISM/blob/codex/q0-medium-early20-20261202/results/q0_w96_l1_medium_early20_20261202/REPORT_ZH.md)

**建议保留附件中的两臂设计，重点补齐恢复、随机数配对、评价参考和统计比较四部分。**

---

**1．直接以已经运行成功的 Q0-A 实现为代码基线。**

锁定公开归档版本：

```text
Repository: zxfly666/ISM
Commit: c0693904a9859b072c4c4c7fdb07793abc0867bf
Directory: results/q0_w96_l1_medium_early20_20261202/implementation
```

模型、NELBO、父场裁剪、原始 sampler 和物理统计定义继续复用。新增独立的 `q0b` 模块，不覆盖 Q0-A 的配置、日志和实验目录。

建议文件职责如下：

| 新增模块 | 职责 |
|---|---|
| `q0b/config.py` | 固定配置、字段校验、配置哈希 |
| `q0b/source.py` | 核验 Q0-A 来源、checkpoint、数据及冻结参考 |
| `q0b/plan.py` | 生成并重放共享更新计划 |
| `q0b/training.py` | C/P 两臂的配对梯度更新 |
| `q0b/checkpoint.py` | 从 Q0-A 派生、Q0-B 完整恢复、成对提交 |
| `q0b/evaluation.py` | validation 条件诊断及原始 sampler 包装 |
| `q0b/statistics.py` | 配对 bootstrap、统一参考比较 |
| `q0b/runner.py` | 预检、预算、训练及评价调度 |
| `q0b/report.py` | 从持久化结果生成图表和报告 |

对已有函数，优先复用计算部分；原来与 Q0-A 目录、配置身份和训练终点绑定的调度代码，需要新的入口包装。

---

**2．将科学配置固定下来，减少执行 agent 的自由解释空间。**

| 项目 | 固定设置 |
|---|---|
| 初始化 | 同一个 Q0-A 15k 最终模型及 AdamW 状态 |
| 实验臂 | C：`(A,B)`；P：`(A,−A)` |
| 新增更新 | 每臂 5,000 次 |
| 模型 | 8 层、128 维、8 头，1,603,840 参数 |
| 空间设置 | W96，RoPE λ=1、base=32 |
| Microbatch / 累积 | 1 / 2 |
| 学习率 | 恒定 `1e-5`，无 warmup、无 cosine |
| AdamW | β=(0.9,0.95)，eps=`1e-8`，weight decay=0.01 |
| 梯度裁剪 | 两次 backward 后，global norm=1 |
| 精度 | BF16 forward，FP32 参数及优化器浮点状态 |
| Dropout | 0.05，更新内及两臂间共享对应随机状态 |
| 损失 | 原 NELBO，保持原归一化与 `1/t` 权重 |
| 数据 | Q0-A 原有父场和冻结参考 |
| 最终生成 | 每臂 128 张，原 64 步 cosine absorbing diffusion |
| 总预算 | 单张 RTX 4090，90 分钟 |

这里应写成“**每次更新累积两个监督样本项**”。P 臂只有一个基础裁剪及其反号版本，不能把它称为两个独立物理构型。

不加入 EMA、对称性辅助损失、推断时对称化、事后反号、RG2、多尺寸或其他实验臂。

---

**3．先核验来源，再从 Q0-A 派生两个新实验臂。**

必须区分两个接口：

```python
branch_from_q0a(source_checkpoint, q0b_config)
resume_q0b(q0b_checkpoint, frozen_q0b_manifest)
```

前者只在 Q0-B 初始化时使用；后者用于本轮断点恢复。

不能直接把旧配置的 `max_updates` 改成 20,000，再调用 Q0-A 的 `restore()`。现有恢复函数会严格核对配置、训练终点、任务计数和预算身份，简单修改既不符合实现，也容易意外沿用旧学习率时钟。[Q0-A 训练实现](https://github.com/zxfly666/ISM/blob/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202/implementation/src/q0/training.py)

派生过程应当：

- 核验源 checkpoint 的文件哈希、模型参数、原配置和完整优化器状态。
- 独立创建 C、P 模型与 optimizer，再分别加载相同状态。
- 保留 AdamW 的一阶矩、二阶矩和已有 step 计数。
- 将两臂所有参数组的学习率设为 `1e-5`。
- 为 Q0-B 建立新的任务随机流、配置身份和预算时钟。
- 检查两臂之间没有共享可变的参数或优化器张量。

日志同时保存三个计数：

```text
parent_update = 15000
local_update  = 0 ... 5000
lineage_update = parent_update + local_update
```

AdamW 的 step 应从源值继续增加，不能重置为零。

数据方面，复核父场、独立链划分、质量报告和 ESS 证据与原清单一致；核验冻结 validation banks 的哈希。**文件缺失或身份不符时，列明缺失项，不自动重新生成父场。**

---

**4．用一份共享更新计划控制两臂，而不是分别设置相同 seed 后自行抽样。**

正式训练前生成并冻结 `shared_update_plan`。每个更新记录：

```text
update_id
task_role
sampled_t
A 的父场、链、时间序号、裁剪坐标、D4、全局翻转身份
B 的同类身份
mask_seed
dropout_seed
```

建议采用新的固定主 seed，例如 `271830`；各随机流的派生规则写入 manifest。不要依赖 Python 进程随机化的 `hash()` 来生成 seed。

任务调度严格按更新计数：

- 每 5 次更新，随机排列 4 个 ordinary 和 1 个 early。
- ordinary：`t ~ U(0.2,1)`。
- early：`t = cos(πj/128)`，`j=0,…,12`，按随机排列循环覆盖。
- 每臂最终恰好有 4,000 ordinary、1,000 early 更新。
- 每臂共 10,000 个 microbatch；两臂合计 20,000 个。

数据安排：

- A、B 按原裁剪和增强分布独立抽取，允许正常的偶然重复。
- P 的第二个输入由**已经完成所有增强的 A 精确反号**得到。
- P 虽不使用 B，B 的身份仍保留在共同计划里。
- 裁剪重放必须与原 `ParentPool` 输出逐元素一致，避免另写一套 D4 坐标约定。

每次更新只生成一张 Bernoulli MASK，供四次前向共用。保持 `sampled_t` conditioning；不强制至少遮盖一个位置，也不额外注入全 MASK 任务。

---

**5．训练内核应明确实现四次前向、四次反向和两次 optimizer step。**

建议使用一个协调器逐个推进共同更新：

```python
for u in range(next_update, 5001):
    spec = shared_plan[u]

    A, B = materialize_crops(spec)
    t = make_sampled_t(spec)

    corrupted_A, mask = original_corruption(A, t, spec.mask_seed)

    corrupted_B = apply_same_mask(B, mask)
    minus_A = flip_clean_tokens(A)
    corrupted_minus_A = flip_visible_tokens(corrupted_A)

    update_arm(C, [(corrupted_A, A), (corrupted_B, B)],
               t, mask, spec.dropout_seed)

    update_arm(P, [(corrupted_A, A), (corrupted_minus_A, minus_A)],
               t, mask, spec.dropout_seed)

    mark_common_update_complete(u)
    run_scheduled_events(u)
```

其中：

```python
def update_arm(arm, microbatches, t, mask, dropout_seed):
    arm.optimizer.zero_grad(set_to_none=True)

    for corrupted, target in microbatches:
        with replay_dropout_rng(dropout_seed):
            logits = arm.model(corrupted, mask_ratio=t, rope_scale=1)
            loss = original_nelbo(logits.float(), target, mask, t)
            (loss / 2).backward()

    clip_grad_norm_(arm.model.parameters(), 1.0)
    arm.optimizer.step()
```

这只是接口伪代码；正式实现必须处理设备、异常、精度和审计。

随机数重放需要满足：

- 同一个更新内，每次前向从相同的 CPU/CUDA dropout RNG 状态开始。
- 下一个更新使用新的状态。
- MASK 使用独立 generator。
- 评价使用独立随机流，并恢复模型原有 train/eval 状态。
- 两臂参数独立；更新 C 不改变 P。

token 约定沿用原实现：`0/1` 是自旋，`2` 是 MASK。反号操作必须保留 `2`，不能对整个 corrupted tensor 直接执行 `1-x`。

**不要把 P 的全 MASK 更新优化成一次软标签前向。**软标签只用于正确性测试；正式训练仍保留两次前向与反向，维持两臂计算协议匹配。

---

**6．完整 checkpoint 应按“两臂共同进度”提交。**

每 1,000 次共同更新保存一对完整 checkpoint，最终保存 5,000；中断时在完整共同更新边界保存 latest。

除模型和 optimizer 外，还需保存：

```text
实验臂身份
源 Q0-A checkpoint 身份
Q0-B 配置与源码身份
local_update / lineage_update
共同计划哈希及当前位置
所有仍有状态的 RNG
任务、时间点、全 MASK 和裁剪计数
累计耗时、预算锁
评价完成清单
```

采用“先写两个臂，再发布共同提交清单”的方式：

1. 写 C checkpoint。
2. 写 P checkpoint。
3. 核验二者 update 一致。
4. 原子发布共同 manifest。

如果 C 已完成某次更新而 P 失败，不能把这个不完整状态作为共同恢复点。恢复到上一对完整 checkpoint，同时归档或回滚超前日志。

恢复后保持本轮冻结配置和原截止时间，不重新计时。

---

**7．正式运行前，以下检查必须通过。**

| 检查 | 验收要求 |
|---|---|
| 初始化一致性 | C/P 的模型及 AdamW 张量逐项相同，且不存在可变存储共享 |
| 构型配对 | P 第二个目标精确等于第一目标反号；MASK 完全相同 |
| 调度一致性 | 两臂每步的任务、t、A、MASK、dropout 身份一致 |
| Dropout 重放 | 同步输入下重复前向一致；跨更新随机状态不同 |
| 全 MASK 数学检查 | 两次互补硬标签损失及梯度，与 0.5 软标签目标一致到预设数值容差 |
| 完整恢复 | 连续更新与保存—恢复后更新，模型、AdamW 和计数一致 |
| 评价隔离 | 插入评价前后，后续训练轨迹不变 |
| 裁剪重放 | 保存的裁剪身份能逐元素重建原输出 |
| sampler 记录 | 开启轨迹记录不改变生成结果，也不增加随机抽样 |
| 配对统计 | C=P 的测试夹具应得到零配对差；打乱 seed 对齐时必须拒绝比较 |

全 MASK 检查应区分：

- FP32 数学实现检查：使用严格容差。
- GPU BF16 参数梯度检查：报告实际绝对及相对误差，使用预先固定的精度容差。
- 同一 GPU 环境下的断点恢复检查：沿用 Q0-A 的确定性执行要求。

Q0-A 曾因默认 GPU 后端导致恢复后的 AdamW 状态不一致，后续使用确定性设置才通过。Q0-B 应继续保留该设置，并在 CUDA 初始化前配置环境。[Q0-A 实现说明](https://github.com/zxfly666/ISM/blob/codex/q0-medium-early20-20261202/results/q0_w96_l1_medium_early20_20261202/IMPLEMENTATION_README.md)

所有预检使用临时状态；通过后重新加载共同起点，不能把预检更新计入正式训练。

---

**8．将 90 分钟预算落实为可检查的运行约束。**

预检必须实测：

- 一次共同更新的耗时——包含 C、P 各一次更新。
- W96 下的显存峰值。
- 一次轻量条件诊断和一次完整条件诊断。
- 原 64 步生成每张构型的耗时。
- 成对 checkpoint 保存与恢复。
- 最终统计分析成本。

预算估计至少包含：

\[
T_{\rm spent}
+5000\,\widehat{\tau}_{\rm paired\ update}
+\widehat T_{\rm diagnostics}
+256\,\widehat{\tau}_{\rm generation}
+\widehat T_{\rm statistics}
+T_{\rm reserve}
\le 5400\ {\rm s}.
\]

建议保留约 10 分钟安全余量，并对测得的主要耗时加保守系数。Q0-A 的约 18 分钟两臂纯训练估计只能作为参考。

预检不能容纳完整协议时，输出预算不可行证据。不要在训练中根据已经看到的结果临时减少步数、生成数量或改变学习率。

若运行中发生不可预见的时间不足，保存共同进度并优先保留评价；报告必须标记“未完成预定 5k”。不能把缩短后的末尾窗口冒充原定主要终点。

---

**9．训练诊断固定频率，并分别记录方向与空间误差。**

| 时点 | 内容 |
|---|---|
| 起点 0 | 对共同 checkpoint 做一次完整 validation 诊断 |
| 每 100 更新 | 两臂 loss、梯度范数、裁剪比例、LR、吞吐、显存 |
| 每 250 更新 | 全 MASK 概率、logit 差、空间概率图及偏差 |
| 每 1,000 更新 | 成对完整 checkpoint、固定验证 loss、轻量条件诊断 |
| 5,000 更新 | 两臂完整 validation 条件诊断和最终生成评价 |

配对身份审计应逐更新保存；每 100 步汇总不能代替原始身份记录。

轻量条件诊断可固定使用原 validation 条件 bank 的前 4 个裁剪，时间点：

```text
0.025, 0.1, 0.5, 0.95, 0.99, 0.999
```

低 MASK 点用于获得足够的局部 Gibbs 合格位置。再加原共线双自旋探针；完整单自旋曲线和完整条件 bank 在起点及终点执行。所有子集和几何位置在训练前冻结。

全 MASK 的主稳定性指标严格使用：

```text
3250, 3500, 3750, 4000, 4250, 4500, 4750, 5000
```

令 \(p_j\) 为每个节点的空间平均正概率：

\[
A_{\rm late}=\frac18\sum_j |p_j-0.5|.
\]

同时报告 RMS、最大偏差、有符号偏差，以及空间平均的 \(|p_i-0.5|\)，防止空间正负误差相互抵消。

完整条件评价保留：

- 分时间翻转误差及尾部分位数。
- `CE_pair`、`CE_sym`、Jensen gap。
- 单可见自旋响应曲线。
- 同号、反号双可见自旋探针。
- 按邻居和分组的 Gibbs 误差。
- 原固定 ordinary、early 及混合验证 loss。

翻转误差保持原代码约定：

\[
b(x)=\frac{p_+(x)+p_+(Fx)-1}{2},
\]

避免新旧报告出现两倍的尺度差异。

**建议增加两个不需要额外模型前向的分解。**

第一，Gibbs 每个邻居和分组同时报告 MAE 与 signed error。特别是 \(h=0\)，真实概率为 0.5；只看 MAE 无法判断错误是否仍具有统一方向。

第二，对原共线等距反号探针，记录两种排列概率 \(p_1,p_2\)，并计算：

\[
b_{\rm direction}=\frac{p_1+p_2-1}{2},
\qquad
b_{\rm contrast}=\frac{p_1-p_2}{2}.
\]

这个几何下两种排列的正确概率都是 0.5。若 P 将结果从约 `0.70/0.71` 变成 `0.65/0.35`，方向平均偏差改善了，但空间条件推断仍然错误，代码和报告必须能识别这种情况。

`CE_sym` 仅作离线诊断，不进入训练损失或 sampler。

---

**10．最终评价必须显式选择 validation，不能继续使用旧入口的隐含规则。**

现有 Q0-A 评价入口把 `final=True` 同时解释为“生成 128 张”和“使用 test 参考”。Q0-B 需要拆开这两个概念。[Q0-A 评价实现](https://github.com/zxfly666/ISM/blob/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202/implementation/src/q0/evaluation.py)

建议新接口明确接收：

```python
generate_evaluate(
    model,
    count=128,
    reference_split="val",
    generation_seed_manifest=...,
    output_identity=...,
)
```

最终执行：

- C、P 各生成 128 张。
- 相同的 128 个冻结 seed，一一对齐。
- 原 64 步 cosine sampler，温度 1，W96，λ=1。
- 不做中间完整生成，主要预算留给训练和最终评价。
- 原 Q0-A 已有 128 张构型，重新对同一 validation 参考计算统计，作为描述性起点。

**相同 seed 不能代替共同随机数审计。**记录每步 MASK/reveal 哈希，核对两臂揭示位置。记录操作不能消耗额外随机数或改变 sampler 调用。

为了保存可重建的完整生成轨迹，每张样本至少保存：

```text
最终 spins[96,96]
每个位置首次被揭示的 reveal_step[96,96]
64 步时间序列
每步可见数量、可见磁化、MASK 上平均预测概率
每步 MASK/reveal 哈希
seed、模型及配置身份
```

absorbing 过程中已揭示自旋不再改变，因此最终构型与 reveal_step 足以重建各步状态，无需重复保存 64 张完整数组。

---

**11．统计比较应直接计算“P 相对 C 的差”，而不是比较两组区间是否重叠。**

两臂和 Q0-A 起点统一输出：

- 平均磁化、正负及零磁化比例。
- \(P(M)\)、\(P(|M|)\)。
- \(\langle|M|\rangle,\langle M^2\rangle,\operatorname{Var}(M)\)、Binder cumulant。
- 能量均值及分布。
- 磁化、绝对磁化及能量的 Wasserstein 距离。
- 原始 \(G\)、\(G_c\) 完整曲线。
- \(r=2\!:\!24\) 和 \(25\!:\!48\) 的相对关联误差。

能量和关联继续使用 Q0-A 的开放窗口定义。特别是：

\[
G_c(r)=G(r)-\langle M\rangle^2,
\]

不能误换成 \(G(r)-\langle M^2\rangle\)。

配对 bootstrap 建议固定 2,000 次。每次：

1. 从 128 个生成 seed 身份中有放回抽样。
2. C、P 使用同一组抽样索引。
3. validation MC 按原链及时间块规则重采样。
4. C、P 使用同一份本次 MC 重采样结果。
5. 分别重算完整统计，再计算 `P − C`。

以下量必须在每次重采样中重新计算：

\[
|\overline M|,\quad
\operatorname{Var}(M),\quad
\mathrm{Binder},\quad
G_c,\quad
W_1,\quad
\text{关联相对误差}.
\]

同时区分相对于理论零磁化的方向偏差，以及相对于有限 MC 样本均值的差异。参考块长度不足时保留原质量警告，不能把相关裁剪视作独立样本。

这些区间反映固定模型的生成及 MC 参考不确定性，不包含重新训练的不确定性。

---

**12．报告结论按预先固定的规则生成，保留“不确定”结果。**

建议将方向稳定性工程判据明确为：

- 当 `A_late_C > 0.02` 时，检查 P 是否同时达到：
  - `A_late_P ≤ 0.5 × A_late_C`；
  - `A_late_P ≤ 0.02`。
- 当 `A_late_C ≤ 0.02` 时，注明对照本身已经较稳定，主要报告绝对差值；不机械要求再降低 50%。
- 最终单点偏差 `≤0.005` 单独报告，不能代替整个后期窗口。

随后分别判断条件响应和联合物理统计。方向指标达标，而 \(G\)、二阶矩或能量明显退化时，不能判为整体修复。区间过宽时应写“证据不足”，不能把没有显著差异解释为已经等效。

交付目录至少包含：

```text
完整配置、来源及随机数 manifest
冻结共同更新计划
预检结果和预算锁
C/P 训练日志、逐更新配对审计
全 MASK 轨迹
成对可恢复 checkpoint
条件诊断原始结果
256 张最终生成构型及可重建轨迹
统一 validation 参考下的 Q0-A/C/P 统计
配对 bootstrap 原始抽样结果
物理统计图
中文报告
源码版本及修改补丁
```

报告必须保留两条解释边界：**这是一个训练谱系上的配对策略比较；P 同时减少了独立基础裁剪的使用次数。**因此，即使有效，也只能支持该训练策略有收益，不能把全部收益唯一归因于梯度方差降低。

以上规格可以直接交给编码 agent：先完成实现和必过测试，再执行预检；只有完整协议能在预算内运行时，才启动两臂正式续训。