下面这份规格可以直接交给实现 agent。**它用于实现一个固定训练组，不要求 agent 再设计实验或自行搜索超参数。**

本轮目标是：在单张 RTX 4090、总计 10 小时内，检查 **Medium 模型＋固定 W96/λ=1＋高 MASK 强化**能否缓解磁化偏置，并改善训练内完整生成。结果属于探索性 baseline 修复，不能解释为单因素容量消融。

---

**一、代码基础与实验隔离**

固定基础仓库：

- 仓库：`https://github.com/zdacongming-glitch/Hackathon-3`
- 基础 commit：`75294f8e5c29f882c718e4f6d2bb69db34c305cf`
- 实验名：`q0_w96_l1_medium_early20`
- 训练 seed：`271829`

新增独立实验入口，复用原仓库的：

- `MaskedSpinTransformer`；
- Wolff 父场生成；
- `ParentPool` 和数据增强；
- `corrupt_tokens`；
- `nelbo_loss_and_accuracy`；
- `absorbing_diffusion_sample`；
- 开放窗口物理统计函数。

**不要直接调用原 Stage 3 的 `--phase all` 流程。** 它包含本轮不需要的尺寸和评价逻辑，并存在自动选择 `best` checkpoint 等行为。

建议入口：

```text
run_q0.py prepare
run_q0.py preflight
run_q0.py train
run_q0.py evaluate
run_q0.py summarize
```

所有阶段读取同一份实验配置和运行清单。支持恢复已有 run，禁止无提示覆盖已有数据或训练产物。

---

**二、训练配置**

以下是新入口应支持的配置规格，不是可以原样传入旧 Stage 3 脚本的配置。

| 配置项 | 固定值 |
|---|---|
| 模型层数 | 8 |
| Embedding dimension | 128 |
| Attention heads | 8 |
| Head dimension | 16 |
| 参数量 | 必须核验为 **1,603,840** |
| MLP ratio | 4 |
| Bias | 沿用原模型配置 `true` |
| Dropout | 0.05，保留原模型各处 dropout |
| RoPE base | 32 |
| RoPE coordinate scale | **1.0** |
| 训练宽度 | **96** |
| Microbatch size | **1** |
| Gradient accumulation | **2** |
| 优化器 | AdamW |
| AdamW betas | `(0.9, 0.95)` |
| AdamW epsilon | `1e-8` |
| Weight decay | 0.01，沿用原参数处理方式 |
| Peak learning rate | `1e-4` |
| Minimum learning rate | `1e-5` |
| Warmup updates | 1,000 |
| Learning-rate schedule | Cosine，终点由预检锁定 |
| Gradient clipping | Global norm=1.0 |
| 混合精度 | BF16 autocast |
| 参数与优化器状态 | 保持 FP32 |
| 数据增强 | 原随机 D4＋随机全局自旋翻转 |
| 目标更新数 | 15,000 |
| EMA、额外对称性损失 | 不使用 |

保留原自旋编码：

```text
-1 spin → token 0
+1 spin → token 1
MASK    → token 2
```

模型每次前向必须明确使用固定 λ=1。不能因继承旧配置而残留 λ=0.3。

---

**三、80%／20% 任务混合的精确定义**

以 **microbatch** 为任务单位。

每个任务块包含 10 个 microbatch：

```text
8 × ordinary
2 × early
```

使用独立随机流打乱顺序。两个 microbatch 累积为一次 optimizer update，因此每 5 次更新精确满足 80%／20%。

普通任务：

\[
t\sim U(0.2,1).
\]

高 MASK 任务：

\[
t_j=\cos\left(\frac{\pi j}{128}\right),
\qquad j\in\{0,1,\ldots,12\}.
\]

这 13 个点来自原 64 步 cosine 采样器的**当前预测时间**，全部满足 \(t\ge0.95\)。

高 MASK 时间点采用随机排列循环：

1. 随机排列 13 个索引；
2. 每遇到一个 early 任务，取下一个索引；
3. 用完后重新排列；
4. 将排列和游标保存进 checkpoint。

所有任务均使用：

\[
m_i\overset{\mathrm{ind}}{\sim}\operatorname{Bernoulli}(t).
\]

固定设置：

```text
force_all_mask_probability = 0.0
ensure_at_least_one        = False
mask_conditioning         = sampled_t
```

全 MASK 专项通过 `sampled_t=1.0` 实现。不能通过强制全 MASK 概率实现，也不能把模型的时间输入替换成实际 MASK 比例。

每个 microbatch 的损失为：

\[
\ell=
\frac{1}{Nt}\sum_{i=1}^{N}
m_i\,\mathrm{CE}\bigl(p_{\theta,i},s_i\bigr),
\qquad N=96^2.
\]

实现要求：

- 交叉熵使用 FP32 logits 计算；
- 每个 microbatch 的损失除以 2 后反向传播；
- 累积两个 microbatch 后裁剪梯度、更新参数；
- 不再额外乘 0.8 或 0.2；
- 不按实际 MASK 数量重新归一化。

这是修改了任务抽样分布的 NELBO 型目标，不能称为原积分目标的无偏 importance sampling。

完成 15k updates 时，预计有 30,000 个任务，其中 ordinary=24,000、early=6,000。实际任务计数、时间点计数及 \(K=0\) 的次数必须写入日志。

---

**四、父场生成与质量检查**

生成三套完全分离的 L512 临界父场：

| 数据集 | 链数 | 每链保存父场 | 总数 | Base seed |
|---|---:|---:|---:|---:|
| Train | 8 | 512 | 4,096 | 2026080101 |
| Validation | 4 | 512 | 2,048 | 2026080102 |
| Test | 4 | 512 | 2,048 | 2026080103 |

其余参数继承公开 Stage 0 expanded 配置：

```text
beta                    = 0.44068679350977147
length                  = 512
adaptation_sweeps       = 5.0
pilot_cluster_steps    = 256
pilot_rounds           = 5
burnin_sweeps          = 50.0
sweeps_between_samples = 2.0
save_samples           = true
```

保留原采样器在生产阶段使用的**固定 cluster-step 间隔**。不要改为每次累计翻转满一定格点数才保存。

训练启动前必须完成：

1. 原 Stage 0 硬性检查：统计恒等式、合法自旋、有限数值等。
2. 检查每条链是否存在构型或慢变量完全不变的退化现象。
3. 核验训练、验证、测试的 run、chain 和 seed 不重叠。
4. 检查各链能量、\(|M|、M^2、M^4、S(k_{\min})\) 的 IAT 与 ESS。
5. 沿用训练池门槛：

\[
\sum_{\text{train chains }c}
\min_{f\in\{E,|M|,M^2,M^4,S_{\min}\}}
\widehat{\mathrm{ESS}}_{c,f}
\ge1000.
\]

6. 检查原报告中的链间混合及物理质量警告，包括能量和 \(|M|\) 的 split-\(\hat R\)、每链慢变量 ESS 等。

特别注意：

- 原 ESS 审计读取整链 CSV，不会自动审计父场子集。本轮默认使用全部 4,096 个训练父场。
- 原 IAT 函数对常量序列可能返回很大的 ESS，必须先排除退化情况。
- 未解释的数据质量异常不得自动放行。
- 若延长数据生成，必须重新审计最终实际使用的数据池，并记录变更。
- 不得通过降低 ESS 门槛或反复挑选“均值更接近零”的随机种子放行。

保存数据文件 hash、链信息、实际配置、逐链时间序列和质量报告。

---

**五、随机流与可复现性**

采用独立随机流管理下列事项：

| 随机流 | 用途 |
|---|---|
| 模型随机流 | 初始化与训练 dropout |
| 父场随机流 | 父场选择、裁剪位置、D4、随机翻转 |
| 任务随机流 | 8∶2 任务排列 |
| Early 随机流 | 13 个时间点的排列 |
| 普通时间随机流 | \(U(0.2,1)\) 抽样 |
| Corruption 随机流 | 训练 MASK |
| 验证随机流 | 冻结验证任务和诊断 MASK |
| 生成随机流 | 正式生成构型 |
| Bootstrap 随机流 | 统计不确定性 |
| 预检随机流 | 吞吐和恢复测试 |

可通过 `SeedSequence([master_seed, stream_id])` 等稳定方式派生，保存实际整数 seed。不得使用不稳定的 Python 内置 `hash()` 派生 seed。

预检使用临时模型和随机流。正式训练开始前重新初始化模型和训练随机流，预检更新不计入正式训练。

评价不得改变训练随机状态。必要时保存并恢复全局 Torch CPU/CUDA RNG 状态和模型训练模式。

---

**六、预检、预算锁定和学习率时钟**

10 小时按服务器实际运行时间计，包括数据准备、预检、训练和评价。代码编写不计入这段实验运行预算。

初始分配：

| 环节 | 预算 |
|---|---:|
| 数据生成、环境与质量检查 | 1 小时 |
| GPU 与恢复预检 | 0.5 小时 |
| 训练及过程诊断 | 6 小时 |
| 阶段生成、最终评价与统计 | 1.5 小时 |
| 余量 | 1 小时 |

预检必须测量：

- W96、实际 80%／20% 任务混合下的训练吞吐；
- 约 30 次暖机更新后，约 200 次更新的稳定耗时；
- 峰值 allocated/reserved 显存及可用显存；
- 至少数张完整 64 步生成的耗时；
- 一次完整条件诊断耗时；
- checkpoint 保存和恢复成本。

GPU 计时必须正确同步，不能用异步提交耗时代替执行耗时。

锁定更新数 \(N_{\mathrm{lock}}\)：

- 上限 15,000；
- 按 500 updates 向下取整；
- 必须容纳条件诊断、中期生成、最终 128 张和安全余量；
- 如果连 5k 更新加最终评价都无法容纳，报告预算不可行，不自动换模型或缩小 W。

保存不可中途改写的 `budget_lock.json`，至少包含：

```text
实际已用时间
训练每update耗时
生成每张耗时
条件诊断耗时
checkpoint耗时
锁定更新数
warmup与cosine终点
各阶段预计成本
最终评价预留时间
预算调整原因
```

学习率复用原 cosine 实现，以 \(N_{\mathrm{lock}}\) 作为终点。

训练途中若出现额外耗时：

- 在完整 optimizer update 后保存；
- 保留最终评价预算；
- 不临时压缩 cosine；
- 明确记录实际更新数小于锁定更新数。

显存不足时，先排查高效 SDPA、BF16 和意外计算图保留。必要时可使用保留 dropout RNG 的梯度检查点，并重新测吞吐。不得悄悄修改模型规模、W96 或有效 batch。

---

**七、验证与条件诊断**

冻结两类验证材料，均来自独立验证链。

**A. 小型目标函数验证集**

固定 65 个任务：

- 52 个 ordinary 任务，时间独立抽自 \(U(0.2,1)\)；
- 13 个 early 任务，每个早期时间点各一个。

保存父场、裁剪、增强、时间和 MASK。每次使用完全相同的任务，分别报告：

\[
L_{\mathrm{ordinary}},\quad
L_{\mathrm{early}},\quad
0.8L_{\mathrm{ordinary}}+0.2L_{\mathrm{early}}.
\]

不要把固定时间网格上的简单平均称为训练混合目标的验证 loss。

**B. 条件诊断集**

固定 16 个验证裁剪，每条验证链 4 个。时间网格为：

\[
\{0.025,0.05,0.1,0.2,0.5,0.9,0.95,0.99,0.995,0.999\}.
\]

每个裁剪、每个时间点使用固定 MASK。对 \(x\) 和 \(F(x)\) 配对前向。最终另使用来自测试链的 32 个裁剪进行同类诊断。

诊断内容：

| 项目 | 定义与要求 |
|---|---|
| 全 MASK | 输入全部 MASK、\(t=1\)，记录平均正概率、位置绝对误差和原始 logit 差 |
| 翻转误差 | \(B=(p(+\mid x)+p(+\mid F(x))-1)/2\)，报告均值、绝对均值和95%分位数 |
| 条件 CE | 按时间、按构型先汇总，再跨构型汇总 |
| Jensen gap | 复用翻转配对前向，报告 `CE_pair`、`CE_sym` 和差值 |
| 局部 Gibbs | 使用低 MASK 条件下目标隐藏、四邻居均可见的内部格点 |
| 单自旋响应 | 固定可见位置，正负输入配对，检查响应幅度和时间敏感性 |
| 双自旋条件 | 仅最终 checkpoint，两个固定几何、四种符号组合 |

全 MASK 的 logit 差直接由输出计算：

\[
z_i=l_{i,+}-l_{i,-},
\]

不要从已舍入概率反推 logit。

Jensen gap 使用：

\[
q_1=p(+\mid x),\quad q_2=1-p(+\mid F(x)),\quad
q_s=(q_1+q_2)/2,
\]

\[
J_{\mathrm{sym}}
=\frac{\mathrm{CE}(y,q_1)+\mathrm{CE}(y,q_2)}2
-\mathrm{CE}(y,q_s).
\]

只在隐藏位置计算；使用稳定的 log-probability 运算。它是诊断量，不加入 loss，也不影响生成。

局部 Gibbs 真值：

\[
p_i^*=\sigma\left(2\beta_c\sum_{j\in\partial i}s_j\right).
\]

按邻居和 \(-4,-2,0,2,4\) 分组报告 MAE 和样本量，避免整体平均掩盖困难条件。

单自旋探针比较两个有效时间：

\[
t_{\mathrm{natural}}=1-\frac1{9216},
\qquad
t_{\mathrm{schedule}}=\cos(\pi/128).
\]

计算：

\[
D_\theta(i,j)=p(+\mid s_j=+1)-p(+\mid s_j=-1),
\]

与对应 MC 两点关联比较。保存完整响应图，并按相同几何权重汇总距离曲线。

双自旋探针固定为中心附近的两种几何，例如：

- 中心两侧各距离 8 的共线可见点；
- 相对中心两个垂直方向、各距离 8 的可见点。

每种几何测试四种符号，共 8 个输入，使用第一个非全 MASK 的采样时间。参考为：

\[
\mathbb E[s_i\mid s_j=a,s_k=b]
=
\frac{aG_{ij}+bG_{ik}}{1+abG_{jk}}.
\]

使用匹配位移的关联，联合传播三项 MC 估计的不确定性。不能随意代入径向插值，也不能裁剪异常参考值来掩盖估计问题。

---

**八、训练事件与完整恢复**

| 触发条件 | 操作 |
|---|---|
| 每 100 updates | 汇总训练日志 |
| 每 500 updates | 全 MASK 诊断；原子保存完整 `latest` |
| 每 2,500 updates | 目标函数验证、条件诊断、保留 checkpoint |
| 5k、10k | 若尚未结束，分别生成 32 张 |
| 最终更新 | 保存最终 checkpoint，生成 128 张，完成测试诊断 |

若最终更新数正好为 5k 或 10k，直接执行最终评价，不重复生成中期样本。

训练日志至少包含：

```text
update、global_microstep、elapsed_seconds、learning_rate
总loss、ordinary loss、early loss及各自任务数
梯度裁剪前norm、裁剪比例
吞吐、显存
sampled_t、实际可见数K
裁剪磁化、随机翻转标志
各时间点累计覆盖数
全MASK输入计数及其sampled_t
```

完整 checkpoint 至少保存：

```text
model_state
optimizer_state
update / global_microstep
locked_updates / learning-rate配置
所有训练随机流状态
任务块排列及游标
early时间排列及游标
ParentPool随机状态与父场清单
实际配置与数据/源码hash
```

仅在完成 optimizer update 后保存，不保存半个梯度累积周期。

恢复必须严格校验配置、数据和代码身份。不能只加载模型权重后重新创建优化器或重新 warmup。

恢复时标记被回滚的日志段，汇总按有效更新去重，避免把重复更新画成新增训练。

---

**九、完整生成协议**

固定使用原始：

```text
absorbing_diffusion_sample
steps       = 64
schedule    = cosine
temperature = 1.0
width       = 96
rope_scale  = 1.0
batch_size  = 1
```

从全 MASK 开始。使用原随机揭示和自旋抽样规则，已揭示自旋保持固定。

提前生成并保存 128 个逐构型 seed：

- 中期使用前 32 个；
- 最终使用全部 128 个；
- checkpoint 间复用 seed，便于比较；
- 不将这些 seed 称为独立训练复现。

正式生成不使用：

- 概率对称化；
- 全 MASK 强制公平化；
- 事后反号配对；
- 置信度揭示；
- 已揭示自旋重采样。

在不改变 sampler 输出的前提下，记录每一步：

```text
current_t
可见数 / MASK数
可见自旋和
MASK位置平均正预测概率
```

记录这些量不能引入额外随机数，也不需要额外模型前向。需测试“带记录与不带记录”的采样在相同模型和 seed 下输出一致。

---

**十、MC 参考与物理统计**

每个验证、测试父场各固定裁剪一个 W96 窗口：

- 验证参考：4×512=2,048 个裁剪；
- 测试参考：4×512=2,048 个裁剪；
- 保存父场索引、链、时间顺序及裁剪坐标；
- 参考构型不作事后反号修正。

中期使用验证参考；最终主结果使用测试参考。

能量采用原开放窗口定义：

\[
e=
-\left(
\overline{s_{x,y}s_{x,y+1}}
+\overline{s_{x,y}s_{x+1,y}}
\right).
\]

完全对齐构型的能量必须为 −2，不添加跨窗口边界的键。

逐构型保存：

\[
M,\quad |M|,\quad M^2,\quad M^4,\quad e,\quad G_{\mathrm{raw}}(r).
\]

系综输出：

- 平均磁化、绝对磁化、二阶矩、磁化方差；
- 正、负、零磁化比例；
- Binder cumulant；
- 能量均值及分布；
- 磁化、绝对磁化、能量的 Wasserstein 距离；
- \(G(r)\) 与 \(G_c(r)=G(r)-\bar M^2\)；
- \(r=2–24\) 和 \(r=25–48\) 的相对 \(L_2\) 误差。

Binder：

\[
U_4=1-\frac{\overline{M^4}}{3\overline{M^2}^{\,2}}.
\]

不能将 W96 裁剪 Binder 与周期晶格的通用值直接比较。

关联使用原非周期、有效点对统计。保存距离分箱和点对计数，避免不同评价脚本采用不同距离定义。

---

**十一、不确定性与有限样本处理**

最终评价采用固定 seed 的 2,000 次 bootstrap；中期可使用 1,000 次。

生成侧按完整构型重采样。MC 侧使用链和链内时间块重采样，不把格点或同父场裁剪当成独立样本。

建议块长采用预先声明的保守规则，例如：

\[
\ell=\max\left(4,\left\lceil2g_{\max}\right\rceil\right),
\]

其中 \(g_{\max}\) 是参考链慢变量的最大统计低效因子。记录实际块长。若有效块数不足，标记区间不可靠，不能强行给出精确结论。

每次 bootstrap 重新计算：

- \(\bar M\) 和 \(\bar M^2\)；
- \(G_c\)；
- Binder；
- Wasserstein 距离；
- 模型与 MC 的误差。

先缓存逐构型统计量和关联曲线，bootstrap 时不重复 FFT。

另外提供 MC–MC 小样本参照：把独立链分成两组，分别抽取与生成数量相同的 32 或 128 个裁剪。明确标注这是 **MC–MC(n,n)** 参照，不是模型与全部 2,048 张参考比较的精确零假设分布。

所有区间均注明：

> 反映当前固定训练模型的生成变动及 MC 参考不确定性，不包含重新训练模型的变动。

128 张最终构型主要用于筛查大偏差。不能因为平均磁化区间包含零，就宣称满足 \(|E[M]|<0.05\)。

---

**十二、结果判读和停止条件**

预先画出以下工程目标线，但不把它们当成统一科学验收标准：

| 指标 | 目标线 |
|---|---:|
| 全 MASK 正概率偏差 | ≤0.005 |
| 高 MASK 平均绝对翻转偏差 | 约≤0.01 |
| 单自旋响应主区间相对误差 | 约≤10% |
| 局部 Gibbs MAE | 约≤0.02 |
| 原始 G 主区间误差 | 目标≤5% |
| 原始 G 远距误差 | 目标≤10% |

必须结合磁化幅度、二阶矩、能量、Binder 和不确定性共同判断。

报告只能作以下类型的结论：

- **有希望的 baseline 候选：**条件能力与多项联合统计同步改善；
- **部分修复：**方向偏置缓解，但幅度、能量或关联仍异常；
- **明显失败：**关键条件或联合统计仍存在大偏差；
- **预算内未完成：**未达到锁定更新数或评价不完整。

不因 5k 的 32 张样本波动提前否定模型，也不据此选择“最好 checkpoint”。

数据检查失败、持续非有限 loss/梯度、无法排除的数值异常或预算不足时，应保存证据并停止相应阶段。不得自动追加训练组、修改训练机制、增加采样步数或开展外推。

---

**十三、实现代码必须通过的测试**

实现 agent 应优先写少量有实际约束力的测试：

1. 模型参数量为 1,603,840，W96/λ=1 正确生效。
2. 每 10 个 microbatch 恰有 8 ordinary、2 early；early 循环完整覆盖 13 个时间点。
3. \(t=1\) 恰为全 MASK；实际训练损失与原 NELBO 函数一致。
4. 翻转只交换 token 0/1，MASK 保持不变。
5. Jensen gap 非负；完全互补预测时为零。
6. 全同号构型能量 −2；Binder、G/Gc 的简单构型结果正确。
7. 同 seed 下，生成轨迹记录不改变采样结果。
8. 评价调用不改变后续训练随机流。
9. 在任务块中途保存再恢复，与连续训练产生相同任务序列、学习率和优化器进度。
10. 非法数据、配置不匹配和缺失恢复状态时明确失败，不能静默降级。

恢复测试可先在小型 CPU 测试实例上验证逻辑，再在预检中验证正式 GPU 路径。GPU 数值一致性应按实际后端注明，不能未经验证承诺逐位一致。

---

**十四、目录与交付**

建议结构：

```text
q0_w96_l1_medium_early20/
  README.md
  configs/
  src/
  scripts/run_q0.py
  tests/
  runs/<run_id>/
    configs/
      effective_config.json
      budget_lock.json
    manifests/
      source.json
      environment.json
      data_manifest.json
      seed_manifest.json
    outputs/
      stage0_l512_train_expanded/
      stage0_l512_val_expanded/
      stage0_l512_test_expanded/
    logs/
      training.jsonl
      allmask.csv
      events.jsonl
    diagnostics/
      validation_loss.csv
      conditional_metrics.csv
      probe_predictions.npz
    checkpoints/
      latest.pt
      step_005000.pt
      step_010000.pt
      final.pt
    evaluation/
      step_005000/
      step_010000/
      final/
    figures/
    status.json
    REPORT_ZH.md
```

每个评价目录保存生成构型、逐构型 seed、轨迹、逐构型统计、关联曲线、区间和汇总指标。所有图均可从保存的原始统计重新生成。

最终报告集中回答四个问题：

1. 全 MASK 与高 MASK 方向偏差是否减小并趋于稳定？
2. 单自旋响应与低 MASK 局部条件能力是否改善？
3. 磁化幅度、涨落、能量和原始关联是否同时接近 MC？
4. 条件诊断与完整生成是否存在明显脱节？

**实现 agent 应交付完整代码、测试结果和使用说明；实际训练的配置、预算和评价节点按本规格锁定，不再自行扩展研究任务。**