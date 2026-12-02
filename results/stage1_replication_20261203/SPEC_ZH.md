这次我建议将实验命名为 **S1-R：Stage 1 Exact-Protocol Replication（原协议复现）**。

我们只训练一个新的模型，严格恢复合作者曾经成功的 Stage 1 训练方案。不扩大模型、不增加训练尺寸、不修改损失函数，也不引入任何磁化修正。

这次的核心目标非常明确：**确认合作者能够同时学好&#x20;**\\(G(r)\\)**、**\\(G_c(r)\\)**&#x20;和磁化分布的结果，在我们的实验环境中是否可复现。**

# **1. 实验总体设计**

**原版 Stage 1 配置**

W32/48/64 · 204,672参数 · Base10000 · λ=1

**从零初始化，训练50,000次更新**

完全继承原始训练算法和数据采样策略

**46.5k**

历史对齐

**Best val**

正式主评价

**50k**

终点诊断

**统一64步采样，评价W32/48/64**

原始G、连通Gc、磁化、能量、Binder

**与合作者 Stage 1 历史结果对照**

判断原协议是否能够复现，并诊断权重选择敏感性

这不是新的超参数搜索，也不是 Bridge D。它是一次针对已有成功结果的独立复现。

# **2. 完全锁定原始训练配置**

我重新读取了合作者正式发布的 `run_config.json`，本轮以该文件为唯一训练协议依据。

## **2.1 数据配置**

| 参数               | 原版 Stage 1 / S1-R   |
| ---------------- | ------------------- |
| 物理系统             | 二维临界 Ising          |
| 逆温度              | 0.44068679350977147 |
| MC采样器            | Wolff Cluster       |
| 父场尺寸             | 512×512             |
| 训练父场             | 8条链×512张＝4096张      |
| 验证父场             | 4条链×512张＝2048张      |
| 测试父场             | 4条链×512张＝2048张      |
| 训练窗口             | W32、W48、W64         |
| 数据增强             | D4及随机全局自旋翻转         |
| Train slow ESS门槛 | ≥1000               |

**直接复用 Q0-A 和 Bridge 已经通过质量检查的 L512 父场，不重新生成 MC 训练数据。**

已有训练父场的保守 ESS 为1042.16，达到原实验要求。

但是，合作者历史训练父场的实际文件哈希尚未取得。因此本次属于相同协议下的独立复现，暂时不能称为数据字节级完全复现。

## **2.2 模型配置**

### **Stage 1 Masked Spin Transformer**

自旋输入 + MASK时间

64维 Token Embedding

**Transformer Block 1**

4 heads

Dense Attention · 2D RoPE · MLP

**Transformer Block 2**

4 heads

Dense Attention · 2D RoPE · MLP

**Transformer Block 3**

4 heads

Dense Attention · 2D RoPE · MLP

**Transformer Block 4**

4 heads

Dense Attention · 2D RoPE · MLP

两分类输出 Head

\\(p\_\theta(-1\mid X_t),\\;p\_\theta(+1\mid X_t)\\)

参数量

# **204,672**

RoPE base

# **10000**

| 参数                   | 固定值   |
| -------------------- | ----- |
| Transformer layers   | 4     |
| Embedding dimension  | 64    |
| Attention heads      | 4     |
| Head dimension       | 16    |
| MLP hidden dimension | 256   |
| Dropout              | 0.05  |
| Bias                 | True  |
| RoPE base            | 10000 |
| 训练 \\(\lambda\\)     | 1     |
| 验证 \\(\lambda\\)     | 1     |
| 生成 \\(\lambda\\)     | 1     |

不引入 EMA、额外时间覆盖、对称性损失或新的模型结构。

# **3. 训练过程**

## **3.1 训练预算分配**

每个 optimizer update 包含两个 microbatch。

训练尺寸严格按照原始代码轮换。

### **Stage 1 的训练尺寸循环**

Update 1

W32

Batch 4

W48

Batch 2

更新θ

Update 2

W64

Batch 1

W32

Batch 4

更新θ

Update 3

W48

Batch 2

W64

Batch 1

更新θ

Update 4

W32

Batch 4

W48

Batch 2

更新θ

原始代码按microbatch索引进行循环，而不是每次随机选择尺寸。

50,000次更新结束后，理论训练材料数量为：

| 尺寸  | Microbatches | Batch size | 累计训练窗口  |
| --- | ------------ | ---------- | ------- |
| W32 | 33,334       | 4          | 133,336 |
| W48 | 33,333       | 2          | 66,666  |
| W64 | 33,333       | 1          | 33,333  |
| 合计  | 100,000      | —          | 233,335 |

这些是累计抽取的训练窗口，不是独立 MC 样本数量。

相较 Bridge C，原有三个尺寸的 microbatch 训练覆盖增加约66.7%。

## **3.2 损失函数**

完全采用原版 sampled-t NELBO。

\\[ t\sim U(0.2,1), \qquad m_i\sim\operatorname{Bernoulli}(t). \\]

损失为：

\\[ \boxed{ \mathcal L(\theta) = -\frac1{BN} \sum\_{b=1}^{B}\frac1{t_b} \sum\_{i=1}^{N} m\_{bi}\log p\_\theta(s\_{bi}\mid X\_{t_b},t_b) } \\]

特别强调：

- 不强制加入全 MASK 样本。
- 不增加 sparse observation 训练。
- 不使用 paired-flip batch。
- 不加入磁化损失或关联函数损失。

这些方法以后可以单独研究，但本轮目标是复现，不是改进。

## **3.3 优化器**

| 参数                  | 固定值           |
| ------------------- | ------------- |
| Optimizer           | AdamW         |
| Peak learning rate  | \\(10^{-4}\\) |
| Final learning rate | \\(10^{-5}\\) |
| Warmup              | 1000 updates  |
| 学习率衰减               | Cosine        |
| Betas               | (0.9, 0.95)   |
| Weight decay        | 0.01          |
| Gradient clipping   | 1.0           |
| 训练精度                | BF16 autocast |
| 梯度累积                | 2             |
| Training seed       | 271829        |
| 总更新次数               | 50,000        |

### **固定学习率日程**

根据原始配置计算的学习率曲线。

# **4. 验证与 checkpoint 选择**

这是本轮特别需要严格执行的部分。

## **4.1 完整恢复 Stage 1 验证机制**

每个尺寸固定128张验证父场裁剪，每张分别接受四种 MASK 概率：

\\[ t\in\\{0.3,0.5,0.7,0.9\\}. \\]

| 验证参数           | 设置                  |
| -------------- | ------------------- |
| 验证间隔           | 500 updates         |
| 验证尺寸           | W32/48/64           |
| 每尺寸父场裁剪数       | 128                 |
| MASK概率档数       | 4                   |
| 验证坐标乘数         | **1.0**             |
| 主验证指标          | 原版 validation NELBO |
| 验证数据及MASK      | 训练前冻结               |
| Early stopping | 不使用                 |

不得重新定义验证损失的聚合方式，要直接沿用合作者原始 `_masked_validation()` 实现。

每次验证后，如果损失低于历史最小值，就更新 `checkpoint_best.pt`。

## **4.2 必须保留的权重**

| 文件                    | 用途     |
| --------------------- | ------ |
| `checkpoint_best.pt`  | 正式主评价  |
| `checkpoint_46500.pt` | 历史对齐诊断 |
| `checkpoint_final.pt` | 训练终点诊断 |

注意：Best checkpoint 未必出现在46,500步。

我们必须复现的是合作者的**模型选择规则**，而不是强行要求本轮最优权重也出现在同一个训练步数。

# **5. 加入低成本监控，但不改变训练**

我们此前最缺乏的是对磁化偏置形成过程的认识。

因此本轮每500步额外检查三个尺寸的全 MASK 概率：

\\[ p\_{\theta,k,W} = \frac1{W^2} \sum_i p\_{\theta_k}(s_i=+1\mid X\_{\mathrm{allmask}},t=1). \\]

理论值为0.5。

### **需要输出的训练监控图**

Training / Validation NELBO

All-MASK p(+1)

Single-spin response error

预先确定绘图内容，不预设实验结果。

| 监控项目                        | 频率             |
| --------------------------- | -------------- |
| Training loss、gradient norm | 每100步记录        |
| 原始 validation NELBO         | 每500步          |
| W32/48/64 全MASK概率           | 每500步          |
| 单自旋条件响应                     | 每10,000步       |
| 关键权重                        | 46.5k、Best、50k |

额外诊断必须在 `eval()` 和 `inference_mode()` 下执行，保护并恢复训练随机数状态、模型模式，不能改变训练数据流、Dropout 随机流或优化器状态。

诊断指标不参与 checkpoint 选择。

# **6. 正式生成评价**

## **6.1 主评价使用 Best checkpoint**

这一部分完全复制合作者成功的 Stage 1 生成协议。

| 参数               | 设置                  |
| ---------------- | ------------------- |
| 生成尺寸             | W32、W48、W64         |
| 每尺寸生成数量          | **1024张**           |
| Sampling repeats | 4                   |
| 每个sampling seed  | 256张                |
| 采样器              | Absorbing diffusion |
| 采样步数             | 64                  |
| Temperature      | 1.0                 |
| 时间日程             | 原始 cosine           |
| 输出对称化            | 无                   |
| MC纠正             | 无                   |
| 生成batch size     | W32/48/64分别8/4/2    |

特别注意：我核查了实际采样器源码，合作者使用的是

\\[ \boxed{ t_j=\cos\left(\frac{\pi j}{2S}\right), \quad S=64 } \\]

而不是 ISM G 实验使用的 cosine-squared。

### **两种采样日程的区别**

Stage 1：cosine

ISM G：cosine²

不能混用两个仓库的采样器。

## **6.2 原始 sampling seeds**

直接使用原版 seed 规则：

\\[ \text{seed}\_{W,k} =271829+10000+W+1000003k, \\]

其中 \\(k=0,1,2,3\\)。

| 尺寸  | Seed 1 | Seed 2  | Seed 3  | Seed 4  |
| --- | ------ | ------- | ------- | ------- |
| W32 | 281861 | 1281864 | 2281867 | 3281870 |
| W48 | 281877 | 1281880 | 2281883 | 3281886 |
| W64 | 281893 | 1281896 | 2281899 | 3281902 |

这能够减少不必要的采样协议差异。

## **6.3 额外 checkpoint 评价**

为了控制成本，46.5k 和50k 首先只评价最重要的 W64，各生成256张。

| 权重        | W32  | W48  | W64  | 证据用途 |
| --------- | ---- | ---- | ---- | ---- |
| Best      | 1024 | 1024 | 1024 | 正式复现 |
| 46.5k     | —    | —    | 256  | 历史对齐 |
| Final 50k | —    | —    | 256  | 终点诊断 |

总计最多3584张生成构型。如果 Best 恰好是46.5k，则直接复用已有样本，不重复计算。

额外 checkpoint 与 Best 的首个256张采样重复进行同口径比较，固定相同 seed、batch size 和完整1024张 MC 参考。不能因生成数量减少而改变 MC 参考样本数量。

# **7. MC 评价协议**

这一点也要恢复原版，而不是继续使用 Bridge 的评价配置。

合作者原始 Stage 1 的测试父场共有四条独立链，代码实际将其拆分为两组。

**2048张 Test MC 父场**

4条独立Wolff链

**Chain 0 / 1**

# **1024张**

主要MC参考

**Chain 2 / 3**

# **1024张**

Independent MC

Independent MC用于估计MC-vs-MC自然误差基线。不同链相互独立，但链内保存样本仍可能存在自相关。

需要保留原版 patch-shuffle 负控制，每个尺寸重复8次，tile size 分别为8、12、16。

# **8. 评价指标与成功标准**

## **8.1 正式主评价指标**

严格沿用合作者原版工程门槛，不增加新的通过条件。

| 指标                   | 通过门槛  |
| -------------------- | ----- |
| 原始 \\(G(r)\\) 相对误差   | ≤10%  |
| 连通 \\(G_c(r)\\) 相对误差 | ≤12%  |
| 有符号磁化 Wasserstein-1  | ≤0.10 |
| 绝对磁化 Wasserstein-1   | ≤0.10 |
| 能量 Wasserstein-1     | ≤0.10 |
| Binder绝对误差           | ≤0.08 |
| 轴向关联误差               | ≤15%  |
| 对角关联误差               | ≤15%  |

此外，原始 \\(G\\) 与连通 \\(G_c\\) 均必须优于 patch-shuffle 负控制的中位误差。这是原版源码中实际执行的额外门槛，不能遗漏。

主评价距离区间：

| 尺寸  | 主评价距离 | 补充远程评价 |
| --- | ----- | ------ |
| W32 | 2–8   | 9–16   |
| W48 | 2–12  | 13–24  |
| W64 | 2–16  | 17–32  |

远程评价用于增加物理解释力，不追溯性加入原版门槛。

## **8.2 历史结果对照**

下面这些是本轮需要尽量恢复的历史水平，而不仅仅是宽松的工程通过条件。

| 指标              | 历史W32   | 历史W48   | 历史W64   |
| --------------- | ------- | ------- | ------- |
| 原始 \\(G\\) 误差   | 1.94%   | 3.80%   | 4.04%   |
| 连通 \\(G_c\\) 误差 | 1.98%   | 3.85%   | 3.93%   |
| 磁化 \\(W_1\\)    | 0.04552 | 0.03842 | 0.02016 |
| 绝对磁化 \\(W_1\\)  | 0.04386 | 0.03821 | 0.00807 |
| 能量 \\(W_1\\)    | 0.01205 | 0.01573 | 0.02273 |
| Binder误差        | 0.04402 | 0.03883 | 0.00616 |

我建议额外预先定义一个更有实际意义的 W64 强复现标准：

\\[ \begin{cases} \operatorname{Err}(G)\leq6.5\\%,\\\ \operatorname{Err}(G_c)\leq6.5\\%,\\\ W_1(M)\leq0.05. \end{cases} \\]

这是我提出的补充筛查标准，参考了历史四个采样 seed 的表现，并非合作者原版门槛，也不代表正式统计等效检验。

# **9. 必须绘制的结果图**

本轮报告必须以真实 MC 曲线和真实生成数据为核心，不只展示误差表格。

## **图1：三种尺寸的双对数关联函数**

### **Stage 1 Replication — Correlation Functions**

Raw G(r)

Connected Gc(r)

MC reference

Independent MC

Stage 1 Replication

正式结果图的排版模板，采用真实MC作为黑色参考曲线。

具体要求：双对数坐标，绘制至 \\(W/2\\)，标记 \\(W/4\\) 的主评价边界，添加 \\(Ar^{-1/4}\\) 理论斜率参考，保留真实 MC 有限尺寸弯曲，不强制将 MC 拟合为直线。遇到非正连通关联时额外绘制线性坐标图。

参考合作者的[原版 W64 关联图](https://github.com/zdacongming-glitch/Hackathon-3/blob/main/results/stage1_baseline_64step/figures/correlation_W64.png?utm_source=chatgpt.com)。

## **图2：磁化与能量分布**

Signed magnetization M

Absolute magnetization |M|

Energy density

Magnetization ECDF

## **图3：checkpoint 敏感性**

比较46.5k、Best、50k的 W64 原始关联、连通关联、磁化分布及全 MASK 预测。

## **图4：真实构型展示**

每个尺寸展示预先固定索引的 MC 样本和模型生成样本，不根据生成质量挑选好看的图片。

## **图5：条件响应曲线**

绘制：

\\[ D\_\theta(r)= p\_\theta(s_i=+1\mid s_j=+1) - p\_\theta(s_i=+1\mid s_j=-1) \\]

与真实 MC 的关联响应对照。

同时报告两种条件概率之和偏离1的程度，以免响应差值正确却掩盖整体方向偏置。

# **10. 具体执行流程与算力预算**

上一次 Bridge 的完整流程实际耗时约53分钟。这次最大训练尺寸减至 W64，但正式生成样本数量增加，因此不能直接照搬之前的耗时估计。

我建议设置**单张 RTX 4090、总预算2小时**，先进行实际吞吐预检。若保守预算预测超过上限，应如实报告并调整资源授权，而不是擅自减少50,000次训练更新或1024张正式评价样本。

### **执行检查清单**

**P0 · 源码和数据检查**

锁定commit、配置、父场SHA256、链划分及环境

**P1 · 预检**

确认训练forward/backward、采样器及实际吞吐

**P2 · 正式训练**

全新初始化，严格完成50,000次optimizer updates

**P3 · 主生成评价**

Best checkpoint，W32/48/64各1024张

**P4 · 补充评价**

46.5k与50k，各256张W64

**P5 · 独立复核**

根据原始生成数组重新计算统计量

**P6 · 报告归档**

中文报告、双对数图、完整数据及全部关键权重

## **推荐的实现方式**

不要重新编写训练器，而是直接调用合作者的原始入口。

```
python scripts/run_stage1.py \
    --config configs/stage1_replication_20261203.json \
    --require-gate
```

新配置从原版 `run_config.json` 复制，只改变输出目录等必要的运行路径。原始 \\(\lambda=1\\) 默认行为保持不变。

允许添加最小化的 checkpoint 保存与只读诊断封装，但不得替换 `_train()`。

对于补充 checkpoint，使用原有 `--checkpoint` 接口或调用原始冻结采样和评价函数。不同权重的评价必须保存到独立目录，防止覆盖正式结果。若使用256张的补充评价，需要专门保证完整1024张 MC 参考不被原版接口自动缩减。

# **11. 如何根据实验结果决定下一步？**

**Stage 1 Replication**

结果 A：Best、46.5k、50k 均表现良好

支持原版训练配方在本次复现中有效，且对所检验的checkpoint较稳定。

**直接进入多λ训练对照。**

结果 B：Best表现良好，但50k明显退化

表明checkpoint敏感性值得关注。

**后续两组统一采用原版Best验证选择规则，同时报告固定终点结果。**

结果 C：所有checkpoint均存在严重偏置

原版历史成功结果未能在本次复现中恢复。

**优先取得合作者历史权重、父场哈希和环境记录，检查随机性及实现版本差异，不继续盲目修改模型。**

无论哪种结果，都不允许根据测试集表现临时挑选最佳权重、延长训练直至通过或删除不利结果。

# **12. GitHub 最终交付要求**

建议目录为：

```
results/stage1_replication_20261203/
├── README.md
├── REPORT_ZH.md
├── SPEC_ZH.md
├── configs/
├── manifests/
├── training/
│   ├── checkpoint_best.pt
│   ├── checkpoint_46500.pt
│   ├── checkpoint_final.pt
│   └── training_history.csv
├── diagnostics/
├── evaluation/
│   ├── baseline_summary.csv
│   ├── sampling_seed_metrics.csv
│   └── checkpoint_comparison.csv
├── figures/
├── raw_samples/
└── audit/
```

保留全部正式生成数组、MC参考裁剪、父场及模型权重哈希、训练日志、随机种子和独立复核记录。

报告必须明确区分历史结果、本轮复现结果、额外诊断以及尚未验证的机制解释。

# **13. 本轮实验之后，真正进入主线**

**S1-R 原版复现**

W32/48/64 · Base10000 · 固定λ=1

**Fixed**

\\[ \lambda=1 \\]

复用本轮基线

**Multiscale**

\\[ \lambda\in[0.3,3] \\]

新增多乘数训练

**统一 λ=1，冻结权重外推**

**W64**

训练内

**W96**

未见尺寸

**W128**

未见尺寸

**正式检验老师的核心构想**

多乘数训练是否能够提高临界长程依赖的尺度泛化能力？

## **原始资料依据**

| 资料      | 来源                                                                                                                                                                                                 |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 原版实验报告  | [Stage 1 README](https://github.com/zdacongming-glitch/Hackathon-3/blob/75294f8e5c29f882c718e4f6d2bb69db34c305cf/results/stage1_baseline_64step/README.md?utm_source=chatgpt.com)                  |
| 正式训练配置  | [run_config.json](https://github.com/zdacongming-glitch/Hackathon-3/blob/75294f8e5c29f882c718e4f6d2bb69db34c305cf/results/stage1_baseline_64step/run_config.json?utm_source=chatgpt.com)           |
| 训练与评价实现 | [stage1_pipeline.py](https://github.com/zdacongming-glitch/Hackathon-3/blob/75294f8e5c29f882c718e4f6d2bb69db34c305cf/src/critical_ising/stage1_pipeline.py?utm_source=chatgpt.com)                 |
| 采样器     | [masked_generation.py](https://github.com/zdacongming-glitch/Hackathon-3/blob/75294f8e5c29f882c718e4f6d2bb69db34c305cf/src/critical_ising/masked_generation.py?utm_source=chatgpt.com)             |
| 历史结果    | [baseline_summary.csv](https://github.com/zdacongming-glitch/Hackathon-3/blob/75294f8e5c29f882c718e4f6d2bb69db34c305cf/results/stage1_baseline_64step/baseline_summary.csv?utm_source=chatgpt.com) |

**我希望这成为我们最后一次专门建立基础训练基线的实验。**

本轮只新增一个训练模型，而且它可以直接充当之后多 \\(\lambda\\) 实验的固定乘数对照，不会浪费计算资源。当前方案的主要限制是历史原始权重与父场哈希尚未取得，而且单个训练 seed 无法建立跨初始化的可靠性；这些限制必须在报告中保留，而不能用四个 sampling seeds 代替独立训练重复。

最重要的是，不要再次偏离原版方法。先确认 Stage 1 的成功能够复现，然后直接研究多乘数训练、尺度外推、Attention 衰减与 Looped Transformer。