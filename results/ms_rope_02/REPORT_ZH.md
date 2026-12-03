# MS-RoPE-02：多尺度 RoPE 外推确认性实验

新增两个训练seed的主要外推收益判定：**通过**。原始生成的训练内能力：**未通过**。W96完整质量：Raw **未通过**，Sym **未通过**。

这些是不同的预先声明结论，不能用其中一项替代另一项。只有271830和271831参与确认；271829属于发现性实例，在新MC上重评仍不能变为独立确认实例。

## 1. 设计与物理目标

新增两对F/M模型，共4次从零训练，每个模型50,000次优化更新。训练材料、冻结验证裁剪/MASK、模型结构、NELBO及优化器不变；唯一训练变量是固定λ=1或28档λ=0.3–3.0。Best由原始λ=1验证NELBO最小值确定，Final为固定50k。

新测试父场为L512临界Wolff构型，主要参考和独立控制各4条链×512张。五个窗口宽度使用相同父场身份，各宽度裁剪位置预先固定。评价对象是有限L512父场的开放窗口分布与context-size外推，不能解释为已经精确生成周期W96系统或所有未见物理距离。

主要终点为W96的r=25–48原始关联相对L2误差。两个新增Best Raw配对均须满足相对下降≥20%、绝对下降≥0.02、配对95%区间上界<0及主区间误差增加≤0.02。20%和0.02是点估计门槛；区间条件支持改善，不等于以95%置信度证明改善超过这两个幅度。

## 2. 新增训练实例的确认结果

| 训练seed | F远区间误差 | M远区间误差 | 相对下降 | 绝对下降 | Δ(M−F) 95%区间 |
| --- | --- | --- | --- | --- | --- |
| 271830 | 49.13% | 12.27% | 75.03% | 36.87 pp | [-0.4429, -0.2981] |
| 271831 | 81.94% | 64.70% | 21.05% | 17.25 pp | [-0.2476, -0.0988] |

每个seed的区间在固定权重条件下计算。两个新增seed通过同一个判据的合取，避免把sampling repeats或bootstrap次数伪装成训练重复。

| 训练seed | 相对幅度 | 绝对幅度 | 区间上界<0 | 主区间保护 | 最终判定 |
| --- | --- | --- | --- | --- | --- |
| 271830 | 通过 | 通过 | 通过 | 通过 | 通过 |
| 271831 | 通过 | 通过 | 通过 | 通过 | 通过 |

## 3. 发现性实例及跨seed描述

| 训练seed | F远区间误差 | M远区间误差 | 相对下降 | 绝对下降 | Δ(M−F) 95%区间 |
| --- | --- | --- | --- | --- | --- |
| 271829 | 46.20% | 3.42% | 92.59% | 42.77 pp | [-0.5001, -0.3296] |

W64：新增两对Δ远区间均值=0.0092，训练实例间样本标准差=0.2541；冻结权重共同MC区间=[-0.0179, 0.0551]。含发现性实例的三对描述均值=-0.0052、标准差=0.1814。

W96：新增两对Δ远区间均值=-0.2706，训练实例间样本标准差=0.1387；冻结权重共同MC区间=[-0.3223, -0.2216]。含发现性实例的三对描述均值=-0.3230、标准差=0.1336。

W128：新增两对Δ远区间均值=-0.6550，训练实例间样本标准差=0.2886；冻结权重共同MC区间=[-0.7069, -0.6109]。含发现性实例的三对描述均值=-0.7374、标准差=0.2490。

三对描述均值不能替代新增两对确认结果。只有两个新增训练实例，无法精确估计训练seed总体不确定性；本报告不把冻结权重区间称作训练总体区间。

## 4. Raw与精确对称化的完整质量

Sym使用每张原始构型x及−x各半权重的经验混合；生成样本、MC参考和独立负控制都按相同规则处理。它是公平全局符号随机化后分布的精确经验期望，不是另一次有限随机符号输出。有效样本仍是原来的native batch，不增加一倍。另存的raw_samples_sym实际随机符号数组用于展示采样方法，独立符号重放已审计；有限实际输出的均值不必恰为0，其有符号指标不冒充本报告的精确混合指标。

原始G、|M|、M²、M⁴、能量和Binder完全不变；Sym均值M=0，连通G等于原始G，Sym有符号W1等于原始绝对磁化W1。Raw仍使用未经对称化的MC。两类判定分别公开，不追溯修改MS-RoPE-01结论。

| 训练seed | W32 Raw | W48 Raw | W64 Raw | W96 Raw完整 | W96 Sym完整 |
| --- | --- | --- | --- | --- | --- |
| 271830 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |
| 271831 | 未通过 | 未通过 | 未通过 | 未通过 | 未通过 |

### Seed 271830：W96完整门槛

| 指标 | 阈值 | Raw | Sym |
| --- | --- | --- | --- |
| G_raw_main_relative_error | 0.1000 | 0.0762 | 0.0762 |
| G_connected_main_relative_error | 0.1200 | 0.0137 | 0.0762 |
| W1_M | 0.1000 | 0.1895 | 0.0359 |
| W1_abs_M | 0.1000 | 0.0359 | 0.0359 |
| W1_energy | 0.1000 | 0.0455 | 0.0455 |
| abs_delta_Binder | 0.0800 | 0.0158 | 0.0158 |
| G_axis_main_relative_error | 0.1500 | 0.0751 | 0.0751 |
| G_diagonal_main_relative_error | 0.1500 | 0.0802 | 0.0802 |
| 严格优于patch G_raw_main_relative_error | 各模式独立负控制中位数 | 0.0762 < 0.0978 | 0.0762 < 0.0978 |
| 严格优于patch G_connected_main_relative_error | 各模式独立负控制中位数 | 0.0137 < 0.0984 | 0.0762 < 0.0978 |
| G_raw_far_relative_error | 0.1000 | 0.1227 | 0.1227 |

### Seed 271831：W96完整门槛

| 指标 | 阈值 | Raw | Sym |
| --- | --- | --- | --- |
| G_raw_main_relative_error | 0.1000 | 0.3576 | 0.3576 |
| G_connected_main_relative_error | 0.1200 | 0.2093 | 0.3576 |
| W1_M | 0.1000 | 0.4689 | 0.1731 |
| W1_abs_M | 0.1000 | 0.1731 | 0.1731 |
| W1_energy | 0.1000 | 0.0300 | 0.0300 |
| abs_delta_Binder | 0.0800 | 0.0529 | 0.0529 |
| G_axis_main_relative_error | 0.1500 | 0.3537 | 0.3537 |
| G_diagonal_main_relative_error | 0.1500 | 0.4247 | 0.4247 |
| 严格优于patch G_raw_main_relative_error | 各模式独立负控制中位数 | 0.3576 < 0.0978 | 0.3576 < 0.0978 |
| 严格优于patch G_connected_main_relative_error | 各模式独立负控制中位数 | 0.2093 < 0.0984 | 0.3576 < 0.0978 |
| G_raw_far_relative_error | 0.1000 | 0.6470 | 0.6470 |

## 5. 最近邻与能量代价

| seed | 宽度 | F轴向r=1相对误差 | M轴向r=1相对误差 | F能量均值相对误差 | M能量均值相对误差 |
| --- | --- | --- | --- | --- | --- |
| 271829 | 64 | 2.41% | 1.99% | 2.41% | 1.99% |
| 271829 | 96 | 2.17% | 3.58% | 2.17% | 3.58% |
| 271829 | 128 | 0.88% | 5.03% | 0.88% | 5.03% |
| 271830 | 64 | 3.08% | 1.98% | 3.08% | 1.98% |
| 271830 | 96 | 1.77% | 3.05% | 1.77% | 3.05% |
| 271830 | 128 | 0.43% | 3.93% | 0.43% | 3.93% |
| 271831 | 64 | 0.61% | 1.38% | 0.61% | 1.38% |
| 271831 | 96 | 2.45% | 0.00% | 2.45% | 0.00% |
| 271831 | 128 | 5.79% | 1.33% | 5.79% | 1.33% |

最近邻使用轴向分量距离1，并分别保留水平、垂直相关。径向四舍五入的r=1箱还包含对角点对，因此不把径向r=1误当纯最近邻。能量采用开放水平键均值与垂直键均值的负和，全同向构型为−2；轴向最近邻均值与−能量/2一致。不能因长程主终点改善而省略局部代价。

| seed | 宽度 | F水平1 | F垂直1 | M水平1 | M垂直1 | MC水平1 | MC垂直1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 271829 | 64 | 0.6912 | 0.6915 | 0.6950 | 0.6936 | 0.7083 | 0.7085 |
| 271829 | 96 | 0.6925 | 0.6927 | 0.6839 | 0.6815 | 0.7081 | 0.7080 |
| 271829 | 128 | 0.7016 | 0.7020 | 0.6739 | 0.6710 | 0.7080 | 0.7080 |
| 271830 | 64 | 0.6866 | 0.6866 | 0.6952 | 0.6935 | 0.7083 | 0.7085 |
| 271830 | 96 | 0.6958 | 0.6951 | 0.6871 | 0.6857 | 0.7081 | 0.7080 |
| 271830 | 128 | 0.7112 | 0.7109 | 0.6810 | 0.6795 | 0.7080 | 0.7080 |
| 271831 | 64 | 0.7035 | 0.7047 | 0.6987 | 0.6986 | 0.7083 | 0.7085 |
| 271831 | 96 | 0.7251 | 0.7257 | 0.7079 | 0.7081 | 0.7081 | 0.7080 |
| 271831 | 128 | 0.7486 | 0.7495 | 0.7175 | 0.7174 | 0.7080 | 0.7080 |

## 6. Best / Final敏感性

固定终点比较使用与Best匹配的256张前缀：W64为repeat0全部256张；W96/128为四个repeat各前64张。四臂Best-prefix F/M及Final F/M共享生成重抽样和MC重抽样。下表中差异中的差异为(M−F)Final−(M−F)Best-prefix。

| seed | 宽度 | Best-prefix Δfar | Final Δfar | 差异中的差异 | 交互95%区间 |
| --- | --- | --- | --- | --- | --- |
| 271829 | 64 | -0.0739 | 0.0643 | 0.1381 | [-0.0328, 0.2095] |
| 271829 | 96 | -0.4245 | -0.6100 | -0.1856 | [-0.3207, -0.0647] |
| 271829 | 128 | -0.8864 | -1.0455 | -0.1591 | [-0.2710, -0.0216] |
| 271830 | 64 | -0.1645 | -0.0294 | 0.1351 | [0.0209, 0.2020] |
| 271830 | 96 | -0.3886 | -0.3396 | 0.0490 | [-0.0994, 0.2211] |
| 271830 | 128 | -0.7647 | -0.6120 | 0.1527 | [0.0262, 0.2825] |
| 271831 | 64 | 0.2120 | 0.1448 | -0.0673 | [-0.0964, 0.0086] |
| 271831 | 96 | -0.2148 | -0.2842 | -0.0694 | [-0.1021, -0.0363] |
| 271831 | 128 | -0.4564 | -0.4891 | -0.0328 | [-0.0563, -0.0103] |

## 7. 冻结权重的Position Interpolation辅助诊断

仅使用旧seed271829的Best权重；λPI=63/(W−1)，每条件四个repeat各64张，与λ=1的Best前缀配对。它不参与确认判据，也不能把位置插值的观察性改善直接解释为Attention机制的因果证据。

| 宽度 | F PI−λ1 Δfar | 95%区间 | M PI−λ1 Δfar | 95%区间 |
| --- | --- | --- | --- | --- |
| 96 | -0.0956 | [-0.1637, -0.0302] | 0.0477 | [-0.0457, 0.0810] |
| 128 | -0.0875 | [-0.1675, -0.0048] | 0.0020 | [-0.0403, 0.0477] |

## 8. 不确定性、负控制与数值审计

每个宽度/比较使用2000次配对bootstrap。生成在固定sampling repeat内整批重抽样native batches，不把batch内部自旋图或半权重反向副本当作独立单位。各训练seed使用独立生成抽样，所有seed、Best/Final/PI及宽度共享同一MC链内块抽样，保持共享参考造成的相关性。

MC保留原四条主链的身份与每链512张，使用循环移动块L=max(4,ceil(2 max(gmax)))。这估计固定链内不确定性，不估计MC链总体差异；不能代替Wolff生成阶段的热化、校准与原版ESS质量门槛。独立MC-vs-MC误差仅用于有限参考误差尺度，不改变预注册阈值。

负控制为独立四条MC链的8次patch shuffle，tile=W/4，每次均使用全部2048张。Raw/Sym各自的模型主区间raw/connected误差必须严格小于对应负控制中位数。

独立数值审计已通过：10个比较、20000个bootstrap draws。独立odd-padding real FFT、整数键积与独立Wasserstein质量积分重算原始数组；所有抽样身份、Raw/Sym标量、曲线区间、配对差值及判定均复核。

- [冻结分析协议](configs/analysis_protocol.json)
- [完整统计JSON](evaluation/statistics_summary.json)
- [配对比较CSV](evaluation/paired_comparison.csv)
- [独立数值审计](audit/numerical_audit.json)
- [MC质量与来源](manifests/mc_quality.json)

## 9. 七组科学图与可复用数据

### figure1a_raw_G

三个训练实例在共同新 MC 上的开放窗口关联；阴影为冻结权重的逐点95%区间，浅绿为远区间。271829属于发现性实例。非正值不能在双对数轴显示，数量与完整数值均保存；未截断数值文件。

![figure1a_raw_G](figures/figure1a_raw_G.png)

[PDF](figures/figure1a_raw_G.pdf) · [数值JSON](figures/numerics/figure1a_raw_G.json)

### figure1b_raw_connected

三个训练实例在共同新 MC 上的开放窗口关联；阴影为冻结权重的逐点95%区间，浅绿为远区间。271829属于发现性实例。非正值不能在双对数轴显示，数量与完整数值均保存；未截断数值文件。

![figure1b_raw_connected](figures/figure1b_raw_connected.png)

[PDF](figures/figure1b_raw_connected.pdf) · [数值JSON](figures/numerics/figure1b_raw_connected.json)

### figure1c_sym_connected

三个训练实例在共同新 MC 上的开放窗口关联；阴影为冻结权重的逐点95%区间，浅绿为远区间。271829属于发现性实例。非正值不能在双对数轴显示，数量与完整数值均保存；未截断数值文件。Sym两端采用精确半权重混合，因此其连通曲线等于原始关联。

![figure1c_sym_connected](figures/figure1c_sym_connected.png)

[PDF](figures/figure1c_sym_connected.pdf) · [数值JSON](figures/numerics/figure1c_sym_connected.json)

### figure2_seed_effects

远程误差差值，负值表示M改善。新增两对均值使用同一个MC重抽样，区间只包括冻结权重的生成与MC不确定性，不是训练seed总体置信区间。

![figure2_seed_effects](figures/figure2_seed_effects.png)

[PDF](figures/figure2_seed_effects.pdf) · [数值JSON](figures/numerics/figure2_seed_effects.json)

### figure3_raw_magnetization

Raw有符号磁化分布。Sym是每个原样本及其反向构型各半权重，MC亦相同处理；没有增加有效样本量。固定40个等宽区间，未挑选样本。

![figure3_raw_magnetization](figures/figure3_raw_magnetization.png)

[PDF](figures/figure3_raw_magnetization.pdf) · [数值JSON](figures/numerics/figure3_raw_magnetization.json)

### figure3_sym_magnetization

Sym有符号磁化分布。Sym是每个原样本及其反向构型各半权重，MC亦相同处理；没有增加有效样本量。固定40个等宽区间，未挑选样本。

![figure3_sym_magnetization](figures/figure3_sym_magnetization.png)

[PDF](figures/figure3_sym_magnetization.pdf) · [数值JSON](figures/numerics/figure3_sym_magnetization.json)

### figure4_even_observables

偶对称物理量及能量分布误差。829*为发现性seed；误差线为冻结权重区间。全局翻转对这些数值不产生改变，因此Raw/Sym不重复绘制。

![figure4_even_observables](figures/figure4_even_observables.png)

[PDF](figures/figure4_even_observables.pdf) · [数值JSON](figures/numerics/figure4_even_observables.json)

### figure5_checkpoint_sensitivity

相同256张抽样身份下的Best-prefix与Final50k比较。W64使用repeat0，W96/128使用四个repeat各前64张。不能将这幅图的Best-prefix与全量Best主分析混为一谈。

![figure5_checkpoint_sensitivity](figures/figure5_checkpoint_sensitivity.png)

[PDF](figures/figure5_checkpoint_sensitivity.pdf) · [数值JSON](figures/numerics/figure5_checkpoint_sensitivity.json)

### figure6_position_interpolation

旧seed271829的冻结Best权重辅助诊断，PI精确取63/(W−1)。λ=1基线使用相同四个repeat各64张前缀。此结果不参与确认性成功判定，也不能单独识别机制因果关系。

![figure6_position_interpolation](figures/figure6_position_interpolation.png)

[PDF](figures/figure6_position_interpolation.pdf) · [数值JSON](figures/numerics/figure6_position_interpolation.json)

### figure7_W96_configurations

W96真实MC与原始生成构型。每组固定展示保存顺序中的前两张，统一黑白色阶，不据视觉质量挑选。重复的MC列使用同一公共测试参考。

![figure7_W96_configurations](figures/figure7_W96_configurations.png)

[PDF](figures/figure7_W96_configurations.pdf) · [数值JSON](figures/numerics/figure7_W96_configurations.json)

### figure7_W128_configurations

W128真实MC与原始生成构型。每组固定展示保存顺序中的前两张，统一黑白色阶，不据视觉质量挑选。重复的MC列使用同一公共测试参考。

![figure7_W128_configurations](figures/figure7_W128_configurations.png)

[PDF](figures/figure7_W128_configurations.pdf) · [数值JSON](figures/numerics/figure7_W128_configurations.json)

## 10. 可支持的结论范围

本轮检验固定配方下两个新增训练实例能否重复主要收益，并在新MC父场上区分模型自主学到的Raw能力与利用精确Z₂对称性的最终采样能力。有限训练重复、共享训练父场、有限L512物理目标和模型选择仍限定推广范围。无论判定通过与否，全部指标与失败门槛均保留；后续Sparse、Looped或Attention干预需要独立研究。


## 数值预检说明

BF16生产后端在同一路径重复求梯度时也可能超过旧逐元素容差；预检保留了该事实和独立SDPA MATH路径的严格等价核验。MATH只用于隔离代码路径差异，正式优化循环未切换为MATH，权重选择规则没有因此改变。

- [隔离等价核验记录](preflight/training/F/lambda_one_equivalence.json)
