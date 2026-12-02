# Q0 数据实现与接口审查

本记录是正式实验启动前的实现验证，不是 L512 数据质量报告，也不代表正式训练已经运行。

## 本地测试

```powershell
python -m pytest q0_w96_l1_medium_early20/tests/test_data.py -q --basetemp=D:\ISM\tmp\q0_data_tests_20261202_audit --junitxml=q0_w96_l1_medium_early20/verification/data_local_pytest.xml
```

结果：**11 passed、1 skipped，2.03 秒**。机器可读记录见 `data_local_pytest.xml`；源码哈希、环境版本、派生种子与接口审查结论见 `data_implementation_audit.json`。

唯一跳过的是冻结评价 bank 的 Torch 集成检查：本地没有 Torch。该项应在服务器环境运行。测试中的上游 Wolff 调用仅为 L8、16 场的单元实例，未生成正式 L512 父场。

本地 NumPy 1.24.3、Numba 0.57.1 低于仓库声明的 NumPy ≥1.26、Numba ≥0.59；这些通过结果用于组件验证。正式环境须保存实际 Python、NumPy、SciPy、Numba、Torch、CUDA 版本并运行完整测试。`requirements-stage0.txt` 不包含 Torch；上游 `pyproject.toml` 的 `stage1` 可选依赖声明为 `torch>=2.13.0`，本审查没有修改该声明。

## 固定规格与接口

- 基础 commit 为 `75294f8e5c29f882c718e4f6d2bb69db34c305cf`，主 seed 为 `271829`。
- Train / validation / test 分别为 8 / 4 / 4 条 L512 链，每链 512 场，总数为 4096 / 2048 / 2048；base seed 分别为 2026080101 / 2026080102 / 2026080103。
- 三份原 expanded 配置保持固定 beta、适应、pilot、burn-in 和生产间隔。链 seed 沿用 `SeedSequence([base_seed, 0, 512, chain])`；16 个派生 seed 互异。直接调用原 Wolff，不改生产阶段固定 cluster-step 间隔。
- `runner.prepare` 传递 `run_dir`、原仓库根目录、`seed_manifest` 及 Unix 截止秒，参数与 `data.prepare` 一致。验证 bank 使用 `seed_manifest['streams']['validation']` 派生私有随机流。
- `load_sources` 返回 train / val / test 的 `ParentSource` 列表。它验证完成状态、通过的质量证据、文件哈希、冻结 banks、链数、链 seed、每链样本数和边长。`TrainingEngine` 再次要求 8 条训练链且每链 512 场、L512，并由原 `ParentPool` 读取全部 4096 个训练父场；训练池不选子集。
- 模型 checkpoint 保存父场身份和文件 hash，恢复时重新验证。`common.identity` 绑定配置、源码、数据 manifest 与 seed manifest；`initialize_run` 不重置已有 runtime budget。

## 质量门槛与数据证据

在调用原 IAT 前拒绝非法自旋、完全不变的构型链，以及 E、|M|、M²、M⁴、Smin 中任一完全恒定或非有限的序列，避免原常量序列回退产生虚假大 ESS。每链和聚合统计复用原函数；流式聚合与原整池统计的数值一致性已有测试。

训练 ESS 门槛固定为各链五慢变量最小 ESS 的和 ≥1000。原 hard checks 和 research-quality warnings **全部阻断**，没有默认 warning waiver，也没有自动换 seed、延长链或降低门槛的路径。正式数据如果被拒绝，应审查保存的质量证据，而不是自动放行。

完成链保存原始自旋、sampler 参数、慢变量序列、物理统计、局部 Gibbs、完成标记、配置 hash、文件 hash 和原始自旋 hash。跨 split 检查来源身份、seed 隔离，并拒绝完整自旋数组重复。验证与测试 bank 保存父链、父场 ordinal、裁剪坐标、增强和翻转信息；物理参考每父场只取一次固定裁剪，不做增强，`g_max` 来自完整 L512 父链的五慢变量。

## 截止与恢复边界

运行 deadline 会终止在途 worker，保留完成链及未完成尝试身份；未完成的 Numba 内部 RNG 无法中间态恢复，后续只能按原 seed 从该链起点重做。已完成链、数据和 bank 不被覆盖。NPZ 恢复同时比较键、dtype 和数组值，保留原文件和原 hash。

单次 `ParentPool.fixed_evaluation_crops` 内部没有逐裁剪 deadline 检查；数据模块在操作边界检查，服务器 supervisor 对整个进程组执行绝对 10 小时上限。正式启动前的 CPU 单元测试不覆盖 Linux supervisor 的真实信号和 CUDA 行为，服务器集成验证仍必需。

## 待服务器确认

运行完整测试，确认冻结 bank 的私有 Torch RNG、65 个目标任务、平衡 16 / 32 个条件裁剪、固定参考裁剪与 provenance。随后仅在实际 L512 数据的全部质量门槛通过后进入 GPU 预检；本记录不能替代正式数据质量报告或预算可行性结论。
