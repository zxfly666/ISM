# MS-Mechanism-02 复现说明

完整实验使用冻结的 M‑271830 和 M‑271831 Best 检查点。权重、MC 构型与 E64/O64 的来源哈希在 `manifests/frozen_inputs.json`。其中 MC 前缀来自旧开发集独立链 2/3。

解压 `source_snapshot.tar.gz`，将 `PRIOR` 设为上一轮完整发布目录，并选择独立的运行目录 `RUN`。GPU 重放与生成使用单张 RTX 4090 和 BF16。

```bash
args=(--run-dir "$RUN" --prior-release "$PRIOR")
python msmechanism02/scripts/run_experiment.py freeze "${args[@]}"
python msmechanism02/scripts/run_experiment.py supervise-infer "${args[@]}"
python msmechanism02/scripts/run_experiment.py supervise-analyze "${args[@]}"
```

预检用存档中的模型前缀验证续跑能否逐格重放，再执行五组正式 MC 接管。每个位置在原日程首次揭示后保持锁定。真实 MC 前缀和生成后缀使用同一套揭示位置。条件探针使用接管后的原生余弦时间点。

原始自旋位于 `raw_samples/`，匹配 MC 的行号与链身份位于 `manifests/donors.npz`。生成子区域的分箱乘积和点对数、配对重抽样以及独立复核存于 `evaluation/` 和 `audit/`。

[上一轮固定发布](https://github.com/zxfly666/ISM/tree/cf9b5e7a45ee0b8a28eb756c11d8d5317f497e2a/results/ms_mechanism_01)
