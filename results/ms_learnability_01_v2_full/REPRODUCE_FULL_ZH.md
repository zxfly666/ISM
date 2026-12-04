# MS-Learnability-01 V2 完整档复现

在同一台 RTX 4090 上使用已审计的最低档目录和原始的固定模型及 MC 档案。完整档使用独立结果目录。以下命令可从上一个安全落盘点补跑。

```bash
export PYTHONPATH="mslearnability01/src:mscapacity01/src:msrope01/src:msrope02/src:msmechanism01/src:msmechanism02/src:s1r/src:bridge/src:q0b/src:q0_w96_l1_medium_early20/src:src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u mslearnability01/scripts/run_full.py --repo "$PWD" \
  --minimum results/ms_learnability_01_v2 --root results/ms_learnability_01_v2_full
```

`configs/budget_lock.json` 保存完整档样本数和更新数。`manifests/frozen_generation_reuse.json` 列出沿用的旧构型块及哈希。所有配对统计按完整档重新计算。六条训练从固定 Final 50k 重新开始，冻结的续训终点为 65k。所有臂完成后才开始 TEST 终评。完整档沿用最低档的训练谱系与 TEST 参考。冻结生成的配对身份有预定重叠，跨档位结果应按相关观测解读。
