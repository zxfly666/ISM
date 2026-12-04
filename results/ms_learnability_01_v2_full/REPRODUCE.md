# MS-Learnability-01 V2 复现说明

在已有 MS-Capacity-01、MS-RoPE-02、S1-R 和 Q0-A 原始数据的单张 4090 服务器上，进入项目根目录。

```bash
export PYTHONPATH="mslearnability01/src:mscapacity01/src:msrope01/src:msrope02/src:msmechanism01/src:msmechanism02/src:s1r/src:bridge/src:q0b/src:q0_w96_l1_medium_early20/src:src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u -m mslearnability.runner --repo "$PWD" --root results/ms_learnability_01_v2 --spec mslearnability01/SPEC_ZH.md
```

P0 在不读取正式科学结果的前提下根据测时锁定预算等级。六小时从首次正式启动计时。同一目录重新启动时沿用原截止时间和已写入的分块。原始训练权重、数据和历史结果使用固定 SHA-256 清单核验。测试参考在续训分支全部固定后进入模型评价。各训练谱系的统计结果单独报告。

续训使用确定性 CUDA 后端。断点验收比对更新 1、30、31、32、60 的权重和 AdamW 状态指纹。BF16 的全层外围排除控制将封闭的核心计算打包到原生 W64 形状，以保留原生 RoPE 数值和注意力归约顺序。FP32 另通过在 W128 上执行显式 K/V 排除来核验等价性。
