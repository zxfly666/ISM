# 复现 MS-Continuation-Validation-01 Revision 2

在 Linux RTX 4090 环境中，从含源项目、上游发布归档和 V2 完整档的项目根目录运行。将本规格和 `mscont` 包放在根目录下的 `mscontinuation01/`。上游引用、数据身份、配对验收及统计口径见 [SPEC_ZH.md](SPEC_ZH.md)。

```bash
export PYTHONPATH="mscontinuation01:mslearnability01/src:mscapacity01/src:msrope01/src:msrope02/src:msmechanism01/src:msmechanism02/src:s1r/src:bridge/src:q0b/src:q0_w96_l1_medium_early20/src:src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u -m mscont.launch --repo "$PWD" \
  --root "$PWD/results/ms_continuation_validation_01" \
  --history "$PWD/results/ms_learnability_01_v2_full"
```

首条命令启动计算前请核对有效 CUDA 环境及历史归档身份。一次运行中的 EVAL 参考、权重和随机带都由锁文件验证。用同一命令继续已停止的运行时，已冻结的时钟、权重和已落盘身份仍然有效。原运行到期后的新复现实验使用新的结果目录。主报告、物理指标与图表均保存在结果目录中。
