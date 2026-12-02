# MS-RoPE-01 复现说明

完整归档包含每组生成样本、两套 MC 测试裁剪、训练与机制诊断、配对重抽样索引和 M 组的三份权重。用发布清单中的文件大小和 SHA-256 核对下载结果。源码归档保留运行时的原始文件字节，源码清单标明哪些文件在正式运行中绑定了哈希。

- [中文报告](REPORT_ZH.md) · [发布清单](PUBLICATION_MANIFEST.json) · [源码清单](SOURCE_MANIFEST.json)
- [执行环境](training/environment.json) · [运行配置](configs/multiscale.json) · [统计协议](configs/analysis_protocol.json)

## 从现有数据复核

统计和独立复核入口在源码归档内的 `msrope01/src/msrope/statistics.py` 和 `msrope01/src/msrope/audit.py`。每次生成重抽样记录整批样本索引，MC 记录链内块索引。两组模型共用这两套索引。每个比较的 `identity.json` 记录原始样本、统计协议和随机数种子。

训练内和 W96/W128 的 Best 比较位于 `evaluation/best/`。对应 256 张的 Best 前缀及 Final 50k 比较位于 `evaluation/sensitivity/`。机制记录中的 `arrays` 字段指向实际数值来源。每组绘图均可在 `figures/` 找到对应 PNG、PDF 和数值档。

- [主要数值](evaluation/statistics_summary.json) · [配对表](evaluation/paired_comparison.csv) · [独立复核](audit/numerical_audit.json)
- [机制记录](diagnostics/mechanisms.json) · [父场身份](manifests/parents.json)

## 重跑原实验

1. 将 `source_snapshot.tar.gz` 解压到新的源码根目录。使用 `training/environment.json` 记录的实际 BF16 CUDA 环境，上游项目的通用依赖锁也随源码归档提供。
2. 将固定 F 组的 S1-R 成品目录作为 `FIXED_RUN`。权重和样本哈希由 `configs/fixed_reference.json` 绑定。 [S1-R 固定提交](https://github.com/zxfly666/ISM/tree/fb55b85fa413128c401941871c68a70706a24722/results/stage1_replication_20261203)
3. 将带有父场原阵列、验证银行和训练证据的原始 Q0-A 运行目录作为 `SOURCE_RUN`。独立取得固定提交的 Q0-A 发布目录作为 `PINNED_ARCHIVE`。源校验依据 `manifests/data_manifest.json` 及固定发布哈希。原始 Q0-A 父场位于计算服务器，MS-RoPE-01 发布包含实际测试裁剪。 [Q0-A 固定提交](https://github.com/zxfly666/ISM/tree/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202)
4. 从源码根目录运行以下命令，`RUN` 指向空的输出目录。监督器设定 10,800 秒绝对预算，并在预检阶段核对设备、来源和预计耗时。

```sh
python msrope01/scripts/supervise.py \
  --run-dir "$RUN" \
  --fixed-run "$FIXED_RUN" \
  --source-run "$SOURCE_RUN" \
  --pinned-archive "$PINNED_ARCHIVE"
```

F 组复用 S1-R 权重及符合固定协议的样本，M 组从固定 seed 重新训练。运行前的固定验证银行和首次采样批次检查留在 `preflight/`。分层 Attention 重建与原生 SDPA 的对照测试随源码提供。
