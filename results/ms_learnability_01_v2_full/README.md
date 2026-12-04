# MS-Learnability-01 V2 完整档

两颗 Medium 种子各完成 C、H、S 三条 15,000 步续训。完整档纳入 5,632 张固定权重构型与 9,216 张独立 TEST 生成构型。H 和 S 均未达到预定的 W64 修复判据。S 在两颗种子上降低了远距条件误差，生成误差点估计仍高于匹配续训对照 C。

- [完整中文报告](FULL_RESULTS_ZH.md) · [流程自动报告](REPORT_ZH.md) · [正式方案](SPEC_ZH.md)
- [W64 原始关联函数双对数图](figures/14_repaired_W64_G_raw_loglog.png) · [主图清单](figures/manifest.json) · [补图图册](supplement/figures/INDEX.md)
- [独立物理审计](audit/physical_audit.json) · [判据评估](audit/decisions.json) · [最低档重叠审计](audit/full_overlap_minimum.json)
- [完整档复现说明](REPRODUCE_FULL_ZH.md) · [源码快照](source_snapshot.tar.gz) · [上游代码锁](manifests/upstream.json) · [权重与 MC 参考锁](manifests/source_lock.json)

## 原始归档

[GitHub Release](https://github.com/zxfly666/ISM/releases/tag/ms-learnability-01-v2-full-20261205) 提供完整档与最低档的原始运行归档。[SHA-256 校验值](SHA256SUMS)

- 完整档包含模型权重、优化器状态、训练记录、逐构型样本及原始输出。后整理的完整中文报告见上方链接。
- 最低档保留了可供完整档重放的冻结生成结果和经审计的 10,000 步训练前缀。完整重放还需按照锁文件准备上游模型与 MC 参考。
