# MS-Continuation-Validation-01 Revision 2

实验于 2026 年 12 月 5 日 23:54（台北时间）完成。两个谱系各完成 15,000 步续训，正式评价覆盖原生 W64 和 W128 各 5,120 张生成构型。运行采用核心档并执行 Ghost 与 C0↔C25 权重交换。

- [中文报告](REPORT_ZH.md) · [16 套图表](figures/INDEX_ZH.md) · [W128 双对数图](figures/correlation_w128_loglog.png)
- [实验规格](SPEC_ZH.md) · [复现步骤](REPRODUCE.md) · [冻结的配置与种子](manifests/protocol_lock.json)
- [完整数值摘要](evaluation/summary.json) · [验证选择记录](validation/selection_lock.json) · [机制实验结果](mechanism/summary.json)
- [实验代码](../../experiments/ms-continuation-validation-01) · [原始运行归档](https://github.com/zxfly666/ISM/releases/tag/ms-continuation-validation-01-r2-20261205)

按原多尺度配方继续训练后，两条谱系的 W128 共同距离区间关联误差增加 11.74 和 8.71 个百分点。固定尺度曝光的增量效应分别为 −0.19 和 +1.69 个百分点，两个配对区间均落在预设的 ±3 个百分点等效界限内。V5-Gated 在两条主要轨迹上均未达到三层联合判据。

复现使用冻结的 MS-Capacity-01 与 MS-Learnability-01 V2 上游输入。归档包含本轮产出的权重、评估样本、MC 参考、运行日志与源码快照。[V2 上游发布](https://github.com/zxfly666/ISM/releases/tag/ms-learnability-01-v2-full-20261205)
