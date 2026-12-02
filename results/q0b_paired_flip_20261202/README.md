# Q0-B 成对翻转续训

两臂均完成 5,000 次新增更新，源模型从 15,000 更新推进到 20,000。正式流程总用时 **26 分 34 秒**，22 项实现测试、GPU 预检和产物审计均通过。

**P 未同时达到预先指定的两个方向稳定性门槛。** C 和 P 的后期全 MASK 平均绝对偏差分别为 0.03671 和 0.02450。两臂自由生成的平均磁化分别为 -0.06718 和 -0.13087。完整报告逐项比较稀疏条件诊断、磁化、能量和关联，并给出配对区间。

- [中文报告](REPORT_ZH.md) · [共享 validation 统计](evaluation/final/statistics/summary.json)
- [协议与实现](implementation/README.md) · [固定原规格](implementation/SPEC_ZH.md) · [源码压缩包](q0b_frozen_code.tar.gz) · [源码补丁](q0b.patch)
- [GPU 预检](preflight/result.json) · [预算锁](configs/budget_lock.json) · [最终审计](audit_completed.json)
- [冻结共同计划](plan/shared_update_plan.jsonl) · [逐更新证据](logs/updates.jsonl)
- 完整证据分卷 [01](run_evidence.tar.gz.part01)、[02](run_evidence.tar.gz.part02)、[03](run_evidence.tar.gz.part03)、[04](run_evidence.tar.gz.part04)、[05](run_evidence.tar.gz.part05)、[06](run_evidence.tar.gz.part06)、[07](run_evidence.tar.gz.part07)、[08](run_evidence.tar.gz.part08)、[09](run_evidence.tar.gz.part09)、[10](run_evidence.tar.gz.part10)、[11](run_evidence.tar.gz.part11)、[12](run_evidence.tar.gz.part12)、[13](run_evidence.tar.gz.part13)

下载所有分卷，在本目录执行 `python reconstruct_evidence.py`。脚本核对 [分卷清单](EVIDENCE_PARTS.json) 中的逐卷和整体 SHA-256，生成 `run_evidence.tar.gz`。完整证据包含两臂可恢复 checkpoint、256 个最终生成场及可重建轨迹、诊断 logits、2,000 次配对重抽样的原始索引和统计，以及服务器执行记录。

本实验从 [Q0-A 的固定发布版本](https://github.com/zxfly666/ISM/tree/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202) 派生。Q0-A 的原始父场与源 checkpoint 是独立输入。两臂和 Q0-A 起点均使用同一 validation MC 参考。结果覆盖单个训练谱系，P 每步使用一个基础裁剪及其反号。

[原始导出清单](EXPORT_MANIFEST.json) 中的 `REPORT_ZH.md` 对应 [REPORT_AUTO_ZH.md](REPORT_AUTO_ZH.md)。当前报告补入实际用时、表格单位说明和从原始统计提取的关键数值。[发布清单](PUBLICATION_MANIFEST.json) 记录当前发布字节。
