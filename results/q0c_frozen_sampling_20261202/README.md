# Q0-C 冻结权重推断实验

R64、R256、S64、S256 四组各完成 **128 张**，合计 **512 张**。所有构型使用同一组 Q0-A 15k 权重，实际模型前向 122,420 次，全部流程用时 **35 分 58 秒**。最终产物审计通过。

中文报告从原始关联、磁化二阶矩、磁化幅度与能量分布判断两种干预的效果，并把有符号磁化、连通关联与事后反号对照放在辅助位置。

- [中文报告](REPORT_ZH.md) · [四组统计与配对区间](statistics/summary.json)
- [冻结协议](configs/effective_config.json) · [预算锁](configs/budget_lock.json) · [GPU 预检](preflight/result.json) · [最终审计](audit_completed.json)
- [实施文档](implementation/README.md) · [源码补丁](q0c.patch) · [源码归档](q0c_frozen_code.tar.gz)
- 完整证据分卷 [01](run_evidence.tar.gz.part01)、[02](run_evidence.tar.gz.part02)

下载所有分卷后，运行 `python reconstruct_evidence.py`。脚本根据 [分卷清单](EVIDENCE_PARTS.json) 校验逐卷和整体 SHA-256 并生成完整归档。归档包含四组原始构型、逐步可重建的揭示轨迹、配对重抽样索引、诊断及执行日志。

Q0-C 复用了 [Q0-A 固定发布版本](https://github.com/zxfly666/ISM/tree/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202) 的最终 checkpoint、采样种子与 test MC 参考。源权重和完整父场由该实验独立保存，Q0-C 的 [来源与运行清单](manifests/identity.json) 固定了其身份。

[原始导出清单](EXPORT_MANIFEST.json) 的报告哈希对应 [服务器自动报告](REPORT_AUTO_ZH.md)；[发布清单](PUBLICATION_MANIFEST.json) 记录加入结果判读后的正式报告。
