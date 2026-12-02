# Stage 1–3 Bridge · RoPE base=10000

C 完成 50,000 次更新，并以最终权重在 W64、W96、W128 各生成 256 张。历史 A/B/D 权重尚未取得，B/C 单因素配对比较待补齐。

W96 的原始关联主区间误差为 1.89%，远区间误差为 13.86%。平均磁化为 +0.345，正磁化构型占 75.39%，Wolff MC 为 48.19%。W64 与 W96 未同时通过预定筛查，实验归入路线 B。

- [中文报告](REPORT_ZH.md) · [最终权重身份](training/final_identity.json)
- [运行来源](manifests/source.json) · [配置](configs/effective_config.json)
- [代码归档](bridge_frozen_code.tar.gz) · [源码清单](SOURCE_MANIFEST.json)
- 完整证据分卷：[01](run_evidence.tar.gz.part01) / [02](run_evidence.tar.gz.part02) / [03](run_evidence.tar.gz.part03) / [04](run_evidence.tar.gz.part04)

完整归档含本次模型、768 个生成构型、三个固定 test MC bank、训练与诊断记录、重抽样索引和冻结源码。原始 Q0-A L512 父场未重复公开，须另行取得才能逐字节复用训练输入。

EXPORT_MANIFEST.json 记录服务器证据的校验值，PUBLICATION_MANIFEST.json 记录各发布文件的校验值。[独立复核](audit_completed.json) 记录从样本重新计算指标、区间和筛查结果的核验。

```bash
python export_bridge.py verify --package .
python export_bridge.py unpack --package . --output ../bridge_evidence
```
第二条命令将已校验的全部证据解包至新目录，拒绝覆盖现有目录。
