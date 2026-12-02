# Q0 固定训练组：结果与复现入口

本轮固定实验已完整完成：15,000 次优化更新、30,000 个训练任务、最终 128 张生成场和 32 个 test 条件裁剪，正式实验墙钟用时 **48 分 38 秒**。46 项实现测试、52 项上游测试通过，最终 9 类产物一致性审计全部通过。

**科学结论：明显失败（未解决关键方向偏置与联合分布问题）。** 这里指本轮 baseline 修复目标没有达到；训练与评价流程均正常完成。单次固定训练不能用于推断容量变化的单因素因果作用。

优先阅读 **[完整中文研究报告](REPORT_ZH.md)**，其中包含四个研究问题、全部预定评价节点、图表、置信区间、条件诊断及解释边界。

| 最终指标 | 模型 | MC 参考 |
| --- | ---: | ---: |
| 平均磁化 M | 0.21313 | −0.01150 |
| 平均绝对磁化 | 0.47050 | 0.50904 |
| 平均能量 | −1.37482 | −1.41533 |
| 正磁化比例 | 91/128 = 71.09% | 48.19% |
| Binder cumulant | 0.57175 | 0.57215 |

模型平均磁化的 95% bootstrap 区间为 **[0.13272, 0.28678]**；模型减 MC 的区间为 **[0.13399, 0.30664]**。全 MASK 的平均 p(+) 为 0.65445。局部条件诊断部分改善，但仍不能恢复正确的联合物理分布。128 张是同一个模型的重复生成，独立训练次数为 1。

## 文件导航

| 内容 | 入口 |
| --- | --- |
| 审阅后的正式报告 | [REPORT_ZH.md](REPORT_ZH.md) |
| 用户固定规格 | [SPEC_ZH.md](SPEC_ZH.md) |
| 实现和运行说明 | [IMPLEMENTATION_README.md](IMPLEMENTATION_README.md) |
| 实现验证说明 | [IMPLEMENTATION_VERIFICATION_ZH.md](IMPLEMENTATION_VERIFICATION_ZH.md) |
| 可浏览的新实现代码 | [implementation/](implementation/) |
| 新实现代码归档 | [q0_implementation.tar.gz](q0_implementation.tar.gz) |
| 最终审计（9/9 通过） | [final_audit.json](final_audit.json) |
| 最终完整 checkpoint | [final_checkpoint.tar.gz](final_checkpoint.tar.gz)，解压得到 `final.pt` |
| 原始证据归档分卷 | [part01](run_evidence.tar.gz.part01)、[part02](run_evidence.tar.gz.part02)、[part03](run_evidence.tar.gz.part03) |
| 分卷顺序和哈希 | [EVIDENCE_PARTS.json](EVIDENCE_PARTS.json) |
| 当前发布文件逐项哈希 | [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json) |

原始证据包含冻结评价 banks、训练日志、逐样本生成结果、条件诊断、轨迹、物理统计与 bootstrap 证据。**不含 L512 完整父场、可重算的大型 FFT 缓存、非最终 checkpoint**；这些文件仍保留在服务器。数据来源、seed、哈希和生成规则均已记录。本发布包可复查本轮统计，但不是包含全部中间状态的离线镜像。

服务器完整运行目录：

```text
/root/q0_medium_20261202/q0_w96_l1_medium_early20/runs/20261202_seed271829_deterministic
```

## 还原归档

下载本目录后，在本目录运行以下命令；脚本只依赖 Python 标准库，会逐卷验证大小及 SHA-256，按清单顺序拼接，并验证整体 SHA-256。目标文件若已存在且正确则复用，若不匹配则拒绝覆盖。

```bash
python reconstruct_evidence.py
```

得到 `run_evidence.tar.gz` 后可用标准 tar 工具解压。最终 checkpoint 另行解压：

```bash
tar -xzf final_checkpoint.tar.gz
```

`final.pt` 的 SHA-256 为 `2c77fda2358c0e7558da97e584107adb09557f98e52a8efeb7c65d106240de2a`；它保存完整模型、优化器及随机状态。

## 复现代码的位置

实现基于 [Hackathon-3](https://github.com/zdacongming-glitch/Hackathon-3) 的固定 commit [`75294f8e5c29f882c718e4f6d2bb69db34c305cf`](https://github.com/zdacongming-glitch/Hackathon-3/commit/75294f8e5c29f882c718e4f6d2bb69db34c305cf)。先获取该版本，再将本发布目录的 `implementation/` 复制到基础仓库根目录，并命名为 `q0_w96_l1_medium_early20/`。ISM 仓库在这里承担结果发布用途，运行时需要上述基础仓库。

依赖环境见 [manifests/environment.json](manifests/environment.json)，运行命令见 [实现说明](IMPLEMENTATION_README.md)。新复现必须使用新的 run 目录；本次完成目录不得覆盖。确定性 GPU 后端修复、初次预检失败记录及继承原预算时钟的证据均保留于报告附录和 [verification/](implementation/verification/)。

## 清单与报告的对应关系

[EXPORT_MANIFEST.json](EXPORT_MANIFEST.json) 是服务器原始导出清单，保持原样。其中 `REPORT_ZH.md` 对应归档内的自动报告，其逐字节副本在本目录为 [REPORT_AUTO_ZH.md](REPORT_AUTO_ZH.md)。本目录的 `REPORT_ZH.md` 是依据相同保存证据生成的审阅版；发布时新增的说明、分卷、压缩 checkpoint 和报告由 [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json) 单独记录。两个清单的适用范围不同，没有修改原始实验哈希来适配发布文件。

最终审计验证协议与产物一致性，不等同于独立重复训练或科学成功。完整不确定性说明、MC 自相关及 MC–MC 校准边界见正式报告。
