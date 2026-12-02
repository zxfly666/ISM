# 实现验证记录

本轮固定实现基于上游 commit `75294f8e5c29f882c718e4f6d2bb69db34c305cf`，上游源码保持原样。正式训练前，在目标 RTX 4090 服务器完成以下测试：

| 检查 | 结果 | 证据 |
|---|---|---|
| 数据、训练、评价、恢复、预算约束 | 44 passed，6.43 秒 | [日志](implementation/verification/server_q0_pytest.log)、[JUnit](implementation/verification/server_q0_pytest.xml) |
| 上游模型、采样器、父场、物理统计组件 | 52 passed，3.54 秒 | [日志](implementation/verification/server_upstream_pytest.log)、[JUnit](implementation/verification/server_upstream_pytest.xml) |
| Linux 监督进程异常退出、孤立孙进程清理 | 2 passed | [日志](implementation/verification/server_supervise_pytest.log)、[JUnit](implementation/verification/server_supervise_pytest.xml) |

初版共 46 项本实验测试与 52 项上游组件测试通过。服务器环境见 [server_environment.json](implementation/verification/server_environment.json)；代码身份见 [source_frozen.json](implementation/verification/source_frozen.json)。固定确定性后端后的源码摘要为 `432b4128826814b459ae60cc536da540618091df3662efcbbb7b27ad0f358221`，本地与远端逐文件清单一致；修订后全套 **46 项测试再次通过，7.31 秒**，见 [日志](implementation/verification/server_q0_deterministic_revision_pytest.log) 和 [JUnit](implementation/verification/server_q0_deterministic_revision_pytest.xml)。

测试确认任务分布、原始损失、模型参数量、RNG 隔离、CPU 完整恢复、数据错误拒绝、采样轨迹不改变输出、统计定义和评价中断恢复。正式 W96 GPU 吞吐及 GPU 完整恢复由运行中的独立 preflight 阶段另行测量；以上通过记录不代表正式数据质量或模型训练结果已通过。

审查修复包括：将数值预测与随机任务身份分开比较；完整检查恢复 RNG；恢复已写权重但尚未写元数据的最终 checkpoint；原始和汇总日志一并回滚；拒绝以部分诊断计时锁预算；计入保留权重的保存成本；最终测试条件纳入报告；禁止覆盖评价身份；监督进程退出时清理整个实验进程组。

数据质量异常、不可行预算和模型统计失败均属于可报告的实验结果，不能通过修改阈值、挑 seed、选择 best 或改变固定模型机制绕过。

## 正式 GPU 预检发现与修复

初次预检中，任务、LR 和所有 RNG 状态一致，但默认后端的 AdamW 数值差异超过 `atol=1e-6, rtol=1e-5`，因此停止。对同一预检 checkpoint 的受控重复实验显示：默认模式模型最大绝对差约 `5.55e-7`、优化器约 `2.44e-5`；确定性模式两项差异都为 0，全部状态逐位一致。见 [后端对照](implementation/verification/gpu_restore_backend_comparison.json)。原容差没有放宽。

入口现固定启用 `torch.use_deterministic_algorithms(True)` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。原模型、任务机制、dropout、精度、数据和 seed 均不变，重新执行完整预检测量新后端吞吐。初版 Q0 源码存档为 [source_before_determinism_q0.tar.gz](implementation/verification/source_before_determinism_q0.tar.gz)，上游源码从固定基础 commit 获取；含上游源码的原始完整存档另保留在本地与服务器。

初次 run `20261202_seed271829` 没有开始正式训练。后续 run `20261202_seed271829_deterministic` 逐文件核验并复用相同数据，在新源码身份下重新初始化预检与正式模型；逐字节继承原 `runtime_budget.json`，开始时间与截止时间均不变。完整引导依据保存在后续 run 的 `manifests/restart_provenance.json`。该修复只解决预检发现的实现问题，没有增加训练组。
