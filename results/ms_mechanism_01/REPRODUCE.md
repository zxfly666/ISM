# MS-Mechanism-01 复现说明

权重和参考数组的 SHA-256 记录在 `manifests/`。所有条件探针和采样干预使用冻结的 Best 权重，训练更新为零。发布清单绑定配置、真实数组、统计量、计算记录和中文报告。

## 从存档复算

解压 `source_snapshot.tar.gz`。配对统计、轨迹和条件探针的实现位于 `msmechanism01/src/msmechanism/`。每个构型的自旋和解掩码时刻保存在 `raw_samples/`。轨迹统计使用同一时刻、同一空间可见位置上的开发集 MC 自旋，各样本对应的 MC 身份保存在配对轨迹数组中。

## 重放冻结权重实验

准备先前的 MS-RoPE-02 完整归档、MS-RoPE-01 开发集归档，以及 S1-R 原运行或认证发布目录。三个来源的版本标识已在冻结方案中记录。

- [MS-RoPE-02 固定提交](https://github.com/zxfly666/ISM/tree/22229394ed0bc68155fbe1afdebcf2f45493a2f1/results/ms_rope_02)
- [MS-RoPE-01 固定提交](https://github.com/zxfly666/ISM/tree/78ae6aa5b8fdb3c7b04443707878fadc145767ca/results/ms_rope_01)
- [S1-R 固定提交](https://github.com/zxfly666/ISM/tree/fb55b85fa413128c401941871c68a70706a24722/results/stage1_replication_20261203)

```bash
args=(--run-dir "$RUN" --prior-release "$PRIOR_RELEASE" \
      --development-release "$DEVELOPMENT_RELEASE" --fixed-run "$FIXED_RUN")
python msmechanism01/scripts/preflight_replay.py freeze "${args[@]}"
python msmechanism01/scripts/preflight_sampler.py freeze "${args[@]}"
python msmechanism01/scripts/recover_probe_audit.py run "${args[@]}"
python msmechanism01/scripts/render_loglog.py --root "$RUN"
```

R64 重放 MS-RoPE-02 Best 前缀并核对每张自旋。对称化干预共享 R64 的批种子及揭示位置。E64 与 L64 各使用 13 个预定时间槽。完整分析按同一开发集比较所有采样臂。

正式运行在轨迹和抽查文件落盘后，因轨迹返回语句缺少 JSON 读取函数而退出。第一次恢复复算了全部配对整数和抽查。空状态在内存中仍为 NaN，已保存的对应条目为 JSON null，因而在复算摘要比较时退出。最终恢复入口补上读取函数，并在比较前统一处理缺失值，沿用原监督器的预算及互斥锁。加上 `--resume` 可校验并复用已封存的十组构型。两次退出的记录和恢复前的产物校验值存于 `recovery/`。

正式探针输出按 float32 汇总。独立审核逐组核对原精度均值，并以 float64 再算一遍。初版的绝对阈值 `2e-7` 拦下了两组，最大差为 `2.086162567138672e-7`，216 组均与原 float32 值逐值一致。发布用入口要求原精度准确匹配，且双精度差在四个 float32 机器精度以内。恢复只重算审核，复用全部概率图及冻结统计结果。审计修订与原记录在 `recovery/attempt_04_probe_precision/`。

双对数相关图直接读取已复核的统计摘要。线性图及全部数值沿用原文件。保存于 `figures/loglog_postprocess.json` 的摘要校验值、源码校验值和绘图输出校验值可用于复查。
