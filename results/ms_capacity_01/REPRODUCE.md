# MS-Capacity-01 复现说明

正式训练使用单张 RTX 4090、BF16 和历史 Small 的父场、冻结验证张量与训练事件流。每个 Medium 从零初始化，按照 271831、271830 的顺序各训练 50,000 步。预检使用可丢弃的测时模型。预检与正式 100,000 次优化更新分别记账。

解压 `source_snapshot.tar.gz`，准备 MS-RoPE-02 完整归档 `PRIOR`、MS-RoPE-01 开发集归档 `DEVELOPMENT`、MS-Mechanism-01 归档 `MECHANISM`，以及原 S1-R 运行或认证归档 `FIXED`、Q0-A 父场运行 `SOURCE` 和固定源代码证据 `PINNED`。将 `RUN` 指向独立的结果目录。

```bash
args=(--run-dir "$RUN" --prior-release "$PRIOR" --development-release "$DEVELOPMENT" \
      --mechanism-release "$MECHANISM" --fixed-run "$FIXED" --source-run "$SOURCE" \
      --pinned-archive "$PINNED")
python mscapacity01/scripts/run_experiment.py freeze "${args[@]}"
python mscapacity01/scripts/run_experiment.py supervise "${args[@]}"
```

预检重放两份共 200,000 条 Small microbatch 事件。正式训练在每次前向前再次核对历史输入，随后按照固定验证 NELBO 保存 Best 和 50k Final。开始 Medium 更新前，Small 的匹配生成、条件探针和物理基线已经封存。

若一颗种子已经完成，其检查点和配对清单可直接复用。若原生训练进程在一颗种子中途退出，保留现场及已完成种子。该原生入口只有在证明优化器、随机流与数据游标能一致恢复时才可继续该部分训练。

[MS-RoPE-02 固定发布](https://github.com/zxfly666/ISM/tree/22229394ed0bc68155fbe1afdebcf2f45493a2f1/results/ms_rope_02) · [开发集固定发布](https://github.com/zxfly666/ISM/tree/78ae6aa5b8fdb3c7b04443707878fadc145767ca/results/ms_rope_01) · [原条件探针固定发布](https://github.com/zxfly666/ISM/tree/cf9b5e7a45ee0b8a28eb756c11d8d5317f497e2a/results/ms_mechanism_01)
