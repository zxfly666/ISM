# Q0-B 成对翻转续训

从 Q0-A 第 15,000 次更新的模型和 AdamW 状态派生 C、P 两臂，各运行 5,000 次共同更新。C 使用两个独立抽取的基础裁剪 A、B，P 使用 A 及其精确反号。每次共同更新复用 A、时间、MASK 和 dropout 状态。完整协议见 [SPEC_ZH.md](SPEC_ZH.md)，冻结参数见 [configs/q0b.json](configs/q0b.json)。

代码运行在 Q0-A 的基础仓库根目录，保留上游 `src/`、`configs/` 和 `q0_w96_l1_medium_early20/`。需要原 Q0-A 服务器运行目录，以及 [固定发布提交](https://github.com/zxfly666/ISM/tree/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202) 中的来源清单与实现。Q0-B 会核对父场、冻结 banks、最终 checkpoint 和原始生成构型，缺失项会使来源检查停止。

服务器使用单张 RTX 4090 及 Q0-A 同一 CUDA 运行环境。从基础仓库根目录启动：

```bash
ORIGIN="$PWD/q0_w96_l1_medium_early20/runs/20261202_seed271829_deterministic"
NEW_RUN="$PWD/q0b/runs/q0b_seed271830"
mkdir -p "$(dirname "$NEW_RUN")"
nohup python q0b/scripts/supervise.py \
  --run-dir "$NEW_RUN" --source-run "$ORIGIN" --pinned-archive "$PWD/pinned_q0a" \
  > "${NEW_RUN}.supervisor.log" 2>&1 < /dev/null &
```

监督进程在来源验证前冻结 90 分钟截止时间。正式训练前执行临时 GPU 预检和预算验证。续跑时保留相同路径，加 `--resume`，并继承原截止时间及最近一次完整的两臂 checkpoint。

用 `status.json` 查看阶段和共同更新数。报告入口为 `REPORT_ZH.md`。两个正式续训臂和原 Q0-A 构型均与冻结 validation 参考比较，主要区间直接由相同种子的 P−C 配对重抽样获得。
