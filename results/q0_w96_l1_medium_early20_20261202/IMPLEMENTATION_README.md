# 固定 Q0：W96 / λ=1 / Medium / early20

本目录实现用户给定的单个探索性 baseline 修复实验。完整约束见 [SPEC_ZH.md](SPEC_ZH.md)，实际配置见 [configs/q0.json](implementation/configs/q0.json)。不搜索超参数、不选择 best checkpoint，不调用上游 Stage 3 的 `--phase all`。

基础仓库为 `https://github.com/zdacongming-glitch/Hackathon-3`，固定 commit `75294f8e5c29f882c718e4f6d2bb69db34c305cf`。全部新代码位于本目录，保持上游实现原样。

## 固定协议

- seed 271829；8 层、128 维、8 heads、MLP ratio 4，1,603,840 参数，dropout 0.05，显式 RoPE scale 1.0。
- W96、microbatch 1、累积 2；BF16 autocast，FP32 参数和 AdamW 状态，原 NELBO 损失除以 2 后反传。
- 每 10 个 microbatch 精确 8 ordinary + 2 early；early 以随机排列循环覆盖 13 个原采样时间。任务、时间、父场、MASK、dropout 与评价各自管理随机状态。
- 独立 L512 train 8×512、validation 4×512、test 4×512。复用原 Wolff 固定 cluster-step 间隔，完整保留原硬检查与质量警告；训练慢变量合计 ESS 门槛 1000。未解释警告阻断训练。
- 生成使用原 64 步 cosine sampler，temperature 1，W96，λ=1，batch 1；中期 32 张、最终 128 张复用预存 seeds。轨迹记录不增加模型前向或随机抽样。
- 开放窗口能量全同号为 −2；关联使用原非周期有效点对统计。生成整图 bootstrap，MC 按链和时间块重抽，记录 MC–MC(n,n) 参照及其适用边界。

## 环境与测试

运行环境为 Linux / Python 3.12 / CUDA BF16 / 单张 RTX 4090。依赖包括 torch、numpy、scipy、numba、matplotlib、pytest；服务器实际版本写入 `manifests/environment.json`，实现测试环境记录于仓库根 `implementation_checks/environment.json`。

在仓库根执行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src:q0_w96_l1_medium_early20/src \
python -m pytest q0_w96_l1_medium_early20/tests -q
```

实现测试覆盖参数量、任务比例、early 循环、原损失、token 翻转、Jensen gap、开放窗口统计、sampler 轨迹等价、RNG 隔离、恢复与错误拒绝。小型 CPU 逻辑测试不替代正式 GPU 预检；GPU 预检另测 W96 吞吐、显存、完整生成、条件诊断、保存与恢复一致性。

## 正式执行

从仓库根运行，`RUN` 必须是新目录。服务器实际实验时钟从首次 prepare 初始化起算，共 36,000 秒；代码编写和此前的实现单元测试不算正式实验时间。

```bash
RUN=/root/q0_medium_20261202/q0_w96_l1_medium_early20/runs/20261202_seed271829
mkdir -p "$(dirname "$RUN")"
nohup python q0_w96_l1_medium_early20/scripts/supervise.py \
  --run-dir "$RUN" > "${RUN}.supervisor.log" 2>&1 < /dev/null &
```

监督进程使用文件锁防止重复运行，保留独立进程组；SSH 断开不影响作业。到绝对截止时间前 90 秒请求结束，截止时终止仍在执行的实验进程组。监督信息为同级 `.process.json`、`.console.log`、`.exit.json`。

`run` 顺序执行 prepare → preflight → train → evaluate → summarize。也可逐阶段运行：

```bash
python q0_w96_l1_medium_early20/scripts/run_q0.py prepare --run-dir "$RUN"
python q0_w96_l1_medium_early20/scripts/run_q0.py preflight --run-dir "$RUN"
python q0_w96_l1_medium_early20/scripts/run_q0.py train --run-dir "$RUN"
python q0_w96_l1_medium_early20/scripts/run_q0.py evaluate --run-dir "$RUN"
python q0_w96_l1_medium_early20/scripts/run_q0.py summarize --run-dir "$RUN"
```

阶段切换和断线期间均不重置总时钟。数据准备的初始 1 小时是分配预案；实际用时参与统一预算，不能挤掉预检、最终评价与安全预留。

## 预检与预算锁

预检使用临时模型与独立随机流，30 次暖机 + 200 次稳定更新，所有 GPU 计时同步。保存后连续训练与恢复后训练比较任务、学习率、完整模型及优化器状态；记录实际容差和是否逐位一致，不预先承诺 GPU 逐位可复现。至少 3 张完整生成，另比较带/不带轨迹记录的同 seed 输出。

目标服务器的初次 GPU 预检发现默认后端存在数值非确定性：相同恢复状态、任务和 RNG 下，两步更新后的 AdamW 最大差异为约 `2.44e-5`，超过原容差。受控对照启用 `torch.use_deterministic_algorithms(True)` 与 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后，参数和优化器状态逐位一致。因此入口固定启用这两个后端设置，仍使用原模型、dropout、BF16、采样规则及恢复容差。初次失败预检保留；正式训练在新运行目录重新预检，并继承最初的预算时钟和完全相同的数据 hash。

正式训练重新初始化。根据实测耗时锁定 `N_lock`：上限 15,000，按 500 向下取整，下限 5,000；保留条件诊断、中期生成、最终 128 张与安全余量。`configs/budget_lock.json` 原子发布且不可覆盖。若连 5k 和最终评价都不能容纳，则保存预算不可行证据并停止。

训练每 100 更新汇总；每 500 全 MASK + latest；每 2,500 目标验证、条件诊断与保留权重；5k/10k 非终点时生成 32 张；终点仅最终 128 张。额外耗时只能在完整更新后保存并保留最终评价预算，cosine 终点保持原锁定值。

## 恢复与检查

相同目录恢复需显式 `--resume`，且只能有一个监督进程：

```bash
nohup python q0_w96_l1_medium_early20/scripts/supervise.py \
  --run-dir "$RUN" --resume > "${RUN}.supervisor.resume.log" 2>&1 < /dev/null &
tail -n 20 "${RUN}.console.log"
cat "$RUN/status.json"
```

恢复严格校验配置、源码、数据、seed、预算以及完整优化器和随机状态。仅完整 optimizer update 后存盘；恢复重放未完成的边界评价，并归档和去重回滚日志。不得删除预算清单后重启计时、换 seed、降低 ESS 门槛或只加载权重重新 warmup。

数据异常、非有限数值、身份不匹配或预算不足会保存 `failure.json` / `status.json` / 事件日志并停止相应阶段。不要通过更改固定配置绕过。数据生成中断保留已完成链；相同 seed 的未完成链可在原预算内重做。

## 输出与判读

`runs/<run_id>/` 保存实际配置、源码/数据 hash、环境、seed、质量审计、冻结任务、训练日志、完整 checkpoint、评价原始构型、轨迹、逐图统计、bootstrap 区间、图和 `REPORT_ZH.md`。图可由持久化统计重建；`summarize` 不训练、不生成新样本。

报告回答方向偏差、局部/单自旋条件能力、联合物理统计和两者是否脱节。工程目标线辅助判断，不是统一科学验收标准。最终仅作“有希望的 baseline 候选”“部分修复”“明显失败”或“预算内未完成”类型结论，并注明实际停止原因。

所有区间仅反映固定模型生成及 MC 参考的不确定性，不包含重新训练变动；128 张主要筛查大偏差，平均磁化区间包含 0 不证明 `|E[M]|<0.05`。同时改变容量、宽度与任务分布，不能作单因素容量消融解释。
