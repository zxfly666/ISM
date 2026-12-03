# MS-RoPE-02 复现说明

用 `PUBLICATION_MANIFEST.json` 核对文件大小与 SHA-256。结果目录保留四份新训练的 Best 和 Final 权重、配对随机流记录、经认证的历史生成数组、新测试父场与裁剪、Raw 和随机反号的一对一输出、抽样记录及独立数值复核。统计表对 Raw 使用原始分布，对 Sym 使用正负构型各半权重的经验分布。

## 从保存的数据复算

解开 `source_snapshot.tar.gz` 后，统计、复核和出图入口位于 `msrope02/src/msrope2/`。配置和统计协议位于本结果目录的 `configs/`。所有实验比较均绑定原生 batch、生成索引和新 MC 链身份。配对区间以训练权重和现有四条主参考链为条件。

## 重跑实验

在源码根目录使用记录的 RTX 4090 BF16 CUDA 环境。准备下列认证输入。

- `FIXED_RUN` 指向 S1-R 成品，包含冻结的验证裁剪和 MASK 数据。[S1-R 固定提交](https://github.com/zxfly666/ISM/tree/fb55b85fa413128c401941871c68a70706a24722/results/stage1_replication_20261203)
- `SOURCE_RUN` 指向计算服务器原始 Q0-A 运行目录，包含 L512 训练和验证父场及原生运行证据。 `PINNED_ARCHIVE` 是用于认证的发布目录。[Q0-A 固定提交](https://github.com/zxfly666/ISM/tree/c0693904a9859b072c4c4c7fdb07793abc0867bf/results/q0_w96_l1_medium_early20_20261202)
- `PRIOR_RELEASE` 指向完整的 MS-RoPE-01 发布目录。已有 271829 样本字节保持完整，评价阶段使用新的 MC；位置插值从旧组 Best 权重开始。[MS-RoPE-01 固定提交](https://github.com/zxfly666/ISM/tree/78ae6aa5b8fdb3c7b04443707878fadc145767ca/results/ms_rope_01)

```bash
args=(--run-dir "$RUN" --fixed-run "$FIXED_RUN" --source-run "$SOURCE_RUN"
      --pinned-archive "$PINNED_ARCHIVE" --prior-release "$PRIOR_RELEASE")
python msrope02/scripts/run_experiment.py freeze "${args[@]}"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python msrope02/scripts/run_experiment.py mc "${args[@]}" &
python msrope02/scripts/supervise.py run "${args[@]}"
wait
```

CPU 进程生成并检查全新的八条 Wolff 链。GPU 监督器先实测吞吐后锁定时限。新 MC 的正式模型比较在全部权重和生成流程冻结后进行。
