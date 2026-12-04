# MS-Learnability-01 V2 研究结果

完成阶段 P0、stage_a、p2、p3、training、stage_c。
预算等级 full，运行范围 full_after_minimum。

## Decision M  有效 MASK 是否改变预测与生成

| Medium | W64 条件尾误差 | Ghost 条件尾误差 | Native W64 生成尾误差 | Ghost W64 | W128 中心 W64 | B−A 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| 271830 | 48.38% | 13.44% | 11.03% | 1.85% | 4.99% | [-12.38%, 0.91%] |
| 271831 | 58.38% | 40.40% | 19.77% | 6.22% | 8.16% | [-16.53%, -9.78%] |

表中生成范围为开放窗口 r=17–32。W128 中心一列按 W128 的实际生成状态裁切。

- 271830 的匹配条件效应达到预定门，Ghost 生成对比未达到收益及保留门。
- 271831 的匹配条件效应达到预定门，Ghost 生成对比未达到收益及保留门。

P2 的 $P-C$ 衡量局部联合误差。P3 的 Ghost、Refined、PrefixCrop 比较限于各自实际干预路径。

## Decision L  稀疏续训能否同时修复条件预测和生成

| Medium | H−C 条件误差相对变化 | H−C 生成尾误差差 | 95% 配对区间 | W128 中心差 | W64 绝对门全部达标 |
|---|---:|---:|---:|---:|---:|
| 271830 | 23.14% | 0.09% | [-1.59%, 1.80%] | -5.68% | 是 |
| 271831 | -5.26% | 7.72% | [5.57%, 9.79%] | -12.77% | 否 |

- 271830 的条件相对门未通过，W64 生成相对门未通过。

- 271831 的条件相对门未通过，W64 生成相对门未通过。

## 证据与适用范围

- [预算与截止时间](configs/budget_lock.json) · [运行状态](status.json) · [输入身份](manifests/source_lock.json)
- [条件探针](diagnostics/stage_a/summary.json) · [局部联合与前缀](diagnostics/p2/summary.json)
- [冻结生成](mechanism/p3_factorial/summary.json) · [揭示分解](mechanism/p3_reveal_decomposition)
- [独立 TEST 条件评价](evaluation/stage_c/diagnostics/test/summary.json) · [生成评价](evaluation/stage_c)
- [图表清单](figures/manifest.json) · [独立数值复核](audit/physical_audit.json) · [决策门](audit/decisions.json)

区间反映固定权重和指定 MC 链上的配对抽样波动。两个训练谱系分别判读。
TEST 来自已用于历史实验的独立父场，终点评价在固定所有续训权重之后进行。
