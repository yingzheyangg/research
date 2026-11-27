# 研究二补充实验结果（2026-11-24）

本次补充实验使用当前 `queued-observed` 环境和已有代码入口完成，未使用旧版 `publication*` 结果作为新证据。

## 1. 探测规则消融

设置为 R10，使用验证窗口 80–197、3 个 GRU 模型种子（101、198、295），保持调度器、任务窗口和随机种子配对，只替换探测规则。

| 方法 | 准时完成率 | 真实违约率 | 平均探测次数 |
|---|---:|---:|---:|
| GRU + 随机探测 | 83.94% | 8.18% | 24.00 |
| GRU + 覆盖探测 | 85.19% | 7.53% | 24.00 |
| GRU + 学习探测 | 84.02% | 7.96% | 23.75 |

相对随机探测，覆盖探测的准时率差为 +1.24 个百分点，95% bootstrap 区间为 [−0.23, 2.80]。学习探测的准时率差为 +0.08 个百分点，区间为 [−1.13, 1.39]。因此，当前证据支持“覆盖规则是可用的实现选择”，不支持把学习探测对象选择写成独立算法贡献。

图文件为 [supp4_4_探测规则消融_20261124.pdf](figures/supp4_4_探测规则消融_20261124.pdf)，数据为 [supp4_4_探测规则消融_20261124_data.csv](data/supp4_4_探测规则消融_20261124_data.csv)。

## 2. 基础可见率敏感性

该实验固定 R10 负载，在 Alibaba 训练块窗口 0–99 上改变基础可见率。比较无探测、实际随机探测、实际 VOI 探测、理想随机探测和揭示状态与队列。该实验是探索性敏感性分析，不能替代独立测试块确认。

在可见率 0.1 时，实际随机探测相对无探测的准时率提高 2.47 个百分点，服务成本 J0 降低 0.218。实际 VOI 探测的准时率为 71.16%，低于无探测的 71.78%。在可见率 0.2 和 0.4 时，随机探测仍有正的成本改善，VOI 规则没有稳定优势。可见率达到 1.0 后，各方法的准时率收敛到约 88%，探测的边际收益接近于零。

图文件为 [supp4_3_可见率敏感性_20261124.pdf](figures/supp4_3_可见率敏感性_20261124.pdf)，数据为 [supp4_3_可见率敏感性_20261124_data.csv](data/supp4_3_可见率敏感性_20261124_data.csv)。

## 3. 可复现入口

- 探测规则消融：`CloudSimPy/.venv/bin/python -m research_2_active_probe.run_probe_decomposition --regime n10_scaled --output research_2_active_probe/results/diagnostics/supplement_probe_decomposition_n10_20261124 --device cpu`
- 可见率敏感性：`CloudSimPy/.venv/bin/python -m research_2_active_probe.run_visibility_scan --visibilities 0.1 0.2 0.4 0.6 1.0 --windows 0 100 --output research_2_active_probe/results/diagnostics/supplement_visibility_scan_20261124`
- 出图：`/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python research_2_active_probe/plot_supplement_experiments.py`
- 环境回归：`CloudSimPy/.venv/bin/python -m unittest research_2_active_probe.test_active_probe -v`

所有误差区间均为窗口配对 bootstrap 95% 区间，不能解释为跨模型种子的置信区间。可见率扫描使用训练块，图中结果应在正文中标记为探索性补充实验。
