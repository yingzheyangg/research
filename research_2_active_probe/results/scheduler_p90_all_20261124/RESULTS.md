# 研究二增加 P90 Finish Greedy 的对比实验

P90 Finish Greedy 在已准入的候选节点中比较预计完工时间的第 90 百分位，并与可按期完成的本地方案比较。各组沿用原有任务窗口、环境、准入阈值和对应的探测配置。现有测试块上的新增对照属于事后补充。

| 实验 | 已补充的范围 | 结果入口 |
|---|---|---|
| 任务量和可用节点数 | 两组各 8 档，完成用时、违约率、拒绝率各一张单图 | [六张趋势图](../scheduler_trends_p90_20261124/RESULTS.md) |
| 验证块调度算法对比 | R5-2、R5-3、R10 规则、R10 含 FF-PPO、R20 和常规到达 R10 | [R10 对比图](validation/r10_all/scheduler_comparison.pdf) · [跨规模图](validation/cross_scale_comparison.pdf) |
| Alibaba 测试块 | 四个场景，包含三种子主结果、五种子补充、信息上限比较和完整 ε 网格 | [场景准时率](alibaba/final_test_decoupled_ontime.pdf) · [四场景数据](alibaba/final_test_decoupled_data.csv) · [配对区间](alibaba/intervals.csv) |
| Azure 跨数据集迁移 | 零样本迁移的四个场景及 R10 重新训练的场景，均覆盖验证块和测试块 | [测试块准时率](azure/final_test_azure_zero_shot_ontime.pdf) · [R10 重新训练](azure/final_test_azure_trained_ontime.pdf) · [配对区间](azure/intervals.csv) |
| 可见率 | 原可见率扫描和补充可见率扫描，各探测条件均进行了 P90 回放 | [补充可见率图](visibility/supplement_visibility_scan_20261124/visibility_ontime_rate_all.pdf) · [扫描数据](visibility/visibility_scan/summary.csv) |
| 准入策略 | 四个场景的常规机会准入、点估计准入及校准版，按原配置回放 | [R10 机会准入](admission/n10_scaled/admission_current.pdf) · [校准版](admission/n10_scaled/admission_calibrated.pdf) |
| 启发式参数调优与放置规则 | 训练和验证 ε 扫描、原启发式调度诊断及早期五节点测试 | [参数曲线示例](rules/heuristic_frontier_n10_scaled/frontier_eval.pdf) · [五节点对比](rules/final_test_n5/placement_comparison.pdf) |

[本次出图下载索引](FIGURES.md)。已有的纯探测头、节点选择消融、训练曲线和校准误差诊断继续用于各自固定变量的分析。可见率和准入的 P90 补充分别复用原探测条件与原校准系数。

Alibaba 三种子测试块上，GRU-PPO 减 P90 的差值如下。区间为按相同窗口配对自助抽样得到的点态 95% 区间，单位为百分点。P90 与 GRU-PPO 均采用覆盖探测，比较固定 ε = 0.1。

| 场景 | 准时率差 | 接纳任务违约率差 |
|---|---:|---:|
| R5-2 | +3.54 [1.17, 6.01] | −4.54 [−7.51, −1.66] |
| R5-3 | +1.44 [0.63, 2.30] | −2.08 [−3.15, −1.04] |
| R10 | +2.61 [0.95, 4.15] | −3.20 [−4.91, −1.39] |
| R20 | +1.38 [−1.10, 3.62] | −1.68 [−3.96, 0.80] |

复现入口为 `run_p90_comparisons.py` 和 `run_p90_diagnostics.py`，绘图入口为 `plot_p90_comparisons.py` 和 `plot_scheduler_comparison.py`。
