# Research workspace

按研究编号组织代码、数据与结果。先进入对应研究的 README，再按该研究的现行协议选择结果。

| 路径 | 用途与入口 |
|---|---|
| [research_1_metric/](research_1_metric/README.md) | 研究一：多维算力度量与匹配评价 |
| [research_2_active_probe/](research_2_active_probe/README.md) | 研究二：部分可观测环境下的主动探测调度 |
| [research_3_routing/](research_3_routing/README.md) | 研究三：链路部分可见下的固定端点路由，比较单路径择优与多径分流 |
| CloudSimPy | 独立仿真基础仓库，不随本仓库提交；研究二训练环境依赖外部 CloudSimPy |
| drl/ | 通用 DRL 环境与训练验证代码 |
| make_pandoc_reference.py、md_to_docx.py | 通用文档转换工具 |

各项研究的结果以各自 README 和协议为准，不能统一把 publication/ 解释为“当前正式结果”。

研究一当前入口：

- [研究一项目说明与运行入口](research_1_metric/README.md)
- [研究一最终结果目录说明](research_1_metric/results/README.md)
- [命题一：指标体系构念有效性图](research_1_metric/results/publication/thesis_core_bars_20261101/fig1_indicator_validity_bars.png)
- [命题二：不可见节点未知语义图](research_1_metric/results/publication/claim2_unknown_mean_zero_v1/figures/claim2_three_core.png)
- [命题三：局部感知下博弈组合图](research_1_metric/results/publication/claim3_game_stress_local_v2/figures/claim3_game_stress.png)
- 主要实现入口：`research_1_metric/core.py`、`research_1_metric/scenario.py`、`research_1_metric/run_research_1.py`

研究一最终正文图使用统一的计算—通信—存储度量矩阵。命题二采用属性偏置缺失，命题三采用
公开节点比例0.4的局部感知压力场景；完整实验协议、统计表和结论边界以研究一项目 README
及其 results README 为准。

研究二当前入口：

- [实验协议与证据边界](research_2_active_probe/EXPERIMENT_PROPOSITIONS.md)
- [原始结果目录说明](research_2_active_probe/results/README.md)
- [独立结果图索引（含训练损失）](research_2_active_probe/results/figures/chapter4_polished/独立结果图索引.md)
- [新增六张算法趋势对比图与实验说明](research_2_active_probe/results/scheduler_trends_p90_20261124/RESULTS.md)
- [项目结构与脚本导航](research_2_active_probe/docs/PROJECT_STRUCTURE.md)

研究二 results/final_test_decoupled/ 等目录包含当前协议的测试块结果；results/publication* 和 results/archive/ 是旧环境历史产物，不能作为当前确认性证据。目录名称相似不表示内容重复。

研究二新增算法趋势对比图使用 Match-Loss Greedy、Earliest Predicted Finish、P90 Finish Greedy、Feedforward PPO 和 GRU-PPO（Ours），以综合均值展示任务量和可用节点数变化下的完成用时、接纳任务违约率和任务拒绝率。

| 扫描变量 | 平均完成用时 | 接纳任务违约率 | 任务拒绝率 |
|---|---|---|---|
| 任务量 | [PNG](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_a.png) · [PDF](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_a.pdf) | [PNG](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_b.png) · [PDF](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_b.pdf) | [PNG](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_c.png) · [PDF](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_c.pdf) |
| 可用节点数 | [PNG](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_a.png) · [PDF](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_a.pdf) | [PNG](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_b.png) · [PDF](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_b.pdf) | [PNG](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_c.png) · [PDF](research_2_active_probe/results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_c.pdf) |

## 研究三：链路部分可见下的固定端点路由

任务的源节点和目的计算节点预先固定。同一场景和种子下，各策略复用同一批任务、链路背景负载和观测，分别做单路径选择或多径分流。主要指标为归一化传输时延 P95（传输时延与网络预算之比的第 95 百分位）和网络预算违约率。

- [研究三项目说明与早期开发结果](research_3_routing/README.md)
- [固定端点首轮实验](research_3_routing/results/FIXED_ENDPOINT_EXPERIMENT_REPORT.md)：24 个开发种子。候选路径数从 1 增至 2 时已获得大部分分流收益，增至 4 时继续改善，4 到 6 的边际收益较小。
- [固定端点扩展实验](research_3_routing/results/expanded_fixed/REPORT.md)：四个场景各用相同的 64 个开发种子，涵盖常规、压力、低可见压力及 Abilene 压力场景。候选路径数为 4 时，相比稳健单路径择优，稳健多径在四个场景中将归一化 P95 降低 0.615–0.830，违约率降低 3.80–4.96 个百分点。稳健多径在三个合成场景中也优于等分多径（ECMP），但在 Abilene 压力场景中反而比 ECMP 高 0.073（归一化 P95）和 1.76 个百分点（违约率）。见[方法对比图](research_3_routing/results/expanded_fixed/method_bars.png)和[候选路径数趋势图](research_3_routing/results/expanded_fixed/path_trends.png)。
- [补充实验](research_3_routing/results/EXTENSION_REPORT.md)：加入共享瓶颈的容量守恒验证，并用逐流离散最优分配作为局部参照。研究二的固定放置按启发式规则重放，源节点由确定性规则生成；回放中的违约率接近零，只用于比较传输时延，不能作为真实部署或端到端违约改善的证据。
- [登记检验协议与结果](research_3_routing/PROTOCOL.md)：首轮多径协议的独立测试块为 48 个种子（3000–3047）。在压力设置、可见率 0.7 下，T1（信念均值优于仅用先验）未通过，T2（稳健估计优于信念均值）通过；零可见对照表明稳健估计的收益主要来自保守余量。固定端点扩展实验属于开发阶段的探索性证据。
