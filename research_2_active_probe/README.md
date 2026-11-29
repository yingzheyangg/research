# 研究二：主动探测与部分可观测调度

本项目复用研究一的任务/节点生成、固定归一化、指标权重及端到端执行模型，实现带信念状态、异步探测、机会准入和 GRU 调度器的实验。当前解释口径是 H1–H4，登记检验是解耦控制器的 P1、P2。

## 当前入口

| 内容 | 文件 |
|---|---|
| 实验主张、登记状态与事后决策 | [EXPERIMENT_PROPOSITIONS.md](EXPERIMENT_PROPOSITIONS.md) |
| 结果解释和限制 | [RESULTS_INTERPRETATION.md](RESULTS_INTERPRETATION.md) |
| 论文章节草稿 | [CHAPTER4_REWRITE.md](CHAPTER4_REWRITE.md) |
| 当前实现设计 | [DESIGN.md](DESIGN.md) |
| 目录与脚本导航 | [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) |
| 实验结果分类 | [results/README.md](results/README.md) |
| 当前11张独立结果图（含训练损失） | [独立结果图索引](results/figures/chapter4_polished/独立结果图索引.md) |
| 新增六张算法趋势对比图 | 见下方“算法趋势对比图” |
| 坐标、单位、差值方向与显示范围 | [坐标汇总](results/figures/chapter4_polished/docs/实验结果图坐标汇总.md) |
| 绘图环境、重画和复检 | [docs/FIGURE_WORKFLOW.md](docs/FIGURE_WORKFLOW.md) |

当前测试证据包括 Alibaba 三种子登记确认、Azure 零样本迁移和 Azure R10 重训。5种子扩展、标准差校准和队列来源检查属于事后补充或诊断；必须分开交代。Azure 重训复用了零样本实验的测试行。

results/publication*、results/archive/ 是旧环境历史产物。旧 P3/CVaR 约束不能作为当前已成立结论。整理前的完整入口说明保存在 [历史README](docs/history/README_legacy_20261103.md)，仅供追溯。

## 算法趋势对比图

这六张单图来自加密扫描实验，比较 Match-Loss Greedy、Earliest Predicted Finish、P90 Finish Greedy、Feedforward PPO 和 GRU-PPO（Ours）。图中只绘制各档位的综合均值，不显示误差棒。任务量扫描的横轴为每回合到达任务数，节点数扫描的横轴为可用远端节点数。

| 扫描变量 | 平均完成用时 | 接纳任务违约率 | 任务拒绝率 |
|---|---|---|---|
| 任务量 | [PNG](results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_a.png) · [PDF](results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_a.pdf) | [PNG](results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_b.png) · [PDF](results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_b.pdf) | [PNG](results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_c.png) · [PDF](results/scheduler_trends_p90_20261124/scheduler_trends_tasks_zoom_means_c.pdf) |
| 可用节点数 | [PNG](results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_a.png) · [PDF](results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_a.pdf) | [PNG](results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_b.png) · [PDF](results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_b.pdf) | [PNG](results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_c.png) · [PDF](results/scheduler_trends_p90_20261124/scheduler_trends_nodes_zoom_means_c.pdf) |

实验协议、逐窗口数据和复现说明见 [P90 Finish Greedy 补充结果](results/scheduler_trends_p90_20261124/RESULTS.md)。

## 运行环境与已有结果

训练/实验从工作区根目录 /Users/sienna/research 运行；现有本机环境为 CloudSimPy/.venv/bin/python。项目 [requirements.txt](requirements.txt) 列出核心依赖。绘图使用独立环境和 [requirements-plot.txt](requirements-plot.txt)，不需要 Torch 或重新训练。

查看实验参数，不运行训练：

~~~sh
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_stage2 --help
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_decoupled_confirmation --help
~~~

主要入口：

| 脚本 | 用途 |
|---|---|
| run_stage2.py | 当前设置的 GRU 训练与验证 |
| run_decoupled_confirmation.py | 解耦控制器的一次性测试块确认 |
| run_heuristic_frontier.py、analyze_heuristic_frontier.py | ε 扫描及风险匹配分析 |
| run_probe_decomposition.py、run_probe_target_headroom.py | 探测头分解与目标余量 |
| run_admission_current.py | 当前环境机会准入对点估计准入 |
| run_admission_calibrated.py | 事后标准差校准与匹配拒绝率比较 |
| run_calibration_queue_check.py | 事后队列等待与过度自信来源检查 |
| run_node_headroom.py、compare_trained_vs_rules.py | 节点选择余量及学习/规则比较 |
| prepare_azure_trace.py | 将 Azure 输入转换为现有任务格式 |
| plot_chapter4_polished.py | 读取已有结果生成当前独立论文图 |
| check_chapter4_polished.py、check_chapter4_axes.py、check_training_loss_figure.py | 最终文件、坐标语义及训练曲线数据检查 |

实验脚本含结果存在性/协议保护。已有确认性测试不因重画或整理而重跑。诊断脚本和训练脚本不是重画步骤。

现有测试入口：

~~~sh
CloudSimPy/.venv/bin/python -m unittest research_2_active_probe.test_active_probe -v
~~~

当前实验入口仍从部分历史命名模块导入公共函数，因此保留全部 Python 文件原路径。具体依赖与后续代码拆分注意事项见项目结构说明。
