# 研究二调度算法对比

新增 **P90 Finish Greedy** 后，两组扫描各比较五种方法。该算法沿用相同的准入条件和覆盖探测规则。它比较已准入远端节点的预计完工时间第 90 百分位和可按期完成的本地方案，选择最小值对应的方案。远端预测计入预计排队时间。第 90 百分位由 32 个样本按最近秩计算。

每组扫描覆盖 8 档。新增方法在每档的 59 个验证窗口上回放，共新增 944 条记录。各方法每回合均使用 24 次覆盖探测。图中每点为对应指标的均值，纵轴局部放大。

固定 10 个可用远端节点时的接纳任务违约率如下。

| 每回合任务数 | Earliest Predicted Finish | P90 Finish Greedy | GRU-PPO (Ours) |
|---|---:|---:|---:|
| 32 | 16.28% | 12.84% | 7.56% |
| 64 | 29.90% | 27.26% | 27.32% |

每回合 32 个任务时，GRU-PPO 相比 P90 Finish Greedy 的违约率低 5.28 个百分点，差值的窗口配对 95% 自助区间为 [−8.33, −2.43]。每回合 64 个任务时，差值为 +0.06 个百分点，区间为 [−2.72, 2.89]。这些差值来自验证块上的补充比较。

| 横轴 | (a) 平均完成用时 | (b) 接纳任务违约率 | (c) 任务拒绝率 |
|---|---|---|---|
| 任务量 | [PDF](scheduler_trends_tasks_zoom_means_a.pdf) | [PDF](scheduler_trends_tasks_zoom_means_b.pdf) | [PDF](scheduler_trends_tasks_zoom_means_c.pdf) |
| 可用节点数 | [PDF](scheduler_trends_nodes_zoom_means_a.pdf) | [PDF](scheduler_trends_nodes_zoom_means_b.pdf) | [PDF](scheduler_trends_nodes_zoom_means_c.pdf) |

逐窗口数据和曲线数据按扫描保存。[任务量数据](tasks) · [节点数数据](nodes)

原有四种方法的配置见加密扫描说明。[实验协议](../scheduler_trends_dense_20261124/RESULTS.md)

复现时，为两组分别使用运行脚本 `run_scheduler_trends` 的 `--dense --add-p90-to` 参数，并将 `--add-p90-to` 指向原四种方法的对应扫描目录。绘图使用 `plot_scheduler_trends --zoom --means-only --split --export`。
