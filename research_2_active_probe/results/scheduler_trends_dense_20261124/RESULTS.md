# 研究二调度算法加密扫描

| 实验 | 横坐标 | 固定条件 |
|---|---|---|
| 任务量扫描 | 每回合到达 8、16、24、32、40、48、56、64 个任务 | 10 个可用远端节点 |
| 节点数扫描 | 可用远端节点为 3、4、5、6、7、8、9、10 个 | 每回合到达 32 个任务 |

每个档位在相同的 59 个非重叠 Alibaba 验证窗口上比较匹配排序贪心、最早完工贪心、前馈 PPO、本文方法（GRU-PPO）。两种 PPO 都使用此前训练的 3 个 R10 模型，推理时固定模型参数。所有方法每回合使用 24 次覆盖探测。两组各 8 档，共 7,552 条回放记录，8 个新增档位贡献其中的 3,776 条。

任务量扫描固定回合为 32 步、每步 2 个调度决策槽。每两步设置一个到达时点，将任务按取整后的累积数均匀分配到 16 个时点，同一窗口内的不同负载使用相同任务序列的前缀。节点数扫描对每个窗口使用嵌套的节点子集，保持本地执行容量固定。不同档位沿用同一任务窗口和外生负载轨迹。

任务量超过 32 个后，本文方法的违约率点估计随负载上升。32、40、48、56 和 64 个任务分别对应 7.56%、12.98%、15.97%、19.42% 和 27.32%。节点从 3 个增至 10 个时，本文方法的拒绝率从 24.65% 逐档降至 5.97%，违约率总体从 16.54% 降至 7.56%。已完成任务的平均用时在相邻节点档位之间有波动。

图中平均用时统计在仿真完成上限内成功完成的任务，包含从到达到实际完成的等待和执行时间。违约率的分母为接纳任务，执行溢出和未服务计为违约。拒绝率的分母为全部到达任务。误差棒为按窗口重采样 2,000 次得到的点态 95% 自助区间。各档的窗口重复使用，统计时按窗口配对。

- [任务量扫描 PDF](scheduler_trends_tasks.pdf) · [曲线数据](tasks/curves.csv) · [逐窗口数据](tasks/episodes.csv)
- [节点数扫描 PDF](scheduler_trends_nodes.pdf) · [曲线数据](nodes/curves.csv) · [逐窗口数据](nodes/episodes.csv)

放大版按各子图的数据范围调整纵轴。双斜线表示省略了零点附近的刻度，T 形误差棒的两个横帽分别标出 95% 区间的下限和上限。

- [任务量扫描放大版 PDF](scheduler_trends_tasks_zoom.pdf)
- [节点数扫描放大版 PDF](scheduler_trends_nodes_zoom.pdf)

仅显示汇总值的版本保留纵轴局部放大。每个点代表该算法在对应档位的指标均值。置信区间存于各组的 `curves.csv`。

- [任务量扫描汇总值折线图 PDF](scheduler_trends_tasks_zoom_means.pdf)
- [节点数扫描汇总值折线图 PDF](scheduler_trends_nodes_zoom_means.pdf)

六张单图使用以下英文图例。四种调度策略都采用相同的覆盖探测规则，优先探测观测最久未更新且没有探测请求在途的可用远端节点。

| 图例 | 调度规则 |
|---|---|
| Match-Loss Greedy | 在通过准入的远端节点中选匹配损失最小者。无远端候选时，若本地可按期完成则本地执行，否则拒绝。匹配损失按任务需求、估计资源和观测置信度计算。 |
| Earliest Predicted Finish | 比较通过准入的远端节点和可按期完成的本地执行选项，选择预计最早完成者。远端预测按有限完成时间样本的中位数计算，并计入排队等待。 |
| Feedforward PPO | 由前馈网络的 PPO 策略选择调度动作。 |
| GRU-PPO (Ours) | 由带 GRU 的 PPO 策略选择调度动作。 |

| 横轴 | (a) 平均完成用时 | (b) 接纳任务违约率 | (c) 任务拒绝率 |
|---|---|---|---|
| 任务量 | [PDF](scheduler_trends_tasks_zoom_means_a.pdf) | [PDF](scheduler_trends_tasks_zoom_means_b.pdf) | [PDF](scheduler_trends_tasks_zoom_means_c.pdf) |
| 可用节点数 | [PDF](scheduler_trends_nodes_zoom_means_a.pdf) | [PDF](scheduler_trends_nodes_zoom_means_b.pdf) | [PDF](scheduler_trends_nodes_zoom_means_c.pdf) |

## 复现

从工作区根目录运行以下命令。

```sh
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_scheduler_trends \
  --sweep tasks --dense --output research_2_active_probe/results/trends_dense_replay/tasks
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_scheduler_trends \
  --sweep nodes --dense --output research_2_active_probe/results/trends_dense_replay/nodes
/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python \
  -m research_2_active_probe.plot_scheduler_trends research_2_active_probe/results/trends_dense_replay --export
```

在绘图命令末尾添加 `--zoom` 可导出纵轴放大版。添加 `--zoom --means-only --split` 可导出六张仅显示汇总值的单图。
