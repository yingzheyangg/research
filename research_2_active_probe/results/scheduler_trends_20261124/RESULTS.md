# 研究二调度算法趋势对比

两组实验回放 Alibaba 验证块。每个横轴取值使用相同的 59 个不重叠任务窗口。匹配排序贪心、最早完工贪心、前馈 PPO 和本文方法（GRU-PPO）使用相同的覆盖探测规则，每窗口发起 24 次探测。机会准入阈值固定为 0.1。两种 PPO 均使用此前在 R10 训练完成的 3 个模型，回放期间保持模型参数固定。

| 实验 | 横轴 | 固定条件 |
|---|---|---|
| 任务量扫描 | 每回合到达 16、32、48、64 个任务 | 10 个可用远端节点，32 个时间步，每两步一批到达，每步 2 个调度决策槽 |
| 节点数扫描 | 可用远端节点数为 4、6、8、10 | 32 个到达任务，每两步到达 2 个，每步 2 个调度决策槽 |

任务量扫描改变每批任务数（1–4），不同任务量使用同一窗口内的任务前缀。节点扫描以固定 10 节点池为基础，每个窗口使用嵌套的节点子集。不可用节点屏蔽观测、探测和放置。本地执行容量固定。扫描反映现有 R10 策略在负载和节点可用性变化下的表现。

## 结果与图注

| 实验变化 | 本文方法的已完成任务平均用时 | 接纳任务违约率 | 拒绝率 | 全到达任务准时完成率 |
|---|---:|---:|---:|---:|
| 每回合任务从 16 增至 64 | 4.69 → 8.26 分钟 | 3.96% → 27.32% | 5.76% → 7.41% | 90.57% → 67.18% |
| 可用远端节点从 4 增至 10 | 7.10 → 6.24 分钟 | 13.98% → 7.56% | 19.16% → 5.97% | 70.00% → 87.13% |

两种学习方法的曲线接近。两种贪心在不少条件下的已完成任务用时更短，违约率和执行溢出率也更高。例如每回合 32 个任务、10 个远端节点时，最早完工贪心的已完成任务平均用时为 2.97 分钟，执行溢出率为 12.82%。本文方法分别为 6.24 分钟和 5.24%。完成用时应与违约率、拒绝率和执行溢出率一起解读。

图中用时从任务到达到实际完成计量，包括等待与执行。该指标汇总在仿真完成上限内确已完成的任务。接纳任务违约率把已接纳但未服务和执行溢出计为违约。拒绝率的分母为全部到达任务。误差棒为按窗口重采样 2,000 次得到的点态 95% 自助区间。比例先在窗口内平均模型种子，用时在重采样窗口内汇总总时间和完成任务数后相除。这些区间反映给定模型下的窗口抽样变动。

- 任务量扫描 [折线图 PDF](scheduler_trends_tasks.pdf) · [绘图数据](tasks/curves.csv) · [逐窗口数据](tasks/episodes.csv)
- 节点数扫描 [折线图 PDF](scheduler_trends_nodes.pdf) · [绘图数据](nodes/curves.csv) · [逐窗口数据](nodes/episodes.csv)

## 复现

从工作区根目录运行以下命令，输出位置可替换为其他新目录。

```sh
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_scheduler_trends \
  --sweep tasks --output research_2_active_probe/results/trends_replay/tasks
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_scheduler_trends \
  --sweep nodes --output research_2_active_probe/results/trends_replay/nodes
/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python \
  -m research_2_active_probe.plot_scheduler_trends research_2_active_probe/results/trends_replay --export
```
