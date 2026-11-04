# 研究二实现设计

## 复用结论

当前项目可以复用，但不适合直接在现有 `CloudSimPy` 调度器上侵入式修改。原因是
CloudSimPy 的候选筛选直接读取 `Machine.cpu/memory` 真值，而研究二要求在线策略不能
读取隐藏状态；另外该仓库已有未提交修改。当前实现因此采用独立 POMDP 环境，只读复用
`research_1_metric` 的以下稳定接口：

- 九维节点与四类任务生成器；
- 固定分位数归一化边界；
- 熵权/CRITIC 一次博弈组合冻结权重；
- 任务需求锚点、硬资源需求和非线性端到端执行时间模型。

CloudSimPy 的异构节点、队列和网络传输思想被保留为环境语义，但没有改动原文件。后续若
接真实 trace，只需替换 `model.generate_episode`，策略与评估层不需要读取真值接口。

## 推导到代码的映射

| 推导机制 | 实现位置 |
|---|---|
| 扩展状态、观测缓存、belief | `environment.ActiveProbeEnv` |
| 异步成功/失败/延迟 probe | `PendingProbe`, `_issue_probe`, `_deliver_probes` |
| 机会约束准入 | `_hard_probability`, `_estimated_finish_samples`, `_candidate_nodes` |
| 非对称需求匹配与 rank 双射 | `_match_loss`, `decision` |
| GRU 近似 belief 记忆 | `ppo.ActorCritic` |
| PPO 均值/风险 critic | `ppo.PPOTrainer.update` |
| CVaR 阈值与拉格朗日更新（保留的旧实现，当前主张不使用） | `ppo.PPOTrainer.update` |
| 右删失和统一任务风险 | `environment.metrics` |
| 同步向量环境 | `environment.SyncVectorActiveProbeEnv` |
| 批量 GRU rollout 与序列 minibatch | `ppo.PPOTrainer.collect_rollouts`, `update` |
| 单服务器本地执行队列（真实完成时间） | `Config.local_mode="queued-observed"`, `environment._local_finish` |
| 到达过程（间隔、成组、每槽任务数） | `Config.arrival_gap`, `burst_size`, `arrival_rate`, `environment.arrival_step` |
| 每个时间步的多个决策槽，探测只在第一个槽 | `Config.decisions_per_step`, `environment._slot` |
| 学习探测头可探测任意无在途探测的节点 | `Config.free_probe_targets` |
| 指针式调度头（对 rank 槽打分） | `Config.pointer_schedule_head`, `ppo.ActorCritic` |
| 解耦控制器（GRU 调度加覆盖探测规则） | `run_decoupled_confirmation.GruRuleProbe` |
| 第二条工作负载（Azure Packing Trace 2020 转作业） | `prepare_azure_trace.py`, `Config.trace_file`, `data/azure_packing_jobs.csv` |

随机数分为隐藏轨迹、基础观测和 probe 三条独立流。同一个 evaluation seed 下，各方法
面对同一节点、任务和隐藏负载轨迹；probe 次数不会改变后续外生负载。

当前每步最多探测一个节点（`Qmax=1`），因此不存在批量探测的非可加联合 VOI。候选门控
使用不确定度、任务紧迫度、never-seen 状态和预算成本构成的可计算 VOI 代理，最终节点由
PPO probe head 选择；它不是式 (R2-30) 的完整反事实 Monte Carlo 求值。这一近似必须通过
随机 probe 对照检验，未胜出时不能宣称 VOI 机制有效。检验结果是学到的探测头没有胜出随机探测，手工 VOI 在可见率扫描中也不如随机探测，因此论文不宣称 VOI 或学习探测对象选择有效；当前的解耦控制器用覆盖规则（探测最久未探测、没有探测在途的节点）替代探测头。

## 环境扩展

相对 `MATH_DERIVATION.md`，当前环境有四处改动，均由诊断驱动：

1. 本地执行从"容量无限、按信念计时、永不违约"改为单服务器 FIFO 队列和真实完成时间（慢速比 1.75，主机准确观测自己的队列）。旧设定下 DRL 只是学到"能本地就本地"的捷径，使节点选择几乎不起作用。
2. 到达过程可配置：到达间隔 `arrival_gap`、成组 `burst_size`、每个到达槽的任务数 `arrival_rate`。`horizon` 是决策步数，任务数为 `horizon // arrival_gap * arrival_rate`。默认值（每步一个任务）与旧环境逐位一致。
3. 每个时间步有 `decisions_per_step` 个决策槽，时间只在最后一个槽之后前进；空闲槽只能推迟且无成本；探测只在第一个槽发起。每个回合的调用次数固定为 `horizon * decisions_per_step`，批量 rollout 因此保持同步。
4. 完成时间按真实执行时间计算，超过 4 倍回合时长或不可执行的任务按上限计，不再按回合末截断。

另外，`Config.trace_file` 可以指定重放文件（Alibaba 作业格式），默认是 CloudSimPy 自带的 Alibaba 文件，默认行为逐位不变。`prepare_azure_trace.py` 把 Azure 的 VM 请求 trace 转成这种格式：同一租户同一分钟启动的 VM 记为一个作业，时长、核数比例、内存比例各乘一个常数使训练块中位数等于 Alibaba 的中位数并裁剪到 Alibaba 的取值范围，作业按启动时间排序并抽样到约 3.1 万行，再按 60/20/20 切成时间段。

## 训练协议

训练预算按独立的 `environment steps`（回合数乘 `horizon`）计。正式设置（`run_stage2.py`，B 组配置）：256 条环境 lane 同步采样，400 万 environment steps，学习率与熵系数线性衰减到底，每 10 个 update 在检查点窗口上评价并保存最佳检查点，4 个 PPO epoch，对完整 episode 序列做 minibatch 以保持 GRU 的时间顺序。检查点窗口：R5、R10 用验证块窗口 0–79，R20 用 0–39，评估窗口与之不重叠。关闭 `free_probe_targets`，机会准入 \(\epsilon=0.1\)（在先导中按训练块选定，GRU 没有再调）。每个设置训练 3 个模型（种子 101、198、295），补充种子 392、489。训练耗时约为：R5 一小时，R10 约一个半小时，R20 四个多小时（3 个进程并行）。

向量层批量执行策略网络，环境内部同时对 belief samples 和所有候选节点执行 NumPy 批量完成时间计算。每条 lane 仍保留独立随机数流和 pending/queue 状态，并通过逐步等价测试保证与单环境语义一致。默认配置下的环境行为由回归测试固定：新增的到达和决策槽参数取默认值时，已保存结果逐位复现。

## 实验矩阵

按 `EXPERIMENT_PROPOSITIONS.md` 的四个主张组织，四种恒定每节点负载设置（R5-2、R5-3、R10、R20）。

- **主比较（H2）**：解耦控制器、GRU 自己的探测头、匹配基线（信念最快节点加每步随机探测）、ε 调优的覆盖探测启发式，以及揭示状态上限，在相同 workload 窗口上评价（`run_decoupled_confirmation.py`、`run_heuristic_frontier.py`、`analyze_heuristic_frontier.py`）。
- **信息与探测价值（H1）**：无探测、随机探测、揭示状态；同一 GRU 关闭探测。
- **探测对象选择（H3）**：学到的、随机的、覆盖规则的探测，含次数匹配臂（`run_probe_decomposition.py`），以及不训练的余量诊断（`run_probe_target_headroom.py`）。
- **节点选择与前瞻**：把节点换成信念最快、事后真实最快、best-fit，以及"先探测再推迟再放置"的手写规则（`run_node_headroom.py`）。
- **风险与准入（H4）**：机会准入对点估计准入的匹配拒绝率比较与校准表（`run_admission_current.py`）；信念校准修正后的比较（`run_admission_calibrated.py`）与过度自信来源检查（`run_calibration_queue_check.py`）；ε 前沿。
- 完全可见的参照、前馈 PPO 和置乱可信度等机制消融作为参考保留；旧协议中的 `GRU-PPO-K4`、`Fixed-VOI-probe-K4` 和三个 CVaR 阈值只在旧版环境里评估过。

每个方法在相同的独立 workload 窗口上评价，原始 episode 数据不先聚合。统计以窗口为独立单位，配对后做自助法；登记检验报告 Bonferroni 区间。

## 结论边界

这是合成机制实验，可用于检验设计闭环和消融方向，不能替代真实生产 trace 的外部有效性。节点来自研究一的生成器，任务来自一条 Alibaba trace 的窗口，加速器类别、网络和 I/O 沿用研究一的画像。trace 行按 60/20/20 切成互不重叠的训练、验证、测试块，每个回合窗口的步长等于每回合任务数，避免相邻窗口共享任务。验证阶段只用于检查点选择和确认，测试块窗口只用一次。

节点数、到达间隔和决策槽数是在看过诊断结果后选的；解耦控制器和补充的 2 个种子也是事后决策。每步最多一次探测，所以节点数加倍时每个节点每步被探测的机会减半，探测预算按节点数同比放大。结论只能表述为"在每节点负载使节点之间出现竞争的区间内成立"。

CloudSimPy 的 CPU/GPU/NPU-like 回放入口为 `run_real_trace_replay.py`。它提供真实 Alibaba trace 的事件级回放和异构配置敏感性；这些配置不是实体硬件测量，外部有效性仍需在 CPU、GPU、NPU 测试床上采集实测运行时间、传输时间和利用率后确认。
