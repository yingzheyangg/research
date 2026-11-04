# 实验一真实数据验证方案

当前 `scenario.py` 是与赋权公式无关的合成节点/任务/完成时间模型，适合做可证伪的机制实验，但不能代替真实集群验证。建议采用“公开 trace + 小型测试床”两层数据方案。

## 数据来源

| 数据 | 可直接使用的指标 | 用途 |
|---|---|---|
| [Alibaba Cluster Trace 2018](https://github.com/alibaba/clusterdata) | 机器 CPU、内存、任务提交/完成、资源请求与利用率 | CPU/内存时序、任务负载和完成时间；用于公开目录掩码和任务到达过程 |
| [Google Cluster Workload Traces](https://github.com/google/cluster-workload-traces) | 任务事件、CPU/内存请求和利用率、机器调度事件 | 交叉验证任务画像、负载漂移和调度决策 |
| [Bitbrains traces](https://www.cs.huji.ac.il/labs/parallel/workload/l_benchmarks.html) | VM CPU、内存、磁盘吞吐和网络吞吐时序 | 补充网络/I/O/存储指标，检验冻结参考空间对负载变化的稳定性 |
| 自建异构测试床 | CPU/GPU/NPU 算力基准、可用内存/磁盘、带宽、端到端吞吐、I/O、内存带宽 | 补齐九指标联合观测和真实完成时间；校准硬门槛、软锚点和过供成本 |

不同数据集不能把不同节点、不同时间的指标任意拼接成一个“九维节点”。trace 用于单独指标和任务负载验证；九指标联合实验应在同一测试床上同步采集。

## 观测与切分

1. 以机器/VM ID 为节点 ID，以固定时间窗（例如 1 min）聚合资源状态。
2. 公开状态使用平台目录或服务发现日志中的静态可见性；若只有完整 trace，则随机隐藏节点只作为可控缺失对照，不作为真实隐私机制结论。
3. 按时间切分训练、验证、测试窗口，禁止同一任务 ID 跨窗口出现。训练只冻结边界和客观权重；验证只选择 `alpha`、`beta`、软锚点比例和 `lambda+`；测试只做一次评价。
4. 对历史标定只保留实际执行过的请求—节点完成时间。未被调度的节点—请求组合记为未观测，不补成反事实真值。
5. 所有统计以独立 seed/日期块为单位；同一块内的任务类型、公开比例和负载档位先聚合，再进行 cluster bootstrap 和配对检验。

## 统一测试床 CSV 接口

[`real_data_adapter.py`](./real_data_adapter.py) 用于把同一测试床上联合采集的数据转换为稀疏标定记录，不负责把不同公开 trace 拼成虚构的九维节点。

- 节点表：`timestamp,node_id,public` 加九个指标列；同一时间快照内 `node_id` 唯一。
- 任务模板表：`task_id,profile` 加任务工作量、数据量、内存/磁盘门槛和截止期字段；可选 `beta` 与 `accel_class`。
- 执行日志：`task_id,node_id,completion_time`，可选行为策略 `propensity`。同一任务模板可包含多次实际执行，适配器取同一节点上的完成时间中位数。

验证命令：

```bash
.venv-plot/bin/python real_data_adapter.py \
  --nodes data/node_states.csv \
  --tasks data/task_templates.csv \
  --executions data/execution_log.csv
```

只有在至少三个节点上留下实际执行记录的任务模板才能进入 NDCG 标定；适配器会显式报告该数量。若日志没有探索策略或倾向概率，不应把未观测节点补成反事实真值。

## 九指标映射

`c_cpu/c_gpu/c_npu` 用同一基准任务族的有效吞吐（TOP/s）表示；`b_av` 为调度时可分配带宽；`q_net` 为端到端有效吞吐；`q_io` 为顺序/随机 I/O 吞吐；`m_av/d_av` 为可分配内存/磁盘；`q_mem` 为内存带宽。每个指标必须保留单位、采样时间和测量误差/量化精度。

## 结果报告

真实数据表至少报告：候选集为空率、条件 NDCG@5、竞争比及 P90、截止期违约率、过供量、平均等待时间、序列 P90 响应时间、吞吐量、公开比例分层结果，以及 `linear (v=wz)` 和 `sqrt(w)` 两种 TOPSIS 距离口径。原始一次博弈的角点比例必须单独报告，不能用 `game_dq` 的结果替代。
