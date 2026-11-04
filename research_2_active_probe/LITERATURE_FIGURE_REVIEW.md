# 权威资源调度论文实验图复核

检索日期：2026-09-03。引用数为 Google Scholar 当日页面显示值，会随时间变化。

| 论文 |  venue / Scholar 引用 | 与研究二最相关的实验图组织 |
|---|---|---|
| Mao et al., Resource Management with Deep Reinforcement Learning | HotNets 2016 / 2173 | 不同负载与资源规模折线；学习策略与启发式端到端比较 |
| Mao et al., Learning Scheduling Algorithms for Data Processing Clusters (Decima) | SIGCOMM 2019 / 1179 | 100 次实验的平均 JCT CDF；连续到达时间序列；多资源敏感性；组件消融误差线；学习曲线与推理延迟 CDF；模拟器与 Spark 实机保真度 |
| Xiao et al., Gandiva | OSDI 2018 / 868 | 真实集群时间序列、资源利用率、模型搜索完成时间与规模扩展；机制贡献通过多个工作负载分开呈现 |
| Mahajan et al., Themis | NSDI 2020 / 409 | 测试床上的公平性 CDF与 GPU-time 柱图；模拟器上的工作负载构成扫描；50/95 分位调度开销 |
| Qiao et al., Pollux | OSDI 2021 / 399 | 8 条独立 workload traces；公平性 CDF；负载、调度间隔、干扰扫描；误差条/带为 95% CI；测试床校准模拟器 |
| Subramanya et al., Sia | SOSP 2023 / 161 | 异构集群上的 JCT/goodput 比较、规模扩展、消融与调度开销；真实 trace 与合成扩展场景并列 |
| Zhang et al., Constrained Risk-Sensitive DRL for eMBB-URLLC | IEEE TWC 2024 / 26 | 约 1e6 训练步收敛曲线；800 次独立测试；均值及 1/99 分位带；经验 PDF/CDF；不同风险水平与到达率扫描 |

Google Scholar 检索入口：

- [DeepRM](https://scholar.google.com/scholar?q=Resource+management+with+deep+reinforcement+learning)
- [Decima](https://scholar.google.com/scholar?q=Learning+scheduling+algorithms+for+data+processing+clusters)
- [Gandiva](https://scholar.google.com/scholar?q=Gandiva+introspective+cluster+scheduling+for+deep+learning)
- [Themis](https://scholar.google.com/scholar?q=Themis+fair+and+efficient+GPU+cluster+scheduling)
- [Pollux](https://scholar.google.com/scholar?q=Pollux+co-adaptive+cluster+scheduling+for+goodput-optimized+deep+learning)
- [Sia](https://scholar.google.com/scholar?q=Sia+heterogeneity-aware+goodput-optimized+ML-cluster+scheduling)
- [Risk-sensitive joint scheduling](https://scholar.google.com/scholar?q=Constrained+risk-sensitive+deep+reinforcement+learning+eMBB+URLLC+joint+scheduling)

## 对研究二的硬性修改结论

1. 不能用单个训练 seed 的 20 个 episode 置信区间作为学习算法稳定性证据；必须拆分模型 seed 与 workload block。
2. 主图应优先给端到端 JCT/slowdown 或风险分布 CDF、负载敏感性和真实/trace 工作负载结果；综合森林图只适合作为补充图。
3. 风险算法必须给经验 PDF/CDF、风险水平扫描和约束间隙；风险乘子触顶但约束未满足时必须明确判为不可行。
4. 调度开销至少报告中位数和 P95；主动探测还要报告次数、失败、超时、返回延迟与 belief 误差。
5. 消融必须保持相同 workload seed 并使用配对统计；模型超参数选择、验证集和最终测试集必须隔离。
6. 合成仿真不能单独支撑系统结论；至少加入公开 trace 校准任务窗口，并保留合成 workload 作为泛化测试。
