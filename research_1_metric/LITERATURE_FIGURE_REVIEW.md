# 权威算力度量论文实验图复核

检索日期：2026-09-03。引用数为 Google Scholar 当日页面显示值，会随时间变化。

| 论文 | venue / Scholar 引用 | 实验图与度量规范 |
|---|---|---|
| Che et al., Rodinia: A Benchmark Suite for Heterogeneous Computing | IEEE IISWC 2009 / 4102 | 按 workload 分解 CPU/GPU speedup；运行时间组成堆叠图；功耗柱图；用应用特征 Kiviat 图证明 workload 覆盖 |
| Williams et al., Roofline | Communications of the ACM 2009 / 4059 | 双对数坐标；横轴 operational intensity、纵轴 GFLOP/s；明确计算上限和内存带宽上限；实测点与理论 ceiling 同图 |
| Reddi et al., MLPerf Inference Benchmark | ISCA 2020 / 969 | 600 多个可复现提交；按模型、场景和硬件类型分解；吞吐/延迟分开；性能相对每类最佳系统归一化；对数轴展示多个数量级；强制精度门槛与审计 |
| Danalis et al., SHOC benchmark suite | GPGPU 2010 / 883 | 多层 benchmark、跨平台比较、可扩展性能和吞吐；不把单个 FLOPS 当作所有 workload 的统一真值 |
| Prieto et al., BenchCast | IEEE TPDS 2021 / 17 | 1000 workload 样本；频率直方图、估计分布、CDF；归一化性能；KS 检验验证抽样 benchmark 与完整测量的一致性 |
| Kumar et al., Entropy-TOPSIS cloud-service evaluation | cloud-service MCDM / 19 | 权重和服务排序柱图、少量方案敏感性；缺少体系结构 benchmark 常见的跨任务性能分布和硬件实测验证 |

Google Scholar 检索入口：

- [Rodinia](https://scholar.google.com/scholar?q=Rodinia+a+benchmark+suite+for+heterogeneous+computing)
- [Roofline](https://scholar.google.com/scholar?q=Roofline+an+insightful+visual+performance+model+for+multicore+architectures)
- [MLPerf Inference](https://scholar.google.com/scholar?q=MLPerf+Inference+Benchmark+ISCA+2020)
- [SHOC](https://scholar.google.com/scholar?q=The+Scalable+Heterogeneous+Computing+SHOC+Benchmark+Suite)
- [BenchCast](https://scholar.google.com/scholar?q=Fast+accurate+processor+evaluation+through+heterogeneous+sample-based+benchmarking)
- [Entropy-TOPSIS cloud evaluation](https://scholar.google.com/scholar?q=Entropy+TOPSIS+evaluating+efficiency+of+cloud+services)

## 对实验一的直接要求

1. 综合得分不能直接称为算力真值；必须用与赋权公式独立的 benchmark 完成时间、吞吐或能效验证。
2. 必须按 CPU/GPU/NPU/网络/存储型 workload 分解，避免总体均值掩盖画像崩溃。
3. 除相关性和 NDCG 外，应报告选择 regret 的 P50/P90/P99 与完整 CDF。
4. 坐标需保留单位或清楚说明归一化参照；跨度超过一个数量级时使用对数轴。
5. 理论能力、实测能力和约束上界应分开；不能用 TOPS/FLOPS 或参数量代替端到端性能。
6. 缺失处理、参考空间和权重方法是机制消融；外部有效性仍需真实 benchmark/testbed。

