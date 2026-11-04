# 图注

## Figure 1 - Benchmark distributions

六套独立 benchmark suites 上 18,000 个任务/方法的 regret 分布。左图为完整 CDF，中图
给出 P50/P90/P99，右图比较 NDCG@5 与真实平均 regret。菱形为方法总体均值，小圆点为
各 workload suite。结果显示排序质量与端到端 regret 并非单调对应。

## Figure 2 - Workload generalization

7 种方法在 mixed ID、CPU/GPU/NPU/ETL OOD 和 Alibaba 校准任务上的平均 regret 与
NDCG@5。单元格保留数值，颜色仅用于帮助比较。不存在跨画像统一最优方法。

## Figure 3 - Frozen reference and missingness

实验 A/B 的核心机制。前两栏显示共享冻结参考空间消除跨主体漂移和秩反转；后两栏显示
把未知状态填 0 会改变权重并降低条件 NDCG，而均值填补在当前统计量下与排除未知等价。

## Figure 4 - Weighting and matching

实验 C/D 的赋权与匹配结果。误差线以 30 个独立 trial 为统计单位。原始 Game 与 Entropy
几乎重合；需求匹配能降低 score-only 的完成时间长尾，但 under-only 在当前合成队列上
仍优于预设非对称惩罚。

## Figure 5 - Robustness and dimension recovery

样本规模收敛、测量噪声，以及需求相关维度配比的恢复。误差线为 30-trial 95% 区间。
DQ-dimension 显著降低维度误差，但其条件 NDCG 并非所有方法中最高。

所有图均提供 400 dpi PNG 和嵌入 TrueType 字体的矢量 PDF。

