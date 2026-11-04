# 研究二本次实验柱状图与折线图

数据来源为上级目录的本次 protocol、episodes、training 和 sensitivity CSV。
本次有 5 个模型种子，每个种子评价相同的 20 个 workload block；
共 100 个方法内 episode 记录，不能视为同样数量的独立工作负载。

## 柱状图

- `research_2_claim_1_admission_bars`：误纳、违约、episode CVaR、成本、拒绝和删失。
- `research_2_claim_2_probing_bars`：总成本、belief MAE、探测次数和违约。
- `research_2_claim_2_matched_budget_bars`：相同最多四次探测预算下的随机、手工 VOI 和学习选择。
- `research_2_claim_3_risk_bars`：GRU-PPO 与 Proposed 的成本、风险和服务代价。

柱高为跨模型种子和工作负载的均值。episode CVaR 先在每个模型种子的工作负载
上计算，再对种子取平均；它不是任务级 CVaR 或 episode 最大风险的简单均值。
误差线为 5000 次交叉 bootstrap 的 95% 百分位区间，分别重采样模型种子和工作负载；
误差线不表示显著性检验，也不表示策略间配对差值区间。

## 折线图

- `research_2_risk_training_lines`：各模型种子的测试 episode CVaR、训练 CVaR 和风险乘子。
  训练 CVaR 使用每个种子 15 update 的移动中位数后，再取跨种子中位数；风险乘子为原始值。
- `research_2_sensitivity_lines`：Proposed 在可见率、隐藏负载和预算扫描中的成本与违约率。
  粗线为跨种子均值，淡线为各模型种子；这些是单策略敏感性，不能证明相对基线收益。

## 解释限制

探测组的实际探测次数不相同，图2不能隔离探测对象选择的独立作用。准入和固定探测
组是同一个训练策略的执行时干预，未分别重新训练。风险柱状图仅在一个冻结阈值
下比较，不能视为风险—成本前沿扫描。完成时间仍采用现有环境的 horizon 截断口径，
删失任务的最终风险可能被低估。显示的概率是经验结果，不能作为机会约束理论保证。
历史 `research_2_fig_6_holdout_confirmation` 不属于本次训练结果，应另行标注。

PNG 为 400 dpi，PDF 为矢量格式。`figure_data.csv` 保存柱高及区间。
