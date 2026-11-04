# 研究二科研图说明

## Figure 1：主结果比较

`research_2_fig_main_comparison` 同时报告平均成本、截止期违约率、episode 尾部风险
CVaR 和候选误纳率。点为 20 个独立 seed block 的估计，误差线为 block bootstrap
95% 置信区间。本文方法以橙色表示，完整状态 oracle 为黑色，基线为蓝色，消融为绿色。

## Figure 2：机制消融

`research_2_fig_mechanism_ablations` 使用相同 seed 的配对差值，定义为“消融方法减完整方法”；
正值表示消融更差，负值表示消融更好。无机会准入显著增大违约率和 episode 最坏违约，
而随机 probe 与对称匹配在本轮中优于完整方法，因此对应机制尚未得到实证支持。

## Figure 3：可见率趋势

`research_2_fig_visibility_trend` 展示主动探测收益随基础可见率提高而减小。右图灰带为完全可见
条件下预注册的等价界 `[-0.10, 0.10]`；`v=1` 的配对 TOST 为 `p=0.002`。

## Figure 4：训练诊断

`research_2_fig_training_diagnostics` 展示 batch CVaR 和风险乘子。风险乘子在第 6 个 update 达到
配置上限 `0.25`，而 batch CVaR 始终高于约束 `zeta=0.35`。因此当前 GRU-CVaR 策略是
可运行的风险敏感基线，但尚未得到满足约束的可行解；论文中不能表述为“CVaR 约束已满足”。

每幅图均提供 400 dpi PNG 和嵌入 TrueType 字体的矢量 PDF。
