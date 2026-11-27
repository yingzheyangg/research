# 图4-9拆图

四组设置各含原登记模型种子101、198、295；PPO更新1–489。浅细线为3个种子的原始轨迹；粗线为各种子尾随20次更新滑动平均的算术均值，前19次使用已有更新；浅色带为3条平滑轨迹的最小值至最大值，不是置信区间。仅成本价值损失使用对数纵轴。训练损失用于过程诊断，不能直接排名测试性能。

运行 `plot_fig4_9_split.py` 预览，增加 `--export` 导出600 dpi PNG、PDF及SVG。

- 总训练损失：[PNG](../figures/fig4_9_a_总训练损失.png) · [PDF](../figures/fig4_9_a_总训练损失.pdf) · [SVG](../figures/fig4_9_a_总训练损失.svg)
- 策略损失：[PNG](../figures/fig4_9_b_策略损失.png) · [PDF](../figures/fig4_9_b_策略损失.pdf) · [SVG](../figures/fig4_9_b_策略损失.svg)
- 成本价值损失：[PNG](../figures/fig4_9_c_成本价值损失.png) · [PDF](../figures/fig4_9_c_成本价值损失.pdf) · [SVG](../figures/fig4_9_c_成本价值损失.svg)
