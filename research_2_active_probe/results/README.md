# 研究二实验结果目录

现行协议见 [EXPERIMENT_PROPOSITIONS.md](../EXPERIMENT_PROPOSITIONS.md)。下表区分测试块登记确认、事后补充、训练产物、探索诊断和历史协议；目录名不能替代证据等级。

## 当前论文图与说明

- [P90 Finish Greedy 补充对比总索引](scheduler_p90_all_20261124/RESULTS.md) 包含任务量和节点数趋势、固定场景、Alibaba 测试、Azure 迁移、启发式参数调优、可见率和准入对比。
- [11张独立结果图索引](figures/chapter4_polished/独立结果图索引.md)：图4-1至4-9和补图S4-1、S4-2，包含训练损失曲线。
- [三张验证图索引](figures/chapter4_validation/README.md)：训练稳定性、训练效率和各场景调度性能；读取已有日志和测试块结果，不重跑训练。
- [坐标汇总](figures/chapter4_polished/docs/实验结果图坐标汇总.md)：指标允许取值、实际记录和显示范围分开列示。
- [正文说明](figures/chapter4_polished/docs/图型分析与图注.md)：样本量、差值方向、统计区间和限制；不嵌入图片。
- [绘图重现步骤](../docs/FIGURE_WORKFLOW.md)。
- figures/chapter4/ 保留原8张PNG，当前使用 chapter4_polished/figures/。PNG、PDF、SVG是同图不同格式，不是三份独立证据。

## 测试块结果

| 目录 | 用途与证据边界 |
|---|---|
| final_test_decoupled/ | Alibaba四设置的3种子登记确认：P1/P2；主结果 |
| final_test_decoupled_5seeds/ | 看到结果后追加的5种子稳健性补充；不替代3种子登记结果 |
| final_test_azure_zero_shot/ | Alibaba模型在Azure上的零样本迁移测试块登记结果 |
| final_test_azure_trained/ | Azure训练块重训的R10模型测试结果；第二次使用相同Azure测试行，不是独立测试集 |
| final_test_n5/ | 更早的5节点、未解耦控制器登记确认；与当前解耦控制器区分 |

上述四设置通常为 n5_gap2、n5_gap3、n10_scaled、n20_scaled；Azure目录使用其az前缀设置。每次实验的协议JSON、原始episodes和comparison CSV一并保留。

## 训练与验证产物

| 目录 | 用途 |
|---|---|
| stage2_n5g2_nofree/、stage2_n5g3_nofree/、stage2_n10s/、stage2_n20s/ | 当前四设置的GRU检查点、训练日志与验证记录。原登记种子101、198、295；392、489属于事后补充 |
| stage2_az_n10s/ | Azure R10重训的检查点、训练日志与验证记录 |
| stage2/ | 早期stage-2训练及规则基线，用于优化检查和对应比较 |
| stage2_n5g2/、stage2_n5g3/ | free_probe_targets开启的版本，不与nofree当前设置混用 |
| azure_zero_shot_validation/ | Azure零样本迁移的探索性验证 |
| azure_trained_validation/ | Azure R10重训模型的探索性验证比较 |

图4-9读取四个Alibaba当前设置的训练日志，固定用101、198、295，不含事后种子或Azure重训；损失变化是训练诊断，不是测试性能证据。

## 主题诊断

diagnostics/ 按实验主题和设置命名。最新补充：

- admission_calibrated_*：事后标准差校准；系数在训练块选取，验证窗口比较匹配拒绝率下的机会准入和点估计准入；测试块未使用。
- calibration_queue_check/：训练块事后来源诊断，普通信念/揭示真实队列/揭示节点状态，只有聚合记录，不构造重复样本区间。
- 其他包括 admission_current_*、heuristic_frontier_*、probe_decomposition_*、probe_target_headroom/、node_headroom_*、trained_vs_rules_* 等。

详见 [诊断目录索引](diagnostics/README.md)。其中pilot、smoke、早期P1/P2/P3命名目录不能自动认定为当前主结果，须核对各协议的环境、block和窗口。

## 历史协议与旧环境

| 目录 | 用途 |
|---|---|
| publication/、publication_p3_v4/、publication_p3_v4_exact_k/、publication_p3_v4_exact_k_true_metrics/ | 旧环境（无容量限制的本地执行）及K4/CVaR、真实指标复核等历史结果 |
| archive/ | 被替代的publication、先导实验、critic诊断、长训练审计等 |

这些目录只作历史追溯，不作为当前确认性证据。相似命名和相同目录大小不表示重复文件；不删除模型、原始CSV、协议或检查点，也不覆盖已有测试块输出。
