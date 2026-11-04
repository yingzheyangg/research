# 诊断结果索引

目录按原路径保留。本索引只做导航，不把诊断升级为确认性检验；当前登记主结果在上级 final_test_* 目录。
名称相近的目录可能使用不同配置、探测限制、模型种子或历史环境，不能直接合并。block与窗口优先以目录内协议JSON为准。

| 目录 | 用途 | 协议文件 |
|---|---|---|
| [admission_calibrated_n10_scaled/](admission_calibrated_n10_scaled/) | 当前事后诊断：信念标准差校准、匹配拒绝率比较 | [research_2_calibrated_protocol.json](admission_calibrated_n10_scaled/research_2_calibrated_protocol.json) |
| [admission_calibrated_n20_scaled/](admission_calibrated_n20_scaled/) | 当前事后诊断：信念标准差校准、匹配拒绝率比较 | [research_2_calibrated_protocol.json](admission_calibrated_n20_scaled/research_2_calibrated_protocol.json) |
| [admission_calibrated_n5_gap2/](admission_calibrated_n5_gap2/) | 当前事后诊断：信念标准差校准、匹配拒绝率比较 | [research_2_calibrated_protocol.json](admission_calibrated_n5_gap2/research_2_calibrated_protocol.json) |
| [admission_calibrated_n5_gap3/](admission_calibrated_n5_gap3/) | 当前事后诊断：信念标准差校准、匹配拒绝率比较 | [research_2_calibrated_protocol.json](admission_calibrated_n5_gap3/research_2_calibrated_protocol.json) |
| [admission_current_n10_scaled/](admission_current_n10_scaled/) | 当前环境：未校准信念的机会/点估计准入 | [research_2_admission_protocol.json](admission_current_n10_scaled/research_2_admission_protocol.json) |
| [admission_current_n20_scaled/](admission_current_n20_scaled/) | 当前环境：未校准信念的机会/点估计准入 | [research_2_admission_protocol.json](admission_current_n20_scaled/research_2_admission_protocol.json) |
| [admission_current_n5_gap2/](admission_current_n5_gap2/) | 当前环境：未校准信念的机会/点估计准入 | [research_2_admission_protocol.json](admission_current_n5_gap2/research_2_admission_protocol.json) |
| [admission_current_n5_gap3/](admission_current_n5_gap3/) | 当前环境：未校准信念的机会/点估计准入 | [research_2_admission_protocol.json](admission_current_n5_gap3/research_2_admission_protocol.json) |
| [calibration_queue_check/](calibration_queue_check/) | 当前事后诊断：计划队列等待与过度自信来源 | 无独立协议JSON；核对对应运行脚本 |
| [heuristic_frontier_n10_scaled/](heuristic_frontier_n10_scaled/) | 当前设置：启发式ε扫描及风险匹配 | [research_2_frontier_protocol.json](heuristic_frontier_n10_scaled/research_2_frontier_protocol.json) |
| [heuristic_frontier_n20_scaled/](heuristic_frontier_n20_scaled/) | 当前设置：启发式ε扫描及风险匹配 | [research_2_frontier_protocol.json](heuristic_frontier_n20_scaled/research_2_frontier_protocol.json) |
| [heuristic_frontier_n5_gap2/](heuristic_frontier_n5_gap2/) | 当前设置：启发式ε扫描及风险匹配 | [research_2_frontier_protocol.json](heuristic_frontier_n5_gap2/research_2_frontier_protocol.json) |
| [heuristic_frontier_n5_gap3/](heuristic_frontier_n5_gap3/) | 当前设置：启发式ε扫描及风险匹配 | [research_2_frontier_protocol.json](heuristic_frontier_n5_gap3/research_2_frontier_protocol.json) |
| [local_fix_pilot/](local_fix_pilot/) | 早期先导或冒烟检查；不作当前确认性证据 | 无独立协议JSON；核对对应运行脚本 |
| [local_fix_pilot_v2/](local_fix_pilot_v2/) | 早期先导或冒烟检查；不作当前确认性证据 | 无独立协议JSON；核对对应运行脚本 |
| [local_fix_pilot_v3/](local_fix_pilot_v3/) | 早期先导或冒烟检查；不作当前确认性证据 | 无独立协议JSON；核对对应运行脚本 |
| [local_fix_pilot_v4/](local_fix_pilot_v4/) | 早期先导或冒烟检查；不作当前确认性证据 | 无独立协议JSON；核对对应运行脚本 |
| [mixed_arm_vs_matched_baseline/](mixed_arm_vs_matched_baseline/) | 其他探索诊断；使用前核对各协议的环境与block | 无独立协议JSON；核对对应运行脚本 |
| [node_headroom_confirm_nodes5/](node_headroom_confirm_nodes5/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_confirm_nodes5/research_2_node_headroom_protocol.json) |
| [node_headroom_heuristics/](node_headroom_heuristics/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_heuristics/research_2_node_headroom_protocol.json) |
| [node_headroom_heuristics_nodes5/](node_headroom_heuristics_nodes5/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_heuristics_nodes5/research_2_node_headroom_protocol.json) |
| [node_headroom_learned/](node_headroom_learned/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_learned/research_2_node_headroom_protocol.json) |
| [node_headroom_rules_n10s/](node_headroom_rules_n10s/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_rules_n10s/research_2_node_headroom_protocol.json) |
| [node_headroom_rules_n20s/](node_headroom_rules_n20s/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_rules_n20s/research_2_node_headroom_protocol.json) |
| [node_headroom_rules_n5g2/](node_headroom_rules_n5g2/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_rules_n5g2/research_2_node_headroom_protocol.json) |
| [node_headroom_rules_n5g3/](node_headroom_rules_n5g3/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_rules_n5g3/research_2_node_headroom_protocol.json) |
| [node_headroom_scaled_n10/](node_headroom_scaled_n10/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_scaled_n10/research_2_node_headroom_protocol.json) |
| [node_headroom_scaled_n20/](node_headroom_scaled_n20/) | 节点选择/前瞻余量诊断；按各协议区分设置与版本 | [research_2_node_headroom_protocol.json](node_headroom_scaled_n20/research_2_node_headroom_protocol.json) |
| [node_selection/](node_selection/) | 其他探索诊断；使用前核对各协议的环境与block | [research_2_node_selection_protocol.json](node_selection/research_2_node_selection_protocol.json) |
| [p1_admission_frontier/](p1_admission_frontier/) | 早期命题命名的探索诊断；不能等同当前P1/P2登记检验 | [research_2_p1_protocol.json](p1_admission_frontier/research_2_p1_protocol.json) |
| [p2_information_ceiling/](p2_information_ceiling/) | 早期命题命名的探索诊断；不能等同当前P1/P2登记检验 | [research_2_p2_protocol.json](p2_information_ceiling/research_2_p2_protocol.json) |
| [p3_epsilon_frontier/](p3_epsilon_frontier/) | 早期命题命名的探索诊断；不能等同当前P1/P2登记检验 | [research_2_p3_protocol.json](p3_epsilon_frontier/research_2_p3_protocol.json) |
| [p3_v4_smoke_20261020/](p3_v4_smoke_20261020/) | 早期先导或冒烟检查；不作当前确认性证据 | [research_2_protocol.json](p3_v4_smoke_20261020/research_2_protocol.json) |
| [probe_decomposition_n10_scaled/](probe_decomposition_n10_scaled/) | 当前设置：同GRU调度器的探测头替换分解 | [research_2_decomposition_protocol.json](probe_decomposition_n10_scaled/research_2_decomposition_protocol.json) |
| [probe_decomposition_n20_scaled/](probe_decomposition_n20_scaled/) | 当前设置：同GRU调度器的探测头替换分解 | [research_2_decomposition_protocol.json](probe_decomposition_n20_scaled/research_2_decomposition_protocol.json) |
| [probe_decomposition_n5_gap2/](probe_decomposition_n5_gap2/) | 当前设置：同GRU调度器的探测头替换分解 | [research_2_decomposition_protocol.json](probe_decomposition_n5_gap2/research_2_decomposition_protocol.json) |
| [probe_decomposition_n5_gap3/](probe_decomposition_n5_gap3/) | 当前设置：同GRU调度器的探测头替换分解 | [research_2_decomposition_protocol.json](probe_decomposition_n5_gap3/research_2_decomposition_protocol.json) |
| [probe_target_ablation_n5g2/](probe_target_ablation_n5g2/) | 其他探索诊断；使用前核对各协议的环境与block | 无独立协议JSON；核对对应运行脚本 |
| [probe_target_ablation_n5g3/](probe_target_ablation_n5g3/) | 其他探索诊断；使用前核对各协议的环境与block | 无独立协议JSON；核对对应运行脚本 |
| [probe_target_headroom/](probe_target_headroom/) | 训练块探测目标余量；oracle是启发式参照 | [research_2_target_protocol.json](probe_target_headroom/research_2_target_protocol.json) |
| [trained_vs_rules_n10_5seeds/](trained_vs_rules_n10_5seeds/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n10s/](trained_vs_rules_n10s/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n20_5seeds/](trained_vs_rules_n20_5seeds/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n20s/](trained_vs_rules_n20s/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n5g2/](trained_vs_rules_n5g2/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n5g2_5seeds/](trained_vs_rules_n5g2_5seeds/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n5g2_nofree/](trained_vs_rules_n5g2_nofree/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n5g3/](trained_vs_rules_n5g3/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n5g3_5seeds/](trained_vs_rules_n5g3_5seeds/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [trained_vs_rules_n5g3_nofree/](trained_vs_rules_n5g3_nofree/) | 学习策略与规则比较；含5seeds的目录为补充 | 无独立协议JSON；核对对应运行脚本 |
| [visibility_scan/](visibility_scan/) | 其他探索诊断；使用前核对各协议的环境与block | [research_2_visibility_protocol.json](visibility_scan/research_2_visibility_protocol.json) |
