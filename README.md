# Research workspace

按研究编号组织代码、数据与结果。先进入对应研究的 README，再按该研究的现行协议选择结果。

| 路径 | 用途与入口 |
|---|---|
| [research_1_metric/](research_1_metric/README.md) | 研究一：多维算力度量与匹配评价 |
| [research_2_active_probe/](research_2_active_probe/README.md) | 研究二：部分可观测环境下的主动探测调度 |
| CloudSimPy | 独立仿真基础仓库，不随本仓库提交；研究二训练环境依赖外部 CloudSimPy |
| drl/ | 通用 DRL 环境与训练验证代码 |
| make_pandoc_reference.py、md_to_docx.py | 通用文档转换工具 |

两项研究的结果以各自 README 和协议为准，不能统一把 publication/ 解释为“当前正式结果”。

研究二当前入口：

- [实验协议与证据边界](research_2_active_probe/EXPERIMENT_PROPOSITIONS.md)
- [原始结果目录说明](research_2_active_probe/results/README.md)
- [独立结果图索引（含训练损失）](research_2_active_probe/results/figures/chapter4_polished/独立结果图索引.md)
- [项目结构与脚本导航](research_2_active_probe/docs/PROJECT_STRUCTURE.md)

研究二 results/final_test_decoupled/ 等目录包含当前协议的测试块结果；results/publication* 和 results/archive/ 是旧环境历史产物，不能作为当前确认性证据。目录名称相似不表示内容重复。
