# 项目结构与脚本导航

本次整理保留实验代码、原始CSV、协议JSON、训练日志、模型检查点和输入数据的路径。目录重排只涉及派生图、说明和审计文件。

~~~text
research_2_active_probe/
├── README.md                         # 当前协议和运行入口
├── EXPERIMENT_PROPOSITIONS.md         # 登记状态、证据边界
├── RESULTS_INTERPRETATION.md          # 解释规则
├── CHAPTER4_REWRITE.md                # 论文草稿
├── DESIGN.md                         # 实现设计
├── environment.py / model.py / ppo.py / risk.py
├── run_*.py / analyze_*.py / compare_*.py
├── plot_chapter4_polished.py          # 当前论文图入口
├── check_*.py                        # 派生图的复检入口
├── requirements.txt                  # 核心实验依赖
├── requirements-plot.txt             # 独立绘图环境快照
├── docs/
│   ├── PROJECT_STRUCTURE.md          # 本导航
│   ├── FIGURE_WORKFLOW.md             # 绘图环境、重画和复检
│   └── history/                      # 整理前入口说明
├── data/                             # Azure转换输入；不移动
└── results/
    ├── README.md                     # 各结果用途与证据等级
    ├── final_test_*/                  # 测试块结果；不移动
    ├── stage2*/                      # 训练产物与验证记录；不移动
    ├── diagnostics/                  # 主题诊断；不移动
    ├── archive/ / publication*/       # 旧环境历史结果；不移动
    └── figures/
        ├── chapter4/                 # 原8张图，保留
        └── chapter4_polished/
            ├── README.md
            ├── 独立结果图索引.md       # 11张独立图查看入口
            ├── manifest.json         # 图、来源、坐标及相对文件路径
            ├── figures/              # 正式PNG、PDF、SVG
            ├── data/                 # 每图绘图数值CSV
            ├── docs/                 # 正文说明、坐标表、整理记录
            ├── audit/
            │   ├── reference_data_sha256.json
            │   ├── profiles/         # 来源数据剖析
            │   ├── layout/           # 当前版面检查
            │   ├── previews/         # 当前单图预览
            │   ├── grayscale/        # 当前灰度图
            │   └── reports/          # 当前检查报告
            └── history/
                └── pre_organization_20261103/
                    ├── README.md      # 旧绘图说明快照
                    └── audit/         # 旧预览、10图/旧修订审计
~~~

## 根目录Python文件为什么暂不整体移动

入口之间有相对导入，并用 Path(__file__).parent 定位实验结果。当前 run_stage2.py 从 run_publication_experiment.py 导入 make_validator、run_detailed，从 run_local_fix_pilot.py 导入 FastestNode；run_admission_current.py 也使用 run_detailed。

因此文件名“publication”“pilot”不等于可以删除。若以后将入口收进 experiments/、analysis/，应先提取公共执行/评估函数，调整相对导入和结果根路径，最后运行已有测试。这次不扩大为实验代码重构。

核心代码：

- environment.py：状态演化、队列、动作、真实结果指标。
- model.py：配置及研究一接口。
- ppo.py：策略、训练和优化日志。
- risk.py：尾部风险工具。
- test_active_probe.py：环境、探测、指标、策略相关测试。

## 当前与历史文档

以项目README、实验协议和结果解释为当前导航。MATH_DERIVATION.md、RISK_CRITIC_V3.md、P3_V4_REPAIR.md 等保留原路径供已有引用追溯，其中旧风险约束内容不代表当前有效实验结论；优先读 EXPERIMENT_PROPOSITIONS.md。整理前完整README另存 docs/history/，其中命令不视为当前运行推荐。

## 审计口径

- audit/reports/ 是最新脚本重新执行得到的报告。
- history/ 是历史修订快照，不能用其图数或检查结论描述最新版。
- audit/reference_data_sha256.json 固定记录本次整理前11个绘图数据表的SHA256。坐标检查要求每图都覆盖并相同；参照缺失或不一致直接失败，不静默跳过。
- 原始结果和输入文件保持性核验、文件搬迁映射保存在绘图目录 docs/文件整理记录_20261103.json。
