# 研究二：当前独立论文图

从 [独立结果图索引](独立结果图索引.md) 查看全部11张图，包括图4-9“训练损失变化”。每个结果单独输出PNG、PDF、SVG，可包含(a)、(b)等子图；不生成总览拼图或合集PDF，图内不放底部解释段落。

| 路径 | 内容 |
|---|---|
| [独立结果图索引.md](独立结果图索引.md) | 唯一正式查看入口，包含训练损失曲线 |
| figures/ | 11张结果的正式PNG、PDF、SVG，共33个文件 |
| data/ | 11份绘图数值CSV |
| [docs/实验结果图坐标汇总.md](docs/实验结果图坐标汇总.md) | 指标范围、实际记录、显示范围和差值方向 |
| [docs/实验结果图坐标汇总.csv](docs/实验结果图坐标汇总.csv) | 同表CSV，共29个子图 |
| [docs/图型分析与图注.md](docs/图型分析与图注.md) | 可供正文使用的统计解释，不嵌入图片 |
| [docs/图型替换记录_20261108.md](docs/图型替换记录_20261108.md) | 本次4张图的图型替换与理由 |
| manifest.json | 图名、来源、尺寸、坐标及相对交付路径 |
| audit/profiles/ | 来源数据剖析 |
| audit/layout/、audit/previews/、audit/grayscale/ | 当前单图版面审计、预览和灰度检查 |
| audit/reports/ | 当前脚本重新执行后的检查报告 |
| audit/reference_data_sha256.json | 整理前绘图数值的持久SHA256基准，覆盖11张图 |
| history/pre_organization_20261103/ | 整理前README、旧预览和历史修订报告，不能代表最新版 |
| [docs/文件整理记录_20261103.json](docs/文件整理记录_20261103.json) | 文件迁移映射、哈希、原始结果保持性记录 |

重画和复检步骤见 [FIGURE_WORKFLOW.md](../../../docs/FIGURE_WORKFLOW.md)。原8张图在 ../chapter4/ 保留，原始实验结果、训练日志、模型检查点、协议均保持原路径。

证据等级见 [结果目录说明](../../README.md) 与 [现行协议](../../../EXPERIMENT_PROPOSITIONS.md)。图4-1及诊断图中的描述性展示不能当作新增登记检验；5种子事后扩展没有混入3种子主结果。Azure重训只含R10且第二次使用同一批测试行。历史环境publication/archive不参与本组确认性绘图。
