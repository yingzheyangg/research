# 当前论文图：环境、重画与复检

当前绘图入口为 [plot_chapter4_polished.py](../plot_chapter4_polished.py)，读取已有结果；不训练、不重跑评估回合、不重新选择检查点。

## 交付与环境

- [独立结果图索引](../results/figures/chapter4_polished/独立结果图索引.md)：图4-1至4-9和补图S4-1、S4-2。
- 正式图在 chapter4_polished/figures/，绘图数据在 data/，坐标表与正文说明在 docs/。
- 各图独立单页，图内不放底部解释；保留必要图例、坐标和子图标记；不生成总览拼图或合集PDF。
- 中文学位论文排版，160 mm宽，PDF/SVG矢量与600dpi PNG。SVG保留文字，跨机器需要相同字体，正式插文优先PDF。
- 训练损失图固定使用四个Alibaba设置、原登记种子101/198/295；更新1–489，每更新8192个环境步。原始轨迹、20更新尾随平滑与种子范围口径见外部说明。

本机已配置的Python：

~~~text
/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python
~~~

依赖快照见 [requirements-plot.txt](../requirements-plot.txt)。如在其他机器重建，用Python 3.11创建独立虚拟环境，再安装该文件；安装动作不属于重画流程。

除了Python包，还需要：

1. SciPilot辅助脚本：setup_style.py、visual_qa.py、export_figure.py、layout_tools.py。本机默认目录为 ~/.codex/skills/scipilot-figure-skill/scripts/。如放在其他位置，设置环境变量 SCIPILOT_SCRIPTS_DIR 指向其 scripts 目录。脚本缺失时会明确报错，不静默降级。
2. Times New Roman 和 Songti SC 字体；换平台需安装或按目标论文规范替换字体后重新视觉检查。Python依赖文件不包含系统字体。
3. 来源实验CSV：本项目 results/ 下原路径保留。重画不需要模型推理，原始结果不能被替换为旧环境数据。

## 先预览，再导出

在工作区根目录 /Users/sienna/research 执行：

~~~sh
PLOT_PY=/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python
$PLOT_PY research_2_active_probe/plot_chapter4_polished.py
~~~

当前单图预览写入 chapter4_polished/audit/previews/，版面检查写入 audit/layout/。确认没有缺字、遮挡、坐标裁切后导出：

~~~sh
$PLOT_PY research_2_active_probe/plot_chapter4_polished.py --export
~~~

可用 --only 1 2 单独重画图4-1、图4-2；--only 6 重画可靠性散点图；--only 10 重画补图S4-2热力图；--only 11 重画图4-9训练损失。其他编号：1–8为图4-1至4-8；9为补图S4-1；10为补图S4-2；11为图4-9。索引、manifest、坐标表会合并保留其他已生成图的元数据。--output 可指定独立输出根目录，内部同样采用 figures/data/docs/audit 层级。

## 当前检查

~~~sh
$PLOT_PY research_2_active_probe/check_chapter4_polished.py
$PLOT_PY research_2_active_probe/check_chapter4_axes.py
$PLOT_PY research_2_active_probe/check_training_loss_figure.py
~~~

- 文件检查：单页PDF、最终物理尺寸、600dpi、字体实际嵌入、SVG无嵌入位图、配对差值与源CSV一致。
- 坐标检查：术语、单位、边界、误差区间未裁切、29子图坐标表、索引链接；逐图SHA256与整理前持久基准一致。
- 训练曲线检查：17,604条原始损失及20更新平滑值逐项匹配12个日志。
- 当前报告写入 audit/reports/；灰度图在 audit/grayscale/，单图灰度预览在 audit/previews/。
- SciPilot check_figure.py 可再执行严格文件检查。它对Type0字体可能误报未嵌入；项目检查已遍历DescendantFonts确认FontDescriptor中实际字体文件，不能只靠上游warning判断。

audit/reference_data_sha256.json 是固定参照，不由绘图脚本重写。数据有授权变更时应先审阅并记录来源，再更新基准；不能为了让检查通过自动接受新数据。

history/ 保存旧版README与审计快照，其中10图/旧坐标统计只描述当时版本，不能作为当前有效检查。此前一次性检查使用的 /tmp/ 参照不再需要。
