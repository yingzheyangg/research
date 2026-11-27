# Research 1: metric evaluation

研究一验证多维算力度量、缺失信息处理、组合赋权和需求锚定匹配。核心实现位于
`core.py` 与 `scenario.py`，主试验入口为 `run_research_1.py`。

从项目根目录运行先导试验与绘图：

```bash
CloudSimPy/.venv/bin/python -m research_1_metric.run_research_1 --exp all --trials 30
MPLCONFIGDIR=/tmp/matplotlib-r1 research_1_metric/.venv-plot/bin/python \
  research_1_metric/plot_research_1.py
```

论文口径的基准验证与绘图：

```bash
CloudSimPy/.venv/bin/python -m research_1_metric.run_research_1_publication_validation
MPLCONFIGDIR=/tmp/matplotlib-r1 research_1_metric/.venv-plot/bin/python \
  research_1_metric/plot_research_1_publication.py
```

先导产物位于 `results/archive/pilot/`，论文产物位于 `results/publication/`。所有产物文件
均使用 `research_1_` 前缀。

科研验证版协议位于 `results/archive/scientific/PROTOCOL.md`，用于补充构念有效性、任务效标
有效性、尾部 regret 和跨 workload 鲁棒性：

```bash
CloudSimPy/.venv/bin/python -m research_1_metric.run_research_1_scientific \
  --trials 30 --nodes 300 --tasks-per-suite 100
MPLCONFIGDIR=/tmp/matplotlib-r1-scientific \
research_1_metric/.venv-plot/bin/python \
  research_1_metric/plot_research_1_scientific.py
```

## 最终正文核心图

当前论文正文采用以下三组最终实验图。图件均使用 `scipilot-figure-skill` 重新绘制，输出
PNG（600 dpi）、PDF 和 SVG；图中柱高为独立 trial 均值，误差线为 trial 级 bootstrap
95% 置信区间，散点为独立 trial 结果。

### 命题一：度量指标体系的构念有效性

![指标体系构念有效性与增量信息价值](results/publication/thesis_core_bars_20261101/fig1_indicator_validity_bars.png)

[PNG](results/publication/thesis_core_bars_20261101/fig1_indicator_validity_bars.png) ·
[PDF](results/publication/thesis_core_bars_20261101/fig1_indicator_validity_bars.pdf) ·
[SVG](results/publication/thesis_core_bars_20261101/fig1_indicator_validity_bars.svg)

图1比较仅计算、计算加通信、计算加存储和完整三维指标组合，并检查资源倍率变化下的
评分方向以及评分与负完成时间的相关性。统一度量矩阵为计算、通信和存储三类指标；
其中 `q_io` 属于存储维度。结论限定为三类指标具有任务服务机制依据和增量信息价值，
不宣称所有底层指标在任何集群中均不可删除。

### 命题二：不可见节点的未知语义

![局部感知下三种缺失处理方式](results/publication/claim2_unknown_mean_zero_v1/figures/claim2_three_core.png)

[PNG](results/publication/claim2_unknown_mean_zero_v1/figures/claim2_three_core.png) ·
[PDF](results/publication/claim2_unknown_mean_zero_v1/figures/claim2_three_core.pdf) ·
[SVG](results/publication/claim2_unknown_mean_zero_v1/figures/claim2_three_core.svg)

图2采用属性偏置缺失机制，公开节点比例为0.2、0.4和0.6。横坐标为缺失处理方式，
纵坐标为有效任务平均相对完成时间比 \(R_T=T_{\mathrm{sel}}/T_{\mathrm{best}}\)。
未知排除、零填充和均值填补分别对应三种策略。结果支持在低可见度局部感知条件下，
将不可见节点保留为未知状态并排除出候选集合能够降低任务选择损失；公开比例较高时，
未知排除与均值填补的差异减小。

### 命题三：局部感知下的博弈组合赋权

![局部感知场景下的赋权方法比较](results/publication/claim3_game_stress_local_v2/figures/claim3_game_stress.png)

[PNG](results/publication/claim3_game_stress_local_v2/figures/claim3_game_stress.png) ·
[PDF](results/publication/claim3_game_stress_local_v2/figures/claim3_game_stress.pdf) ·
[SVG](results/publication/claim3_game_stress_local_v2/figures/claim3_game_stress.svg)

图3在属性偏置缺失、公开节点比例0.4的局部感知场景下比较熵权、CRITIC、博弈组合和等权。
节点群体为NPU边缘节点占主导的高异质、低冗余资源结构；每个 trial 使用300个节点和
600个混合任务，共30个独立 trial。所有方法只使用公开节点训练权重，并只在公开可行节点
中选择。图3(a)给出平均 \(R_T\)，图3(b)给出P90和CVaR90尾部 \(R_T\)，图3(c)给出
博弈组合相对基线的配对差值。

图3显示博弈组合相对于熵权、CRITIC和等权具有条件性优势，但完整统计表中的算术平均
在该场景下的平均 \(R_T\) 略低于博弈组合。因此，正文结论限定为局部感知压力场景下
相对于部分客观赋权基线的优势，不表述为对所有赋权方法普遍最优。完整 trial 数据、
配对统计和协议分别见：

- `results/publication/claim3_game_stress_local_v2/trial_summary.csv`
- `results/publication/claim3_game_stress_local_v2/statistics.csv`
- `results/publication/claim3_game_stress_local_v2/protocol.json`

全节点可见的 `claim3_game_stress_v1` 图仅用于隔离赋权机制，不作为局部感知主结果。
