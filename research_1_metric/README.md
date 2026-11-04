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
