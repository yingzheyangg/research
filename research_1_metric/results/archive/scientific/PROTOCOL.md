# Research 1 scientific validation protocol

The scientific runner separates mechanism evidence from criterion validity.
Training snapshots are used to fit frozen bounds and weights; benchmark tasks
on fresh test snapshots are used only for evaluation.

## Commands

Smoke run:

```bash
CloudSimPy/.venv/bin/python -m research_1_metric.run_research_1_scientific \
  --trials 2 --nodes 80 --tasks-per-suite 10

MPLCONFIGDIR=/tmp/matplotlib-r1-scientific \
research_1_metric/.venv-plot/bin/python \
  research_1_metric/plot_research_1_scientific.py
```

Full synthetic validation:

```bash
CloudSimPy/.venv/bin/python -m research_1_metric.run_research_1_scientific \
  --trials 30 --nodes 300 --tasks-per-suite 100
```

## Interpretation

`benchmark` measures criterion validity using task regret, conditional NDCG,
tail regret, and deadline violations. `robustness` scans visibility,
heterogeneity, fleet profile, and measurement noise. `construct` applies
controlled resource perturbations and reports score-to-time rank agreement.

The test unit is the trial; task rows are not treated as independent samples
for confidence intervals. The output is synthetic mechanism evidence. A real
testbed or time-split trace adapter is still required before claiming external
validity on production systems.
