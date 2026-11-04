# Data profile: research_2_active_probe/results/diagnostics/calibration_queue_check/research_2_queue_check.csv

**Shape:** 12 rows × 8 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `regime` | unknown | 12 | 0 |  |
| `information` | unknown | 12 | 0 |  |
| `placements` | continuous | 12 | 0 | mean=3.01e+03, sd=2.2e+03, range=[970, 6.39e+03], skew=0.63 (moderately skewed) |
| `observed_feasible` | continuous | 12 | 0 | mean=0.804, sd=0.0961, range=[0.649, 0.949], skew=0.04 (approximately symmetric) |
| `top_bin_placements` | continuous | 12 | 0 | mean=1.93e+03, sd=1.69e+03, range=[409, 5.6e+03], skew=0.88 (moderately skewed) |
| `top_bin_predicted` | boolean | 12 | 0 | 1 levels: 1.0(12); min_group_n=12 |
| `top_bin_observed` | continuous | 12 | 0 | mean=0.915, sd=0.0683, range=[0.806, 0.983], skew=-0.56 (moderately skewed) |
| `brier` | continuous | 12 | 0 | mean=0.114, sd=0.0633, range=[0.0423, 0.221], skew=0.60 (moderately skewed) |

## Group structure
- Grouped by: `regime`
- Number of groups: 4
- Group size: min=3, median=3, max=3
- **WARN**: at least one group has n<10 — use box/violin + stripplot rather than mean-only bar chart.

## Correlations (Pearson, sorted by |r|)
- `placements` ↔ `top_bin_placements` : r = 0.961 (very strong)
- `top_bin_observed` ↔ `brier` : r = -0.913 (very strong)
- `observed_feasible` ↔ `brier` : r = -0.841 (very strong)
- `observed_feasible` ↔ `top_bin_placements` : r = 0.797 (very strong)
- `placements` ↔ `observed_feasible` : r = 0.760 (very strong)
- `observed_feasible` ↔ `top_bin_observed` : r = 0.717 (very strong)
- `top_bin_placements` ↔ `brier` : r = -0.434 (moderate)
- `placements` ↔ `brier` : r = -0.346 (moderate)
- `top_bin_placements` ↔ `top_bin_observed` : r = 0.255 (weak)
- `placements` ↔ `top_bin_observed` : r = 0.213 (weak)

## Chart suggestions (preliminary)
- 分类 vs 连续，小样本（每组 n<10）→ **箱线图/小提琴图 + stripplot 叠加原始点**；**避免**只画均值柱状图，会掩盖分布。
- ≥3 个连续变量 → 相关性热力图（['placements', 'observed_feasible', 'top_bin_placements', 'top_bin_observed', 'brier']）或 pairplot 散点矩阵

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。