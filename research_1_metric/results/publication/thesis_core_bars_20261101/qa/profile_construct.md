# Data profile: research_1_metric/results/publication/claims/research_1_claim_construct.csv

**Shape:** 900 rows × 8 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `trial` | continuous | 900 | 0 | mean=14.5, sd=8.66, range=[0, 29], skew=0.00 (approximately symmetric) |
| `group` | unknown | 900 | 0 |  |
| `task` | boolean | 900 | 0 | 2 levels: 0(450), 1(450); min_group_n=450 |
| `scale` | continuous | 900 | 0 | mean=1.05, sd=0.349, range=[0.6, 1.6], skew=0.32 (approximately symmetric) |
| `score_mean` | continuous | 900 | 0 | mean=0.154, sd=0.0254, range=[0.103, 0.301], skew=1.35 (highly skewed); outliers=54 (IQR) |
| `time_ratio` | continuous | 900 | 0 | mean=1.07, sd=0.354, range=[0.626, 1.67], skew=0.47 (approximately symmetric) |
| `score_time_spearman` | continuous | 900 | 0 | mean=0.544, sd=0.218, range=[0.128, 0.984], skew=-0.25 (approximately symmetric) |
| `score_time_kendall` | continuous | 900 | 0 | mean=0.403, sd=0.17, range=[0.105, 0.912], skew=0.41 (approximately symmetric); outliers=7 (IQR) |

## Group structure
- Grouped by: `group`, `scale`
- Number of groups: 15
- Group size: min=60, median=60, max=60

## Correlations (Pearson, sorted by |r|)
- `score_time_spearman` ↔ `score_time_kendall` : r = 0.970 (very strong)
- `scale` ↔ `time_ratio` : r = -0.955 (very strong)
- `scale` ↔ `score_mean` : r = 0.598 (strong)
- `score_mean` ↔ `time_ratio` : r = -0.570 (strong)
- `score_mean` ↔ `score_time_kendall` : r = 0.493 (moderate)
- `score_mean` ↔ `score_time_spearman` : r = 0.345 (moderate)
- `time_ratio` ↔ `score_time_kendall` : r = -0.174 (weak)
- `scale` ↔ `score_time_kendall` : r = 0.167 (weak)
- `time_ratio` ↔ `score_time_spearman` : r = -0.152 (weak)
- `scale` ↔ `score_time_spearman` : r = 0.146 (weak)
- ... +5 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['trial', 'scale', 'score_mean', 'time_ratio', 'score_time_spearman']）或 pairplot 散点矩阵
- score_mean 高度偏态（skew=1.35）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
