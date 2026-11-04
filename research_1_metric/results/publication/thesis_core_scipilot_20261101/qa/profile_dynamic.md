# Data profile: research_1_metric/results/publication/claim3_confirmation_v1/dynamic_summary.csv

**Shape:** 300 rows × 18 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `trial` | continuous | 300 | 0 | mean=29.5, sd=17.3, range=[0, 59], skew=0.00 (approximately symmetric) |
| `method` | unknown | 300 | 0 |  |
| `split` | unknown | 300 | 0 |  |
| `target` | continuous | 300 | 0 | mean=0.6, sd=0, range=[0.6, 0.6], skew=0.00 (approximately symmetric) |
| `mode` | unknown | 300 | 0 |  |
| `mean_wait` | continuous | 300 | 0 | mean=207, sd=26.9, range=[146, 284], skew=0.47 (approximately symmetric) |
| `mean_response_ratio` | continuous | 300 | 0 | mean=14.6, sd=2.27, range=[10.5, 24.2], skew=0.96 (moderately skewed); outliers=5 (IQR) |
| `p90_response_ratio` | continuous | 300 | 0 | mean=28.3, sd=4.58, range=[19.8, 46], skew=0.99 (moderately skewed); outliers=9 (IQR) |
| `cvar90_response_ratio` | continuous | 300 | 0 | mean=44.4, sd=9.98, range=[28.9, 101], skew=1.62 (highly skewed); outliers=4 (IQR) |
| `violation` | continuous | 300 | 0 | mean=0.136, sd=0.0311, range=[0.0467, 0.182], skew=-0.63 (moderately skewed) |
| `arrival_span` | continuous | 300 | 0 | mean=171, sd=11.1, range=[146, 198], skew=0.07 (approximately symmetric) |
| `horizon` | continuous | 300 | 0 | mean=3.52e+03, sd=902, range=[1.93e+03, 6.29e+03], skew=0.88 (moderately skewed); outliers=11 (IQR) |
| `node_busy_fraction` | continuous | 300 | 0 | mean=0.812, sd=0.0277, range=[0.725, 0.876], skew=-0.24 (approximately symmetric) |
| `network_utilization` | continuous | 300 | 0 | mean=0.54, sd=0.0518, range=[0.426, 0.679], skew=0.34 (approximately symmetric); outliers=1 (IQR) |
| `mean_queue_length` | continuous | 300 | 0 | mean=148, sd=11.7, range=[123, 182], skew=0.15 (approximately symmetric) |
| `max_queue_length` | continuous | 300 | 0 | mean=350, sd=20.6, range=[301, 391], skew=-0.29 (approximately symmetric) |
| `busy_zero_estimate` | boolean | 300 | 0 | 1 levels: 0(300); min_group_n=300 |
| `p90_node_busy_fraction` | continuous | 300 | 0 | mean=1, sd=0.00166, range=[0.982, 1], skew=-8.76 (highly skewed); outliers=28 (IQR) |

## Group structure
- Grouped by: `method`
- Number of groups: 5
- Group size: min=60, median=60, max=60

## Correlations (Pearson, sorted by |r|)
- `trial` ↔ `target` : r = nan (very strong)
- `mean_response_ratio` ↔ `p90_response_ratio` : r = 0.945 (very strong)
- `mean_response_ratio` ↔ `cvar90_response_ratio` : r = 0.942 (very strong)
- `mean_wait` ↔ `max_queue_length` : r = 0.765 (very strong)
- `mean_wait` ↔ `mean_queue_length` : r = 0.723 (very strong)
- `mean_response_ratio` ↔ `violation` : r = 0.641 (strong)
- `mean_response_ratio` ↔ `max_queue_length` : r = 0.639 (strong)
- `mean_wait` ↔ `violation` : r = 0.634 (strong)
- `mean_response_ratio` ↔ `mean_queue_length` : r = 0.608 (strong)
- `mean_wait` ↔ `mean_response_ratio` : r = 0.589 (strong)
- ... +81 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['trial', 'target', 'mean_wait', 'mean_response_ratio', 'p90_response_ratio']）或 pairplot 散点矩阵
- cvar90_response_ratio 高度偏态（skew=1.62）→ 考虑对数变换或小提琴图代替均值柱图
- p90_node_busy_fraction 高度偏态（skew=-8.76）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
