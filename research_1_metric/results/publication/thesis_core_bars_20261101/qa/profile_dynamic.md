# Data profile: research_1_metric/results/publication/claim3_dynamic_v2/summary.csv

**Shape:** 2100 rows × 27 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `trial` | continuous | 2100 | 0 | mean=14.5, sd=8.66, range=[0, 29], skew=0.00 (approximately symmetric) |
| `target` | continuous | 2100 | 0 | mean=0.48, sd=0.147, range=[0.3, 0.6], skew=-0.41 (approximately symmetric) |
| `mode` | unknown | 2100 | 0 |  |
| `method` | unknown | 2100 | 0 |  |
| `layer` | unknown | 2100 | 0 |  |
| `reference` | unknown | 2100 | 0 |  |
| `mean_response` | continuous | 2100 | 0 | mean=718, sd=1.67e+03, range=[47.5, 2.62e+04], skew=5.40 (highly skewed); outliers=349 (IQR); -> log axis |
| `p90_response` | continuous | 2100 | 0 | mean=882, sd=3.47e+03, range=[110, 1.05e+05], skew=20.49 (highly skewed); outliers=141 (IQR); -> log axis |
| `mean_ratio` | continuous | 2100 | 0 | mean=14.9, sd=21.5, range=[1.38, 314], skew=4.87 (highly skewed); outliers=167 (IQR); -> log axis |
| `p90_ratio` | continuous | 2100 | 0 | mean=23.8, sd=45.3, range=[1.87, 1.06e+03], skew=14.24 (highly skewed); outliers=123 (IQR); -> log axis |
| `cvar90_ratio` | continuous | 2100 | 0 | mean=82.6, sd=195, range=[2.04, 1.79e+03], skew=4.05 (highly skewed); outliers=188 (IQR); -> log axis |
| `mean_wait` | continuous | 2100 | 0 | mean=106, sd=63.8, range=[8.87e-05, 406], skew=0.11 (approximately symmetric); outliers=5 (IQR); -> log axis |
| `mean_contention_delay` | continuous | 2100 | 0 | mean=4.06, sd=4.37, range=[6.24e-15, 25.8], skew=0.92 (moderately skewed); outliers=10 (IQR); -> log axis |
| `mean_local` | continuous | 2100 | 0 | mean=573, sd=1.67e+03, range=[20.7, 2.61e+04], skew=5.42 (highly skewed); outliers=642 (IQR); -> log axis |
| `violation` | continuous | 2100 | 0 | mean=0.0712, sd=0.062, range=[0, 0.333], skew=0.47 (approximately symmetric); outliers=6 (IQR) |
| `throughput` | continuous | 2100 | 0 | mean=0.186, sd=0.187, range=[8.69e-05, 1.01], skew=1.66 (highly skewed); outliers=252 (IQR); -> log axis |
| `completion_rate` | boolean | 2100 | 0 | 1 levels: 1.0(2100); min_group_n=2100 |
| `tasks` | ordinal | 2100 | 0 | 2 levels: 600(1680), 18(420); min_group_n=420 |
| `completed` | ordinal | 2100 | 0 | 2 levels: 600(1680), 18(420); min_group_n=420 |
| `horizon` | continuous | 2100 | 0 | mean=2.7e+04, sd=9.06e+04, range=[423, 8.59e+05], skew=4.31 (highly skewed); outliers=202 (IQR); -> log axis |
| `arrival_span` | continuous | 1680 | 420 (20%) | mean=488, sd=206, range=[251, 835], skew=0.10 (approximately symmetric) |
| `node_busy_fraction` | continuous | 1680 | 420 (20%) | mean=0.631, sd=0.154, range=[0.239, 0.885], skew=-0.87 (moderately skewed); outliers=64 (IQR) |
| `network_utilization` | continuous | 1680 | 420 (20%) | mean=0.331, sd=0.211, range=[0.0809, 0.889], skew=0.57 (moderately skewed) |
| `mean_queue_length` | continuous | 1680 | 420 (20%) | mean=72, sd=42.4, range=[8.28e-05, 150], skew=-0.04 (approximately symmetric); -> log axis |
| `max_queue_length` | continuous | 1680 | 420 (20%) | mean=157, sd=97.6, range=[1, 334], skew=0.13 (approximately symmetric); -> log axis |
| `busy_zero_estimate` | boolean | 1680 | 420 (20%) | 1 levels: 0.0(1680); min_group_n=1680 |
| `p90_node_busy_fraction` | continuous | 1680 | 420 (20%) | mean=0.976, sd=0.0341, range=[0.784, 1], skew=-2.32 (highly skewed); outliers=211 (IQR) |

## Group structure
- Grouped by: `layer`, `method`
- Number of groups: 14
- Group size: min=60, median=150, max=240

## Correlations (Pearson, sorted by |r|)
- `mean_response` ↔ `mean_local` : r = 0.999 (very strong)
- `mean_response` ↔ `cvar90_ratio` : r = 0.991 (very strong)
- `mean_ratio` ↔ `cvar90_ratio` : r = 0.990 (very strong)
- `cvar90_ratio` ↔ `mean_local` : r = 0.989 (very strong)
- `mean_response` ↔ `mean_ratio` : r = 0.980 (very strong)
- `target` ↔ `arrival_span` : r = -0.979 (very strong)
- `mean_ratio` ↔ `mean_local` : r = 0.972 (very strong)
- `mean_wait` ↔ `mean_queue_length` : r = 0.958 (very strong)
- `mean_queue_length` ↔ `max_queue_length` : r = 0.951 (very strong)
- `mean_local` ↔ `horizon` : r = 0.946 (very strong)
- ... +161 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['trial', 'target', 'mean_response', 'p90_response', 'mean_ratio']）或 pairplot 散点矩阵
- mean_response 跨数个量级（47.5 ~ 2.62e+04）→ 用对数 y 轴
- p90_response 跨数个量级（110 ~ 1.05e+05）→ 用对数 y 轴
- mean_ratio 跨数个量级（1.38 ~ 314）→ 用对数 y 轴
- p90_ratio 跨数个量级（1.87 ~ 1.06e+03）→ 用对数 y 轴
- cvar90_ratio 跨数个量级（2.04 ~ 1.79e+03）→ 用对数 y 轴
- mean_wait 跨数个量级（8.87e-05 ~ 406）→ 用对数 y 轴
- mean_contention_delay 跨数个量级（6.24e-15 ~ 25.8）→ 用对数 y 轴
- mean_local 跨数个量级（20.7 ~ 2.61e+04）→ 用对数 y 轴
- throughput 跨数个量级（8.69e-05 ~ 1.01）→ 用对数 y 轴
- horizon 跨数个量级（423 ~ 8.59e+05）→ 用对数 y 轴
- mean_queue_length 跨数个量级（8.28e-05 ~ 150）→ 用对数 y 轴
- max_queue_length 跨数个量级（1 ~ 334）→ 用对数 y 轴
- p90_node_busy_fraction 高度偏态（skew=-2.32）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
