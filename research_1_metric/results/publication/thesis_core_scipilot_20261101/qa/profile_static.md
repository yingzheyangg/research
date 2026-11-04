# Data profile: research_1_metric/results/publication/claim3_confirmation_v1/static_summary.csv

**Shape:** 1200 rows × 10 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `trial` | continuous | 1200 | 0 | mean=29.5, sd=17.3, range=[0, 59], skew=-0.00 (approximately symmetric) |
| `regime` | unknown | 1200 | 0 |  |
| `method` | unknown | 1200 | 0 |  |
| `split` | unknown | 1200 | 0 |  |
| `mean_regret` | continuous | 1200 | 0 | mean=41.6, sd=80.4, range=[0.152, 1.08e+03], skew=8.29 (highly skewed); outliers=82 (IQR); -> log axis |
| `p90` | continuous | 1200 | 0 | mean=193, sd=398, range=[0.561, 6.53e+03], skew=9.41 (highly skewed); outliers=99 (IQR); -> log axis |
| `p99` | continuous | 1200 | 0 | mean=281, sd=551, range=[0.577, 8.64e+03], skew=8.81 (highly skewed); outliers=125 (IQR); -> log axis |
| `cvar90` | continuous | 1200 | 0 | mean=235, sd=461, range=[0.585, 7.7e+03], skew=9.33 (highly skewed); outliers=98 (IQR); -> log axis |
| `violation` | continuous | 1200 | 0 | mean=0.18, sd=0.0781, range=[0, 0.417], skew=-0.74 (moderately skewed); outliers=300 (IQR) |
| `valid_tasks` | ordinal | 1200 | 0 | 1 levels: 600(1200); min_group_n=1200 |

## Group structure
- Grouped by: `method`, `regime`
- Number of groups: 20
- Group size: min=60, median=60, max=60

## Correlations (Pearson, sorted by |r|)
- `mean_regret` ↔ `cvar90` : r = 0.986 (very strong)
- `p90` ↔ `cvar90` : r = 0.984 (very strong)
- `mean_regret` ↔ `p90` : r = 0.984 (very strong)
- `p99` ↔ `cvar90` : r = 0.976 (very strong)
- `mean_regret` ↔ `p99` : r = 0.955 (very strong)
- `p90` ↔ `p99` : r = 0.937 (very strong)
- `mean_regret` ↔ `violation` : r = 0.497 (moderate)
- `p90` ↔ `violation` : r = 0.473 (moderate)
- `cvar90` ↔ `violation` : r = 0.461 (moderate)
- `p99` ↔ `violation` : r = 0.423 (moderate)
- ... +5 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['trial', 'mean_regret', 'p90', 'p99', 'cvar90']）或 pairplot 散点矩阵
- mean_regret 跨数个量级（0.152 ~ 1.08e+03）→ 用对数 y 轴
- p90 跨数个量级（0.561 ~ 6.53e+03）→ 用对数 y 轴
- p99 跨数个量级（0.577 ~ 8.64e+03）→ 用对数 y 轴
- cvar90 跨数个量级（0.585 ~ 7.7e+03）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
