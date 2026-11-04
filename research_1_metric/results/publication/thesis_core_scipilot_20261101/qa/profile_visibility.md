# Data profile: research_1_metric/results/publication/claims/research_1_claim_visibility.csv

**Shape:** 2160 rows × 11 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `trial` | continuous | 2160 | 0 | mean=14.5, sd=8.66, range=[0, 29], skew=0.00 (approximately symmetric) |
| `mask` | unknown | 2160 | 0 |  |
| `ratio` | continuous | 2160 | 0 | mean=0.5, sd=0.224, range=[0.2, 0.8], skew=0.00 (approximately symmetric) |
| `weight` | unknown | 2160 | 0 |  |
| `arm` | unknown | 2160 | 0 |  |
| `weight_error_full` | continuous | 2160 | 0 | mean=0.114, sd=0.118, range=[0.00782, 0.563], skew=1.65 (highly skewed); outliers=260 (IQR) |
| `score_mae_full` | continuous | 2160 | 0 | mean=0.0161, sd=0.018, range=[0.000482, 0.106], skew=1.88 (highly skewed); outliers=259 (IQR); -> log axis |
| `rank_reversal_full` | continuous | 2160 | 0 | mean=0.0462, sd=0.0517, range=[0.00174, 0.311], skew=1.91 (highly skewed); outliers=246 (IQR); -> log axis |
| `completion_ratio` | continuous | 2160 | 0 | mean=4.7, sd=1.41, range=[2.03, 11.2], skew=1.14 (highly skewed); outliers=83 (IQR) |
| `completion_ratio_p90` | continuous | 2160 | 0 | mean=12.9, sd=6.03, range=[2.13, 34.2], skew=1.15 (highly skewed); outliers=98 (IQR) |
| `violation` | continuous | 2160 | 0 | mean=0.00167, sd=0.00501, range=[0, 0.0375], skew=3.46 (highly skewed); outliers=249 (IQR) |

## Group structure
- Grouped by: `arm`, `mask`
- Number of groups: 6
- Group size: min=360, median=360, max=360

## Correlations (Pearson, sorted by |r|)
- `weight_error_full` ↔ `score_mae_full` : r = 0.980 (very strong)
- `score_mae_full` ↔ `rank_reversal_full` : r = 0.979 (very strong)
- `weight_error_full` ↔ `rank_reversal_full` : r = 0.968 (very strong)
- `completion_ratio` ↔ `completion_ratio_p90` : r = 0.848 (very strong)
- `ratio` ↔ `rank_reversal_full` : r = -0.389 (moderate)
- `ratio` ↔ `weight_error_full` : r = -0.387 (moderate)
- `ratio` ↔ `score_mae_full` : r = -0.384 (moderate)
- `ratio` ↔ `completion_ratio` : r = 0.294 (weak)
- `ratio` ↔ `completion_ratio_p90` : r = 0.280 (weak)
- `trial` ↔ `completion_ratio_p90` : r = -0.226 (weak)
- ... +18 more pairs

## Chart suggestions (preliminary)
- ≥3 个连续变量 → 相关性热力图（['trial', 'ratio', 'weight_error_full', 'score_mae_full', 'rank_reversal_full']）或 pairplot 散点矩阵
- 单个连续变量 trial → 直方图 / KDE / 箱线图看分布
- weight_error_full 高度偏态（skew=1.65）→ 考虑对数变换或小提琴图代替均值柱图
- score_mae_full 跨数个量级（0.000482 ~ 0.106）→ 用对数 y 轴
- rank_reversal_full 跨数个量级（0.00174 ~ 0.311）→ 用对数 y 轴
- completion_ratio 高度偏态（skew=1.14）→ 考虑对数变换或小提琴图代替均值柱图
- completion_ratio_p90 高度偏态（skew=1.15）→ 考虑对数变换或小提琴图代替均值柱图
- violation 高度偏态（skew=3.46）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
