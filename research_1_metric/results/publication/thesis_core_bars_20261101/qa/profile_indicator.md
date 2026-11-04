# Data profile: research_1_metric/results/publication/claims/research_1_claim_indicator.csv

**Shape:** 720 rows × 7 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `trial` | continuous | 720 | 0 | mean=14.5, sd=8.66, range=[0, 29], skew=-0.00 (approximately symmetric) |
| `suite` | unknown | 720 | 0 |  |
| `arm` | unknown | 720 | 0 |  |
| `completion_ratio` | continuous | 720 | 0 | mean=8.04, sd=23.6, range=[1, 393], skew=9.35 (highly skewed); outliers=57 (IQR); -> log axis |
| `completion_ratio_p90` | continuous | 720 | 0 | mean=11.8, sd=26.6, range=[1, 414], skew=7.85 (highly skewed); outliers=84 (IQR); -> log axis |
| `violation` | continuous | 720 | 0 | mean=0.0197, sd=0.124, range=[0, 1], skew=7.16 (highly skewed); outliers=91 (IQR) |
| `candidate_ndcg5` | continuous | 720 | 0 | mean=0.513, sd=0.238, range=[0.0387, 0.996], skew=0.42 (approximately symmetric) |

## Group structure
- Grouped by: `arm`, `suite`
- Number of groups: 24
- Group size: min=30, median=30, max=30

## Correlations (Pearson, sorted by |r|)
- `completion_ratio` ↔ `completion_ratio_p90` : r = 0.962 (very strong)
- `completion_ratio` ↔ `violation` : r = 0.843 (very strong)
- `completion_ratio_p90` ↔ `violation` : r = 0.809 (very strong)
- `completion_ratio_p90` ↔ `candidate_ndcg5` : r = -0.342 (moderate)
- `completion_ratio` ↔ `candidate_ndcg5` : r = -0.310 (moderate)
- `violation` ↔ `candidate_ndcg5` : r = -0.204 (weak)
- `trial` ↔ `violation` : r = 0.023 (negligible)
- `trial` ↔ `completion_ratio_p90` : r = -0.021 (negligible)
- `trial` ↔ `completion_ratio` : r = -0.013 (negligible)
- `trial` ↔ `candidate_ndcg5` : r = -0.005 (negligible)

## Chart suggestions (preliminary)
- ≥3 个连续变量 → 相关性热力图（['trial', 'completion_ratio', 'completion_ratio_p90', 'violation', 'candidate_ndcg5']）或 pairplot 散点矩阵
- 单个连续变量 trial → 直方图 / KDE / 箱线图看分布
- completion_ratio 跨数个量级（1 ~ 393）→ 用对数 y 轴
- completion_ratio_p90 跨数个量级（1 ~ 414）→ 用对数 y 轴
- violation 高度偏态（skew=7.16）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。
