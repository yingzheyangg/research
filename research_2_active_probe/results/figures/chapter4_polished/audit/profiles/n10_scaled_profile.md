# Data profile: research_2_active_probe/results/final_test_decoupled/n10_scaled/research_2_decoupled_episodes.csv

**Shape:** 3762 rows × 14 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `regime` | unknown | 3762 | 0 |  |
| `arm` | unknown | 3762 | 0 |  |
| `model_seed` | ordinal | 3762 | 0 | 4 levels: -1(1980), 101(594), 198(594), 295(594); min_group_n=594 |
| `window` | continuous | 3762 | 0 | mean=98.5, sd=57.2, range=[0, 197], skew=0.00 (approximately symmetric) |
| `ontime_rate_all` | continuous | 3762 | 0 | mean=0.821, sd=0.156, range=[0.125, 1], skew=-0.83 (moderately skewed); outliers=16 (IQR) |
| `J0_service` | continuous | 3762 | 0 | mean=0.876, sd=0.858, range=[0, 13.1], skew=1.86 (highly skewed); outliers=9 (IQR) |
| `violation_rate_true` | continuous | 3762 | 0 | mean=0.106, sd=0.129, range=[0, 0.839], skew=1.67 (highly skewed); outliers=141 (IQR) |
| `CVaR_task_all` | continuous | 3762 | 0 | mean=23.8, sd=46.6, range=[0, 335], skew=3.19 (highly skewed); outliers=333 (IQR) |
| `reject_rate` | continuous | 3762 | 0 | mean=0.0836, sd=0.0936, range=[0, 0.469], skew=0.90 (moderately skewed); outliers=8 (IQR) |
| `unserved_rate` | continuous | 3762 | 0 | mean=0.000183, sd=0.00367, range=[0, 0.188], skew=37.92 (highly skewed); outliers=17 (IQR) |
| `probes` | continuous | 3762 | 0 | mean=21, sd=7.45, range=[0, 24], skew=-2.32 (highly skewed); outliers=654 (IQR) |
| `placements` | continuous | 3762 | 0 | mean=23.5, sd=7.01, range=[2, 32], skew=-0.51 (moderately skewed) |
| `queued_placements` | continuous | 3762 | 0 | mean=3.66, sd=3.66, range=[0, 21], skew=1.17 (highly skewed); outliers=64 (IQR) |
| `defers` | continuous | 3762 | 0 | mean=0.232, sd=1.86, range=[0, 34], skew=11.43 (highly skewed); outliers=120 (IQR) |

## Group structure
- Grouped by: `arm`
- Number of groups: 13
- Group size: min=198, median=198, max=594

## Correlations (Pearson, sorted by |r|)
- `J0_service` ↔ `reject_rate` : r = 0.907 (very strong)
- `ontime_rate_all` ↔ `violation_rate_true` : r = -0.850 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.830 (very strong)
- `violation_rate_true` ↔ `queued_placements` : r = 0.739 (very strong)
- `ontime_rate_all` ↔ `reject_rate` : r = -0.670 (strong)
- `unserved_rate` ↔ `defers` : r = 0.537 (strong)
- `ontime_rate_all` ↔ `queued_placements` : r = -0.526 (strong)
- `violation_rate_true` ↔ `CVaR_task_all` : r = 0.517 (strong)
- `J0_service` ↔ `violation_rate_true` : r = 0.467 (moderate)
- `ontime_rate_all` ↔ `CVaR_task_all` : r = -0.409 (moderate)
- ... +45 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['window', 'ontime_rate_all', 'J0_service', 'violation_rate_true', 'CVaR_task_all']）或 pairplot 散点矩阵
- J0_service 高度偏态（skew=1.86）→ 考虑对数变换或小提琴图代替均值柱图
- violation_rate_true 高度偏态（skew=1.67）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=3.19）→ 考虑对数变换或小提琴图代替均值柱图
- unserved_rate 高度偏态（skew=37.92）→ 考虑对数变换或小提琴图代替均值柱图
- probes 高度偏态（skew=-2.32）→ 考虑对数变换或小提琴图代替均值柱图
- queued_placements 高度偏态（skew=1.17）→ 考虑对数变换或小提琴图代替均值柱图
- defers 高度偏态（skew=11.43）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。