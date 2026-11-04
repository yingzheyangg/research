# Data profile: research_2_active_probe/results/diagnostics/admission_calibrated_n5_gap2/research_2_admission_episodes.csv

**Shape:** 2304 rows × 16 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `block` | unknown | 2304 | 0 |  |
| `family` | unknown | 2304 | 0 |  |
| `knob` | unknown | 2304 | 0 |  |
| `value` | continuous | 2304 | 0 | mean=0.195, sd=0.166, range=[0.02, 0.5], skew=0.74 (moderately skewed) |
| `model_seed` | ordinal | 2304 | 0 | 4 levels: -1(576), 101(576), 198(576), 295(576); min_group_n=576 |
| `workload_seed` | continuous | 2304 | 0 | mean=348, sd=27.7, range=[300, 395], skew=0.00 (approximately symmetric) |
| `reject_rate` | continuous | 2304 | 0 | mean=0.256, sd=0.176, range=[0, 0.875], skew=0.31 (approximately symmetric); outliers=5 (IQR) |
| `violation_rate_true` | continuous | 2304 | 0 | mean=0.0585, sd=0.112, range=[0, 0.733], skew=2.46 (highly skewed); outliers=260 (IQR) |
| `CVaR_task_true` | continuous | 2304 | 0 | mean=8.89, sd=25.9, range=[0, 259], skew=4.43 (highly skewed); outliers=534 (IQR) |
| `CVaR_task_all` | continuous | 2304 | 0 | mean=9.57, sd=25.8, range=[0, 259], skew=4.46 (highly skewed); outliers=843 (IQR) |
| `ontime_rate_all` | continuous | 2304 | 0 | mean=0.695, sd=0.17, range=[0.125, 1], skew=-0.19 (approximately symmetric); outliers=2 (IQR) |
| `misadmission_rate` | continuous | 2304 | 0 | mean=0.104, sd=0.202, range=[0, 1], skew=2.28 (highly skewed); outliers=263 (IQR) |
| `overflow_rate` | continuous | 2304 | 0 | mean=0.0409, sd=0.09, range=[0, 0.688], skew=2.96 (highly skewed); outliers=213 (IQR) |
| `J0_service` | continuous | 2304 | 0 | mean=2.14, sd=1.36, range=[0, 7], skew=0.32 (approximately symmetric); outliers=5 (IQR) |
| `slowdown_true` | continuous | 2304 | 0 | mean=22.4, sd=52.2, range=[1.56, 642], skew=5.36 (highly skewed); outliers=343 (IQR); -> log axis |
| `J0` | continuous | 2304 | 0 | mean=2.18, sd=1.36, range=[0, 7.06], skew=0.32 (approximately symmetric); outliers=8 (IQR) |

## Group structure
- Grouped by: `block`, `family`
- Number of groups: 2
- Group size: min=576, median=1152, max=1728

## Correlations (Pearson, sorted by |r|)
- `CVaR_task_true` ↔ `CVaR_task_all` : r = 1.000 (very strong)
- `J0_service` ↔ `J0` : r = 1.000 (very strong)
- `reject_rate` ↔ `J0` : r = 0.991 (very strong)
- `reject_rate` ↔ `J0_service` : r = 0.991 (very strong)
- `violation_rate_true` ↔ `overflow_rate` : r = 0.945 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.908 (very strong)
- `ontime_rate_all` ↔ `J0` : r = -0.908 (very strong)
- `violation_rate_true` ↔ `misadmission_rate` : r = 0.850 (very strong)
- `reject_rate` ↔ `ontime_rate_all` : r = -0.845 (very strong)
- `misadmission_rate` ↔ `overflow_rate` : r = 0.790 (very strong)
- ... +56 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['value', 'workload_seed', 'reject_rate', 'violation_rate_true', 'CVaR_task_true']）或 pairplot 散点矩阵
- violation_rate_true 高度偏态（skew=2.46）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_true 高度偏态（skew=4.43）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=4.46）→ 考虑对数变换或小提琴图代替均值柱图
- misadmission_rate 高度偏态（skew=2.28）→ 考虑对数变换或小提琴图代替均值柱图
- overflow_rate 高度偏态（skew=2.96）→ 考虑对数变换或小提琴图代替均值柱图
- slowdown_true 跨数个量级（1.56 ~ 642）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。