# Data profile: research_2_active_probe/results/diagnostics/admission_calibrated_n10_scaled/research_2_admission_episodes.csv

**Shape:** 2832 rows × 16 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `block` | unknown | 2832 | 0 |  |
| `family` | unknown | 2832 | 0 |  |
| `knob` | unknown | 2832 | 0 |  |
| `value` | continuous | 2832 | 0 | mean=0.195, sd=0.166, range=[0.02, 0.5], skew=0.74 (moderately skewed) |
| `model_seed` | ordinal | 2832 | 0 | 4 levels: -1(708), 101(708), 198(708), 295(708); min_group_n=708 |
| `workload_seed` | continuous | 2832 | 0 | mean=138, sd=34.1, range=[80, 197], skew=0.00 (approximately symmetric) |
| `reject_rate` | continuous | 2832 | 0 | mean=0.193, sd=0.155, range=[0, 0.719], skew=0.45 (approximately symmetric) |
| `violation_rate_true` | continuous | 2832 | 0 | mean=0.0773, sd=0.13, range=[0, 0.969], skew=3.09 (highly skewed); outliers=250 (IQR) |
| `CVaR_task_true` | continuous | 2832 | 0 | mean=13.8, sd=32.3, range=[0, 308], skew=3.82 (highly skewed); outliers=507 (IQR) |
| `CVaR_task_all` | continuous | 2832 | 0 | mean=14.4, sd=32.1, range=[0, 308], skew=3.84 (highly skewed); outliers=512 (IQR) |
| `ontime_rate_all` | continuous | 2832 | 0 | mean=0.741, sd=0.165, range=[0.0312, 1], skew=-0.66 (moderately skewed); outliers=42 (IQR) |
| `misadmission_rate` | continuous | 2832 | 0 | mean=0.0887, sd=0.14, range=[0, 0.909], skew=2.00 (highly skewed); outliers=195 (IQR) |
| `overflow_rate` | continuous | 2832 | 0 | mean=0.0454, sd=0.0849, range=[0, 0.656], skew=2.58 (highly skewed); outliers=248 (IQR) |
| `J0_service` | continuous | 2832 | 0 | mean=1.92, sd=2.25, range=[0, 24.7], skew=5.74 (highly skewed); outliers=52 (IQR) |
| `slowdown_true` | continuous | 2832 | 0 | mean=53.7, sd=99.5, range=[1.26, 1.03e+03], skew=3.87 (highly skewed); outliers=403 (IQR); -> log axis |
| `J0` | continuous | 2832 | 0 | mean=1.98, sd=2.25, range=[0, 24.8], skew=5.74 (highly skewed); outliers=52 (IQR) |

## Group structure
- Grouped by: `block`, `family`
- Number of groups: 2
- Group size: min=708, median=1416, max=2124

## Correlations (Pearson, sorted by |r|)
- `CVaR_task_true` ↔ `CVaR_task_all` : r = 1.000 (very strong)
- `J0_service` ↔ `J0` : r = 1.000 (very strong)
- `misadmission_rate` ↔ `overflow_rate` : r = 0.858 (very strong)
- `CVaR_task_true` ↔ `slowdown_true` : r = 0.850 (very strong)
- `CVaR_task_all` ↔ `slowdown_true` : r = 0.849 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.776 (very strong)
- `ontime_rate_all` ↔ `J0` : r = -0.775 (very strong)
- `reject_rate` ↔ `ontime_rate_all` : r = -0.738 (very strong)
- `value` ↔ `reject_rate` : r = -0.697 (strong)
- `violation_rate_true` ↔ `overflow_rate` : r = 0.693 (strong)
- ... +56 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['value', 'workload_seed', 'reject_rate', 'violation_rate_true', 'CVaR_task_true']）或 pairplot 散点矩阵
- violation_rate_true 高度偏态（skew=3.09）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_true 高度偏态（skew=3.82）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=3.84）→ 考虑对数变换或小提琴图代替均值柱图
- misadmission_rate 高度偏态（skew=2.00）→ 考虑对数变换或小提琴图代替均值柱图
- overflow_rate 高度偏态（skew=2.58）→ 考虑对数变换或小提琴图代替均值柱图
- J0_service 高度偏态（skew=5.74）→ 考虑对数变换或小提琴图代替均值柱图
- slowdown_true 跨数个量级（1.26 ~ 1.03e+03）→ 用对数 y 轴
- J0 高度偏态（skew=5.74）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。