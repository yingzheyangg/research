# Data profile: research_2_active_probe/results/diagnostics/admission_calibrated_n5_gap3/research_2_admission_episodes.csv

**Shape:** 4800 rows × 16 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `block` | unknown | 4800 | 0 |  |
| `family` | unknown | 4800 | 0 |  |
| `knob` | unknown | 4800 | 0 |  |
| `value` | continuous | 4800 | 0 | mean=0.195, sd=0.166, range=[0.02, 0.5], skew=0.74 (moderately skewed) |
| `model_seed` | ordinal | 4800 | 0 | 4 levels: -1(1200), 101(1200), 198(1200), 295(1200); min_group_n=1200 |
| `workload_seed` | continuous | 4800 | 0 | mean=400, sd=57.7, range=[300, 499], skew=0.00 (approximately symmetric) |
| `reject_rate` | continuous | 4800 | 0 | mean=0.239, sd=0.177, range=[0, 0.8], skew=0.23 (approximately symmetric) |
| `violation_rate_true` | continuous | 4800 | 0 | mean=0.0768, sd=0.134, range=[0, 0.889], skew=2.10 (highly skewed); outliers=347 (IQR) |
| `CVaR_task_true` | continuous | 4800 | 0 | mean=18.1, sd=49.6, range=[0, 339], skew=3.41 (highly skewed); outliers=1080 (IQR) |
| `CVaR_task_all` | continuous | 4800 | 0 | mean=18.7, sd=49.4, range=[0, 339], skew=3.42 (highly skewed); outliers=1568 (IQR) |
| `ontime_rate_all` | continuous | 4800 | 0 | mean=0.696, sd=0.173, range=[0.1, 1], skew=-0.14 (approximately symmetric); outliers=22 (IQR) |
| `misadmission_rate` | continuous | 4800 | 0 | mean=0.133, sd=0.229, range=[0, 1], skew=1.80 (highly skewed); outliers=336 (IQR) |
| `overflow_rate` | continuous | 4800 | 0 | mean=0.0531, sd=0.106, range=[0, 0.8], skew=2.41 (highly skewed); outliers=333 (IQR) |
| `J0_service` | continuous | 4800 | 0 | mean=2.04, sd=1.35, range=[0, 6.4], skew=0.23 (approximately symmetric) |
| `slowdown_true` | continuous | 4800 | 0 | mean=42, sd=120, range=[1.32, 1.33e+03], skew=4.84 (highly skewed); outliers=852 (IQR); -> log axis |
| `J0` | continuous | 4800 | 0 | mean=2.07, sd=1.35, range=[0, 6.44], skew=0.23 (approximately symmetric) |

## Group structure
- Grouped by: `block`, `family`
- Number of groups: 2
- Group size: min=1200, median=2400, max=3600

## Correlations (Pearson, sorted by |r|)
- `CVaR_task_true` ↔ `CVaR_task_all` : r = 1.000 (very strong)
- `J0_service` ↔ `J0` : r = 1.000 (very strong)
- `reject_rate` ↔ `J0` : r = 0.988 (very strong)
- `reject_rate` ↔ `J0_service` : r = 0.988 (very strong)
- `violation_rate_true` ↔ `overflow_rate` : r = 0.919 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.876 (very strong)
- `ontime_rate_all` ↔ `J0` : r = -0.875 (very strong)
- `violation_rate_true` ↔ `misadmission_rate` : r = 0.858 (very strong)
- `reject_rate` ↔ `ontime_rate_all` : r = -0.790 (very strong)
- `misadmission_rate` ↔ `overflow_rate` : r = 0.777 (very strong)
- ... +56 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['value', 'workload_seed', 'reject_rate', 'violation_rate_true', 'CVaR_task_true']）或 pairplot 散点矩阵
- violation_rate_true 高度偏态（skew=2.10）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_true 高度偏态（skew=3.41）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=3.42）→ 考虑对数变换或小提琴图代替均值柱图
- misadmission_rate 高度偏态（skew=1.80）→ 考虑对数变换或小提琴图代替均值柱图
- overflow_rate 高度偏态（skew=2.41）→ 考虑对数变换或小提琴图代替均值柱图
- slowdown_true 跨数个量级（1.32 ~ 1.33e+03）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。