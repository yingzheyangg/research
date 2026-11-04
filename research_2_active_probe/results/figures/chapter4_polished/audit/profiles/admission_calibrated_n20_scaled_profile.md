# Data profile: research_2_active_probe/results/diagnostics/admission_calibrated_n20_scaled/research_2_admission_episodes.csv

**Shape:** 1416 rows × 16 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `block` | unknown | 1416 | 0 |  |
| `family` | unknown | 1416 | 0 |  |
| `knob` | unknown | 1416 | 0 |  |
| `value` | continuous | 1416 | 0 | mean=0.195, sd=0.166, range=[0.02, 0.5], skew=0.74 (moderately skewed) |
| `model_seed` | ordinal | 1416 | 0 | 4 levels: -1(354), 101(354), 198(354), 295(354); min_group_n=354 |
| `workload_seed` | continuous | 1416 | 0 | mean=69, sd=17, range=[40, 98], skew=-0.00 (approximately symmetric) |
| `reject_rate` | continuous | 1416 | 0 | mean=0.0447, sd=0.0708, range=[0, 0.422], skew=1.88 (highly skewed); outliers=119 (IQR) |
| `violation_rate_true` | continuous | 1416 | 0 | mean=0.0922, sd=0.0974, range=[0, 0.566], skew=1.43 (highly skewed); outliers=34 (IQR) |
| `CVaR_task_true` | continuous | 1416 | 0 | mean=23.1, sd=41.5, range=[0, 294], skew=2.88 (highly skewed); outliers=171 (IQR) |
| `CVaR_task_all` | continuous | 1416 | 0 | mean=23.3, sd=41.4, range=[0, 294], skew=2.88 (highly skewed); outliers=171 (IQR) |
| `ontime_rate_all` | continuous | 1416 | 0 | mean=0.867, sd=0.114, range=[0.359, 1], skew=-1.00 (highly skewed); outliers=15 (IQR) |
| `misadmission_rate` | continuous | 1416 | 0 | mean=0.115, sd=0.122, range=[0, 0.707], skew=1.32 (highly skewed); outliers=42 (IQR) |
| `overflow_rate` | continuous | 1416 | 0 | mean=0.0797, sd=0.0903, range=[0, 0.547], skew=1.46 (highly skewed); outliers=52 (IQR) |
| `J0_service` | continuous | 1416 | 0 | mean=0.531, sd=0.587, range=[0, 3.41], skew=1.61 (highly skewed); outliers=87 (IQR) |
| `slowdown_true` | continuous | 1416 | 0 | mean=95.1, sd=134, range=[1.7, 977], skew=2.90 (highly skewed); outliers=131 (IQR); -> log axis |
| `J0` | continuous | 1416 | 0 | mean=0.571, sd=0.588, range=[0, 3.46], skew=1.61 (highly skewed); outliers=79 (IQR) |

## Group structure
- Grouped by: `block`, `family`
- Number of groups: 2
- Group size: min=354, median=708, max=1062

## Correlations (Pearson, sorted by |r|)
- `CVaR_task_true` ↔ `CVaR_task_all` : r = 1.000 (very strong)
- `J0_service` ↔ `J0` : r = 0.999 (very strong)
- `violation_rate_true` ↔ `overflow_rate` : r = 0.975 (very strong)
- `violation_rate_true` ↔ `misadmission_rate` : r = 0.962 (very strong)
- `reject_rate` ↔ `J0` : r = 0.949 (very strong)
- `reject_rate` ↔ `J0_service` : r = 0.949 (very strong)
- `misadmission_rate` ↔ `overflow_rate` : r = 0.934 (very strong)
- `CVaR_task_true` ↔ `slowdown_true` : r = 0.895 (very strong)
- `CVaR_task_all` ↔ `slowdown_true` : r = 0.895 (very strong)
- `violation_rate_true` ↔ `ontime_rate_all` : r = -0.822 (very strong)
- ... +56 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['value', 'workload_seed', 'reject_rate', 'violation_rate_true', 'CVaR_task_true']）或 pairplot 散点矩阵
- reject_rate 高度偏态（skew=1.88）→ 考虑对数变换或小提琴图代替均值柱图
- violation_rate_true 高度偏态（skew=1.43）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_true 高度偏态（skew=2.88）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=2.88）→ 考虑对数变换或小提琴图代替均值柱图
- ontime_rate_all 高度偏态（skew=-1.00）→ 考虑对数变换或小提琴图代替均值柱图
- misadmission_rate 高度偏态（skew=1.32）→ 考虑对数变换或小提琴图代替均值柱图
- overflow_rate 高度偏态（skew=1.46）→ 考虑对数变换或小提琴图代替均值柱图
- J0_service 高度偏态（skew=1.61）→ 考虑对数变换或小提琴图代替均值柱图
- slowdown_true 跨数个量级（1.7 ~ 977）→ 用对数 y 轴
- J0 高度偏态（skew=1.61）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。