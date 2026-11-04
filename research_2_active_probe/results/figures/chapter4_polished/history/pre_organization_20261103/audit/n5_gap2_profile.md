# Data profile: research_2_active_probe/results/final_test_decoupled/n5_gap2/research_2_decoupled_episodes.csv

**Shape:** 1824 rows × 14 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `regime` | unknown | 1824 | 0 |  |
| `arm` | unknown | 1824 | 0 |  |
| `model_seed` | ordinal | 1824 | 0 | 4 levels: -1(960), 101(288), 198(288), 295(288); min_group_n=288 |
| `window` | continuous | 1824 | 0 | mean=348, sd=27.7, range=[300, 395], skew=-0.00 (approximately symmetric) |
| `ontime_rate_all` | continuous | 1824 | 0 | mean=0.746, sd=0.176, range=[0.188, 1], skew=-0.35 (approximately symmetric); outliers=2 (IQR) |
| `J0_service` | continuous | 1824 | 0 | mean=1.56, sd=1.13, range=[0, 5.31], skew=0.37 (approximately symmetric); outliers=7 (IQR) |
| `violation_rate_true` | continuous | 1824 | 0 | mean=0.107, sd=0.146, range=[0, 0.769], skew=1.77 (highly skewed); outliers=109 (IQR) |
| `CVaR_task_all` | continuous | 1824 | 0 | mean=31.2, sd=59.1, range=[0, 339], skew=2.24 (highly skewed); outliers=262 (IQR) |
| `reject_rate` | continuous | 1824 | 0 | mean=0.165, sd=0.135, range=[0, 0.562], skew=0.52 (moderately skewed) |
| `unserved_rate` | boolean | 1824 | 0 | 1 levels: 0.0(1824); min_group_n=1824 |
| `probes` | continuous | 1824 | 0 | mean=10, sd=3.88, range=[0, 12], skew=-1.81 (highly skewed); outliers=277 (IQR) |
| `placements` | continuous | 1824 | 0 | mean=9.19, sd=4.29, range=[0, 16], skew=-0.10 (approximately symmetric) |
| `queued_placements` | continuous | 1824 | 0 | mean=0.799, sd=1.53, range=[0, 9], skew=2.32 (highly skewed); outliers=227 (IQR) |
| `defers` | continuous | 1824 | 0 | mean=0.528, sd=2.3, range=[0, 14], skew=4.30 (highly skewed); outliers=96 (IQR) |

## Group structure
- Grouped by: `arm`
- Number of groups: 13
- Group size: min=96, median=96, max=288

## Correlations (Pearson, sorted by |r|)
- `J0_service` ↔ `reject_rate` : r = 0.942 (very strong)
- `violation_rate_true` ↔ `queued_placements` : r = 0.907 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.829 (very strong)
- `ontime_rate_all` ↔ `reject_rate` : r = -0.705 (very strong)
- `ontime_rate_all` ↔ `violation_rate_true` : r = -0.699 (strong)
- `ontime_rate_all` ↔ `queued_placements` : r = -0.576 (strong)
- `violation_rate_true` ↔ `CVaR_task_all` : r = 0.544 (strong)
- `CVaR_task_all` ↔ `queued_placements` : r = 0.487 (moderate)
- `reject_rate` ↔ `placements` : r = -0.373 (moderate)
- `ontime_rate_all` ↔ `CVaR_task_all` : r = -0.335 (moderate)
- ... +35 more pairs

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['window', 'ontime_rate_all', 'J0_service', 'violation_rate_true', 'CVaR_task_all']）或 pairplot 散点矩阵
- violation_rate_true 高度偏态（skew=1.77）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=2.24）→ 考虑对数变换或小提琴图代替均值柱图
- probes 高度偏态（skew=-1.81）→ 考虑对数变换或小提琴图代替均值柱图
- queued_placements 高度偏态（skew=2.32）→ 考虑对数变换或小提琴图代替均值柱图
- defers 高度偏态（skew=4.30）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。