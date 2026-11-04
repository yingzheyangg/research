# Data profile: research_2_active_probe/results/final_test_decoupled/n20_scaled/research_2_decoupled_episodes.csv

**Shape:** 1881 rows × 14 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `regime` | unknown | 1881 | 0 |  |
| `arm` | unknown | 1881 | 0 |  |
| `model_seed` | ordinal | 1881 | 0 | 4 levels: -1(990), 101(297), 198(297), 295(297); min_group_n=297 |
| `window` | continuous | 1881 | 0 | mean=49, sd=28.6, range=[0, 98], skew=0.00 (approximately symmetric) |
| `ontime_rate_all` | continuous | 1881 | 0 | mean=0.875, sd=0.118, range=[0.328, 1], skew=-1.17 (highly skewed); outliers=44 (IQR) |
| `J0_service` | continuous | 1881 | 0 | mean=0.457, sd=0.531, range=[0, 4.06], skew=1.95 (highly skewed); outliers=129 (IQR) |
| `violation_rate_true` | continuous | 1881 | 0 | mean=0.0951, sd=0.101, range=[0, 0.548], skew=1.32 (highly skewed); outliers=42 (IQR) |
| `CVaR_task_all` | continuous | 1881 | 0 | mean=33.3, sd=51.9, range=[0, 263], skew=2.26 (highly skewed); outliers=140 (IQR) |
| `reject_rate` | continuous | 1881 | 0 | mean=0.0338, sd=0.0579, range=[0, 0.453], skew=2.35 (highly skewed); outliers=196 (IQR) |
| `unserved_rate` | continuous | 1881 | 0 | mean=9.14e-05, sd=0.00119, range=[0, 0.0156], skew=12.95 (highly skewed); outliers=11 (IQR) |
| `probes` | ordinal | 1881 | 0 | 6 levels: 32(1583), 0(198), 16(70), 15(23), 14(6) +1 more; min_group_n=1 |
| `placements` | continuous | 1881 | 0 | mean=52.6, sd=11.6, range=[16, 64], skew=-1.00 (highly skewed); outliers=18 (IQR) |
| `queued_placements` | continuous | 1881 | 0 | mean=10.1, sd=7.71, range=[0, 39], skew=0.73 (moderately skewed); outliers=17 (IQR) |
| `defers` | continuous | 1881 | 0 | mean=0.437, sd=4.17, range=[0, 57], skew=10.98 (highly skewed); outliers=34 (IQR) |

## Group structure
- Grouped by: `arm`
- Number of groups: 13
- Group size: min=99, median=99, max=297

## Correlations (Pearson, sorted by |r|)
- `J0_service` ↔ `reject_rate` : r = 0.924 (very strong)
- `ontime_rate_all` ↔ `violation_rate_true` : r = -0.911 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.835 (very strong)
- `unserved_rate` ↔ `defers` : r = 0.753 (very strong)
- `violation_rate_true` ↔ `queued_placements` : r = 0.633 (strong)
- `ontime_rate_all` ↔ `reject_rate` : r = -0.592 (strong)
- `violation_rate_true` ↔ `CVaR_task_all` : r = 0.548 (strong)
- `J0_service` ↔ `violation_rate_true` : r = 0.543 (strong)
- `ontime_rate_all` ↔ `queued_placements` : r = -0.518 (strong)
- `ontime_rate_all` ↔ `CVaR_task_all` : r = -0.418 (moderate)
- ... +35 more pairs

## Warnings
- 列 'probes' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['window', 'ontime_rate_all', 'J0_service', 'violation_rate_true', 'CVaR_task_all']）或 pairplot 散点矩阵
- 分类维度组合数 = 24（model_seed, probes 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- ontime_rate_all 高度偏态（skew=-1.17）→ 考虑对数变换或小提琴图代替均值柱图
- J0_service 高度偏态（skew=1.95）→ 考虑对数变换或小提琴图代替均值柱图
- violation_rate_true 高度偏态（skew=1.32）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=2.26）→ 考虑对数变换或小提琴图代替均值柱图
- reject_rate 高度偏态（skew=2.35）→ 考虑对数变换或小提琴图代替均值柱图
- unserved_rate 高度偏态（skew=12.95）→ 考虑对数变换或小提琴图代替均值柱图
- placements 高度偏态（skew=-1.00）→ 考虑对数变换或小提琴图代替均值柱图
- defers 高度偏态（skew=10.98）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。