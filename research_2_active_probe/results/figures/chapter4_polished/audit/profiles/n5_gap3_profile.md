# Data profile: research_2_active_probe/results/final_test_decoupled/n5_gap3/research_2_decoupled_episodes.csv

**Shape:** 5700 rows × 14 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `regime` | unknown | 5700 | 0 |  |
| `arm` | unknown | 5700 | 0 |  |
| `model_seed` | ordinal | 5700 | 0 | 4 levels: -1(3000), 101(900), 198(900), 295(900); min_group_n=900 |
| `window` | continuous | 5700 | 0 | mean=450, sd=86.6, range=[300, 599], skew=-0.00 (approximately symmetric) |
| `ontime_rate_all` | continuous | 5700 | 0 | mean=0.754, sd=0.176, range=[0, 1], skew=-0.46 (approximately symmetric); outliers=12 (IQR) |
| `J0_service` | continuous | 5700 | 0 | mean=1.69, sd=1.22, range=[0, 6.05], skew=0.37 (approximately symmetric); outliers=30 (IQR) |
| `violation_rate_true` | continuous | 5700 | 0 | mean=0.0724, sd=0.134, range=[0, 1], skew=2.35 (highly skewed); outliers=409 (IQR) |
| `CVaR_task_all` | continuous | 5700 | 0 | mean=14.8, sd=51, range=[0, 390], skew=4.67 (highly skewed); outliers=1112 (IQR) |
| `reject_rate` | continuous | 5700 | 0 | mean=0.188, sd=0.147, range=[0, 0.7], skew=0.41 (approximately symmetric); outliers=1 (IQR) |
| `unserved_rate` | boolean | 5700 | 0 | 1 levels: 0.0(5700); min_group_n=5700 |
| `probes` | continuous | 5700 | 0 | mean=9.89, sd=3.96, range=[0, 12], skew=-1.67 (highly skewed); outliers=669 (IQR) |
| `placements` | continuous | 5700 | 0 | mean=5.71, sd=2.6, range=[0, 10], skew=-0.04 (approximately symmetric) |
| `queued_placements` | ordinal | 5700 | 0 | 7 levels: 0(4782), 1(479), 2(287), 3(97), 4(44) +2 more; min_group_n=1 |
| `defers` | continuous | 5700 | 0 | mean=0.413, sd=1.84, range=[0, 14], skew=4.58 (highly skewed); outliers=304 (IQR) |

## Group structure
- Grouped by: `arm`
- Number of groups: 13
- Group size: min=300, median=300, max=900

## Correlations (Pearson, sorted by |r|)
- `J0_service` ↔ `reject_rate` : r = 0.949 (very strong)
- `ontime_rate_all` ↔ `J0_service` : r = -0.858 (very strong)
- `ontime_rate_all` ↔ `reject_rate` : r = -0.787 (very strong)
- `ontime_rate_all` ↔ `violation_rate_true` : r = -0.612 (strong)
- `reject_rate` ↔ `placements` : r = -0.445 (moderate)
- `violation_rate_true` ↔ `CVaR_task_all` : r = 0.441 (moderate)
- `J0_service` ↔ `placements` : r = -0.348 (moderate)
- `J0_service` ↔ `defers` : r = 0.261 (weak)
- `ontime_rate_all` ↔ `placements` : r = 0.235 (weak)
- `ontime_rate_all` ↔ `CVaR_task_all` : r = -0.199 (weak)
- ... +26 more pairs

## Warnings
- 列 'queued_placements' 至少有一个类别 n<10 — 小样本必须展示原始数据点，不要只画均值柱状图。

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['window', 'ontime_rate_all', 'J0_service', 'violation_rate_true', 'CVaR_task_all']）或 pairplot 散点矩阵
- 分类维度组合数 = 28（model_seed, unserved_rate, queued_placements 全交叉），**一张图塞不下**——建议按某一维拆成多面板，或选择子集。
- violation_rate_true 高度偏态（skew=2.35）→ 考虑对数变换或小提琴图代替均值柱图
- CVaR_task_all 高度偏态（skew=4.67）→ 考虑对数变换或小提琴图代替均值柱图
- probes 高度偏态（skew=-1.67）→ 考虑对数变换或小提琴图代替均值柱图
- defers 高度偏态（skew=4.58）→ 考虑对数变换或小提琴图代替均值柱图

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。