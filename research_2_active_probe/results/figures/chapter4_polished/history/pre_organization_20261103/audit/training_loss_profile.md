# Data profile: <DataFrame>

**Shape:** 5868 rows × 7 cols

## Columns

| Column | Type | n | missing | summary |
|---|---|---|---|---|
| `model_seed` | ordinal | 5868 | 0 | 3 levels: 101(1956), 198(1956), 295(1956); min_group_n=1956 |
| `update` | continuous | 5868 | 0 | mean=245, sd=141, range=[1, 489], skew=0.00 (approximately symmetric); -> log axis |
| `env_steps` | continuous | 5868 | 0 | mean=2.01e+06, sd=1.16e+06, range=[8.19e+03, 4.01e+06], skew=0.00 (approximately symmetric); -> log axis |
| `loss` | continuous | 5868 | 0 | mean=7.64, sd=2.36, range=[0.891, 26.2], skew=0.83 (moderately skewed); outliers=125 (IQR) |
| `actor_loss` | continuous | 5868 | 0 | mean=-0.000446, sd=0.00102, range=[-0.0137, 0.00629], skew=-6.59 (highly skewed); outliers=389 (IQR) |
| `cost_value_loss` | continuous | 5868 | 0 | mean=0.109, sd=0.0948, range=[0.00429, 1.46], skew=2.26 (highly skewed); outliers=22 (IQR); -> log axis |
| `regime` | unknown | 5868 | 0 |  |

## Group structure
- Grouped by: `regime`, `model_seed`
- Number of groups: 12
- Group size: min=489, median=489, max=489

## Correlations (Pearson, sorted by |r|)
- `update` ↔ `env_steps` : r = 1.000 (very strong)
- `actor_loss` ↔ `cost_value_loss` : r = -0.356 (moderate)
- `update` ↔ `actor_loss` : r = 0.329 (moderate)
- `env_steps` ↔ `actor_loss` : r = 0.329 (moderate)
- `update` ↔ `cost_value_loss` : r = -0.155 (weak)
- `env_steps` ↔ `cost_value_loss` : r = -0.155 (weak)
- `loss` ↔ `actor_loss` : r = -0.061 (negligible)
- `loss` ↔ `cost_value_loss` : r = -0.057 (negligible)
- `update` ↔ `loss` : r = -0.056 (negligible)
- `env_steps` ↔ `loss` : r = -0.056 (negligible)

## Chart suggestions (preliminary)
- 分类 vs 连续，样本量充足 → 箱线图 / 小提琴图，或带误差棒的柱状图（误差棒说明 SD/SEM/CI）
- ≥3 个连续变量 → 相关性热力图（['update', 'env_steps', 'loss', 'actor_loss', 'cost_value_loss']）或 pairplot 散点矩阵
- update 跨数个量级（1 ~ 489）→ 用对数 y 轴
- env_steps 跨数个量级（8.19e+03 ~ 4.01e+06）→ 用对数 y 轴
- actor_loss 高度偏态（skew=-6.59）→ 考虑对数变换或小提琴图代替均值柱图
- cost_value_loss 跨数个量级（0.00429 ~ 1.46）→ 用对数 y 轴

> 这是基于数据形态的**初步建议**。最终图型选择必须结合**论证目标**（你想说什么）—— 详见 `references/chart_selection.md`。