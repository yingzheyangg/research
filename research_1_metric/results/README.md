# Research 1 results

- `publication/thesis_core_bars_20261101/`: user-approved bar-chart thesis set.
  Fig1a mean bars with 95% CI and all trial points; fig1b/c and fig2 line plots;
  fig3 restores original dynamic-v2 replay/closed-response/measured-load content,
  all seven methods, in three vertically aligned panels at 170 mm width.
  PNG600dpi, PDF/SVG, captions, source hashes and visual QA are included.
  Previous boxplot/static-confirmation version remains in thesis_core_scipilot_20261101.

- `publication/thesis_core_scipilot_20261101/`: three thesis-body figures redrawn
  with `scipilot-figure-skill`, exact 170 mm width, 600 dpi PNG and vector PDF/SVG.
  Includes trial-level plotted tables, source hashes, EDA/layout/font checks and
  Chinese captions. Replot only; figure 3 clearly distinguishes static n=60 and
  dynamic-v2 n=30. The accompanying note corrects the older confirmation report's
  reversed dynamic waiting-time interpretation.

- `publication/claim3_dynamic_v2/`: finite-burst arrival rates calibrated using
  disjoint pilot tasks and a fixed EFT reference; observable conditional residual
  estimates, EFT/least-backlog baselines, common-state single-step branches from
  equal/EFT traces, and closed-loop comparisons. Check `protocol.json` status and
  `validation.json` before use. `REPORT.md` separates pilot targets from measured
  test utilization and single-step effects from whole-policy effects. V1 retained.

- `publication/claim3_dynamic_v1/`: event-driven FCFS nodes, rack bandwidth
  competition and task/node-keyed common execution noise. Four mechanism
  conditions, two arrival intensities, five unchanged weighting methods.
  `REPORT.md` distinguishes static-reference response ratios from dynamic oracle
  regret; `same_node_pairs.csv` attributes same-node timing gaps to queue/network
  history. Existing static experiments remain unchanged.

- `publication/claim3_factorial_v2/`: 2×2 dispersion/redundancy experiment with
  identical six-suite tasks across cells, 600 test tasks per cell, raw-game
  geometry and extreme-task audits. `REPORT.md` and `figures/claim3_factorial.png`
  provide the current three-panel presentation; all eight method results remain
  in the report and trial-level statistical tables. Earlier runs are preserved.

- `publication/claim3_robust_v1/`: current original-game versus validation-calibrated
  robust-combination experiment. Includes equal-feedback baselines, fresh seeds,
  a frozen protocol, task-level records, Holm-corrected comparisons, one figure,
  and `REPORT.md`. The minimax combination is supervised calibration, not a new
  game-theoretic equilibrium. `publication/claim3_game/` retains the earlier raw-game run.

- `publication/`: current publication-facing benchmark results and figures.
- `publication/revised_figures/`: revised figures selected for the thesis body;
  definitions and captions are in `publication/RESEARCH_1_REVISED_FIGURE_CAPTIONS.md`.
- `publication/supplementary_v4/`: current score/matching separation, task-level
  indicator audit, construct validity, and weighting stability experiments.
- `archive/pilot/`: exploratory A–F outputs used by legacy plots.
- `archive/revised/`: revised mechanism audits.
- `archive/scientific/`: scientific validation protocol and outputs.
- `publication/claims/`: focused three-claim validation used for the thesis body. It contains
  the revised C/N/S indicator grouping, unknown-versus-zero missingness experiment, downstream
  utility baselines, three figures, trial-level paired statistics, and the reproducibility protocol.

## 最终正文核心结果（2026-11-08）

正文最终采用三组核心图：

1. **命题一：指标体系构念有效性**
   - 图件：`publication/thesis_core_bars_20261101/fig1_indicator_validity_bars.{png,pdf,svg}`
   - 内容：计算、通信、存储三类指标的嵌套消融、资源响应方向和任务效标相关性。

2. **命题二：不可见节点的未知语义**
   - 图件：`publication/claim2_unknown_mean_zero_v1/figures/claim2_three_core.{png,pdf,svg}`
   - 内容：属性偏置缺失下，公开节点比例0.2、0.4、0.6时，未知排除、零填充和均值填补的有效任务相对完成时间比比较。
   - 纵坐标定义：\(R_T=T_{\mathrm{sel}}/T_{\mathrm{best}}\)，其中最优基准限定为当前可见候选节点。

3. **命题三：局部感知下的博弈组合赋权**
   - 图件：`publication/claim3_game_stress_local_v2/figures/claim3_game_stress.{png,pdf,svg}`
   - 内容：属性偏置缺失、公开比例0.4、NPU边缘节点占主导的高异质低冗余场景；比较熵权、CRITIC、博弈组合和等权的平均与尾部 \(R_T\)。
   - 说明：图中为核心基线的正文展示，算术平均结果保留在 `trial_summary.csv` 和 `statistics.csv` 中。完整数据表明博弈组合相对于熵权、CRITIC和等权具有条件性优势，但不宣称相对于算术平均也普遍最优。

三组图均为30个独立 trial 的统计结果，柱高为均值，误差线为 trial 级 bootstrap 95%置信区间，
散点为 trial 结果。局部感知图的实验协议、可见性统计和配对检验见：
`publication/claim3_game_stress_local_v2/protocol.json`、`visibility.csv` 和 `statistics.csv`。
