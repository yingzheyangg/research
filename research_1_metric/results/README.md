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
