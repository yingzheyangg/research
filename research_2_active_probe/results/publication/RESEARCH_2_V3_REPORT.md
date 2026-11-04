# Research 2 v3 audit report

> **Protocol status (2026-10-13):** This report records the prior v3 run and is retained
> for provenance. It is superseded as the formal claim report by the proposition-aligned
> experiment in `research_2_active_probe/EXPERIMENT_PROPOSITIONS.md`. Re-run the
> publication command before interpreting new evidence.


## Protocol repairs

- The Alibaba trace is split into disjoint raw-row blocks: 60% train, 20% validation, and 20% test.
- Episode windows use a stride equal to the horizon, so windows inside a block do not overlap.
- The risk limit is calibrated only on the validation block. The test block is untouched until final evaluation.
- Proposed evaluation uses the learned probe head. The handcrafted VOI rule remains `Bayes+VOI`.
- The risk critic is version 3: raw episode-risk targets, upper-quantile CVaR, and balanced body/tail replay.
- Statistics treat workload blocks as the independent unit, report 95% intervals, paired exact sign tests, and Holm correction.

## Formal v3 result

The run used five model seeds, one million environment steps per model, 100 test windows, and 40 validation windows. The validation no-probe CVaR was `79.898`; the frozen limit was `63.918`.

Test CVaR values for Proposed were:

| Model seed | CVaR | Feasible |
|---:|---:|:---:|
| 101 | 14.639 | yes |
| 198 | 14.144 | yes |
| 295 | 14.144 | yes |
| 392 | 23.147 | yes |
| 489 | 23.976 | yes |

The new protocol therefore gives 5/5 feasible seeds. This should be interpreted together with the much higher, independently recalibrated limit; it is not directly comparable to the old `13.243` threshold.

On the 100 workload blocks, Proposed had mean `J0=0.8766`, violation rate `0.0142`, mean episode risk `3.6020`, and belief MAE `0.0567`. No-probe had `J0=0.8886`, violation rate `0.0138`, mean episode risk `3.5525`, and belief MAE `0.0596`. Thus learned probing reduced cost slightly and improved belief error, but did not reduce violation rate or episode risk.

The paired block analysis reports the cost difference Proposed minus No-probe as `-0.0121` with Holm-adjusted `p<0.001`, while the violation-rate and episode-risk differences are not significant after correction. Proposed also has lower belief MAE than No-probe after Holm correction.

Removing chance admission remains strongly harmful: mean episode risk rises to `25.27` and violation rate to `0.1071`. This is the most stable positive mechanism result.

## External trace replay

`run_real_trace_replay.py` replays non-overlapping Alibaba windows through the CloudSimPy event simulator on CPU, GPU-like, and NPU-like heterogeneous profiles. The current output is in `research_2_active_probe/results/publication/research_2_real_replay.csv`.

These profiles are simulator configurations, not physical CPU/GPU/NPU measurements. They support trace-level event replay and heterogeneity sensitivity, but a hardware claim still requires a real testbed with measured runtime, transfer, and utilization data.

## Reproducibility files

- `research_2_protocol.json`: block boundaries and frozen risk limit.
- `research_2_training.csv`: training and risk-critic diagnostics.
- `research_2_episodes.csv` and `research_2_tasks.csv`: raw test records.
- `research_2_statistics.csv`: block-level intervals, paired tests, and Holm-adjusted values.
- `research_2_constraints.csv`: per-seed test CVaR feasibility.
