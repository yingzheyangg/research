# Research 2 single-seed long-training audit

## Protocol

- Model: GRU-CVaR PPO, model seed `101`.
- Workload: Alibaba trace-calibrated tasks.
- Environment steps: requested `1,000,000`; completed `1,001,472`.
- Episodes: `31,296` (`64` synchronous lanes, horizon `32`).
- PPO optimizer steps: `7,824` (`4` epochs, `16` full episodes per recurrent minibatch).
- Validation: every 25 updates on 16 fixed validation windows.
- Test: 20 held-out workload windows, never used for training or checkpoint selection.

## Checkpoint and recovery

`research_2_gru_resume.pt` is the exact continuation checkpoint. It contains model weights,
optimizer state, CVaR eta, risk multiplier, update/episode/environment-step counters, complete
training diagnostics, best-model state, and PyTorch RNG state. The runner's recovery test
compares uninterrupted and resumed training parameter-by-parameter and passes exactly.

`research_2_gru_best.pt` is the validation-selected model. The best validation update was `25`;
selection prioritized feasible CVaR and then validation `J0`, rather than blindly taking the last
training update.

## Diagnostics

Across 489 updates:

- median approximate KL: `7.1e-4`; P95: `3.45e-3`;
- median clip fraction: `0.0018`; P95: `0.0403`;
- median cost-critic explained variance: `0.808`;
- median risk-critic explained variance: `0.002`;
- median gradient norm: `2.09`; P95: `5.64`;
- median sampling throughput: `1,579 environment steps/s`.

The actor update is numerically conservative and the cost critic learns a useful value estimate.
The risk critic does not explain the terminal-tail target, so the CVaR actor signal remains weak
even after one million environment steps.

## Generalization result

The selected checkpoint's held-out test results are:

| Metric | Value |
|---|---:|
| Test `J0` | `0.846` |
| Test violation rate | `0.0712` |
| Test reject rate | `0.0797` |
| Test belief MAE | `0.0511` |
| Test VaR@0.8 | `48.666` |
| Test CVaR@0.8 | `61.841` |
| Frozen CVaR limit | `13.243` |
| Constraint feasible | `false` |

The model is not CVaR-feasible on the independent test windows. Validation CVaR was low after
update 25, but the test tail risk remained high, indicating a large validation-to-test tail
generalization gap. The long run therefore rules out insufficient training duration as the only
explanation for the earlier failure; the next change must target tail-value estimation and
distribution shift.

## Next algorithmic step

Use a larger risk batch or a replayed tail buffer, a distributional/risk critic, and checkpoint
selection with a minimum rejection-rate/service constraint. Re-run on new model seeds and new
workload windows. Do not report this run as satisfying the CVaR constraint.

