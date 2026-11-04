# Research 2 tail-replay risk-critic debug run

## Protocol

- Model seed: `101`.
- Risk critic: 16 sorted quantiles with quantile-Huber regression.
- Tail replay: capacity `256` episodes; each PPO minibatch adds up to `16` replay episodes
  to the risk-critic loss. Replay episodes are selected from the current upper-tail batch.
- Rollout lanes: `64`; PPO epochs: `4`; recurrent minibatch: `16` complete episodes.
- Requested budget: `250,000` environment steps; completed `251,904`.
- Training: `7,872` episodes and `1,968` optimizer steps.
- Validation: every 25 updates on 16 fixed windows; test: 20 held-out windows.

## Checkpoint selection

Validation selection requires both `CVaR <= zeta` and `reject_rate <= 0.20`. Among feasible
checkpoints it minimizes validation `J0`; if none is feasible it minimizes a large combined
CVaR/rejection-gap score. The selected checkpoint is update `50`, with validation CVaR
`10.248` and rejection rate `0.123`. Later checkpoints that reached zero CVaR but had
rejection rate `0.316` were correctly rejected as service-rate-infeasible.

## Results

| Metric | Quantile critic, no replay | Quantile + tail replay |
|---|---:|---:|
| Test `J0` | `0.796` | `0.740` |
| Test violation rate | `0.0411` | `0.0286` |
| Test mean `V_ep` | `13.542` | `8.939` |
| Test CVaR@0.8 | `64.720` | `44.459` |
| Test reject rate | `0.0828` | `0.0797` |
| Frozen CVaR limit | `13.243` | `13.243` |

The tail replay buffer materially improves average and tail test behavior at the same
250k-step budget. It does not yet satisfy the independent CVaR constraint: test CVaR
`44.459` remains above `13.243`. The result is therefore a meaningful risk-critic improvement,
not a feasible final policy.

## Diagnostics and recovery

The replay buffer filled to its configured capacity (`256`) and the replay loss remained
finite. The checkpoint stores the replay episodes, model/optimizer state, RNG state, CVaR
state, counters, and validation history. The exact interruption/resume test passes, including
replay state. The new test suite has `16` passing tests.

## Next decision

Proceed to a short three-seed comparison of scalar critic, quantile-only, and quantile+tail-replay
using the same validation/test blocks. Do not claim CVaR feasibility yet; if the three-seed
comparison is stable, then run the full five-seed confirmation with this risk critic.

