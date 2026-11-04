# Research 2 quantile risk-critic debug run

## Configuration

- Model seed: `101`.
- Risk critic: 16 sorted quantiles with quantile-Huber regression.
- Upper-tail actor value: mean of the upper half of predicted quantiles.
- Rollout lanes: `64`.
- PPO epochs: `4`.
- Recurrent minibatch: `16` complete episodes.
- Requested budget: `250,000` environment steps.
- Completed: `251,904` steps, `7,872` episodes, `1,968` optimizer steps.
- Validation every 25 updates on 16 fixed windows; test on 20 held-out windows.

## Implementation

The quantile head is in `ppo.ActorCritic`; the quantile-Huber objective is in
`PPOTrainer._quantile_huber_loss`. Quantiles are sorted before the upper-tail value
is used by the actor. The checkpoint includes `n_risk_quantiles` and
`risk_quantile_weight`, so an old scalar-risk checkpoint cannot be silently resumed
with the new architecture.

## Training diagnostics

The run was numerically stable: median approximate KL was `1.19e-3`, median clip
fraction was `0.0059`, and median sampling throughput was approximately `1,591`
environment steps/s. The quantile tail spread increased from roughly 8 at update 25
to 27 at the final update, so the new head represents non-degenerate tail variation.
The scalar risk explained variance remained close to zero (`0.0004` median), which
means the quantile representation did not by itself make the terminal risk value
predictable under the current state features.

## Validation and test

| Metric | Scalar critic, 1M-step run | Quantile critic, 250k-step debug |
|---|---:|---:|
| Test `J0` | `0.846` | `0.796` |
| Test violation rate | `0.0712` | `0.0411` |
| Test reject rate | `0.0797` | `0.0828` |
| Test mean `V_ep` | `18.689` | `13.542` |
| Test CVaR@0.8 | `61.841` | `64.720` |
| Frozen CVaR limit | `13.243` | `13.243` |

The quantile critic improves average cost, violation rate, and mean episode risk at
only one quarter of the former interaction budget. It does not satisfy the CVaR
constraint and its empirical test CVaR is slightly worse. The upper tail remains
dominated by a few held-out workload blocks.

## Decision

This is a promising optimization baseline, not a solved risk-sensitive policy. Do
not start the five-seed confirmation run yet. The next experiment should add a
tail-replay buffer or larger risk batches and enforce a service-rate constraint in
checkpoint selection. Keep this directory as the quantile-critic audit trail and
start modified algorithms from scratch rather than resuming the scalar critic.

