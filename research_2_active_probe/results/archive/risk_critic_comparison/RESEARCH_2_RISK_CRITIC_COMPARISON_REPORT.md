# Research 2 risk-critic comparison

## Matched protocol

Three risk critics were trained from scratch with the same GRU actor, rollout
configuration, validation windows, test windows, and `251,904` completed environment
steps per model:

- `scalar`: one scalar risk head with MSE loss;
- `quantile`: 16 sorted quantiles with quantile-Huber loss;
- `quantile-replay`: 16 quantiles plus a 256-episode upper-tail replay buffer, with up to
  16 replay episodes per risk minibatch.

Model seeds were `101`, `198`, and `295`. Every model was evaluated on the same 20
held-out workload seeds. Checkpoint selection required both `CVaR <= 13.243` and
`reject_rate <= 0.20`; if no checkpoint was feasible, the smallest combined risk/service
gap was selected. The comparison has 9 models and 180 held-out test episodes.

## Results

| Risk critic | Test `J0` | Violation rate | Mean `V_ep` | Test CVaR | Reject rate | Feasible models |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 0.774 | 0.0392 | 14.806 | 55.667 | 0.0797 | 0/3 |
| Quantile | 0.757 | 0.0318 | 12.176 | 59.483 | 0.0807 | 0/3 |
| Quantile + tail replay | **0.735** | **0.0254** | **10.011** | **49.774** | 0.0797 | 0/3 |

Mean values above are averages over the three model-seed results; Test CVaR is first
computed within each model seed over 20 episodes, then averaged across seeds. This is
not a pooled-CVaR estimate.

Seed-level Test CVaR values:

| Risk critic | Seed 101 | Seed 198 | Seed 295 | SD |
|---|---:|---:|---:|---:|
| Scalar | 61.841 | 78.149 | 27.011 | 26.122 |
| Quantile | 64.720 | 69.271 | 44.459 | 13.209 |
| Quantile + tail replay | 44.459 | 60.405 | 44.459 | 9.206 |

## Interpretation

Tail replay is the best candidate for the next algorithmic iteration: relative to scalar
risk critics it lowers mean `J0` by about 5.1%, violation rate by about 35%, mean episode
risk by about 32%, and average Test CVaR by about 10.6%. Quantile-only lowers mean cost
and violation rate but has the highest average Test CVaR in this three-seed comparison.

The result is still not a solved constrained policy. All 9 models violate the frozen CVaR
limit on held-out windows. The three-seed sample is too small for a confirmatory claim,
and the repeated `44.459` values for replay seeds 101 and 295 suggest policy-mode
collapse or a common censored-tail pattern that should be investigated before scaling.

## Decision

Carry `quantile-replay` forward to a three-seed diagnostic study with per-seed risk
distributions, tail replay composition, and a service-rate constraint in the actor
objective. Do not launch the five-seed final experiment until at least two of three
seeds have a held-out CVaR gap close to zero without increasing rejection above 0.20.

Raw rows are in `research_2_risk_critic_comparison.csv`; each method/seed directory
contains the complete training history and resumable checkpoint.

