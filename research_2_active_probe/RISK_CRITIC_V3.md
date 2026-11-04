# Risk critic v3

The previous critic had three problems: it always averaged the upper half of
the quantile head even when `cvar_alpha=0.8`, terminal CVaR targets could be
orders of magnitude larger than the network outputs, and tail-only replay
changed the target distribution. Version 2 addresses these issues:

- the critic averages quantiles from `floor(alpha * N)` onward;
- predictions and terminal targets are divided by `risk_scale` during the
  quantile loss, while reported risk remains in the original units;
- replay retains body and tail episodes and samples uniformly, so it does not
  estimate a conditional tail distribution by construction;
- a high diagnostic cap prevents a single censored episode from destabilizing
  the critic, and `risk_target_clip_fraction` is reported for audit;
- checkpoints carry `risk_critic_version=2` and cannot be resumed with the
legacy critic.

Version 3 changes the terminal target to the raw episode-risk distribution,
forms CVaR only from the upper quantiles, and uses balanced body/tail replay.
This avoids training on a transformed, heavily clipped CVaR target that had
near-zero explained variance. Version-2 checkpoints are intentionally not
resumable; start a new run in a new output directory.

Example smoke/full command:

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_publication_experiment \
  --model-seeds 5 --eval-windows 20 --sensitivity-windows 8 \
  --total-env-steps 1000000 --rollout-envs 64 --ppo-epochs 4 \
  --minibatch-episodes 16 --validate-every 25 \
  --risk-scale 10 --risk-replay-weight 0.75 \
  --output research_2_active_probe/results/publication \
  --device mps
```

The old publication checkpoints must not be mixed with v3. Report the target
clipping fraction and risk-critic explained variance with the final results.
