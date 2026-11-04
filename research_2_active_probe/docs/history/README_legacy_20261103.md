# 研究二旧版入口说明（历史存档）

以下是2026-11-03整理前README的完整快照。其中publication、P3/CVaR等段落为历史流程，不能视为当前确认性证据或当前运行建议。命令中的路径按工作区根目录解释。

---

# Research 2 experiment

This module implements the design in `MATH_DERIVATION.md` without
changing the existing CloudSimPy worktree. It reuses Research 1's node/task
generator, fixed normalization, entropy/CRITIC game weights, task demand anchors,
and nonlinear end-to-end execution model.

## Current status

The paper claims, their registration status and the interpretation rules are in
`EXPERIMENT_PROPOSITIONS.md` and `RESULTS_INTERPRETATION.md`; the chapter draft is
`CHAPTER4_REWRITE.md` and the implementation notes are in `DESIGN.md`. The original
three propositions (chance admission, fixed-K probe-target selection, CVaR
constraint) were evaluated in the legacy environment described further below and
have been rewritten as four claims (H1-H4). The sections below describing the
publication protocol, the K4 controller and the CVaR risk frontier document that
historical protocol and its outputs under `results/publication*` and
`results/archive/`; they are not the current protocol.

Current entry points (stage-2 configuration, four constant per-node-load regimes):

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_stage2 --help             # train / evaluate GRU, heuristics
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_heuristic_frontier --help  # epsilon-tuned heuristics
CloudSimPy/.venv/bin/python -m research_2_active_probe.analyze_heuristic_frontier     # risk-matched comparison
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_decoupled_confirmation --help  # one-shot test-block run
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_admission_current --help   # chance vs point admission
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_probe_decomposition --help # learned / random / coverage probes
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_probe_target_headroom --help
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_node_headroom --help       # node-selection and lookahead headroom
CloudSimPy/.venv/bin/python -m research_2_active_probe.compare_trained_vs_rules --help
CloudSimPy/.venv/bin/python -m research_2_active_probe.prepare_azure_trace <packing_trace_zone_a_v1.sqlite>  # second workload
```

Implemented mechanisms:

- hidden Markov load and Markov observation masks;
- cached Bayesian/Kalman belief summaries with age and confidence;
- asynchronous, fallible, response-time probes with a hard episode budget;
- belief-sample chance admission and rank-based schedule actions;
- demand-anchored asymmetric matching with frozen Research 1 weights;
- feed-forward PPO and GRU-PPO with separate mean/risk critics;
- Rockafellar-Uryasev CVaR threshold and Lagrange multiplier updates;
- ten paired evaluation arms required by the derivation;
- configurable arrival process (`Config.arrival_gap`, `Config.burst_size`,
  `Config.arrival_rate`) and decision slots (`Config.decisions_per_step`):
  `horizon` counts time steps and `horizon // arrival_gap * arrival_rate` tasks
  arrive, `arrival_rate` at a time, in groups of `burst_size` slots. A time step
  ends after `decisions_per_step` controller calls and only the first call may
  probe. The defaults (one task and one decision per step) reproduce all earlier
  results bit for bit; other settings create steps without a task, where
  deferring is not backlog.

Run from the repository root:

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_baseline_experiment
CloudSimPy/.venv/bin/python -m unittest research_2_active_probe.test_active_probe -v
MPLCONFIGDIR=/tmp/matplotlib-r2 research_1_metric/.venv-plot/bin/python \
  research_2_active_probe/plot_exploratory.py
```

Figure captions and interpretation are in
`results/archive/pilot/RESEARCH_2_FIGURE_CAPTIONS.md`; each figure is exported as both a
400 dpi PNG and a vector PDF.

The canonical publication protocol and figures are generated with:

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_publication_experiment
CloudSimPy/.venv/bin/python -m research_2_active_probe.confirm_probe_budget
MPLCONFIGDIR=/tmp/matplotlib-r2 research_1_metric/.venv-plot/bin/python \
  research_2_active_probe/plot_publication.py
```

The publication command now defaults to 1,000,000 environment steps per model,
64 synchronous rollout environments, 4 PPO epochs, 16 full episodes per recurrent
minibatch, and validation every 25 updates. Use a separate output directory for a
new long run so the short-training audit remains reproducible:

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_publication_experiment \
  --total-env-steps 1000000 --rollout-envs 64 \
  --minibatch-episodes 16 --validate-every 25 \
  --output research_2_active_probe/results/diagnostics/long_training
```

The canonical formal output is under `results/publication/`. Historical pilot and
diagnostic outputs are under `results/archive/`. Every result filename uses the
`research_2_` prefix.

The publication run reports three pre-registered propositions. P1 compares chance,
point-estimate, and no-admission screening. P2 compares no probing, random probing,
fixed VOI probing, and the learned probe head with the same recurrent scheduler. P3
compares an unconstrained GRU-PPO controller with the CVaR-constrained GRU controller;
the latter is accepted only against the frozen validation risk limit. All primary
contrasts use paired workload blocks and report service, risk, rejection, censoring,
belief-error, and probe-overhead metrics together.

The repaired protocol trains a dedicated GRU-PPO-K4 controller with an exact four-probe
training mask and evaluates matched-budget
(K=4) arms; it also calibrates the CVaR limit
from the unconstrained GRU-PPO validation risk. GRU-PPO and GRU-CVaR use the same
initialization seed per model block.

P3 uses risk critic v4: the actor optimizes RU upper-tail cost rather than raw mean
episode risk. Calibration and checkpoint-validation windows are disjoint. Three
independently trained limits (0.8, 1.0, 1.2 times calibration GRU-PPO CVaR) are
evaluated together. Defaults: 40 validation windows, 40 calibration windows and
100 test windows per seed. Legacy checkpoints are rejected.

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.run_publication_experiment \
  --total-env-steps 1000000 --rollout-envs 64 --minibatch-episodes 16 \
  --validate-every 25 --risk-ratios 0.8 1.0 1.2 --risk-reduction 0.8 \
  --risk-multiplier-max 2 --lambda-lr 0.001 \
  --output research_2_active_probe/results/publication_p3_v4
```

This trains six controllers per seed (FF, GRU, GRU-K4 and three risk limits), about
30 million transitions for five seeds. Outputs include
`research_2_risk_frontier_{episodes,constraints,summary,statistics,cvar_intervals}.csv`.
Feasibility includes a rejection cap; saturation does not prove environmental
infeasibility. Horizon-censored risks remain lower bounds. Reruns on the inspected
test block are diagnostic rather than independent confirmation.

Generate proposition-specific bar charts and training/sensitivity line charts:

```bash
MPLCONFIGDIR=/tmp/matplotlib-r2 research_1_metric/.venv-plot/bin/python \
  research_2_active_probe/plot_claims.py
```

The current-run figures, vector PDFs, bootstrap summaries, and captions are saved
under `results/publication/figures/claims/`.

The default is a reproducible synthetic mechanism experiment. It is not a claim
about a production trace; replace `generate_episode` with a time-split trace adapter
before reporting external-validity results.

The single-seed long-training runner is:

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.train_gru \
  --total-env-steps 1000000 --rollout-envs 64 \
  --minibatch-episodes 16 --validate-every 25 \
  --output research_2_active_probe/results/diagnostics/seed101
```

Resume an interrupted run with the exact continuation checkpoint:

```bash
CloudSimPy/.venv/bin/python -m research_2_active_probe.train_gru \
  --resume research_2_active_probe/results/diagnostics/seed101/research_2_gru_resume.pt \
  --total-env-steps 1000000 --output research_2_active_probe/results/diagnostics/seed101
```

The completed seed-101 audit is in
`results/archive/long_training/seed101/RESEARCH_2_LONG_TRAINING_REPORT.md`.

The historical risk critic is version 3. It uses the configured CVaR quantile
(`cvar_alpha`) rather than always averaging the upper half of the quantiles,
trains the quantile head on raw episode-risk targets, uses balanced body/tail
replay, and reports target clipping. New runs must use a separate output
directory; legacy checkpoints are intentionally rejected.

Publication runs split the Alibaba trace into disjoint 60/20/20 train,
validation and test row blocks and use non-overlapping episode windows within
each block. The learned probe head is evaluated directly; the handcrafted VOI
rule is a separate `Bayes+VOI` baseline. Block-level confidence intervals,
paired sign tests and Holm correction are written to
`research_2_statistics.csv`.

For real trace replay through the CloudSimPy event simulator (CPU, GPU-like and
NPU-like heterogeneous pools), run:

```bash
CloudSimPy/.venv/bin/python research_2_active_probe/run_real_trace_replay.py \
  --windows 8 --jobs 50 --output research_2_active_probe/results/publication/research_2_real_replay.csv
```

The CPU/GPU/NPU profiles in this script are simulator configurations. They are
external workload replay evidence, not physical hardware measurements.

The quantile-critic debug run is in
`results/archive/quantile_debug/seed101/RESEARCH_2_QUANTILE_DEBUG_REPORT.md`.

The tail-replay debug run is in
`results/archive/quantile_replay_debug/seed101/RESEARCH_2_TAIL_REPLAY_DEBUG_REPORT.md`.

The matched three-seed scalar/quantile/quantile-replay comparison is in
`results/archive/risk_critic_comparison/RESEARCH_2_RISK_CRITIC_COMPARISON_REPORT.md`.
