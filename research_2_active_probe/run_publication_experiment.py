"""Publication-oriented, multi-seed Research-2 experiment protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .environment import ActiveProbeEnv, Decision
from .run_baseline_experiment import RankGreedy, upper_cvar, write_csv
from .model import Config, fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy, PPOTrainer


HERE = Path(__file__).resolve().parent


class VOIRankGreedy(RankGreedy):
    def __init__(self):
        super().__init__(probe=True)

    def act(self, decision: Decision) -> tuple[int, int]:
        schedule, _ = super().act(decision)
        eligible = np.flatnonzero(decision.probe_mask[1:])
        probe = (int(eligible[np.argmax(decision.probe_scores[eligible])]) + 1
                 if eligible.size else 0)
        return schedule, probe


def run_detailed(policy, cfg, frozen, seed, env_kwargs=None,
                 disable_probe=False, random_probe=False,
                 probe_quota=None, probe_selector=None):
    env = ActiveProbeEnv(cfg, frozen, seed=seed, **(env_kwargs or {}))
    if hasattr(policy, "env"):  # heuristics that read belief estimates
        policy.env = env
    decision = env.reset(seed)
    policy.reset()
    act_times, step_times = [], []
    done = False
    while not done:
        tic = perf_counter()
        force_quota_probe = (probe_quota is not None
                             and env.probe_count < probe_quota)
        if isinstance(policy, LearnedPolicy):
            schedule, probe = policy.act(
                decision,
                force_probe=force_quota_probe and probe_selector == "learned"
            )
        else:
            schedule, probe = policy.act(decision)
        act_times.append((perf_counter() - tic) * 1000.0)
        if disable_probe:
            probe = 0
            random_this_step = False
        elif probe_quota is not None:
            random_this_step = force_quota_probe and probe_selector == "random"
            if force_quota_probe and probe_selector == "voi":
                blocked = {pending.node for pending in env.pending}
                eligible = np.array([node for node in range(cfg.nodes)
                                     if node not in blocked], dtype=int)
                probe = (int(eligible[np.argmax(decision.probe_scores[eligible])]) + 1
                         if eligible.size else 0)
            elif force_quota_probe and probe_selector == "learned" and probe == 0:
                # If all positive-VOI actions are masked, use the least-bad
                # available node so the fixed-budget arm remains budget matched.
                blocked = {pending.node for pending in env.pending}
                eligible = np.array([node for node in range(cfg.nodes)
                                     if node not in blocked], dtype=int)
                probe = (int(eligible[np.argmax(decision.probe_scores[eligible])]) + 1
                         if eligible.size else 0)
            elif not force_quota_probe:
                probe = 0
        else:
            random_this_step = random_probe
        tic = perf_counter()
        current = decision
        decision, _, done, metrics = env.step(
            schedule, probe, random_probe=random_this_step, current_decision=current,
            force_probe=force_quota_probe and probe_selector in ("voi", "learned")
        )
        step_times.append((perf_counter() - tic) * 1000.0)
    metrics.update({
        "decision_ms_p50": float(np.percentile(act_times, 50)),
        "decision_ms_p95": float(np.percentile(act_times, 95)),
        "environment_ms_p50": float(np.percentile(step_times, 50)),
        "environment_ms_p95": float(np.percentile(step_times, 95)),
    })
    return metrics, env.task_records()


def calibrate_risk_limit(cfg, frozen, models, seeds, device, reduction=0.80):
    """Calibrate risk from the actual unconstrained GRU validation baseline."""
    model_cvars = []
    for model in models:
        rows = [run_detailed(LearnedPolicy(model, device), cfg, frozen, seed)[0]
                for seed in seeds]
        model_cvars.append(upper_cvar([row["V_ep"] for row in rows], cfg.cvar_alpha)[1])
    baseline_cvar = float(np.mean(model_cvars))
    limit = float(reduction * baseline_cvar)
    return limit, baseline_cvar, model_cvars


def calibrate_risk_grid(cfg, frozen, models, seeds, device,
                        reductions=(0.80, 1.00, 1.20), selected_reduction=0.80):
    """Precompute a validation-only risk threshold grid for P3."""
    limit, baseline, model_cvars = calibrate_risk_limit(
        cfg, frozen, models, seeds, device, reduction=selected_reduction
    )
    return {
        "baseline_cvar": baseline,
        "model_cvars": model_cvars,
        "reductions": list(reductions),
        "limits": [float(reduction * baseline) for reduction in reductions],
        "selected_reduction": float(selected_reduction),
        "selected_limit": float(limit),
    }


def make_validator(cfg, frozen, seeds, device, risk_constrained,
                   max_reject_rate: float = 0.20):
    def validate(model):
        rows = [run_detailed(
            # Validation must exercise the learned probe head.  The
            # handcrafted VOI rule is evaluated as a separate ablation.
            LearnedPolicy(model, device),
            cfg, frozen, seed
        )[0] for seed in seeds]
        _, risk = upper_cvar([row["V_ep"] for row in rows], cfg.cvar_alpha)
        mean_cost = float(np.mean([row["J0"] for row in rows]))
        reject_rate = float(np.mean([row["reject_rate"] for row in rows]))
        risk_gap = max(risk - cfg.cvar_limit, 0.0)
        reject_gap = max(reject_rate - max_reject_rate, 0.0)
        feasible = risk <= cfg.cvar_limit and reject_rate <= max_reject_rate
        score = (mean_cost if (reject_gap == 0 and (not risk_constrained or risk_gap == 0))
                 else 1e6 + 1e3 * risk_gap + 1e3 * reject_gap)
        return {"J0": mean_cost, "CVaR": risk, "reject_rate": reject_rate,
                "risk_gap": risk_gap, "reject_gap": reject_gap,
                "max_reject_rate": max_reject_rate,
            "feasible": feasible,
                "selection_score": score}
    return validate


def train_models(cfg, frozen, model_seeds, updates, total_env_steps,
                 rollout_envs, ppo_epochs, minibatch_episodes,
                 validation_cfg, validation_seeds, validate_every, max_reject_rate,
                 device, output,
                 resume_existing=False, risk_scale=10.0,
                 risk_target_cap=None, risk_replay_weight=0.75,
                 risk_multiplier_max=2.0, lambda_lr=0.001,
                 risk_reduction=0.80, risk_reductions=(0.8, 1.0, 1.2),
                 calibration_seeds=None):
    ff_models, gru_mean_models, gru_k4_models, history = [], [], [], []
    for model_seed in model_seeds:
        print(f"Training seed {model_seed}: feed-forward PPO")
        ff = PPOTrainer(cfg, frozen, recurrent=False, seed=model_seed, device=device,
                        risk_constraint=False)
        ff_path = output / f"research_2_ff_ppo_seed{model_seed}.pt"
        if resume_existing and ff_path.exists():
            ff.restore(ff_path)
            print(f"Resuming FF-PPO seed {model_seed} at {ff.total_env_steps} steps")
        for row in ff.train(
                updates=updates, total_env_steps=None if updates else total_env_steps,
                episodes_per_update=rollout_envs, epochs=ppo_epochs,
                minibatch_episodes=minibatch_episodes,
                validate_fn=make_validator(validation_cfg, frozen, validation_seeds, device, False,
                                           max_reject_rate),
                validate_every=validate_every):
            history.append({"model": "FF-PPO", "model_seed": model_seed, **row})
        ff.save(ff_path)
        ff_models.append(ff.model)

        print(f"Training seed {model_seed}: GRU-PPO mean-cost control")
        gru_mean = PPOTrainer(cfg, frozen, recurrent=True, seed=model_seed + 2500,
                              device=device, risk_constraint=False,
                              risk_scale=risk_scale, risk_target_cap=risk_target_cap,
                              risk_replay_weight=risk_replay_weight)
        gru_mean_path = output / f"research_2_gru_ppo_seed{model_seed}.pt"
        if resume_existing and gru_mean_path.exists():
            gru_mean.restore(gru_mean_path)
            print(f"Resuming GRU-PPO seed {model_seed} at {gru_mean.total_env_steps} steps")
        for row in gru_mean.train(
                updates=updates, total_env_steps=None if updates else total_env_steps,
                episodes_per_update=rollout_envs, epochs=ppo_epochs,
                minibatch_episodes=minibatch_episodes,
                validate_fn=make_validator(validation_cfg, frozen, validation_seeds, device, False,
                                           max_reject_rate),
                validate_every=validate_every):
            history.append({"model": "GRU-PPO", "model_seed": model_seed, **row})
        gru_mean.save(gru_mean_path)
        gru_mean_models.append(gru_mean.model)

        print(f"Training seed {model_seed}: GRU-PPO fixed-budget K=4 control")
        k4_cfg = replace(cfg, probe_budget=4, probe_quota=4, exact_probe_quota=True)
        k4_validation_cfg = replace(validation_cfg, probe_budget=4,
                                    probe_quota=4, exact_probe_quota=True)
        gru_k4 = PPOTrainer(k4_cfg, frozen, recurrent=True,
                            seed=model_seed + 3500, device=device,
                            risk_constraint=False)
        k4_path = output / f"research_2_gru_ppo_k4_seed{model_seed}.pt"
        if resume_existing and k4_path.exists():
            gru_k4.restore(k4_path)
            print(f"Resuming GRU-PPO K=4 seed {model_seed} at {gru_k4.total_env_steps} steps")
        for row in gru_k4.train(
                updates=updates, total_env_steps=None if updates else total_env_steps,
                episodes_per_update=rollout_envs, epochs=ppo_epochs,
                minibatch_episodes=minibatch_episodes,
                validate_fn=make_validator(k4_validation_cfg, frozen, validation_seeds,
                                           device, False, max_reject_rate),
                validate_every=validate_every):
            history.append({"model": "GRU-PPO-K4", "model_seed": model_seed, **row})
        gru_k4.save(k4_path)
        gru_k4_models.append(gru_k4.model)

    risk_grid = calibrate_risk_grid(
        validation_cfg, frozen, gru_mean_models,
        calibration_seeds if calibration_seeds is not None else validation_seeds, device,
        reductions=risk_reductions, selected_reduction=risk_reduction
    )
    risk_limit = risk_grid["selected_limit"]
    validation_cvar = risk_grid["baseline_cvar"]
    validation_model_cvars = risk_grid["model_cvars"]
    risk_models = {}
    risk_grid["checkpoint_validation"] = []
    for reduction in risk_reductions:
        limit = float(reduction * validation_cvar)
        cvar_cfg = replace(cfg, cvar_limit=limit)
        cvar_validation_cfg = replace(validation_cfg, cvar_limit=limit)
        models = []
        for model_seed in model_seeds:
            print(f"Training seed {model_seed}: GRU-CVaR ratio={reduction:g}, limit={limit:.4f}")
            # Every threshold uses the baseline's initialization and seed stream.
            gru = PPOTrainer(cvar_cfg, frozen, recurrent=True, seed=model_seed + 2500,
                            device=device, risk_constraint=True, risk_warmup=8,
                            risk_multiplier_max=risk_multiplier_max,
                            lambda_lr=lambda_lr, risk_scale=risk_scale,
                            risk_target_cap=risk_target_cap,
                            risk_replay_weight=risk_replay_weight)
            gru_path = output / f"research_2_gru_cvar_r{reduction:g}_seed{model_seed}.pt"
            if resume_existing and gru_path.exists():
                gru.restore(gru_path)
            for row in gru.train(
                    updates=updates, total_env_steps=None if updates else total_env_steps,
                    episodes_per_update=rollout_envs, epochs=ppo_epochs,
                    minibatch_episodes=minibatch_episodes,
                    validate_fn=make_validator(cvar_validation_cfg, frozen, validation_seeds,
                                               device, True, max_reject_rate),
                    validate_every=validate_every):
                history.append({"model": "GRU-CVaR", "risk_reduction": reduction,
                                "risk_limit": limit, "model_seed": model_seed, **row})
            gru.save(gru_path)
            models.append(gru.model)
            assessment = make_validator(cvar_validation_cfg, frozen, validation_seeds,
                                        device, True, max_reject_rate)(gru.model)
            risk_grid["checkpoint_validation"].append({
                "model_seed": model_seed, "risk_reduction": reduction,
                "limit": limit, **assessment
            })
        risk_models[reduction] = models
    return (ff_models, gru_mean_models, gru_k4_models, risk_models, history,
            risk_limit, validation_cvar, validation_model_cvars, risk_grid)


def _append_run(rows, task_rows, method, model_seed, workload_seed, cfg,
                policy, frozen, env_kwargs=None, **run_kwargs):
    metrics, tasks = run_detailed(policy, cfg, frozen, workload_seed,
                                  env_kwargs=env_kwargs, **run_kwargs)
    claim = {
        "No-chance": "claim1_admission",
        "Point-estimate": "claim1_admission",
        "No-probe": "claim2_probing",
        "Random-probe": "claim2_probing",
        "Fixed-VOI-probe": "claim2_probing",
        "Random-probe-K4": "claim2_probing_matched_budget",
        "Fixed-VOI-probe-K4": "claim2_probing_matched_budget",
        "Learned-probe-K4": "claim2_probing_matched_budget",
        "No-probe-K4": "claim2_probing_matched_budget",
        "Proposed": "claim3_risk_joint",
        "GRU-PPO": "claim3_risk_joint",
    }.get(method, "reference")
    base = {
        "method": method,
        "model_seed": model_seed,
        "workload_seed": workload_seed,
        "workload": cfg.workload,
        "visibility": cfg.visibility,
        "load_level": cfg.load_level,
        "probe_budget": cfg.probe_budget,
        "probe_quota": run_kwargs.get("probe_quota", "free"),
        "probe_selector": run_kwargs.get("probe_selector", "policy"),
        "experiment_claim": claim,
    }
    rows.append({**base, **metrics})
    if task_rows is not None:
        task_rows.extend({**base, **task} for task in tasks)


def evaluate_main(cfg, frozen, ff_models, gru_mean_models, gru_k4_models, gru_cvar_models,
                  model_seeds, workload_seeds, device):
    rows, tasks = [], []
    for workload_seed in workload_seeds:
        _append_run(rows, tasks, "Oracle", -1, workload_seed, cfg,
                    RankGreedy(False), frozen, env_kwargs={"oracle": True})
        _append_run(rows, tasks, "Congestion-greedy", -1, workload_seed, cfg,
                    RankGreedy(False), frozen, env_kwargs={"admission_mode": "none"})
        _append_run(rows, tasks, "Bayes+VOI", -1, workload_seed, cfg,
                    VOIRankGreedy(), frozen)

    for model_seed, ff_model, gru_mean_model, gru_k4_model, gru_model in zip(
            model_seeds, ff_models, gru_mean_models, gru_k4_models, gru_cvar_models):
        for workload_seed in workload_seeds:
            _append_run(rows, tasks, "FF-PPO", model_seed, workload_seed, cfg,
                        LearnedPolicy(ff_model, device), frozen)
            _append_run(rows, tasks, "GRU-PPO", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_mean_model, device), frozen)
            _append_run(rows, tasks, "Proposed", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen)
            _append_run(rows, tasks, "Fixed-VOI-probe", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device, force_voi=True), frozen)
            k4_cfg = replace(cfg, probe_budget=4, probe_quota=4,
                             exact_probe_quota=True)
            for selector, method in (("random", "Random-probe-K4"),
                                     ("voi", "Fixed-VOI-probe-K4"),
                                     ("learned", "Learned-probe-K4")):
                _append_run(rows, tasks, method, model_seed, workload_seed, k4_cfg,
                            LearnedPolicy(gru_k4_model, device), frozen,
                            probe_quota=4, probe_selector=selector)
            no_probe_k4_cfg = replace(k4_cfg, exact_probe_quota=False,
                                      probe_quota=None)
            _append_run(rows, tasks, "No-probe-K4", model_seed, workload_seed,
                        no_probe_k4_cfg, LearnedPolicy(gru_k4_model, device), frozen,
                        disable_probe=True)
            _append_run(rows, tasks, "No-probe", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen,
                        disable_probe=True)
            _append_run(rows, tasks, "Random-probe", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen, random_probe=True)
            _append_run(rows, tasks, "No-chance", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen,
                        env_kwargs={"admission_mode": "none"})
            _append_run(rows, tasks, "Point-estimate", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen,
                        env_kwargs={"admission_mode": "point"})
            _append_run(rows, tasks, "Symmetric-match", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen,
                        env_kwargs={"asymmetric": False})
            _append_run(rows, tasks, "Shuffled-confidence", model_seed, workload_seed, cfg,
                        LearnedPolicy(gru_model, device), frozen,
                        env_kwargs={"confidence_mode": "shuffled"})
    return rows, tasks


def evaluate_sensitivity(cfg, frozen, gru_models, model_seeds, seeds, device):
    rows = []
    scans = {
        "visibility": [0.20, 0.45, 0.70, 1.00],
        "load_level": [0.20, 0.35, 0.50, 0.65],
        "probe_budget": [0, 4, 8, 12, 16],
    }
    for parameter, values in scans.items():
        for value in values:
            scan_cfg = replace(cfg, **{parameter: value})
            for model_seed, model in zip(model_seeds, gru_models):
                for workload_seed in seeds:
                    metrics, _ = run_detailed(
                        LearnedPolicy(model, device), scan_cfg, frozen,
                        workload_seed
                    )
                    rows.append({"scan": parameter, "value": value,
                                 "model_seed": model_seed,
                                 "workload_seed": workload_seed, **metrics})

    for workload in ("alibaba-trace", "synthetic"):
        scan_cfg = replace(cfg, workload=workload)
        for model_seed, model in zip(model_seeds, gru_models):
            for workload_seed in seeds:
                metrics, _ = run_detailed(
                    LearnedPolicy(model, device), scan_cfg, frozen,
                    workload_seed
                )
                rows.append({"scan": "workload", "value": workload,
                             "model_seed": model_seed,
                             "workload_seed": workload_seed, **metrics})
    return rows


def constraint_summary(rows, alpha, limit, max_reject_rate=0.20):
    proposed = [row for row in rows if row["method"] == "Proposed"]
    output = []
    for model_seed in sorted({row["model_seed"] for row in proposed}):
        values = [row["V_ep"] for row in proposed if row["model_seed"] == model_seed]
        group = [row for row in proposed if row["model_seed"] == model_seed]
        reject = float(np.mean([row["reject_rate"] for row in group]))
        var, cvar = upper_cvar(values, alpha)
        output.append({"model_seed": model_seed, "episodes": len(values),
                       "VaR": var, "CVaR": cvar, "limit": limit,
                       "gap": cvar - limit, "risk_feasible": int(cvar <= limit),
                       "reject_rate": reject, "reject_limit": max_reject_rate,
                       "service_feasible": int(reject <= max_reject_rate),
                       "censor_rate": float(np.mean([row["censor_rate"] for row in group])),
                       "feasible": int(cvar <= limit and reject <= max_reject_rate)})
    return output


def risk_frontier(cfg, frozen, models_by_ratio, baseline_models, model_seeds,
                  workload_seeds, device, baseline_cvar, max_reject_rate):
    """Evaluate every predeclared threshold; never select a model using test."""
    rows, constraints = [], []
    for ratio, models in models_by_ratio.items():
        limit = ratio * baseline_cvar
        scan_cfg = replace(cfg, cvar_limit=limit)
        for index, seed in enumerate(model_seeds):
            for method, model in (("GRU-PPO", baseline_models[index]),
                                  ("GRU-CVaR", models[index])):
                episode_rows = []
                for workload_seed in workload_seeds:
                    metrics, _ = run_detailed(LearnedPolicy(model, device), scan_cfg,
                                              frozen, workload_seed)
                    record = {"method": method, "risk_reduction": ratio,
                              "risk_limit": limit, "model_seed": seed,
                              "workload_seed": workload_seed, **metrics}
                    rows.append(record)
                    episode_rows.append(record)
                values = [row["V_ep"] for row in episode_rows]
                var, cvar = upper_cvar(values, cfg.cvar_alpha)
                reject = float(np.mean([row["reject_rate"] for row in episode_rows]))
                constraints.append({
                    "method": method, "risk_reduction": ratio, "model_seed": seed,
                    "episodes": len(values), "VaR": var, "CVaR": cvar,
                    "limit": limit, "gap": cvar - limit,
                    "tail_observations_above_var": sum(value > var for value in values),
                    "nominal_tail_mass": len(values) * (1 - cfg.cvar_alpha),
                    "reject_rate": reject, "reject_limit": max_reject_rate,
                    "censor_rate": float(np.mean([row["censor_rate"] for row in episode_rows])),
                    "J0": float(np.mean([row["J0"] for row in episode_rows])),
                    "slowdown": float(np.mean([row["slowdown"] for row in episode_rows])),
                    "risk_feasible": int(cvar <= limit),
                    "service_feasible": int(reject <= max_reject_rate),
                    "feasible": int(cvar <= limit and reject <= max_reject_rate),
                })
    return rows, constraints


def risk_frontier_summary(constraints):
    result = []
    for ratio in sorted({row["risk_reduction"] for row in constraints}):
        for method in ("GRU-PPO", "GRU-CVaR"):
            group = [row for row in constraints
                     if row["risk_reduction"] == ratio and row["method"] == method]
            feasible = sum(row["feasible"] for row in group)
            result.append({"method": method, "risk_reduction": ratio,
                           "risk_limit": group[0]["limit"], "model_seeds": len(group),
                           "feasible_seeds": feasible, "feasible_fraction": feasible / len(group),
                           "at_least_80pct_empirically_feasible": int(feasible / len(group) >= .8),
                           "mean_J0": float(np.mean([row["J0"] for row in group])),
                           "mean_slowdown": float(np.mean([row["slowdown"] for row in group])),
                           "mean_CVaR": float(np.mean([row["CVaR"] for row in group])),
                           "worst_seed_CVaR": max(row["CVaR"] for row in group),
                           "mean_reject_rate": float(np.mean([row["reject_rate"] for row in group])),
                           "mean_censor_rate": float(np.mean([row["censor_rate"] for row in group]))})
    return result


def frontier_cvar_intervals(rows, alpha, draws=2000):
    """Paired crossed bootstrap of seed-mean episode CVaR differences."""
    results = []
    for ratio in sorted({row["risk_reduction"] for row in rows}):
        sub = [row for row in rows if row["risk_reduction"] == ratio]
        seeds = sorted({row["model_seed"] for row in sub})
        blocks = sorted({row["workload_seed"] for row in sub})
        arrays = []
        for method in ("GRU-CVaR", "GRU-PPO"):
            lookup = {(row["model_seed"], row["workload_seed"]): row["V_ep"]
                      for row in sub if row["method"] == method}
            arrays.append(np.array([[lookup[(seed, block)] for block in blocks] for seed in seeds]))
        center = float(np.mean([upper_cvar(a, alpha)[1] for a in arrays[0]])
                       - np.mean([upper_cvar(a, alpha)[1] for a in arrays[1]]))
        rng = np.random.default_rng(20261020)
        estimates = []
        for _ in range(draws):
            si = rng.integers(len(seeds), size=len(seeds))
            bi = rng.integers(len(blocks), size=len(blocks))
            estimates.append(np.mean([upper_cvar(a, alpha)[1]
                                      for a in arrays[0][si][:, bi]])
                             - np.mean([upper_cvar(a, alpha)[1]
                                        for a in arrays[1][si][:, bi]]))
        low, high = np.quantile(estimates, [.025, .975])
        results.append({"risk_reduction": ratio, "metric": "CVaR_episode",
                        "delta_constrained_minus_baseline": center,
                        "ci_low": float(low), "ci_high": float(high),
                        "n_model_seeds": len(seeds), "n_workload_blocks": len(blocks),
                        "bootstrap_draws": draws})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-seeds", type=int, default=5)
    parser.add_argument("--eval-windows", type=int, default=100)
    parser.add_argument("--sensitivity-windows", type=int, default=8)
    parser.add_argument("--total-env-steps", type=int, default=1_000_000)
    parser.add_argument("--updates", type=int, default=None,
                        help="legacy override; otherwise total-env-steps controls training")
    parser.add_argument("--rollout-envs", "--batch", dest="rollout_envs",
                        type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-episodes", type=int, default=16)
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--validation-windows", type=int, default=40)
    parser.add_argument("--calibration-windows", type=int, default=40,
                        help="disjoint validation windows for freezing risk thresholds")
    parser.add_argument("--max-validation-reject-rate", type=float, default=0.20)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--chance-epsilon", type=float, default=0.02)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--resume-existing", action="store_true",
                        help="reuse matching per-model checkpoints in --output")
    parser.add_argument("--risk-scale", type=float, default=10.0)
    parser.add_argument("--risk-target-cap", type=float, default=None)
    parser.add_argument("--risk-replay-weight", type=float, default=0.75)
    parser.add_argument("--risk-multiplier-max", type=float, default=2.0)
    parser.add_argument("--lambda-lr", type=float, default=0.001)
    parser.add_argument("--risk-reduction", type=float, default=0.80,
                        help="validation GRU-PPO CVaR multiplier used for the frozen limit")
    parser.add_argument("--risk-ratios", nargs="+", type=float, default=[0.8, 1.0, 1.2],
                        help="train one constrained controller per ratio, then test all")
    parser.add_argument("--output", type=Path, default=HERE / "results" / "publication_p3_v4")
    args = parser.parse_args(argv)
    if args.risk_reduction not in args.risk_ratios:
        parser.error("--risk-reduction must be included in --risk-ratios")
    if (any(not np.isfinite(r) or r <= 0 for r in args.risk_ratios)
            or len(set(args.risk_ratios)) != len(args.risk_ratios)):
        parser.error("risk ratios must be unique, finite and positive")
    if min(args.model_seeds, args.eval_windows, args.validation_windows,
           args.calibration_windows) < 1:
        parser.error("model seeds and evaluation/validation/calibration windows must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "research_2_protocol.json"
    if protocol_path.exists() and not args.resume_existing:
        parser.error("output contains results; choose a new directory or explicitly resume matching v4 checkpoints")

    frozen = fit_research_1_interface()
    blocks = trace_blocks(args.horizon)
    train_start, train_end = blocks["train"]
    validation_start, validation_end = blocks["validation"]
    test_start, test_end = blocks["test"]
    # Seed values are local to each disjoint block.  The seed is never used
    # modulo the full trace, so no train/validation/test window can overlap.
    base_cfg = Config(horizon=args.horizon, belief_samples=32, workload="alibaba-trace",
                      cvar_limit=1.0, chance_epsilon=args.chance_epsilon,
                      trace_block_start=train_start, trace_block_end=train_end,
                      trace_block_name="train", trace_window_stride=args.horizon)
    validation_seeds = list(range(args.validation_windows))
    calibration_seeds = list(range(args.validation_windows,
                                   args.validation_windows + args.calibration_windows))
    if ((args.validation_windows + args.calibration_windows) * args.horizon
            > validation_end - validation_start):
        parser.error("validation plus calibration windows exceed the non-overlapping block")
    if args.eval_windows * args.horizon > test_end - test_start:
        parser.error("test windows exceed the non-overlapping test block")
    model_seeds = [101 + 97 * i for i in range(args.model_seeds)]
    # Validation is calibrated on its own block, then the same frozen limit is
    # evaluated on a completely untouched test block.
    validation_cfg = replace(base_cfg, trace_block_start=validation_start,
                             trace_block_end=validation_end,
                             trace_block_name="validation")
    test_cfg = replace(base_cfg, trace_block_start=test_start,
                       trace_block_end=test_end, trace_block_name="test")
    # The risk limit is calibrated after the unconstrained GRU-PPO models are
    # trained, using only the independent validation block.
    cfg = base_cfg
    workload_seeds = list(range(args.eval_windows))
    sensitivity_seeds = workload_seeds[:args.sensitivity_windows]
    checkpoint_validation_seeds = validation_seeds[:args.validation_windows]

    (ff_models, gru_mean_models, gru_k4_models, risk_models, history,
     risk_limit, validation_cvar, validation_model_cvars, risk_grid) = train_models(
        cfg, frozen, model_seeds, args.updates, args.total_env_steps,
        args.rollout_envs, args.ppo_epochs, args.minibatch_episodes,
        validation_cfg,
        checkpoint_validation_seeds, args.validate_every, args.max_validation_reject_rate,
        args.device, args.output, args.resume_existing,
        args.risk_scale, args.risk_target_cap, args.risk_replay_weight,
        args.risk_multiplier_max, args.lambda_lr, args.risk_reduction,
        tuple(args.risk_ratios), calibration_seeds
    )
    gru_cvar_models = risk_models[args.risk_reduction]
    rows, tasks = evaluate_main(
        replace(test_cfg, cvar_limit=risk_limit), frozen, ff_models, gru_mean_models,
        gru_k4_models, gru_cvar_models,
        model_seeds, workload_seeds, args.device
    )
    sensitivity = evaluate_sensitivity(
        replace(test_cfg, cvar_limit=risk_limit), frozen, gru_cvar_models, model_seeds,
        sensitivity_seeds, args.device
    )
    test_cfg = replace(test_cfg, cvar_limit=risk_limit)
    constraints = constraint_summary(rows, test_cfg.cvar_alpha, test_cfg.cvar_limit,
                                     args.max_validation_reject_rate)
    frontier_rows, frontier_constraints = risk_frontier(
        test_cfg, frozen, risk_models, gru_mean_models, model_seeds,
        workload_seeds, args.device, validation_cvar, args.max_validation_reject_rate
    )
    frontier_summary = risk_frontier_summary(frontier_constraints)
    risk_activation = {}
    for ratio in args.risk_ratios:
        for model_seed in model_seeds:
            risk_rows = [row for row in history
                         if row["model"] == "GRU-CVaR" and row["model_seed"] == model_seed
                         and row["risk_reduction"] == ratio]
            risk_activation[f"ratio={ratio:g}/seed={model_seed}"] = {
                "fraction_updates_lambda_positive": float(np.mean([
                    float(row["lambda_R"]) > 1e-12 for row in risk_rows
                ])) if risk_rows else 0.0,
                "max_lambda_R": float(max((float(row["lambda_R"]) for row in risk_rows), default=0.0)),
                "fraction_updates_lambda_at_max": float(np.mean([
                    float(row["lambda_R"]) >= args.risk_multiplier_max - 1e-12
                    for row in risk_rows
                ])) if risk_rows else 0.0,
                "mean_risk_gap": float(np.mean([float(row["risk_gap"]) for row in risk_rows]))
                if risk_rows else 0.0,
            }

    write_csv(args.output / "research_2_training.csv", history)
    write_csv(args.output / "research_2_episodes.csv", rows)
    write_csv(args.output / "research_2_tasks.csv", tasks)
    write_csv(args.output / "research_2_sensitivity.csv", sensitivity)
    write_csv(args.output / "research_2_constraints.csv", constraints)
    write_csv(args.output / "research_2_risk_frontier_episodes.csv", frontier_rows)
    write_csv(args.output / "research_2_risk_frontier_constraints.csv", frontier_constraints)
    write_csv(args.output / "research_2_risk_frontier_summary.csv", frontier_summary)
    write_csv(args.output / "research_2_risk_frontier_cvar_intervals.csv",
              frontier_cvar_intervals(frontier_rows, test_cfg.cvar_alpha))
    frontier_statistics = []
    from .analyze_statistics import analyze_rows, holm
    for ratio in args.risk_ratios:
        sub = [dict(row, method="Proposed" if row["method"] == "GRU-CVaR" else row["method"])
               for row in frontier_rows if row["risk_reduction"] == ratio]
        frontier_statistics.extend(dict(row, risk_reduction=ratio) for row in analyze_rows(sub))
    primary = [row for row in frontier_statistics if row["kind"] == "primary_paired"]
    for record, adjusted in zip(primary, holm([row["p_sign"] for row in primary])):
        record["p_holm_all_risk_ratios"] = adjusted
    write_csv(args.output / "research_2_risk_frontier_statistics.csv", frontier_statistics)
    # Workload-block statistics are kept separate from the raw episode table.
    from .analyze_statistics import write_report
    write_report(rows, args.output / "research_2_statistics.csv")
    protocol = {
        "protocol_revision": "p3-ru-tail-v4-2026-10-20",
        "planned_methods": [
            "Oracle", "Congestion-greedy", "Bayes+VOI", "FF-PPO", "GRU-PPO",
            "Proposed", "Fixed-VOI-probe", "No-probe", "Random-probe",
            "No-probe-K4", "Random-probe-K4", "Fixed-VOI-probe-K4", "Learned-probe-K4",
            "No-chance", "Point-estimate", "Symmetric-match", "Shuffled-confidence",
        ],
        "trained_controllers": ["FF-PPO", "GRU-PPO", "GRU-PPO-K4"] +
                               [f"GRU-CVaR-r{ratio:g}" for ratio in args.risk_ratios],
        "propositions": {
            "P1_opportunity_admission": {
                "question": "Does belief-distribution chance admission reduce misadmission and tail risk versus point-estimate and no admission?",
                "primary_contrast": "Proposed vs Point-estimate vs No-chance",
                "primary_metrics": ["misadmission_rate", "violation_rate", "CVaR_task", "reject_rate", "censor_rate"],
            },
            "P2_active_probing": {
                "question": "Under a policy trained with a fixed K=4 probe budget, does selecting the probe target improve outcomes over no probe, random probe, and heuristic VOI?",
                "primary_contrast": "No-probe-K4 vs Random-probe-K4 vs Fixed-VOI-probe-K4 vs Learned-probe-K4",
                "primary_metrics": ["J0", "slowdown", "belief_mae", "probes", "probe_latency", "probe_failure_rate", "violation_rate"],
            },
            "P3_risk_sensitive_joint_control": {
                "question": "Does the CVaR-constrained recurrent controller improve the cost-risk frontier while meeting the frozen risk limit?",
                "primary_contrast": "GRU-PPO vs Proposed",
                "primary_metrics": ["J0", "slowdown", "V_ep", "CVaR_task", "violation_rate", "reject_rate", "censor_rate"],
            },
        },
        "p2_probe_protocol": {
            "training_controller": "GRU-PPO-K4",
            "probe_budget": 4,
            "probe_quota": 4,
            "exact_probe_quota_during_training": True,
            "arms": {
                "No-probe-K4": {"exact_probe_quota": False, "probe_quota": None},
                "Random-probe-K4": {"selector": "random", "exact_probe_quota": True},
                "Fixed-VOI-probe-K4": {"selector": "voi", "exact_probe_quota": True},
                "Learned-probe-K4": {"selector": "learned", "exact_probe_quota": True},
            },
            "primary_contrasts": [
                "Learned-probe-K4 minus Random-probe-K4",
                "Learned-probe-K4 minus Fixed-VOI-probe-K4",
                "Learned-probe-K4 minus No-probe-K4",
            ],
        },
        "config": test_cfg.__dict__,
        "trace_blocks": {name: {"start": start, "end": end}
                         for name, (start, end) in blocks.items()},
        "training": {"trace_block": "train", "start": train_start, "end": train_end},
        "validation": {"seeds": validation_seeds,
                       "calibration_seeds": calibration_seeds,
                       "unconstrained_gru_cvar_by_model": validation_model_cvars,
                       "unconstrained_gru_mean_cvar": validation_cvar,
                       "frozen_limit": risk_limit,
                       "rule": f"{args.risk_reduction:g} times calibration GRU-PPO CVaR",
                       "disjoint_checkpoint_and_calibration_windows": True},
        "risk_activation": risk_activation,
        "risk_grid": risk_grid,
        "risk_objective": "RU episode tail cost, full-episode Monte Carlo return; normalized by risk_scale",
        "risk_target_censoring": "horizon-censored lower bound; not a guarantee on final completion risk",
        "p3_acceptance": "At least 80% of seeds jointly feasible is necessary, not sufficient; also inspect paired CVaR interval, cost, rejection and censoring",
        "test_status": "Previously inspected trace block; this rerun is diagnostic, not new independent confirmation",
        "risk_frontier_summary": frontier_summary,
        "model_seeds": model_seeds,
        "checkpoint_validation_seeds": checkpoint_validation_seeds,
        "max_validation_reject_rate": args.max_validation_reject_rate,
        "test_workload_seeds": workload_seeds,
        "sensitivity_workload_seeds": sensitivity_seeds,
        "args": vars(args),
    }
    with (args.output / "research_2_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2, default=str)
    print(f"Artifacts: {args.output}")
    print(f"Validation GRU-PPO CVaR={validation_cvar:.3f}; frozen limit={risk_limit:.3f}")
    if not any(item["fraction_updates_lambda_positive"] > 0.0
               for item in risk_activation.values()):
        print("WARNING: CVaR multiplier never activated; treat P3 as feasibility-only.")
    for row in constraints:
        print(f"seed={row['model_seed']} CVaR={row['CVaR']:.3f} "
              f"gap={row['gap']:+.3f} feasible={row['feasible']}")
    for row in frontier_summary:
        print(f"ratio={row['risk_reduction']:g} {row['method']}: "
              f"joint feasible {row['feasible_seeds']}/{row['model_seeds']}, "
              f"mean CVaR={row['mean_CVaR']:.3f}, J0={row['mean_J0']:.3f}")


if __name__ == "__main__":
    main()
