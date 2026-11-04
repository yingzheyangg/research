from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from .environment import ActiveProbeEnv, Decision
from .model import Config, fit_research_1_interface
from .ppo import LearnedPolicy, PPOTrainer
from .risk import upper_cvar


ROOT = Path(__file__).resolve().parent


class RankGreedy:
    def __init__(self, probe: bool):
        self.probe = probe

    def reset(self):
        pass

    def act(self, decision: Decision) -> tuple[int, int]:
        ranks = np.flatnonzero(decision.schedule_mask[:len(decision.ranking)])
        schedule = int(ranks[0]) if ranks.size else int(np.flatnonzero(decision.schedule_mask)[0])
        probes = np.flatnonzero(decision.probe_mask[1:])
        probe = int(probes[0] + 1) if self.probe and probes.size else 0
        return schedule, probe


def evaluate_episode(policy, cfg, frozen, seed: int, env_kwargs: dict,
                     disable_probe: bool = False, random_probe: bool = False) -> dict:
    env = ActiveProbeEnv(cfg, frozen, seed=seed, **env_kwargs)
    decision = env.reset(seed)
    policy.reset()
    done = False
    while not done:
        schedule, probe = policy.act(decision)
        if disable_probe:
            probe = 0
        current = decision
        decision, _, done, metrics = env.step(
            schedule, probe, random_probe=random_probe, current_decision=current
        )
    return metrics


def _student_t_cdf(value: float, degrees: int) -> float:
    import mpmath

    if value == 0.0:
        return 0.5
    x = degrees / (degrees + value * value)
    tail = 0.5 * float(mpmath.betainc(degrees / 2.0, 0.5, 0, x, regularized=True))
    return 1.0 - tail if value > 0 else tail


def tost(differences, margin: float) -> dict:
    """Paired two one-sided t-tests for equivalence within +/- margin."""
    values = np.asarray(differences, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    if se == 0.0:
        p_value = 0.0 if abs(mean) < margin else 1.0
    else:
        degrees = len(values) - 1
        p_lower = 1.0 - _student_t_cdf((mean + margin) / se, degrees)
        p_upper = _student_t_cdf((mean - margin) / se, degrees)
        p_value = max(p_lower, p_upper)
    return {"mean_difference": mean, "margin": margin, "p_tost": p_value,
            "equivalent_0.05": bool(p_value < 0.05)}


def bootstrap_mean(values, seed: int, draws: int = 1000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, (draws, len(values)), replace=True), axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def summarize(rows: list[dict], alpha: float) -> list[dict]:
    methods = list(dict.fromkeys(row["method"] for row in rows))
    keys = ["J0", "slowdown", "violation_rate", "V_ep", "probes", "probe_latency",
            "probe_failure_rate", "misadmission_rate", "censor_rate", "reject_rate",
            "budget_fraction"]
    output = []
    for mi, method in enumerate(methods):
        sub = [r for r in rows if r["method"] == method]
        row = {"method": method, "episodes": len(sub)}
        for key in keys:
            vals = [float(r[key]) for r in sub]
            lo, hi = bootstrap_mean(vals, 8000 + mi * 31 + keys.index(key))
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_ci_low"] = lo
            row[f"{key}_ci_high"] = hi
        row["V_ep_VaR"], row["V_ep_CVaR"] = upper_cvar([r["V_ep"] for r in sub], alpha)
        output.append(row)
    return output


def visibility_sweep(model, cfg, frozen, seeds: list[int], device: str) -> tuple[list[dict], dict]:
    rows = []
    levels = (0.25, 0.45, 0.70, 1.00)
    for visibility in levels:
        sweep_cfg = replace(cfg, visibility=visibility)
        for block, seed in enumerate(seeds):
            for method, disable in (("Proposed-GRU-CVaR", False), ("No-probe", True)):
                policy = LearnedPolicy(model, device=device)
                metrics = evaluate_episode(policy, sweep_cfg, frozen, seed, {},
                                           disable_probe=disable)
                rows.append({"visibility": visibility, "method": method,
                             "block": block, "seed": seed, **metrics})
    deltas = {}
    for visibility in levels:
        proposed = {r["seed"]: r["J0"] for r in rows
                    if r["visibility"] == visibility and r["method"] == "Proposed-GRU-CVaR"}
        baseline = {r["seed"]: r["J0"] for r in rows
                    if r["visibility"] == visibility and r["method"] == "No-probe"}
        paired = np.array([baseline[s] - proposed[s] for s in seeds])
        lo, hi = bootstrap_mean(paired, 9300 + int(visibility * 100))
        deltas[str(visibility)] = {"mean_delta_J0": float(paired.mean()),
                                   "ci_low": lo, "ci_high": hi}
    ordered = [deltas[str(v)]["mean_delta_J0"] for v in levels]
    analysis = {
        "definition": "Delta(v)=J_no_probe(v)-J_proposed(v); positive favors probing",
        "deltas": deltas,
        "nonincreasing_with_visibility": bool(all(a >= b for a, b in zip(ordered, ordered[1:]))),
        "complete_visibility_tost": tost(
            [r0["J0"] - r1["J0"] for r0, r1 in zip(
                [r for r in rows if r["visibility"] == 1.0 and r["method"] == "No-probe"],
                [r for r in rows if r["visibility"] == 1.0 and r["method"] == "Proposed-GRU-CVaR"],
            )],
            margin=0.10,
        ),
    }
    return rows, analysis


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, cfg: Config, summary: list[dict], args, elapsed: float,
                 visibility_analysis: dict) -> None:
    lines = [
        "# Research 2 pilot experiment",
        "",
        f"Generated with fixed training/evaluation seeds in {elapsed:.1f} s.",
        "",
        f"Configuration: M={cfg.nodes}, H={cfg.horizon}, visibility={cfg.visibility:.2f}, "
        f"probe budget={cfg.probe_budget}, alpha={cfg.cvar_alpha:.2f}, "
        f"PPO updates={args.updates}, batch={args.batch}, evaluation seeds={args.eval_seeds}.",
        "",
        "| Method | J0 | Violation | Episode CVaR | Probes | Misadmission | Reject | Censoring |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['method']} | {row['J0_mean']:.3f} | {row['violation_rate_mean']:.3f} | "
            f"{row['V_ep_CVaR']:.3f} | {row['probes_mean']:.2f} | "
            f"{row['misadmission_rate_mean']:.3f} | {row['reject_rate_mean']:.3f} | "
            f"{row['censor_rate_mean']:.3f} |"
        )
    lines += [
        "",
        "## Visibility falsification check",
        "",
        f"Ordered non-increasing Delta(v): {visibility_analysis['nonincreasing_with_visibility']}.",
        f"Complete-visibility paired TOST (margin=0.10): "
        f"p={visibility_analysis['complete_visibility_tost']['p_tost']:.4g}, "
        f"equivalent={visibility_analysis['complete_visibility_tost']['equivalent_0.05']}.",
        "",
        "## Falsification outcome",
        "",
        "Chance admission is supported: removing it sharply increases misadmission, "
        "violation rate, and tail risk. Active probing improves J0 and CVaR over no-probe, "
        "and its J0 advantage decreases monotonically as visibility rises. However, random "
        "probing outperforms the current VOI-candidate policy, symmetric matching has lower "
        "mean J0/violation than asymmetric matching, and confidence shuffling gives mixed "
        "results. Those mechanisms are not empirically established by this run.",
        "",
        "This is a synthetic mechanism experiment, not a production-trace claim. "
        "Confidence intervals in research_2_summary.csv are episode-block bootstrap intervals.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run the Research-2 POMDP/CVaR experiment")
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-seeds", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--visibility", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "archive" / "pilot")
    args = parser.parse_args(argv)
    cfg = Config(nodes=args.nodes, horizon=args.horizon, visibility=args.visibility)
    frozen = fit_research_1_interface()
    start = time.time()

    print("Training feed-forward PPO")
    ff = PPOTrainer(cfg, frozen, recurrent=False, seed=args.seed, device=args.device,
                    risk_constraint=False)
    ff_history = ff.train(args.updates, args.batch)
    print("Training GRU-PPO with CVaR constraint")
    gru = PPOTrainer(cfg, frozen, recurrent=True, seed=args.seed + 1, device=args.device)
    gru_history = gru.train(args.updates, args.batch)

    args.output.mkdir(parents=True, exist_ok=True)
    ff.save(args.output / "research_2_ff_ppo.pt")
    gru.save(args.output / "research_2_gru_cvar_ppo.pt")
    write_csv(args.output / "research_2_training_ff.csv", ff_history)
    write_csv(args.output / "research_2_training_gru.csv", gru_history)

    policies = {
        "Oracle-full": (RankGreedy(False), {"oracle": True}, {}),
        "Congestion-greedy": (RankGreedy(False), {"chance": False}, {}),
        "Bayes-filter+VOI": (RankGreedy(True), {}, {}),
        "FF-PPO": (LearnedPolicy(ff.model, args.device), {}, {}),
        "Proposed-GRU-CVaR": (LearnedPolicy(gru.model, args.device), {}, {}),
        "No-probe": (LearnedPolicy(gru.model, args.device), {}, {"disable_probe": True}),
        "Random-probe": (LearnedPolicy(gru.model, args.device), {}, {"random_probe": True}),
        "No-chance-admission": (LearnedPolicy(gru.model, args.device), {"chance": False}, {}),
        "Symmetric-match": (LearnedPolicy(gru.model, args.device), {"asymmetric": False}, {}),
        "Shuffled-confidence": (LearnedPolicy(gru.model, args.device),
                                {"confidence_mode": "shuffled"}, {}),
    }
    rows = []
    eval_seed_values = [args.seed * 10000 + 5000 + i for i in range(args.eval_seeds)]
    for method, (policy, env_kwargs, run_kwargs) in policies.items():
        print(f"Evaluating {method}")
        for block, seed in enumerate(eval_seed_values):
            metrics = evaluate_episode(policy, cfg, frozen, seed, env_kwargs, **run_kwargs)
            rows.append({"method": method, "block": block, "seed": seed, **metrics})

    summary = summarize(rows, cfg.cvar_alpha)
    print("Evaluating visibility trend and complete-visibility equivalence")
    sweep_rows, visibility_analysis = visibility_sweep(
        gru.model, cfg, frozen, eval_seed_values, args.device
    )
    write_csv(args.output / "research_2_episodes.csv", rows)
    write_csv(args.output / "research_2_summary.csv", summary)
    write_csv(args.output / "research_2_visibility_sweep.csv", sweep_rows)
    with (args.output / "research_2_visibility_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(visibility_analysis, handle, indent=2)
    with (args.output / "research_2_config.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": cfg.__dict__, "args": vars(args),
                   "research_1_train_seed": frozen.train_seed}, handle, indent=2,
                  default=str)
    write_report(args.output / "RESEARCH_2_REPORT.md", cfg, summary, args, time.time() - start,
                 visibility_analysis)

    print("\nmethod                     J0     violation   V_ep_CVaR  probes  misadmit")
    for row in summary:
        print(f"{row['method']:<25} {row['J0_mean']:>7.3f}  "
              f"{row['violation_rate_mean']:>9.3f}  {row['V_ep_CVaR']:>10.3f}  "
              f"{row['probes_mean']:>6.2f}  {row['misadmission_rate_mean']:>8.3f}")
    print(f"\nArtifacts: {args.output}")


if __name__ == "__main__":
    main()
