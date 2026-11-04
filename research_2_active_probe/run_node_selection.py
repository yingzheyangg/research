"""Main-claim diagnostic: does DRL select better nodes, or just use other actions?

No training.  Learned controllers and three heuristics that share the full
action set (node, local, reject) are replayed step by step.  Each decision is
logged with its action type; node placements additionally get the true finish
time on every node, so placement regret against the hindsight-best node (and
against the best admitted candidate) isolates node-selection quality from the
use of local execution and rejection.

Under the legacy local mode the local finish time is the belief estimate that
also opens the local action, so it can never be late; the counterfactual true
local finish is logged to quantify that shortcut.  Under the queued local
modes the logged value is the true local finish (local queue + true state).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .environment import ActiveProbeEnv, true_time_batch
from .model import Config, fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy
from .reevaluate_true_metrics import load_ff_model
from .run_baseline_experiment import write_csv


HERE = Path(__file__).resolve().parent
EPISODE_METRICS = ("ontime_rate_all", "J0_service", "violation_rate_true",
                   "CVaR_task_all", "reject_rate", "misadmission_rate")


class Heuristic:
    """Full-action-set rules; they read only the Decision and belief estimates."""

    def __init__(self, rule):
        self.rule = rule
        self.env = None

    def reset(self):
        pass

    def act(self, decision):
        n = self.env.cfg.nodes
        mask = decision.schedule_mask
        ranked = len(decision.ranking) > 0
        local_ok = bool(mask[n + 2])
        if self.rule == "rank-first":
            action = 0 if ranked else (n + 2 if local_ok else n)
        elif self.rule == "local-first":
            action = n + 2 if local_ok else (0 if ranked else n)
        else:  # min-predicted-finish over admitted nodes and local
            task = self.env.tasks[self.env.queue[0]] if self.env.queue else None
            options = []
            if task is not None:
                for rank, node in enumerate(decision.ranking):
                    s = self.env._estimated_finish_samples(int(node), task)
                    s = s[np.isfinite(s)]
                    options.append((float(np.median(s)) if s.size else np.inf, rank))
                if local_ok:
                    options.append((self.env._local_finish(task), n + 2))
            action = min(options)[1] if options else n
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])
        return action, 0


def run_episode(policy, cfg, frozen, seed, device):
    env = ActiveProbeEnv(cfg, frozen, seed=seed)
    if hasattr(policy, "env"):  # heuristics and hybrids read belief estimates
        policy.env = env
    decision = env.reset(seed)
    policy.reset()
    n, steps, done = cfg.nodes, [], False
    while not done:
        schedule, probe = policy.act(decision)
        record = None
        if env.queue:
            task = env.tasks[env.queue[0]]
            now = env.t * cfg.delta
            raw = env._current_raw()
            true_finish = (np.maximum(env.busy_until - now, 0.0)
                           + true_time_batch(raw, task))
            if schedule < len(decision.ranking):
                node = int(decision.ranking[schedule])
                cand = true_finish[decision.ranking]
                best = float(true_finish.min())
                record = {"action": "node", "rank": schedule,
                          "n_candidates": len(decision.ranking),
                          "regret": float(true_finish[node] - best),
                          "regret_candidates": float(true_finish[node] - cand.min()),
                          "best_node": int(true_finish[node] <= best + 1e-9),
                          "late": int(true_finish[node] > task.deadline),
                          "deadline": float(task.deadline)}
            elif schedule == n + 2:
                local_true = env._local_finish(task, truth=True)
                record = {"action": "local", "local_true_late": int(local_true > task.deadline),
                          "any_node_on_time": int(true_finish.min() <= task.deadline)}
            else:
                record = {"action": "reject" if schedule == n else "defer",
                          "any_node_on_time": int(true_finish.min() <= task.deadline)}
        decision, _, done, metrics = env.step(schedule, probe, current_decision=decision)
        if record is not None:
            steps.append(record)
    return steps, metrics


def summarize(steps, episodes, block, method):
    kinds = [s["action"] for s in steps]
    node = [s for s in steps if s["action"] == "node"]
    local = [s for s in steps if s["action"] == "local"]
    reject = [s for s in steps if s["action"] == "reject"]
    finite = [s for s in node if np.isfinite(s["regret"])]

    def share(items):
        return len(items) / max(len(kinds), 1)

    return {
        "block": block, "method": method, "decisions": len(kinds),
        "share_node": share(node), "share_local": share(local),
        "share_reject": share(reject),
        "share_defer": share([k for k in kinds if k == "defer"]),
        "node_mean_rank": float(np.mean([s["rank"] for s in node])) if node else np.nan,
        "node_rank0_share": float(np.mean([s["rank"] == 0 for s in node])) if node else np.nan,
        "node_mean_candidates": float(np.mean([s["n_candidates"] for s in node])) if node else np.nan,
        "node_infeasible_share": 1 - len(finite) / max(len(node), 1),
        "node_best_share": float(np.mean([s["best_node"] for s in node])) if node else np.nan,
        "node_regret_over_deadline": float(np.median([s["regret"] / s["deadline"]
                                                      for s in finite])) if finite else np.nan,
        "node_regret_candidates_over_deadline": float(np.median(
            [s["regret_candidates"] / s["deadline"] for s in finite
             if np.isfinite(s["regret_candidates"])])) if finite else np.nan,
        "node_late_share": float(np.mean([s["late"] for s in node])) if node else np.nan,
        "local_true_late_share": float(np.mean([s["local_true_late"] for s in local]))
        if local else np.nan,
        "reject_avoidable_share": float(np.mean([s["any_node_on_time"] for s in reject]))
        if reject else np.nan,
        **{m: float(np.mean([e[m] for e in episodes])) for m in EPISODE_METRICS},
    }


def paired(episodes, block, reference, draws=2000):
    sub = [e for e in episodes if e["block"] == block]
    windows = sorted({e["workload_seed"] for e in sub})
    means = {}
    for method in sorted({e["method"] for e in sub}):
        means[method] = np.array([[np.mean([e[m] for e in sub if e["method"] == method
                                            and e["workload_seed"] == w])
                                   for m in EPISODE_METRICS] for w in windows])
    rng = np.random.default_rng(20261022)
    index = rng.integers(len(windows), size=(draws, len(windows)))
    rows = []
    for method, value in means.items():
        if method == reference:
            continue
        delta = means[reference] - value
        boot = delta[index].mean(axis=1)
        for j, metric in enumerate(EPISODE_METRICS):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            rows.append({"block": block, "method": reference, "baseline": method,
                         "metric": metric, "delta": float(delta[:, j].mean()),
                         "ci_low": float(lo), "ci_high": float(hi),
                         "n_windows": len(windows)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=HERE / "results" / "publication_p3_v4_exact_k")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "node_selection")
    parser.add_argument("--validation-windows", type=int, nargs=2, default=(80, 180))
    parser.add_argument("--test-windows", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)
    if (args.output / "research_2_node_selection_protocol.json").exists():
        parser.error("output already contains results; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)

    protocol = json.loads((args.source / "research_2_protocol.json").read_text(encoding="utf-8"))
    config = dict(protocol["config"])
    config["probe_delays"] = tuple(config["probe_delays"])
    test_cfg = Config(**config)
    start, end = trace_blocks(test_cfg.horizon)["validation"]
    validation_cfg = replace(test_cfg, trace_block_start=start, trace_block_end=end,
                             trace_block_name="validation")
    blocks = {"validation_unused": (validation_cfg, list(range(*args.validation_windows))),
              "test_inspected": (test_cfg, list(range(args.test_windows)))}
    frozen = fit_research_1_interface()
    seeds = protocol["model_seeds"]
    ratio = protocol["risk_grid"]["selected_reduction"]

    def stem(name, s):
        return args.source / f"research_2_{name}_seed{s}.pt"

    learned = {
        "Proposed": [load_model(stem(f"gru_cvar_r{ratio:g}", s), test_cfg, frozen, args.device)
                     for s in seeds],
        "GRU-PPO": [load_model(stem("gru_ppo", s), test_cfg, frozen, args.device) for s in seeds],
        "FF-PPO": [load_ff_model(stem("ff_ppo", s), test_cfg, frozen, args.device) for s in seeds],
    }
    heuristics = ("rank-first", "local-first", "min-predicted-finish")

    summary, episodes = [], []
    for block, (cfg, windows) in blocks.items():
        jobs = [(m, s, LearnedPolicy(model, args.device))
                for m, models in learned.items() for s, model in zip(seeds, models)]
        jobs += [(f"H-{rule}", -1, Heuristic(rule)) for rule in heuristics]
        steps_by_method = {}
        for method, model_seed, policy in jobs:
            print(f"{block}: {method} seed={model_seed}")
            for window in windows:
                steps, metrics = run_episode(policy, cfg, frozen, window, args.device)
                steps_by_method.setdefault(method, ([], []))[0].extend(steps)
                steps_by_method[method][1].append(metrics)
                episodes.append({"block": block, "method": method, "model_seed": model_seed,
                                 "workload_seed": window,
                                 **{m: metrics[m] for m in EPISODE_METRICS}})
        for method, (steps, metrics) in steps_by_method.items():
            summary.append(summarize(steps, metrics, block, method))
    write_csv(args.output / "research_2_node_selection_summary.csv", summary)
    write_csv(args.output / "research_2_node_selection_episodes.csv", episodes)
    write_csv(args.output / "research_2_node_selection_paired.csv",
              [row for block in blocks for row in paired(episodes, block, "Proposed")])
    record = {
        "purpose": "main-claim diagnostic; node selection quality versus action-type use",
        "source_run": str(args.source), "training": "none",
        "learned": list(learned), "heuristics": list(heuristics),
        "regret": "true finish (true queue + true state) of the chosen node minus the best "
                  "node in hindsight, divided by the deadline; median over finite placements",
        "local_true_late": "1.75 x true node-0 finish would miss the deadline",
        "local_semantics": "environment local finish = 1.75 x belief median; never late by "
                           "construction",
        "blocks": {name: {"trace_block": cfg.trace_block_name, "windows": windows}
                   for name, (cfg, windows) in blocks.items()},
    }
    with (args.output / "research_2_node_selection_protocol.json").open("w", encoding="utf-8") as h:
        json.dump(record, h, indent=2, default=str)
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
