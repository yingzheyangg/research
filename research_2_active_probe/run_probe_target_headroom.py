"""How much room is there in choosing probe targets?  (No training.)

Belief-fastest scheduling with one probe per step until the budget is used, so
that only the target differs between arms: random, stalest node without
repeats, most uncertain node, and an oracle that sees the hidden state (the node
whose belief is furthest from the truth; a heuristic oracle, not a strict
bound).  Train-block windows, paired differences against random probing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .model import fit_research_1_interface
from .run_baseline_experiment import write_csv
from .run_node_headroom import paired, run_episode, summarize
from .run_node_selection import Heuristic
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
ARMS = (("none", "none", False), ("random", "none", True), ("stale", "stale", False),
        ("uncertainty", "uncertainty", False), ("oracle-error", "oracle-error", False))


class Targeted:
    """Belief-fastest scheduling; one probe per step until the budget is used."""

    def __init__(self, mode):
        self.mode, self.base, self.env = mode, Heuristic("min-predicted-finish"), None

    def reset(self):
        pass

    def act(self, decision):
        env = self.env
        self.base.env = env
        action, _ = self.base.act(decision)
        if self.mode == "none" or env.budget <= 0 or env._slot > 0:
            return action, 0
        if self.mode == "stale":
            score = env.age.astype(float)
        elif self.mode == "uncertainty":
            score = env.belief_var.mean(axis=1)
        else:
            score = np.abs(env.belief_mean - env._current_z()).sum(axis=1)
        score = score.astype(float).copy()
        score[[p.node for p in env.pending]] = -np.inf
        node = int(np.argmax(score))
        return action, (node + 1 if np.isfinite(score[node]) else 0)


def parse_setting(text):
    nodes, gap = (int(x) for x in text.split("x"))
    return nodes, gap


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", nargs="+", default=["10x1", "5x2"],
                        help="NODESxGAP; 10x1 is the original one-task-per-step environment")
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 12])
    parser.add_argument("--windows", type=int, nargs=2, default=(0, 200))
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "probe_target_headroom")
    args = parser.parse_args(argv)
    if (args.output / "research_2_target_protocol.json").exists():
        parser.error(f"{args.output} already contains results")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = fit_research_1_interface()
    episodes = []
    for text in args.settings:
        nodes, gap = parse_setting(text)
        for budget in args.budgets:
            setting = f"n{nodes}_gap{gap}_K{budget}"
            cfg = stage2_config(0.2, 0.1, nodes=nodes, arrival_gap=gap, probe_budget=budget)[0]
            for arm, mode, random_probe in ARMS:
                for window in range(*args.windows):
                    result = run_episode(Targeted(mode), cfg, frozen, window,
                                         random_probe=random_probe, force_probe=not random_probe)
                    episodes.append({"setting": setting, "arm": arm, "model_seed": -1,
                                     "window": window, **result})
            print(setting, flush=True)
    write_csv(args.output / "research_2_target_episodes.csv", episodes)
    write_csv(args.output / "research_2_target_summary.csv", summarize(episodes))
    comparisons = paired(episodes, "random")
    write_csv(args.output / "research_2_target_paired.csv", comparisons)
    with (args.output / "research_2_target_protocol.json").open("w", encoding="utf-8") as h:
        json.dump({"purpose": "probe-target headroom; no training", "settings": args.settings,
                   "budgets": args.budgets, "windows": list(args.windows), "block": "train",
                   "test_block": "not used"}, h, indent=2)
    for row in comparisons:
        if row["metric"] == "ontime_rate_all":
            print(f"{row['setting']:14s} {row['arm']:13s} - random: {row['delta']:+.4f} "
                  f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
