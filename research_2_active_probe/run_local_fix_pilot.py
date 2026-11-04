"""Pilot after the local-execution fix: does node selection start to matter?

Trains GRU-PPO (mean cost, no CVaR, free probe budget) under a chosen local
mode on the train block, selects the checkpoint on validation windows 0..39,
and replays the node-selection diagnostic on unused validation windows.  The
test block is not touched.  This is a pilot for the environment change, not
evidence for any proposition.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .model import Config, fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy, PPOTrainer
from .run_baseline_experiment import write_csv
from .run_node_selection import Heuristic, paired, run_episode, summarize
from .run_publication_experiment import make_validator


HERE = Path(__file__).resolve().parent


class FastestNode:
    """Keep the learned action type; replace a node placement by the admitted
    node with the smallest belief-median finish time (hybrid decomposition)."""

    def __init__(self, policy):
        self.policy = policy
        self.env = None

    def reset(self):
        self.policy.reset()

    def act(self, decision):
        schedule, probe = self.policy.act(decision)
        env = self.env
        if env.queue and schedule < len(decision.ranking):
            task = env.tasks[env.queue[0]]
            medians = []
            for node in decision.ranking:
                samples = env._estimated_finish_samples(int(node), task)
                finite = samples[np.isfinite(samples)]
                medians.append(float(np.median(finite)) if finite.size else np.inf)
            schedule = int(np.argmin(medians))
        return schedule, probe


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-mode", default="queued-observed",
                        choices=("legacy", "queued-observed", "queued-belief"))
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--chance-epsilon", type=float, default=0.02)
    parser.add_argument("--node-finish-features", action="store_true")
    parser.add_argument("--ranked-observation", action="store_true")
    parser.add_argument("--pointer-head", action="store_true")
    parser.add_argument("--total-env-steps", type=int, default=300_000)
    parser.add_argument("--rollout-envs", type=int, default=64)
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--eval-windows", type=int, nargs=2, default=(80, 180))
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "local_fix_pilot")
    args = parser.parse_args(argv)
    if (args.output / "research_2_local_pilot_protocol.json").exists():
        parser.error("output already contains results; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)

    blocks = trace_blocks(32)
    train_cfg = Config(horizon=32, belief_samples=32, workload="alibaba-trace",
                       cvar_limit=1.0, chance_epsilon=args.chance_epsilon,
                       local_mode=args.local_mode,
                       node_finish_features=args.node_finish_features,
                       ranked_observation=args.ranked_observation,
                       pointer_schedule_head=args.pointer_head,
                       trace_block_start=blocks["train"][0], trace_block_end=blocks["train"][1],
                       trace_block_name="train", trace_window_stride=32)
    validation_cfg = replace(train_cfg, trace_block_start=blocks["validation"][0],
                             trace_block_end=blocks["validation"][1],
                             trace_block_name="validation")
    frozen = fit_research_1_interface()
    windows = list(range(*args.eval_windows))

    history, episodes, summary = [], [], []
    jobs = []
    for model_seed in args.model_seeds:
        print(f"Training GRU-PPO seed {model_seed}, local_mode={args.local_mode}")
        tic = perf_counter()
        trainer = PPOTrainer(train_cfg, frozen, recurrent=True, seed=model_seed + 2500,
                             device=args.device, risk_constraint=False)
        for row in trainer.train(total_env_steps=args.total_env_steps,
                                 episodes_per_update=args.rollout_envs,
                                 validate_fn=make_validator(validation_cfg, frozen,
                                                            list(range(40)), args.device,
                                                            False),
                                 validate_every=args.validate_every, verbose=False):
            history.append({"model_seed": model_seed, **row})
        trainer.save(args.output / f"research_2_gru_ppo_{args.local_mode}_seed{model_seed}.pt")
        print(f"  {perf_counter() - tic:.0f}s, best update {trainer.best_update}")
        jobs.append(("GRU-PPO", model_seed, LearnedPolicy(trainer.model, args.device)))
        jobs.append(("GRU-PPO+fastest-node", model_seed,
                     FastestNode(LearnedPolicy(trainer.model, args.device))))
    jobs += [(f"H-{rule}", -1, Heuristic(rule))
             for rule in ("rank-first", "local-first", "min-predicted-finish")]

    steps_by_method = {}
    for method, model_seed, policy in jobs:
        for window in windows:
            steps, metrics = run_episode(policy, validation_cfg, frozen, window, args.device)
            steps_by_method.setdefault(method, ([], []))[0].extend(steps)
            steps_by_method[method][1].append(metrics)
            episodes.append({"block": "validation_unused", "method": method,
                             "model_seed": model_seed, "workload_seed": window,
                             **{k: metrics[k] for k in
                                ("ontime_rate_all", "J0_service", "violation_rate_true",
                                 "CVaR_task_all", "reject_rate", "misadmission_rate")}})
    for method, (steps, metrics) in steps_by_method.items():
        row = summarize(steps, metrics, "validation_unused", method)
        row["local_late_rate"] = float(np.mean([m["local_late_rate"] for m in metrics]))
        summary.append(row)
    write_csv(args.output / "research_2_local_pilot_training.csv", history)
    write_csv(args.output / "research_2_local_pilot_episodes.csv", episodes)
    write_csv(args.output / "research_2_local_pilot_summary.csv", summary)
    write_csv(args.output / "research_2_local_pilot_paired.csv",
              paired([dict(e, method="Proposed" if e["method"] == "GRU-PPO" else e["method"])
                      for e in episodes], "validation_unused", "Proposed"))
    record = {"purpose": "pilot of the local-execution fix; not proposition evidence",
              "local_mode": args.local_mode, "model_seeds": args.model_seeds,
              "chance_epsilon": args.chance_epsilon,
              "node_finish_features": args.node_finish_features,
              "ranked_observation": args.ranked_observation,
              "pointer_schedule_head": args.pointer_head,
              "total_env_steps": args.total_env_steps,
              "checkpoint_validation_windows": list(range(40)),
              "evaluation_windows": windows, "test_block": "not used",
              "note": "'Proposed' in the paired table is the pilot GRU-PPO, not GRU-CVaR"}
    with (args.output / "research_2_local_pilot_protocol.json").open("w", encoding="utf-8") as h:
        json.dump(record, h, indent=2, default=str)
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
