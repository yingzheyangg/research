"""Stage 2: train and screen controllers in the sensing-limited regime.

One invocation trains (or, for ``heuristics``, only replays) one controller
family for one visibility and model seed, then evaluates it on validation
windows that were not used for checkpoint selection.  The test block is not
touched.  Configuration follows the v4 pilot: queued local execution observed
by the host, chance epsilon 0.1, rank-slot observation with the pointer
schedule head and node finish features.

Controllers
- ``gru``: GRU-PPO, free probe budget 12 (main claim: node selection);
- ``ff``: feed-forward PPO, same inputs (does memory matter);
- ``k4``: GRU-PPO trained with an exact four-probe quota (P2 arms);
- ``heuristics``: rank-first, local-first, min-predicted-finish and the
  reveal-state information ceiling.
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
from .run_local_fix_pilot import FastestNode
from .run_node_selection import Heuristic, run_episode, summarize
from .run_publication_experiment import make_validator, run_detailed


HERE = Path(__file__).resolve().parent
METRICS = ("ontime_rate_all", "J0", "J0_service", "J0_probe", "violation_rate_true",
           "CVaR_task_all", "reject_rate", "misadmission_rate", "misadmission_rate_all",
           "local_late_rate", "belief_mae", "probes")
CHECKPOINT_WINDOWS = list(range(40))
TRAINER_SEED_OFFSET = {"ff": 0, "gru": 2500, "k4": 3500}


def stage2_config(visibility, epsilon, **overrides):
    blocks = trace_blocks(32, overrides.get("trace_file"))
    train = Config(horizon=32, belief_samples=32, workload="alibaba-trace", cvar_limit=1.0,
                   chance_epsilon=epsilon, visibility=visibility,
                   local_mode="queued-observed", node_finish_features=True,
                   ranked_observation=True, pointer_schedule_head=True,
                   trace_block_start=blocks["train"][0], trace_block_end=blocks["train"][1],
                   trace_block_name="train", trace_window_stride=32)
    validation = replace(train, trace_block_start=blocks["validation"][0],
                         trace_block_end=blocks["validation"][1],
                         trace_block_name="validation")
    if overrides:
        if overrides.get("arrival_gap", 1) > 1 or overrides.get("burst_size", 1) > 1:
            overrides.setdefault("trace_window_stride", 0)  # windows of one episode's tasks
        train, validation = replace(train, **overrides), replace(validation, **overrides)
    return train, validation


def k4(cfg):
    return replace(cfg, probe_budget=4, probe_quota=4, exact_probe_quota=True)


def record(method, model_seed, window, metrics):
    return {"method": method, "model_seed": model_seed, "workload_seed": window,
            **{m: metrics[m] for m in METRICS}}


def evaluate_selection(jobs, cfg, frozen, windows, device):
    """Step-logged replay for node-selection summaries."""
    episodes, summary = [], []
    for method, model_seed, policy in jobs:
        steps, metrics_list = [], []
        for window in windows:
            s, metrics = run_episode(policy, cfg, frozen, window, device)
            steps.extend(s)
            metrics_list.append(metrics)
            episodes.append(record(method, model_seed, window, metrics))
        row = summarize(steps, metrics_list, "validation_unused", method)
        row["model_seed"] = model_seed
        summary.append(row)
    return episodes, summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", required=True, choices=("gru", "ff", "k4", "heuristics"))
    parser.add_argument("--visibility", type=float, required=True)
    parser.add_argument("--model-seed", type=int, default=101)
    parser.add_argument("--chance-epsilon", type=float, default=0.1)
    parser.add_argument("--total-env-steps", type=int, default=2_000_000)
    parser.add_argument("--rollout-envs", type=int, default=64)
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--eval-windows", type=int, nargs=2, default=(80, 198),
                        help="half-open range of validation windows outside checkpoint selection")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--output-root", type=Path, default=HERE / "results" / "stage2")
    parser.add_argument("--anneal", action="store_true",
                        help="linearly decay learning rate and entropy bonus to zero")
    parser.add_argument("--checkpoint-windows", type=int, default=40,
                        help="validation windows 0..N-1 used for checkpoint selection")
    parser.add_argument("--tag", default="", help="suffix of the output directory")
    parser.add_argument("--nodes", type=int, default=None)
    parser.add_argument("--arrival-gap", type=int, default=None)
    parser.add_argument("--burst-size", type=int, default=None)
    parser.add_argument("--arrival-rate", type=int, default=None)
    parser.add_argument("--decisions-per-step", type=int, default=None)
    parser.add_argument("--probe-budget", type=int, default=None)
    parser.add_argument("--trace-file", default=None,
                        help="replay file in the Alibaba jobs schema (e.g. data/azure_packing_jobs.csv)")
    parser.add_argument("--free-probe-targets", action="store_true",
                        help="probe head may target any node without a probe in flight")
    args = parser.parse_args(argv)
    windows = list(range(*args.eval_windows))
    checkpoint_windows = list(range(args.checkpoint_windows))
    if set(windows) & set(checkpoint_windows):
        parser.error("evaluation windows overlap checkpoint-selection windows")
    name = (args.controller if args.controller == "heuristics"
            else f"{args.controller}{args.tag}_seed{args.model_seed}")
    output = args.output_root / f"vis{args.visibility:g}" / name
    if (output / "research_2_stage2_protocol.json").exists():
        parser.error(f"{output} already contains results")
    output.mkdir(parents=True, exist_ok=True)

    overrides = {k: v for k, v in (("nodes", args.nodes), ("arrival_gap", args.arrival_gap),
                                   ("burst_size", args.burst_size),
                                   ("arrival_rate", args.arrival_rate),
                                   ("decisions_per_step", args.decisions_per_step),
                                   ("probe_budget", args.probe_budget)) if v is not None}
    if args.free_probe_targets:
        overrides["free_probe_targets"] = True
    if args.trace_file:
        overrides["trace_file"] = args.trace_file
    train_cfg, validation_cfg = stage2_config(args.visibility, args.chance_epsilon, **overrides)
    frozen = fit_research_1_interface()
    tic = perf_counter()
    history, episodes, summary = [], [], []

    if args.controller == "heuristics":
        jobs = [(f"H-{rule}", -1, Heuristic(rule))
                for rule in ("rank-first", "local-first", "min-predicted-finish")]
        episodes, summary = evaluate_selection(jobs, validation_cfg, frozen, windows, args.device)
        for window in windows:
            for arm, kwargs in (("H-min-predicted-finish+reveal-state", {"reveal_state": True}),):
                metrics = run_detailed(Heuristic("min-predicted-finish"), validation_cfg,
                                       frozen, window, env_kwargs=kwargs)[0]
                episodes.append(record(arm, -1, window, metrics))
    else:
        cfg = k4(train_cfg) if args.controller == "k4" else train_cfg
        val_cfg = k4(validation_cfg) if args.controller == "k4" else validation_cfg
        trainer = PPOTrainer(cfg, frozen, recurrent=args.controller != "ff",
                             seed=args.model_seed + TRAINER_SEED_OFFSET[args.controller],
                             device=args.device, risk_constraint=False)
        if args.anneal:
            trainer.anneal_updates = -(-args.total_env_steps
                                       // (args.rollout_envs * cfg.horizon))
        print(f"Training {args.controller} seed {args.model_seed} visibility {args.visibility:g}",
              flush=True)
        for row in trainer.train(total_env_steps=args.total_env_steps,
                                 episodes_per_update=args.rollout_envs,
                                 validate_fn=make_validator(val_cfg, frozen, checkpoint_windows,
                                                            args.device, False),
                                 validate_every=args.validate_every, verbose=False):
            history.append({"model_seed": args.model_seed, **row})
        trainer.save(output / f"research_2_stage2_{args.controller}_seed{args.model_seed}.pt")
        print(f"  trained in {perf_counter() - tic:.0f}s, best update {trainer.best_update}",
              flush=True)
        model = trainer.model

        if args.controller in ("gru", "ff"):
            label = "GRU-PPO" if args.controller == "gru" else "FF-PPO"
            jobs = [(label, args.model_seed, LearnedPolicy(model, args.device)),
                    (f"{label}+fastest-node", args.model_seed,
                     FastestNode(LearnedPolicy(model, args.device)))]
            episodes, summary = evaluate_selection(jobs, validation_cfg, frozen, windows,
                                                   args.device)
            if args.controller == "gru":
                for window in windows:
                    metrics = run_detailed(LearnedPolicy(model, args.device), validation_cfg,
                                           frozen, window, disable_probe=True)[0]
                    episodes.append(record("GRU-PPO-no-probe", args.model_seed, window, metrics))
        else:
            k4_val = k4(validation_cfg)
            no_probe = replace(k4_val, probe_quota=None, exact_probe_quota=False)
            for window in windows:
                metrics = run_detailed(LearnedPolicy(model, args.device), no_probe, frozen,
                                       window, disable_probe=True)[0]
                episodes.append(record("No-probe-K4", args.model_seed, window, metrics))
                for selector, method in (("random", "Random-probe-K4"),
                                         ("voi", "Fixed-VOI-probe-K4"),
                                         ("learned", "Learned-probe-K4")):
                    metrics = run_detailed(LearnedPolicy(model, args.device), k4_val, frozen,
                                           window, probe_quota=4, probe_selector=selector)[0]
                    episodes.append(record(method, args.model_seed, window, metrics))

    for row in episodes:
        row["visibility"] = args.visibility
    for row in summary:
        row["visibility"] = args.visibility
    if history:
        write_csv(output / "research_2_stage2_training.csv", history)
    write_csv(output / "research_2_stage2_episodes.csv", episodes)
    if summary:
        write_csv(output / "research_2_stage2_selection_summary.csv", summary)
    protocol = {
        "purpose": "stage-2 screening in the sensing-limited regime; not confirmation",
        "controller": args.controller, "visibility": args.visibility,
        "model_seed": args.model_seed, "chance_epsilon": args.chance_epsilon,
        "total_env_steps": args.total_env_steps, "config": train_cfg.__dict__,
        "checkpoint_validation_windows": checkpoint_windows,
        "anneal": args.anneal, "rollout_envs": args.rollout_envs,
        "validate_every": args.validate_every,
        "evaluation_windows": windows, "test_block": "not used",
        "pilot_decisions": ["local_mode=queued-observed", "chance_epsilon=0.1 (train block)",
                            "ranked_observation + pointer_schedule_head",
                            "visibility candidates from the train-block visibility scan"],
        "seconds": perf_counter() - tic,
    }
    with (output / "research_2_stage2_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2, default=str)
    print(f"Artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
