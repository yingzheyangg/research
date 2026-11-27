"""Controlled task-count and node-availability sweeps for the R10 schedulers."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from math import ceil
from pathlib import Path

import numpy as np

from .environment import ActiveProbeEnv, DRAIN_FACTOR
from .model import Config, fit_research_1_interface
from .ppo import LearnedPolicy
from .run_baseline_experiment import write_csv
from .run_decoupled_confirmation import SEEDS
from .run_heuristic_frontier import REGIMES
from .run_node_selection import Heuristic
from .run_scheduler_comparison import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, RESULTS, models
from .run_stage2 import stage2_config

TASK_COUNTS = (16, 32, 48, 64)
NODE_COUNTS = (4, 6, 8, 10)
DENSE_TASK_COUNTS = tuple(range(8, 65, 8))
DENSE_NODE_COUNTS = tuple(range(3, 11))
ARMS = ("H-rank-first+coverage", "H-fastest+coverage", "FF-PPO+coverage", "GRU+coverage")
P90_ARM = "H-p90-finish+coverage"
FINISH_QUANTILE = .90
METRICS = ("completion_mean_s", "violation_rate_true", "reject_rate", "ontime_rate_all",
           "unserved_rate", "overflow_rate")


@dataclass(frozen=True)
class TaskSweepConfig(Config):
    """Specify the number of arrivals in each two-step batch for this sweep."""

    batch_sizes: tuple[int, ...] = ()

    @property
    def task_count(self):
        return sum(self.batch_sizes)


def balanced_task_config(cfg, task_count):
    batches = cfg.horizon // cfg.arrival_gap
    # Round cumulative arrivals up so even the lightest load starts at step 0.
    cumulative = (np.arange(batches + 1) * task_count + batches - 1) // batches
    batch_sizes = tuple(int(size) for size in np.diff(cumulative))
    return TaskSweepConfig(**asdict(cfg), batch_sizes=batch_sizes)


class AvailableNodesEnv(ActiveProbeEnv):
    """Mask unavailable remote slots while preserving R10 inputs and exogenous noise."""

    def __init__(self, cfg, frozen, seed, active):
        self.active = active
        super().__init__(cfg, frozen, seed)

    def _update_hidden(self, initial=False):
        super()._update_hidden(initial=initial)
        self.visible &= self.active
        if initial and isinstance(self.cfg, TaskSweepConfig):
            steps = np.arange(len(self.cfg.batch_sizes)) * self.cfg.arrival_gap
            self.arrival_step = np.repeat(steps, self.cfg.batch_sizes)

    def _candidate_nodes(self, task):
        candidates = super()._candidate_nodes(task)
        return candidates[self.active[candidates]]

    def decision(self):
        decision = super().decision()
        inactive = np.flatnonzero(~self.active)
        decision.probe_mask[inactive + 1] = False
        # Rank slots are already zero-padded. Mark unavailable per-node rows
        # and probabilities as zero and their normalized finish as unavailable.
        n = self.cfg.nodes
        decision.observation[:n * 14].reshape(n, 14)[inactive] = 0
        end = decision.observation.size - n * self._rank_slot_width()
        end -= int(self.cfg.decisions_per_step > 1)
        finish, probability = decision.observation[end - 2 * n:end].reshape(2, n)
        finish[inactive] = 3
        probability[inactive] = 0
        return decision


def active_nodes(seed, nodes, count):
    # Node 0 also supplies the local host's resource profile, held fixed here.
    order = np.random.default_rng(seed + 400_001).permutation(np.arange(1, nodes))
    active = np.zeros(nodes, dtype=bool)
    active[np.r_[0, order[:count - 1]]] = True
    return active


class QuantileFinishGreedy:
    """Select the admitted placement with the lowest P90 predicted finish."""

    def __init__(self):
        self.env = None

    def reset(self):
        pass

    def act(self, decision):
        env = self.env
        nodes = env.cfg.nodes
        if not env.queue:
            return int(np.flatnonzero(decision.schedule_mask)[0]), 0

        task = env.tasks[env.queue[0]]
        options = []
        if decision.ranking.size:
            samples, _ = env._belief_feasibility(task)
            position = ceil(FINISH_QUANTILE * samples.shape[1]) - 1
            scores = np.partition(samples[decision.ranking], position, axis=1)[:, position]
            options.extend((float(score), rank) for rank, score in enumerate(scores))
        if decision.schedule_mask[nodes + 2]:
            options.append((env._local_finish(task), nodes + 2))
        return (min(options)[1] if options else nodes), 0


def replay(make, cfg, frozen, window, count):
    active = active_nodes(window, cfg.nodes, count)
    env = AvailableNodesEnv(cfg, frozen, window, active)
    policy = make()
    policy.env = env
    decision = env.reset(window)
    policy.reset()
    done = False
    while not done:
        schedule, _ = policy.act(decision)
        probe = 0
        if env.budget > 0 and env._slot == 0:
            eligible = active.copy()
            eligible[[p.node for p in env.pending]] = False
            choices = np.flatnonzero(eligible)
            if choices.size:
                probe = int(choices[env.age[choices].argmax()]) + 1
        decision, _, done, metrics = env.step(schedule, probe, force_probe=True,
                                              current_decision=decision)
    completed = (~env.rejected & ~env.unserved &
                 (env.completion <= DRAIN_FACTOR * cfg.horizon * cfg.delta))
    durations = env.completion[completed] - env.arrival_step[completed] * cfg.delta
    return {
        "completion_sum_s": float(durations.sum()),
        "n_completed": int(durations.size),
        "probes": metrics["probes"],
        **{key: metrics[key] for key in METRICS[1:]},
    }


def summarize(rows, points, windows, arms=ARMS):
    data = {(r["sweep"], r["x"], r["arm"], r["model_seed"], r["window"]): r for r in rows}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    index = rng.integers(len(windows), size=(BOOTSTRAP_DRAWS, len(windows)))
    for sweep, x, _, _ in points:
        for arm in arms:
            seeds = (-1,) if arm.startswith("H-") else SEEDS
            cells = [[data[sweep, x, arm, seed, w] for w in windows] for seed in seeds]
            for metric in METRICS:
                if metric == "completion_mean_s":
                    totals = np.array([[r["completion_sum_s"] for r in group] for group in cells]).sum(axis=0)
                    counts = np.array([[r["n_completed"] for r in group] for group in cells]).sum(axis=0)
                    mean = totals.sum() / counts.sum()
                    bootstrap = totals[index].sum(axis=1) / counts[index].sum(axis=1)
                else:
                    per_window = np.array([[r[metric] for r in group] for group in cells]).mean(axis=0)
                    mean = per_window.mean()
                    bootstrap = per_window[index].mean(axis=1)
                if not np.isfinite(bootstrap).all():
                    raise ValueError(f"Non-finite metric in {sweep}/{x}/{arm}: {metric}")
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                yield dict(sweep=sweep, x=x, arm=arm, metric=metric,
                           mean=mean, ci_low=low, ci_high=high,
                           n_windows=len(windows), n_models=0 if seeds == (-1,) else len(seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep", choices=("tasks", "nodes"), required=True)
    parser.add_argument("--dense", action="store_true", help="evaluate eight levels in the sweep")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--add-p90-to", type=Path, metavar="SWEEP_DIR",
                        help="reuse a matching four-method sweep and replay P90 Finish Greedy")
    args = parser.parse_args()
    if (args.output / "protocol.json").exists():
        parser.error("choose a new output directory")

    spec = REGIMES["n10_scaled"]
    train, validation = stage2_config(.2, .1, **spec["over"])
    start = validation.trace_block_start + 80 * validation.task_count
    stride = max(TASK_COUNTS)
    window_count = (validation.trace_block_end - start) // stride
    cfg = replace(validation, trace_block_start=start, trace_block_end=start + window_count * stride,
                  trace_window_stride=stride)
    start_seed = window_count * 170
    windows = range(start_seed, start_seed + (2 if args.smoke else window_count))
    if args.sweep == "tasks":
        task_counts = DENSE_TASK_COUNTS if args.dense else TASK_COUNTS
        points = [(args.sweep, n, balanced_task_config(cfg, n) if args.dense
                   else replace(cfg, arrival_rate=n // 16), cfg.nodes) for n in task_counts]
    else:
        node_counts = DENSE_NODE_COUNTS if args.dense else NODE_COUNTS
        points = [(args.sweep, n, cfg, n) for n in node_counts]

    frozen = fit_research_1_interface()
    gru_root = RESULTS / spec["gru"]
    ff_root = RESULTS / "supplement_compare_r10_ff_20261124"
    rows = []
    protocol = dict(
        sweep=args.sweep, window_seeds=list(windows), model_seeds=SEEDS, arms=ARMS,
        points=[dict(x=x, config=asdict(point_cfg), active_remote_nodes=count)
                for _, x, point_cfg, count in points],
        checkpoints=dict(ff=str(ff_root), gru=str(gru_root)),
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                       unit="window; seeds averaged for rates, pooled task totals for completion"),
    )
    if args.add_p90_to:
        previous = json.loads((args.add_p90_to / "protocol.json").read_text())
        if previous != json.loads(json.dumps(protocol)):
            parser.error("the source sweep protocol does not match the requested replay")
        with (args.add_p90_to / "episodes.csv").open(newline="") as f:
            rows = [{key: value if key in ("sweep", "arm") else float(value)
                     for key, value in row.items()} for row in csv.DictReader(f)]
        keys = {(row["x"], row["arm"], row["model_seed"], row["window"]) for row in rows}
        expected = {(x, arm, seed, window) for _, x, _, _ in points for arm in ARMS
                    for seed in ((-1,) if arm.startswith("H-") else SEEDS) for window in windows}
        if len(rows) != len(expected) or keys != expected:
            parser.error("the source sweep does not contain all paired episodes")
        jobs = [(P90_ARM, -1, QuantileFinishGreedy)]
        protocol.update(arms=ARMS + (P90_ARM,), source=str(args.add_p90_to),
                        finish_quantile=FINISH_QUANTILE)
    else:
        jobs = [(ARMS[0], -1, lambda: Heuristic("rank-first")),
                (ARMS[1], -1, lambda: Heuristic("min-predicted-finish"))]
        for kind, root, tag, arm in (("ff", ff_root, "", ARMS[2]),
                                     ("gru", gru_root, "_annealB", ARMS[3])):
            for seed, model in models(root, kind, tag, train, validation, frozen, windows, False):
                jobs.append((arm, seed, lambda model=model: LearnedPolicy(model)))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    for sweep, x, point_cfg, count in points:
        for arm, seed, make in jobs:
            for window in windows:
                outcome = replay(make, point_cfg, frozen, window, count)
                if outcome["probes"] != point_cfg.probe_budget:
                    raise ValueError(f"Unmatched probe use: {sweep}/{x}/{arm}/{window}")
                rows.append(dict(sweep=sweep, x=x, arm=arm, model_seed=seed, window=window,
                                 tasks=point_cfg.task_count, active_nodes=count, **outcome))
        print(f"{sweep}: x={x}, {len(windows)} paired windows complete", flush=True)
    write_csv(args.output / "episodes.csv", rows)
    write_csv(args.output / "curves.csv", list(summarize(rows, points, windows, protocol["arms"])))


if __name__ == "__main__":
    main()
