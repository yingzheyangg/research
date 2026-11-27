"""Replay scheduler baselines on common Alibaba validation windows."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .model import Config, fit_research_1_interface
from .ppo import LearnedPolicy
from .reevaluate_true_metrics import load_ff_model
from .run_baseline_experiment import write_csv
from .run_decoupled_confirmation import SEEDS, GruRuleProbe
from .run_heuristic_frontier import REGIMES, StaleProbe, arms
from .run_node_headroom import METRICS, run_episode, summarize
from .run_node_selection import Heuristic
from .run_stage2 import stage2_config

RESULTS = Path(__file__).resolve().parent / "results"
MAIN = "GRU+coverage"
SCENARIOS = {"r5_2": "n5_gap2", "r5_3": "n5_gap3", "r10": "n10_scaled",
             "r20": "n20_scaled"}
BOOTSTRAP_SEED = 20261023
BOOTSTRAP_DRAWS = 2000


class NoProbe(LearnedPolicy):
    def act(self, decision):
        schedule, _ = super().act(decision)
        return schedule, 0


def models(root, kind, tag, train, cfg, frozen, windows, regular):
    loader = load_ff_model if kind == "ff" else load_model
    for seed in SEEDS:
        path = root / "vis0.2" / f"{kind}{tag}_seed{seed}"
        protocol = json.loads((path / "research_2_stage2_protocol.json").read_text())
        saved = protocol["config"]
        saved["probe_delays"] = tuple(saved["probe_delays"])
        if Config(**saved) != train or protocol["model_seed"] != seed:
            raise ValueError(f"Checkpoint configuration differs: {path}")
        if set(protocol["checkpoint_validation_windows"]) & set(windows):
            raise ValueError(f"Evaluation overlaps checkpoint selection: {path}")
        if regular:
            if protocol["total_env_steps"] != 2_000_000:
                raise ValueError(f"Expected the 2-million-step screening model: {path}")
        elif (protocol["total_env_steps"], protocol["rollout_envs"], protocol["validate_every"],
              protocol["anneal"]) != (4_000_000, 256, 10, True):
            raise ValueError(f"Checkpoint training protocol differs: {path}")
        model = loader(path / f"research_2_stage2_{kind}_seed{seed}.pt", cfg, frozen, "cpu")
        yield seed, model


def statistics(rows, windows, model_seeds=SEEDS):
    by_arm = {}
    for row in rows:
        cell = by_arm.setdefault(row["arm"], {}).setdefault(row["model_seed"], {})
        if row["window"] in cell:
            raise ValueError("Duplicate method, seed and window")
        cell[row["window"]] = [row[metric] for metric in METRICS]

    window_means, per_seed = {}, []
    for arm, seeds in by_arm.items():
        expected = {-1} if -1 in seeds else set(model_seeds)
        if set(seeds) != expected:
            raise ValueError(f"Incomplete seeds for {arm}")
        values = []
        for seed, runs in sorted(seeds.items()):
            if set(runs) != set(windows):
                raise ValueError(f"Incomplete windows for {arm}, seed {seed}")
            sample = np.array([runs[window] for window in windows])
            values.append(sample)
            per_seed.append(dict(arm=arm, model_seed=seed, n_windows=len(windows),
                                 **dict(zip(METRICS, sample.mean(axis=0)))))
        window_means[arm] = np.mean(values, axis=0)

    index = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(windows), size=(BOOTSTRAP_DRAWS, len(windows))
    )
    intervals = []
    for arm, sample in window_means.items():
        series = [("absolute", sample)]
        if arm != MAIN:
            series.append(("gru_minus_baseline", window_means[MAIN] - sample))
        for kind, values in series:
            low, high = np.quantile(values[index].mean(axis=1), [0.025, 0.975], axis=0)
            for metric, mean, lo, hi in zip(METRICS, values.mean(axis=0), low, high):
                intervals.append(dict(kind=kind, arm=arm, metric=metric, mean=mean,
                                      ci_low=lo, ci_high=hi, n_windows=len(windows)))
    return intervals, per_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "regular"), default="r10")
    parser.add_argument("--ff-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.scenario != "r10" and args.ff_root:
        parser.error("--ff-root is for the R10 scenario")
    if (args.output / "protocol.json").exists():
        parser.error("choose a new output directory")

    regular = args.scenario == "regular"
    spec = REGIMES[SCENARIOS[args.scenario]] if not regular else {
        "over": {}, "gru": "stage2", "windows": (80, 198),
    }
    overrides = spec["over"]
    train, cfg = stage2_config(0.2, 0.1, **overrides)
    gru_root = RESULTS / spec["gru"]
    ff_root = RESULTS / "stage2" if regular else args.ff_root
    windows = range(*spec["windows"])
    if args.smoke:
        windows = windows[:2]
    rules = arms(None)
    jobs = [
        ("H-fastest+random", -1, rules["H-random-probe"]["make"], {"random_probe": True}),
        ("H-fastest+coverage", -1, StaleProbe, {"force_probe": True}),
        ("H-reveal-state", -1, rules["H-reveal-state"]["make"],
         {"env_kwargs": {"reveal_state": True}}),
    ]

    def rank_coverage():
        policy = StaleProbe()
        policy.base = Heuristic("rank-first")
        return policy

    jobs.insert(0, ("H-rank-first+coverage", -1, rank_coverage, {"force_probe": True}))
    frozen = fit_research_1_interface()
    for seed, model in models(gru_root, "gru", "" if regular else "_annealB",
                              train, cfg, frozen, windows, regular):
        jobs += [
            (MAIN, seed, lambda m=model: GruRuleProbe(LearnedPolicy(m), "stale"),
             {"force_probe": True}),
            ("GRU+random", seed, lambda m=model: LearnedPolicy(m), {"random_probe": True}),
            ("GRU+learned", seed, lambda m=model: LearnedPolicy(m), {}),
            ("GRU+no-probe", seed, lambda m=model: NoProbe(m), {}),
        ]
    if ff_root is not None:
        for seed, model in models(ff_root, "ff", "", train, cfg, frozen, windows, regular):
            jobs += [
                ("FF-PPO+coverage", seed, lambda m=model: GruRuleProbe(LearnedPolicy(m), "stale"),
                 {"force_probe": True}),
                ("FF-PPO+learned", seed, lambda m=model: LearnedPolicy(m), {}),
            ]

    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        scenario=args.scenario, smoke=args.smoke, evidence="exploratory validation",
        windows=list(windows), model_seeds=SEEDS, config=asdict(cfg),
        gru_root=str(gru_root), ff_root=str(ff_root) if ff_root is not None else None,
        arms=list(dict.fromkeys(name for name, *_ in jobs)),
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                       unit="paired window after averaging model seeds"),
    )
    with (args.output / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)

    episodes = []
    for name, seed, make, kwargs in jobs:
        print(f"{args.scenario}: {name} seed={seed}", flush=True)
        for window in windows:
            metrics = run_episode(make(), cfg, frozen, window, **kwargs)
            episodes.append(dict(setting=args.scenario, arm=name, model_seed=seed,
                                 window=window, **metrics))
    intervals, per_seed = statistics(episodes, windows)
    write_csv(args.output / "episodes.csv", episodes)
    write_csv(args.output / "summary.csv", summarize(episodes))
    write_csv(args.output / "intervals.csv", intervals)
    write_csv(args.output / "model_seed_means.csv", per_seed)
    print(f"Artifacts: {args.output}", flush=True)


if __name__ == "__main__":
    main()
