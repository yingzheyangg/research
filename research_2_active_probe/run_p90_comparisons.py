"""Replay P90 Finish Greedy on the windows of the existing scheduler comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .model import Config, fit_research_1_interface
from .run_baseline_experiment import write_csv
from .run_decoupled_confirmation import DECOUPLED, MATCHED, SEEDS, block_config, earlier_rows
from .run_heuristic_frontier import REGIMES, StaleProbe
from .run_final_confirmation import GRU as LEGACY_GRU, block_config as legacy_config
from .run_node_headroom import paired as headroom_paired, run_episode, summarize
from .run_scheduler_comparison import MAIN, RESULTS, statistics
from .run_scheduler_trends import FINISH_QUANTILE, P90_ARM, QuantileFinishGreedy
from .run_stage2 import stage2_config

VALIDATION = "scheduler_comparison_20261124"
SOURCES = {
    "alibaba": ("final_test_decoupled", "final_test_decoupled_5seeds"),
    "azure": ("final_test_azure_zero_shot", "final_test_azure_trained",
              "azure_zero_shot_validation", "azure_trained_validation"),
}


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validation_rows(path):
    text_columns = {"setting", "arm"}
    integer_columns = {"window", "model_seed", "probes", "placements", "queued_placements", "defers"}
    return [{key: value if key in text_columns else int(value) if key in integer_columns
             else float(value) for key, value in row.items()} for row in read_rows(path)]


def make_replay(frozen):
    @lru_cache(maxsize=None)
    def replay(cfg, window):
        policy = StaleProbe()
        policy.base = QuantileFinishGreedy()
        metrics = run_episode(policy, cfg, frozen, window, force_probe=True)
        if metrics["probes"] != min(cfg.probe_budget, cfg.horizon):
            raise ValueError(f"Probe counts differ in window {window}")
        return metrics

    return replay


def extend_validation(output, replay):
    for source in sorted((RESULTS / VALIDATION).glob("*/protocol.json")):
        protocol = json.loads(source.read_text())
        rows = validation_rows(source.with_name("episodes.csv"))
        cfg = Config(**{**protocol["config"], "probe_delays": tuple(protocol["config"]["probe_delays"])})
        windows = protocol["windows"]
        rows += [dict(setting=protocol["scenario"], arm=P90_ARM, model_seed=-1,
                      window=window, **replay(cfg, window)) for window in windows]
        intervals, per_seed = statistics(rows, windows, model_seeds=tuple(protocol["model_seeds"]))
        folder = output / source.parent.name
        folder.mkdir(parents=True)
        protocol.update(arms=protocol["arms"] + [P90_ARM], finish_quantile=FINISH_QUANTILE,
                        source=str(source), new_comparison="post-hoc baseline on validation windows")
        (folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        write_csv(folder / "episodes.csv", rows)
        write_csv(folder / "summary.csv", summarize(rows))
        write_csv(folder / "intervals.csv", intervals)
        write_csv(folder / "model_seed_means.csv", per_seed)
        print(f"{source.parent.name}: {len(windows)} added episodes", flush=True)


def extend_confirmation(output, sources, replay):
    published, paired, frontier = [], [], []
    for run in sources:
        for source in sorted((RESULTS / run).glob("*/research_2_decoupled_protocol.json")):
            protocol = json.loads(source.read_text())
            regime = source.parent.name
            windows = list(range(*protocol["windows"][regime]))
            over = REGIMES[regime]["over"]
            rows = earlier_rows(source.parent, regime)
            epsilon_prefix = "H-stale-front@eps"
            epsilons = sorted({float(row["arm"].removeprefix(epsilon_prefix)) for row in rows
                               if row["arm"].startswith(epsilon_prefix)})
            reference = dict(dataset=run, regime=regime, block=protocol["block"])
            new_rows = []
            for epsilon in epsilons:
                cfg = block_config(protocol["block"], over, epsilon)
                for window in windows:
                    new_rows.append(dict(**reference, arm=P90_ARM, model_seed=-1,
                                         window=window, epsilon=epsilon, **replay(cfg, window)))
            published.extend(new_rows)
            baseline = [row for row in new_rows if row["epsilon"] == .1]
            comparisons = [{**row, "arm": MAIN if row["arm"] == DECOUPLED else row["arm"]}
                           for row in rows if row["arm"] in (DECOUPLED, MATCHED)]
            seeds = tuple(protocol["model_seeds"])
            if (protocol.get("supplementary") or {}).get("reuses"):
                seeds = SEEDS + seeds
            intervals, _ = statistics(comparisons + baseline, windows, model_seeds=seeds)
            paired.extend(dict(**reference, **row) for row in intervals)
            frontier.extend(frontier_means(rows, new_rows, epsilons, reference))
            print(f"{run}/{regime}: {len(windows)} windows × {len(epsilons)} thresholds", flush=True)
    write_csv(output / "p90_episodes.csv", published)
    write_csv(output / "intervals.csv", paired)
    write_csv(output / "frontier.csv", frontier)


def frontier_means(rows, new_rows, epsilons, reference):
    metrics = ("ontime_rate_all", "violation_rate_true", "reject_rate")
    groups = [(DECOUPLED, .1, [row for row in rows if row["arm"] == DECOUPLED]),
              (MATCHED, .1, [row for row in rows if row["arm"] == MATCHED])]
    for epsilon in epsilons:
        groups.append(("H-stale-front", epsilon,
                       [row for row in rows if row["arm"] == f"H-stale-front@eps{epsilon}"]))
        groups.append((P90_ARM, epsilon, [row for row in new_rows if row["epsilon"] == epsilon]))
    for arm, epsilon, group in groups:
        if not group:
            raise ValueError(f"Missing episodes for {reference}, {arm}, {epsilon}")
        yield dict(**reference, arm=arm, epsilon=epsilon,
                   **{metric: sum(row[metric] for row in group) / len(group) for metric in metrics})


def extend_rule_studies(output, replay, frozen):
    diagnostics = RESULTS / "diagnostics"
    for protocol_path in sorted(diagnostics.glob("heuristic_frontier_*/research_2_frontier_protocol.json")):
        protocol = json.loads(protocol_path.read_text())
        rows = []
        for epsilon in protocol["epsilons"]:
            configs = stage2_config(.2, epsilon, **protocol["config_overrides"])
            for block, cfg, key in zip(("tune", "eval"), configs, ("tune_windows", "eval_windows")):
                for window in range(*protocol[key]):
                    rows.append(dict(block=block, epsilon=epsilon, arm=P90_ARM,
                                     window=window, **replay(cfg, window)))
        folder = output / protocol_path.parent.name
        folder.mkdir()
        write_csv(folder / "p90_episodes.csv", rows)
        print(f"{folder.name}: {len(rows)} added episodes", flush=True)

    for protocol_path in sorted(diagnostics.glob("node_headroom_*/research_2_node_headroom_protocol.json")):
        protocol = json.loads(protocol_path.read_text())
        if protocol["mode"] != "heuristics":
            continue
        config = protocol["config"]
        cfg = Config(**{**config, "probe_delays": tuple(config["probe_delays"])})
        rows = validation_rows(protocol_path.with_name("research_2_node_headroom_episodes.csv"))
        for setting in protocol["arrivals"]:
            gap, burst = setting.removeprefix("gap").split("_burst")
            setting_cfg = replace(cfg, arrival_gap=int(gap), burst_size=int(burst),
                                  trace_window_stride=0)
            for window in range(*protocol["windows"]):
                outcome = run_episode(QuantileFinishGreedy(), setting_cfg, frozen, window,
                                      random_probe=True)
                rows.append(dict(setting=setting, arm="H-p90-finish+random", model_seed=-1,
                                 window=window, **outcome))
        folder = output / protocol_path.parent.name
        folder.mkdir()
        write_csv(folder / "summary.csv", summarize(rows))
        write_csv(folder / "paired.csv", headroom_paired(rows, MATCHED))
        write_csv(folder / "episodes.csv", rows)
        print(f"{folder.name}: completed", flush=True)

    legacy = RESULTS / "final_test_n5"
    protocol = json.loads((legacy / "research_2_final_protocol.json").read_text())
    rows = validation_rows(legacy / "research_2_final_episodes.csv")
    windows = list(range(*protocol["windows"]))
    intervals = []
    for setting, gap in protocol["settings"].items():
        for window in windows:
            outcome = run_episode(QuantileFinishGreedy(), legacy_config(protocol["block"], gap),
                                  frozen, window, random_probe=True)
            rows.append(dict(setting=setting, arm="H-p90-finish+random", model_seed=-1,
                             window=window, **outcome))
        original = [{**row, "arm": MAIN if row["arm"] == LEGACY_GRU else row["arm"]}
                    for row in rows if row["setting"] == setting]
        result, _ = statistics(original, windows, model_seeds=tuple(protocol["model_seeds"]))
        intervals.extend(dict(setting=setting, **row) for row in result)
    folder = output / "final_test_n5"
    folder.mkdir()
    write_csv(folder / "episodes.csv", rows)
    write_csv(folder / "summary.csv", summarize(rows))
    write_csv(folder / "intervals.csv", intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("validation", "rules", *SOURCES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = fit_research_1_interface()
    replay = make_replay(frozen)
    if args.family == "validation":
        extend_validation(args.output, replay)
    elif args.family == "rules":
        extend_rule_studies(args.output, replay, frozen)
    else:
        extend_confirmation(args.output, SOURCES[args.family], replay)


if __name__ == "__main__":
    main()
