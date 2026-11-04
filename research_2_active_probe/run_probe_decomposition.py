"""Where does the trained GRU's advantage come from: scheduling or probing?  (No training.)

The same trained GRU scheduler is evaluated with three probing rules: its own
learned probe head, a random probe each step, and the stalest-node coverage
rule.  Where the learned controller uses clearly fewer probes than the budget
(the 5-node regimes) the random and coverage arms are also run with the budget
set to the learned controller's mean count (``@K``).  Differences are paired
over validation windows, models averaged per window.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .model import fit_research_1_interface
from .ppo import LearnedPolicy
from .run_baseline_experiment import write_csv
from .run_decoupled_confirmation import GruRuleProbe
from .run_heuristic_frontier import REGIMES
from .run_node_headroom import paired, run_episode, summarize
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
SEEDS = (101, 198, 295)
LEARNED, RANDOM, STALE = "GRU-learned-probe", "GRU+random-probe", "GRU+stalest-probe"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", required=True, choices=sorted(REGIMES))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--max-windows", type=int, default=None, help="smoke runs only")
    args = parser.parse_args(argv)
    spec = REGIMES[args.regime]
    output = args.output or HERE / "results" / "diagnostics" / f"probe_decomposition_{args.regime}"
    if (output / "research_2_decomposition_protocol.json").exists():
        parser.error(f"{output} already contains results")
    output.mkdir(parents=True, exist_ok=True)
    windows = list(range(*spec["windows"]))[:args.max_windows]
    frozen = fit_research_1_interface()
    cfg = stage2_config(0.2, 0.1, **spec["over"])[1]
    matched = spec["matched"]
    episodes = []
    for seed in SEEDS:
        path = (HERE / "results" / spec["gru"] / "vis0.2" / f"gru_annealB_seed{seed}"
                / f"research_2_stage2_gru_seed{seed}.pt")
        model = load_model(path, cfg, frozen, args.device)
        arms = [(LEARNED, cfg, "learned", False), (RANDOM, cfg, "learned", True),
                (STALE, cfg, "stale", False)]
        if matched:
            small = replace(cfg, probe_budget=matched)
            arms += [(f"{RANDOM}@K{matched}", small, "learned", True),
                     (f"{STALE}@K{matched}", small, "stale", False)]
        for arm, c, mode, random_probe in arms:
            print(f"{args.regime}: {arm} seed={seed}", flush=True)
            for window in windows:
                result = run_episode(GruRuleProbe(LearnedPolicy(model, args.device), mode), c,
                                     frozen, window, random_probe=random_probe,
                                     force_probe=not random_probe)
                episodes.append({"setting": args.regime, "arm": arm, "model_seed": seed,
                                 "window": window, **result})
    write_csv(output / "research_2_decomposition_episodes.csv", episodes)
    write_csv(output / "research_2_decomposition_summary.csv", summarize(episodes))
    comparisons = []
    for reference in (RANDOM, LEARNED) + ((f"{RANDOM}@K{matched}",) if matched else ()):
        comparisons += paired(episodes, reference)
    write_csv(output / "research_2_decomposition_paired.csv", comparisons)
    protocol = {"purpose": "probe decomposition; no training", "regime": args.regime,
                "windows": [windows[0], windows[-1] + 1], "model_seeds": list(SEEDS),
                "matched_probe_count": matched, "block": "validation", "test_block": "not used"}
    with (output / "research_2_decomposition_protocol.json").open("w", encoding="utf-8") as h:
        json.dump(protocol, h, indent=2)
    for row in comparisons:
        if row["metric"] in ("ontime_rate_all", "violation_rate_true") and row["arm"] != row["reference"]:
            print(f"{row['arm']:28s} - {row['reference']:28s} {row['metric']:20s} "
                  f"{row['delta']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")
    for row in summarize(episodes):
        print(f"{row['arm']:28s} ontime={row['ontime_rate_all']:.4f} "
              f"viol={row['violation_rate_true']:.4f} probes={row['probes']:.1f}")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
