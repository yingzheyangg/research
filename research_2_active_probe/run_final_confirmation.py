"""One-shot confirmation on the test block (no training).

The claims and acceptance rules are written to the protocol file before any
test episode is run, and the script refuses to run again on the test block
once that protocol exists.  Models are the stage-2 GRUs trained without
``free_probe_targets`` (three seeds per arrival setting).

Pre-registered claims, evaluated per arrival setting on paired windows:

* P1 (superiority): GRU on-time rate minus the matched baseline (belief-fastest
  rule with a random probe every step, same budget) has a 95% interval above 0.
* P2 (non-inferiority): GRU minus its own fastest-node hybrid has a lower
  interval bound above -0.01.
* Reported without a claim: GRU minus probe-ahead, minus probe-then-place
  k2+ahead, and minus the same GRU with probing switched off.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .confirm_probe_budget import load_model
from .model import fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy
from .run_baseline_experiment import write_csv
from .run_node_headroom import (MATCHED_BASELINE, NodeOverride, heuristic_arms, paired,
                                run_episode, summarize)
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
SETTINGS = {"gap2": 2, "gap3": 3}
SEEDS = (101, 198, 295)
NODES, VISIBILITY, EPSILON = 5, 0.2, 0.1
MARGIN = 0.01
GRU, HYBRID, NO_PROBE = "GRU-PPO", "GRU-PPO+fastest-node", "GRU-PPO-no-probe"
RULE_ARMS = ("H-fastest", MATCHED_BASELINE, "H-probe-ahead", "H-probe-then-place-k2+ahead",
             "H-fastest+reveal-state")


class NoProbe:
    """Keep the learned scheduling decisions, never spend a probe."""

    def __init__(self, policy):
        self.policy, self.env = policy, None

    def reset(self):
        self.policy.reset()

    def act(self, decision):
        schedule, _ = self.policy.act(decision)
        return schedule, 0


def block_config(block, gap):
    train, validation = stage2_config(VISIBILITY, EPSILON, nodes=NODES, arrival_gap=gap)
    if block == "train":
        return train
    if block == "validation":
        return validation
    start, end = trace_blocks(32)["test"]
    return replace(validation, trace_block_start=start, trace_block_end=end,
                   trace_block_name="test")


def verdicts(episodes):
    out = {}
    for setting in sorted({e["setting"] for e in episodes}):
        def delta(reference, metric="ontime_rate_all"):
            rows = [r for r in paired([e for e in episodes if e["setting"] == setting],
                                      reference)
                    if r["arm"] == GRU and r["metric"] == metric]
            return rows[0]
        p1, p2 = delta(MATCHED_BASELINE), delta(HYBRID)
        out[setting] = {
            "P1_vs_matched_baseline": {**p1, "pass": p1["ci_low"] > 0.0},
            "P2_non_inferior_to_fastest_node": {**p2, "pass": p2["ci_low"] > -MARGIN},
            "reported": {name: delta(ref) for name, ref in (
                ("vs_probe_ahead", "H-probe-ahead"),
                ("vs_k2_ahead", "H-probe-then-place-k2+ahead"),
                ("vs_no_probe", NO_PROBE))},
            "violation_vs_matched_baseline": delta(MATCHED_BASELINE, "violation_rate_true"),
        }
    return out

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("test", "validation"), default="test")
    parser.add_argument("--windows", type=int, nargs=2, default=(0, 300))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)
    if args.block == "validation" and args.output is None:
        parser.error("a validation dry run needs an explicit --output (not the test directory)")
    output = args.output or HERE / "results" / "final_test_n5"
    protocol_path = output / "research_2_final_protocol.json"
    if protocol_path.exists():
        parser.error(f"{output} already contains a protocol; the test block is used once")
    output.mkdir(parents=True, exist_ok=True)
    windows = list(range(*args.windows))

    protocol = {
        "purpose": "one-shot confirmation; written before any episode is run",
        "block": args.block, "windows": [windows[0], windows[-1] + 1],
        "settings": SETTINGS, "nodes": NODES, "visibility": VISIBILITY,
        "chance_epsilon": EPSILON, "model_seeds": list(SEEDS),
        "models": "stage2_n5g{2,3}_nofree/vis0.2/gru_annealB_seed*, free_probe_targets off",
        "claims": {
            "P1": "GRU minus matched baseline on-time rate: 95% interval above 0",
            "P2": f"GRU minus GRU+fastest-node on-time rate: lower bound above -{MARGIN}",
            "reported": ["vs probe-ahead", "vs k2+ahead", "vs no-probe GRU",
                         "violation vs matched baseline"]},
        "bootstrap": "2000 draws over windows, models averaged per window, seed 20261023",
    }
    with protocol_path.open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2)

    frozen = fit_research_1_interface()
    episodes = []
    for setting, gap in SETTINGS.items():
        cfg = block_config(args.block, gap)
        models = {}
        for seed in SEEDS:
            root = HERE / "results" / f"stage2_n5g{gap}_nofree" / "vis0.2"
            path = root / f"gru_annealB_seed{seed}" / f"research_2_stage2_gru_seed{seed}.pt"
            models[seed] = load_model(path, cfg, frozen, args.device)
        jobs = []
        for seed, model in models.items():
            jobs += [(GRU, seed, lambda m=model: NodeOverride(LearnedPolicy(m, args.device),
                                                              "none"), {}),
                     (HYBRID, seed, lambda m=model: NodeOverride(LearnedPolicy(m, args.device),
                                                                 "fastest"), {}),
                     (NO_PROBE, seed, lambda m=model: NoProbe(LearnedPolicy(m, args.device)),
                      {})]
        rules = heuristic_arms()
        jobs += [(name, -1, rules[name]["make"], rules[name]) for name in RULE_ARMS]
        for arm, seed, make, spec in jobs:
            print(f"{setting}: {arm} seed={seed}", flush=True)
            for window in windows:
                result = run_episode(make(), cfg, frozen, window,
                                     random_probe=spec.get("random_probe", False),
                                     force_probe=spec.get("force_probe", False),
                                     env_kwargs=spec.get("env_kwargs"))
                episodes.append({"setting": setting, "arm": arm, "model_seed": seed,
                                 "window": window, **result})

    result = verdicts(episodes)
    write_csv(output / "research_2_final_episodes.csv", episodes)
    write_csv(output / "research_2_final_summary.csv", summarize(episodes))
    with (output / "research_2_final_verdicts.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    for setting, items in result.items():
        for key in ("P1_vs_matched_baseline", "P2_non_inferior_to_fastest_node"):
            r = items[key]
            print(f"{setting} {key}: {r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
                  f"{'PASS' if r['pass'] else 'FAIL'}")
        for name, r in items["reported"].items():
            print(f"{setting} {name}: {r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
        r = items["violation_vs_matched_baseline"]
        print(f"{setting} violation vs matched: {r['delta']:+.4f} "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
