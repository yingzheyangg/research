"""Strengthened heuristic baselines: admission threshold tuned per method.

No training.  For every regime the belief-fastest scheduler is combined with
several probing rules and run over a grid of chance-admission thresholds
``epsilon``.  The threshold of each arm is chosen on train-block windows, and
the arm is then evaluated at that threshold on the same validation windows as
the trained GRU controllers, so that GRU minus tuned heuristic is a paired
comparison.  The full epsilon frontier on the evaluation windows is also saved;
"best on evaluation" is an optimistic bound for the heuristic.

Probing rules (all use the same total budget unless marked ``@K``):
random, stalest node without repeats (front-loaded or spread over the episode),
the idle-step and probe-then-place rules of ``run_node_headroom``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .model import fit_research_1_interface
from .run_baseline_experiment import write_csv
from .run_node_headroom import METRICS, ProbeThenPlace, run_episode
from .run_node_selection import Heuristic
from .run_stage2 import stage2_config
from .compare_trained_vs_rules import read

HERE = Path(__file__).resolve().parent
EPSILONS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
REGIMES = {
    "n5_gap2": dict(over=dict(nodes=5, arrival_gap=2), windows=(300, 396), matched=7,
                    gru="stage2_n5g2_nofree"),
    "n5_gap3": dict(over=dict(nodes=5, arrival_gap=3), windows=(300, 500), matched=7,
                    gru="stage2_n5g3_nofree"),
    "n10_scaled": dict(over=dict(nodes=10, arrival_gap=2, arrival_rate=2,
                                 decisions_per_step=2, probe_budget=24),
                       windows=(80, 198), matched=None, gru="stage2_n10s"),
    "n20_scaled": dict(over=dict(nodes=20, arrival_gap=2, arrival_rate=4,
                                 decisions_per_step=4, probe_budget=48),
                       windows=(40, 99), matched=None, gru="stage2_n20s"),
}
# Zero-shot transfer: the same regimes on the Azure packing trace (data/azure_packing_jobs.csv,
# see prepare_azure_trace.py) with the models trained on the Alibaba trace.
AZURE = "data/azure_packing_jobs.csv"
for _name, _spec in list(REGIMES.items()):
    REGIMES["az_" + _name.replace("_scaled", "")] = dict(
        _spec, over=dict(_spec["over"], trace_file=AZURE),
        windows={"n5_gap2": (0, 300), "n5_gap3": (0, 300), "n10_scaled": (0, 196),
                 "n20_scaled": (0, 98)}[_name])
# R10 with models trained on the Azure train block (run_stage2 --trace-file ...).
REGIMES["az_n10_trained"] = dict(REGIMES["az_n10"], gru="stage2_az_n10s")


class StaleProbe:
    """Belief-fastest scheduling; probe the stalest node, never one already in flight."""

    def __init__(self, spread=False):
        self.spread, self.base, self.env = spread, Heuristic("min-predicted-finish"), None

    def reset(self):
        pass

    def act(self, decision):
        env = self.env
        self.base.env = env
        action, _ = self.base.act(decision)
        if env.budget <= 0 or env._slot > 0:
            return action, 0
        if self.spread:
            interval = max(1, env.cfg.horizon // max(env.cfg.probe_budget, 1))
            if env.t % interval:
                return action, 0
        score = env.age.astype(float).copy()
        score[[p.node for p in env.pending]] = -np.inf
        node = int(np.argmax(score))
        return action, (node + 1 if np.isfinite(score[node]) else 0)


def arms(matched):
    plain = lambda: Heuristic("min-predicted-finish")  # noqa: E731
    out = {
        "H-fastest": dict(make=plain),
        "H-random-probe": dict(make=plain, random_probe=True),
        "H-stale-front": dict(make=lambda: StaleProbe(), force_probe=True),
        "H-stale-spread": dict(make=lambda: StaleProbe(True), force_probe=True),
        "H-probe-ahead": dict(make=lambda: ProbeThenPlace(0, ahead=True), force_probe=True),
        "H-probe-then-place-k2+ahead": dict(make=lambda: ProbeThenPlace(2, ahead=True),
                                            force_probe=True),
        "H-reveal-state": dict(make=plain, env_kwargs={"reveal_state": True}),
    }
    if matched:
        out[f"H-random-probe@K{matched}"] = dict(make=plain, random_probe=True, budget=matched)
        out[f"H-stale-front@K{matched}"] = dict(make=lambda: StaleProbe(), force_probe=True,
                                                budget=matched)
        out[f"H-stale-spread@K{matched}"] = dict(make=lambda: StaleProbe(True),
                                                 force_probe=True, budget=matched)
    return out

# The stage-2 episode files do not record the unserved rate.
COMPARED = tuple(m for m in METRICS if m != "unserved_rate")


def window_means(rows, key_fn, windows):
    """Per-window mean of every compared metric over the rows selected by key_fn."""
    table = {}
    for row in rows:
        if key_fn(row):
            table.setdefault(int(row["window"]), []).append([float(row[m]) for m in COMPARED])
    return np.array([np.mean(table[w], axis=0) for w in windows])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", required=True, choices=sorted(REGIMES))
    parser.add_argument("--tune-windows", type=int, nargs=2, default=(0, 200))
    parser.add_argument("--epsilons", type=float, nargs="+", default=list(EPSILONS))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-gru", action="store_true",
                        help="only run the heuristics; compare with GRU later "
                             "(analyze_heuristic_frontier)")
    args = parser.parse_args(argv)
    spec = REGIMES[args.regime]
    output = args.output or HERE / "results" / "diagnostics" / f"heuristic_frontier_{args.regime}"
    if (output / "research_2_frontier_protocol.json").exists():
        parser.error(f"{output} already contains results")
    output.mkdir(parents=True, exist_ok=True)
    blocks = {"tune": range(*args.tune_windows), "eval": range(*spec["windows"])}
    frozen = fit_research_1_interface()
    episodes = []
    for eps in args.epsilons:
        train_cfg, validation_cfg = stage2_config(0.2, eps, **spec["over"])
        for block, cfg in (("tune", train_cfg), ("eval", validation_cfg)):
            for arm, arm_spec in arms(spec["matched"]).items():
                arm_cfg = (replace(cfg, probe_budget=arm_spec["budget"])
                           if "budget" in arm_spec else cfg)
                for window in blocks[block]:
                    result = run_episode(arm_spec["make"](), arm_cfg, frozen, window,
                                         random_probe=arm_spec.get("random_probe", False),
                                         force_probe=arm_spec.get("force_probe", False),
                                         env_kwargs=arm_spec.get("env_kwargs"))
                    episodes.append({"block": block, "epsilon": eps, "arm": arm,
                                     "window": window, **result})
        print(f"{args.regime}: epsilon {eps} done", flush=True)

    names = list(arms(spec["matched"]))
    frontier, tuned = [], {}
    for arm in names:
        by_eps = {}
        for block in ("tune", "eval"):
            for eps in args.epsilons:
                rows = [e for e in episodes if e["block"] == block and e["arm"] == arm
                        and e["epsilon"] == eps]
                by_eps[(block, eps)] = {m: float(np.mean([e[m] for e in rows])) for m in METRICS}
                frontier.append({"arm": arm, "block": block, "epsilon": eps,
                                 **by_eps[(block, eps)]})
        tuned[arm] = max(args.epsilons, key=lambda e: (by_eps[("tune", e)]["ontime_rate_all"], -e))
        tuned[arm + "|best_on_eval"] = max(
            args.epsilons, key=lambda e: (by_eps[("eval", e)]["ontime_rate_all"], -e))
    write_csv(output / "research_2_frontier_episodes.csv", episodes)
    write_csv(output / "research_2_frontier_curve.csv", frontier)

    eval_windows = list(blocks["eval"])
    gru_rows = []
    for run in [] if args.skip_gru else sorted((HERE / "results" / spec["gru"] / "vis0.2").glob("gru_annealB_seed*")):
        gru_rows += [{**r, "window": r["workload_seed"]} for r in
                     read(run / "research_2_stage2_episodes.csv") if r["method"] == "GRU-PPO"]
    gru = (window_means(gru_rows, lambda r: True, eval_windows) if gru_rows
           else np.full((len(eval_windows), len(COMPARED)), np.nan))
    index = np.random.default_rng(20261023).integers(len(eval_windows),
                                                     size=(2000, len(eval_windows)))
    out = []
    for key, eps in tuned.items():
        arm = key.split("|")[0]
        rows = [e for e in episodes if e["block"] == "eval" and e["arm"] == arm
                and e["epsilon"] == eps]
        value = window_means(rows, lambda r: True, eval_windows)
        delta = gru - value
        boot = delta[index].mean(axis=1)
        for j, metric in enumerate(COMPARED):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            out.append({"arm": key, "epsilon": eps, "metric": metric,
                        "heuristic_mean": float(value[:, j].mean()),
                        "gru_mean": float(gru[:, j].mean()), "gru_minus_heuristic":
                        float(delta[:, j].mean()), "ci_low": float(lo), "ci_high": float(hi),
                        "n_windows": len(eval_windows)})
    write_csv(output / "research_2_frontier_vs_gru.csv", out)
    protocol = {
        "purpose": "tuned heuristic baselines; no training", "regime": args.regime,
        "epsilons": args.epsilons, "tune_windows": list(args.tune_windows),
        "eval_windows": list(spec["windows"]), "config_overrides": spec["over"],
        "selection": "epsilon maximising on-time rate on the tune (train-block) windows; "
                     "'|best_on_eval' picks it on the evaluation windows (optimistic bound)",
        "matched_probe_count": spec["matched"], "gru_models": spec["gru"],
        "test_block": "not used",
    }
    with (output / "research_2_frontier_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2)
    print(f"GRU on-time {gru[:, 0].mean():.4f}")
    for row in out:
        if row["metric"] == "ontime_rate_all":
            print(f"{row['arm']:40s} eps={row['epsilon']:<5} heur={row['heuristic_mean']:.4f} "
                  f"GRU-heur={row['gru_minus_heuristic']:+.4f} "
                  f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
