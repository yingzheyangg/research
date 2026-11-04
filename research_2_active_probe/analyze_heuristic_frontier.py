"""Risk-matched and objective-tuned comparison of GRU with the heuristic frontier.

No training, no new episodes: reads ``run_heuristic_frontier`` output.  Two
comparisons per heuristic arm, both paired over evaluation windows:

* tuned on the training objective: epsilon minimising ``J0_service`` on the tune
  windows (the cost the GRU was trained on), then GRU minus heuristic at that
  epsilon;
* risk-matched: the heuristic's on-time rate interpolated along its epsilon
  frontier at the GRU's true violation rate, recomputed inside every bootstrap
  draw.  A single on-time maximiser is a loophole because rejecting a task and
  violating its deadline both count as not on time.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .compare_trained_vs_rules import read
from .run_baseline_experiment import write_csv
from .run_heuristic_frontier import COMPARED, REGIMES

HERE = Path(__file__).resolve().parent
OUT = ("ontime_rate_all", "J0_service", "violation_rate_true", "reject_rate")
SKIP = ("H-reveal-state", "H-fastest")


def per_window(rows, windows, key=lambda r: True):
    table = {}
    for row in rows:
        if key(row):
            table.setdefault(int(row["window"]), []).append([float(row[m]) for m in COMPARED])
    return np.array([np.mean(table[w], axis=0) for w in windows])


def main():
    result = []
    for regime, spec in REGIMES.items():
        folder = HERE / "results" / "diagnostics" / f"heuristic_frontier_{regime}"
        if not (folder / "research_2_frontier_protocol.json").exists():
            continue
        episodes = [{**r, "epsilon": float(r["epsilon"])} for r in
                    read(folder / "research_2_frontier_episodes.csv")]
        windows = list(range(*spec["windows"]))
        gru_rows = []
        for run in sorted((HERE / "results" / spec["gru"] / "vis0.2").glob("gru_annealB_seed*")):
            gru_rows += [{**r, "window": r["workload_seed"]} for r in
                         read(run / "research_2_stage2_episodes.csv") if r["method"] == "GRU-PPO"]
        gru = per_window(gru_rows, windows)
        index = np.random.default_rng(20261023).integers(len(windows),
                                                         size=(2000, len(windows)))
        epsilons = sorted({e["epsilon"] for e in episodes})
        arms = sorted({e["arm"] for e in episodes} - set(SKIP))
        j0, ontime, viol = COMPARED.index("J0_service"), 0, COMPARED.index("violation_rate_true")
        for arm in arms:
            tune = {eps: np.mean([float(e["J0_service"]) for e in episodes
                                  if e["block"] == "tune" and e["arm"] == arm
                                  and e["epsilon"] == eps]) for eps in epsilons}
            eps_j = min(epsilons, key=lambda e: (tune[e], e))
            sel = per_window([e for e in episodes if e["block"] == "eval" and e["arm"] == arm
                              and e["epsilon"] == eps_j], windows)
            delta = gru - sel
            boot = delta[index].mean(axis=1)
            for metric in OUT:
                j = COMPARED.index(metric)
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                result.append({"regime": regime, "arm": arm, "comparison": "tuned_on_J0_service",
                               "epsilon": eps_j, "metric": metric,
                               "heuristic_mean": float(sel[:, j].mean()),
                               "gru_mean": float(gru[:, j].mean()),
                               "gru_minus_heuristic": float(delta[:, j].mean()),
                               "ci_low": float(lo), "ci_high": float(hi)})
            curve = {eps: per_window([e for e in episodes if e["block"] == "eval"
                                      and e["arm"] == arm and e["epsilon"] == eps], windows)
                     for eps in epsilons}
            diffs, outside = [], 0
            for draw in index:
                points = sorted((curve[e][draw].mean(axis=0)[viol], curve[e][draw].mean(axis=0)[ontime])
                                for e in epsilons)
                xs, ys = zip(*points)
                target = gru[draw].mean(axis=0)[viol]
                outside += not (xs[0] <= target <= xs[-1])
                diffs.append(gru[draw].mean(axis=0)[ontime] - float(np.interp(target, xs, ys)))
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            result.append({"regime": regime, "arm": arm, "comparison": "risk_matched",
                           "epsilon": "", "metric": "ontime_rate_all", "heuristic_mean": "",
                           "gru_mean": float(gru[:, 0].mean()),
                           "gru_minus_heuristic": float(np.mean(diffs)), "ci_low": float(lo),
                           "ci_high": float(hi), "outside_range_share": outside / len(index)})
    write_csv(HERE / "results" / "diagnostics" / "heuristic_frontier_summary.csv", result)
    for r in result:
        if r["metric"] == "ontime_rate_all":
            print(f"{r['regime']:11s} {r['arm']:34s} {r['comparison']:20s} eps={str(r['epsilon']):<5} "
                  f"GRU-heur={r['gru_minus_heuristic']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
