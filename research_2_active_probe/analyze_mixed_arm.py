"""Paired comparison of learned controllers and their fastest-node hybrids.

No training.  For every stage-2 run family, the three model seeds are averaged
per validation window and compared with the matched baseline (belief-fastest
rule plus a random probe on every step, same budget) on the same windows.
Reports GRU, GRU+fastest-node, and the hybrid-minus-GRU difference.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .run_baseline_experiment import write_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "stage2"
METRICS = ("ontime_rate_all", "J0_service", "violation_rate_true", "CVaR_task_all")
BASELINE = "H-min-predicted-finish+random-probe-12"
FAMILIES = {"gru": ("GRU-PPO", "GRU-PPO+fastest-node"),
            "gru_annealA": ("GRU-PPO", "GRU-PPO+fastest-node"),
            "gru_annealB": ("GRU-PPO", "GRU-PPO+fastest-node"),
            "ff": ("FF-PPO", "FF-PPO+fastest-node")}


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def per_window(rows, method, windows):
    out = {}
    for row in rows:
        if row["method"] == method:
            out.setdefault(int(row["workload_seed"]), []).append(
                [float(row[m]) for m in METRICS])
    return np.array([np.mean(out[w], axis=0) for w in windows])


def interval(delta, index):
    boot = delta[index].mean(axis=1)
    return [np.quantile(boot[:, j], [0.025, 0.975]) for j in range(delta.shape[1])]


def main():
    out = []
    for vis in ("0.1", "0.2"):
        base_rows = read(ROOT / f"vis{vis}" / "heuristics"
                         / "research_2_stage2_heuristic_random_probe.csv")
        windows = sorted({int(r["workload_seed"]) for r in base_rows})
        baseline = per_window(base_rows, BASELINE, windows)
        index = np.random.default_rng(20261023).integers(len(windows),
                                                         size=(2000, len(windows)))
        for family, (plain, hybrid) in FAMILIES.items():
            rows = []
            for run in sorted((ROOT / f"vis{vis}").glob(f"{family}_seed*")):
                rows += read(run / "research_2_stage2_episodes.csv")
            if not rows:
                continue
            arms = {plain: per_window(rows, plain, windows),
                    hybrid: per_window(rows, hybrid, windows)}
            for name, delta in ((f"{plain} - baseline", arms[plain] - baseline),
                                (f"{hybrid} - baseline", arms[hybrid] - baseline),
                                (f"{hybrid} - {plain}", arms[hybrid] - arms[plain])):
                for j, (lo, hi) in enumerate(interval(delta, index)):
                    out.append({"visibility": vis, "family": family, "comparison": name,
                                "metric": METRICS[j], "delta": float(delta[:, j].mean()),
                                "ci_low": float(lo), "ci_high": float(hi),
                                "n_windows": len(windows)})
    target = HERE / "results" / "diagnostics" / "mixed_arm_vs_matched_baseline"
    write_csv(target / "research_2_mixed_arm_paired.csv", out)
    for row in out:
        if row["metric"] == "ontime_rate_all":
            print(f"vis{row['visibility']} {row['family']:12s} {row['comparison']:42s} "
                  f"{row['delta']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")
    print(f"Artifacts: {target}")


if __name__ == "__main__":
    main()
