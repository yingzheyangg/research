"""Paired comparison of two stage-2 run families on the same windows (no training)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .compare_trained_vs_rules import METRICS, per_window, read
from .run_baseline_experiment import write_csv


def load(root, visibility, family):
    rows = []
    for run in sorted((Path(root) / f"vis{visibility}").glob(f"{family}_seed*")):
        rows += read(run / "research_2_stage2_episodes.csv")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True, help="stage-2 root of the first family")
    parser.add_argument("--right", type=Path, required=True, help="stage-2 root of the second")
    parser.add_argument("--visibility", default="0.2")
    parser.add_argument("--family", default="gru_annealB")
    parser.add_argument("--methods", nargs="+", default=["GRU-PPO", "GRU-PPO+fastest-node",
                                                         "GRU-PPO-no-probe"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    left, right = (load(r, args.visibility, args.family) for r in (args.left, args.right))
    windows = sorted({int(r["workload_seed"]) for r in left}
                     & {int(r["workload_seed"]) for r in right})
    index = np.random.default_rng(20261023).integers(len(windows), size=(2000, len(windows)))
    out = []
    for method in args.methods:
        a = per_window(left, "method", method, "workload_seed", windows)
        b = per_window(right, "method", method, "workload_seed", windows)
        delta = a - b
        boot = delta[index].mean(axis=1)
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            out.append({"method": method, "left": str(args.left.name), "right": str(args.right.name),
                        "metric": metric, "left_mean": float(a[:, j].mean()),
                        "right_mean": float(b[:, j].mean()), "delta": float(delta[:, j].mean()),
                        "ci_low": float(lo), "ci_high": float(hi), "n_windows": len(windows)})
    write_csv(args.output / "research_2_family_comparison.csv", out)
    for row in out:
        if row["metric"] in ("ontime_rate_all", "violation_rate_true", "probes"):
            print(f"{row['method']:22s} {row['metric']:20s} left={row['left_mean']:.4f} "
                  f"right={row['right_mean']:.4f} delta={row['delta']:+.4f} "
                  f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
