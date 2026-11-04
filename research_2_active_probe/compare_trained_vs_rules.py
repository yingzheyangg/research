"""Paired comparison of trained controllers with hand-written rules.

No training.  Trained-controller episodes (``run_stage2`` output) and rule
episodes (``run_node_headroom`` output) are matched by window; model seeds are
averaged per window and differences are bootstrapped over windows.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .run_baseline_experiment import write_csv

HERE = Path(__file__).resolve().parent
METRICS = ("ontime_rate_all", "J0_service", "violation_rate_true", "CVaR_task_all",
           "reject_rate", "probes")
TRAINED = ("GRU-PPO", "GRU-PPO+fastest-node", "GRU-PPO-no-probe")
RULES = ("H-fastest+random-probe", "H-probe-ahead", "H-probe-then-place-k2+ahead",
         "H-fastest+reveal-state")


def read(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def per_window(rows, key, name, window_key, windows):
    table = {}
    for row in rows:
        if row[key] == name:
            table.setdefault(int(row[window_key]), []).append([float(row[m]) for m in METRICS])
    return np.array([np.mean(table[w], axis=0) for w in windows])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2-root", type=Path, required=True)
    parser.add_argument("--rules-dir", type=Path, required=True)
    parser.add_argument("--visibility", default="0.2")
    parser.add_argument("--family", default="gru_annealB")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    trained_rows = []
    runs = sorted((args.stage2_root / f"vis{args.visibility}").glob(f"{args.family}_seed*"))
    for run in runs:
        trained_rows += read(run / "research_2_stage2_episodes.csv")
    rule_rows = read(args.rules_dir / "research_2_node_headroom_episodes.csv")
    windows = sorted({int(r["workload_seed"]) for r in trained_rows}
                     & {int(r["window"]) for r in rule_rows})
    index = np.random.default_rng(20261023).integers(len(windows), size=(2000, len(windows)))
    trained = {m: per_window(trained_rows, "method", m, "workload_seed", windows)
               for m in TRAINED if any(r["method"] == m for r in trained_rows)}
    rules = {m: per_window(rule_rows, "arm", m, "window", windows) for m in RULES}
    out = []
    for name, value in trained.items():
        for rule, reference in rules.items():
            delta = value - reference
            boot = delta[index].mean(axis=1)
            for j, metric in enumerate(METRICS):
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                out.append({"arm": name, "reference": rule, "metric": metric,
                            "delta": float(delta[:, j].mean()), "ci_low": float(lo),
                            "ci_high": float(hi), "n_windows": len(windows),
                            "n_models": len(runs)})
    write_csv(args.output / "research_2_trained_vs_rules.csv", out)
    for name, value in {**trained, **rules}.items():
        print(f"{name:30s} ontime={value[:, 0].mean():.4f} viol={value[:, 2].mean():.4f} "
              f"probes={value[:, 5].mean():.1f}")
    for row in out:
        if row["metric"] == "ontime_rate_all":
            print(f"{row['arm']:24s} - {row['reference']:30s} {row['delta']:+.4f} "
                  f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
