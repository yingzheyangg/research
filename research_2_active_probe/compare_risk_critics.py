"""Aggregate matched scalar/quantile/tail-replay risk-critic experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODES = ("scalar", "quantile", "quantile-replay")


def upper_cvar(values, alpha=0.8):
    values = np.asarray(values, dtype=float)
    ordered = np.sort(values)
    tail_mass = max((1.0 - alpha) * len(ordered), 1.0)
    full = int(np.floor(tail_mass))
    fraction = tail_mass - full
    total = float(ordered[-full:].sum()) if full else 0.0
    if fraction > 1e-12 and full < len(ordered):
        total += fraction * float(ordered[-full - 1])
    return total / tail_mass


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 198, 295])
    args = parser.parse_args(argv)

    rows = []
    for mode in MODES:
        for seed in args.seeds:
            directory = args.root / mode / f"seed{seed}"
            summary = json.loads(
                (directory / "research_2_gru_long_summary.json").read_text(encoding="utf-8")
            )
            test_rows = list(csv.DictReader(
                (directory / "research_2_gru_long_test.csv").open(encoding="utf-8")
            ))
            values = lambda key: np.array([float(row[key]) for row in test_rows])
            rows.append({
                "risk_mode": mode,
                "model_seed": seed,
                "env_steps": summary["total_env_steps"],
                "best_update": summary["best_update"],
                "test_J0": float(values("J0").mean()),
                "test_violation_rate": float(values("violation_rate").mean()),
                "test_reject_rate": float(values("reject_rate").mean()),
                "test_mean_V_ep": float(values("V_ep").mean()),
                "test_CVaR": upper_cvar(values("V_ep")),
                "test_belief_mae": float(values("belief_mae").mean()),
                "cvar_limit": summary["cvar_limit"],
                "test_feasible": int(upper_cvar(values("V_ep")) <= summary["cvar_limit"]),
            })

    output = args.root / "research_2_risk_critic_comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("risk critic              J0       violation    mean V_ep    CVaR       reject")
    for mode in MODES:
        selected = [row for row in rows if row["risk_mode"] == mode]
        mean = lambda key: np.mean([row[key] for row in selected])
        print(f"{mode:<24} {mean('test_J0'):>7.3f}   {mean('test_violation_rate'):>8.4f}"
              f"   {mean('test_mean_V_ep'):>8.3f}   {mean('test_CVaR'):>8.3f}"
              f"   {mean('test_reject_rate'):>7.4f}")
    print(f"rows={len(rows)} -> {output}")


if __name__ == "__main__":
    main()
