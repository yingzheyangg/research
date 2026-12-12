# -*- coding: utf-8 -*-
"""Verify real routing comparisons after fixing shared-bottleneck capacity conservation in sim.py."""
from __future__ import annotations

from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .network import Config, build_beliefs, generate_episode
from .sim import evaluate, route_episode

OUT = Path(__file__).parent / "results" / "conservation_fix_check"
BASE = Config(visibility=0.7, flows_per_step=18, k_paths=4)
STRESS = replace(BASE, bg_link_jitter=0.3, load_persistence=0.95, bg_sigma=0.2)

SCENARIOS = {
    "regular": BASE,
    "stress": STRESS,
    "limited": replace(STRESS, visibility=0.2),
    "abilene_stress": replace(STRESS, topology="Abilene", domains=3, flows_per_step=6.16, bits_scale=0.8556),
}
METHODS = (
    "shortest", "sp-robust", "ecmp",
    "prior-only", "zero-fill", "belief-mean", "robust", "optimal", "oracle",
)
OBJECTIVES = ("maxutil", "sqload")


def run_job(job):
    scenario, objective, seed = job
    cfg = replace(SCENARIOS[scenario], objective=objective)
    ep = generate_episode(seed, cfg)
    beliefs = build_beliefs(ep, seed)
    rows = []
    for method in METHODS:
        plans = route_episode(ep, method, beliefs, cfg)
        res = evaluate(ep, plans, cfg)
        rows.append({
            "scenario": scenario,
            "objective": objective,
            "seed": seed,
            "method": method,
            **res,
        })
    return rows


def paired_ci(df: pd.DataFrame, m_a: str, m_b: str, metric: str, seed: int = 20261212):
    a = df[df["method"] == m_a].sort_values("seed")[metric].to_numpy(float)
    b = df[df["method"] == m_b].sort_values("seed")[metric].to_numpy(float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(d), size=(5000, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (sc, obj, seed)
        for sc in SCENARIOS
        for obj in OBJECTIVES
        for seed in range(1500, 1516)
    ]
    with Pool(6) as pool:
        rows = [r for batch in pool.imap_unordered(run_job, jobs) for r in batch]
    df = pd.DataFrame(rows).sort_values(["objective", "scenario", "seed", "method"])
    df.to_csv(OUT / "episodes.csv", index=False)

    print("=== SUMMARY MEANS (16 seeds: 1500-1515, K=4) ===")
    for obj in OBJECTIVES:
        print(f"\n--- Objective: {obj} ---")
        sub_obj = df[df["objective"] == obj]
        piv_p95 = sub_obj.pivot_table(index="method", columns="scenario", values="ratio_p95", aggfunc="mean").reindex(METHODS)
        piv_viol = (sub_obj.pivot_table(index="method", columns="scenario", values="viol", aggfunc="mean") * 100.0).reindex(METHODS)
        print("[ratio_p95]")
        print(piv_p95[["regular", "stress", "limited", "abilene_stress"]].round(4).to_string())
        print("\n[viol (%)]")
        print(piv_viol[["regular", "stress", "limited", "abilene_stress"]].round(2).to_string())

        print(f"\n[Paired diffs on ratio_p95 ({obj}), negative = first method better]")
        pairs = [
            ("robust", "sp-robust"),
            ("robust", "ecmp"),
            ("robust", "belief-mean"),
            ("belief-mean", "prior-only"),
            ("optimal", "belief-mean"),
            ("robust", "oracle"),
        ]
        for sc in ("regular", "stress", "limited", "abilene_stress"):
            sub_sc = sub_obj[sub_obj["scenario"] == sc]
            parts = []
            for a, b in pairs:
                m, lo, hi = paired_ci(sub_sc, a, b, "ratio_p95")
                sig = "*" if (hi < 0 or lo > 0) else ""
                parts.append(f"{a}-{b}: {m:+.3f}[{lo:+.3f},{hi:+.3f}]{sig}")
            print(f"  {sc:14s} | " + " | ".join(parts[:3]))
            print(f"  {'':14s} | " + " | ".join(parts[3:]))


if __name__ == "__main__":
    main()
