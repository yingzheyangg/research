"""Local-observation confirmation of game weighting.

This is the local-sensing counterpart of claim3_game_stress_v1.  The node
population and task stress scenario are unchanged, but an attribute-biased
public mask is fixed at 40% visibility.  Every weighting method is fitted only
on public training records and selects only from public feasible nodes.  The
oracle denominator is therefore the fastest feasible *visible* node.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import core, scenario as sc, stats as st
from .run_research_1 import ENG_BOUNDS, perturb
from .run_research_1_claim3_factorial import balanced_tasks
from .run_research_1_revised import SUITES

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "publication" / "claim3_game_stress_local_v2"
METHODS = ("entropy", "critic", "game_raw", "mean_combine", "equal")
BASE = {"entropy": "entropy", "critic": "critic", "game_raw": "game",
        "mean_combine": "mean_combine", "equal": "equal"}
SCENARIO = {
    "name": "高异质低冗余CPU主导混合任务",
    "sigma_profile": "uniform", "heterogeneity": 1.5, "redundancy": 0.0,
    "archetype_probs": [0.12, 0.08, 0.45, 0.07, 0.27],
    "task_mix": "balanced", "visibility_ratio": 0.4,
    "visibility_mode": "attribute",
}


def cvar(values: np.ndarray, level: float = .9) -> float:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    if not len(v): return np.nan
    mass = len(v) * (1 - level); whole = int(np.floor(mass)); frac = mass - whole
    total = v[:whole].sum()
    if frac and whole < len(v): total += frac * v[whole]
    return float(total / mass)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def evaluate(X, public, tasks, weights):
    active = np.ones(core.K, dtype=bool)
    Z = core.normalize(X, *ENG_BOUNDS, active=active)
    T = sc.true_time_matrix(X, tasks)
    task_rows, summaries = [], []
    for method, weight in weights.items():
        scores = core.topsis(Z, weight, active, ideal="frozen", distance="linear")
        regrets = []
        for j, task in enumerate(tasks):
            cand = core.feasible_mask(X, task, public)
            if not np.any(cand): continue
            best = float(np.min(T[cand, j]))
            utility = np.where(cand & np.isfinite(scores), scores, -np.inf)
            selected = int(np.argmax(utility)); ratio = float(T[selected, j] / best)
            regret = ratio - 1.0; regrets.append(regret)
            task_rows.append({"method": method, "task": j, "profile": task.profile,
                              "regret": regret, "R_T": ratio,
                              "selected_time": float(T[selected, j]), "best_time": best})
        rv = np.asarray(regrets, dtype=float)
        summaries.append({"method": method, "mean_regret": float(rv.mean()),
                          "mean_R_T": float((1 + rv).mean()),
                          "p90_R_T": float(1 + np.quantile(rv, .9)),
                          "cvar90_R_T": float(1 + cvar(rv)),
                          "valid_tasks": int(rv.size)})
    return task_rows, summaries


def run(trials=30, nodes=300, tasks_per_suite=100):
    task_rows, trial_rows, weight_rows, vis_rows = [], [], [], []
    for trial in range(trials):
        seed = 280000 + trial; rng = np.random.default_rng(seed)
        X_base, meta = sc.generate_nodes(
            nodes, rng, heterogeneity=SCENARIO["heterogeneity"],
            redundancy=SCENARIO["redundancy"], sigma_profile=SCENARIO["sigma_profile"],
            archetype_probs=np.asarray(SCENARIO["archetype_probs"], dtype=float))
        public = sc.public_mask(meta, np.random.default_rng(seed + 50),
                                ratio=SCENARIO["visibility_ratio"],
                                mode=SCENARIO["visibility_mode"])
        train = [perturb(X_base, np.random.default_rng(seed + 1000 + k)) for k in range(8)]
        X_train = np.vstack(train); public_train = np.tile(public, len(train))
        Z_train = core.normalize(X_train, *ENG_BOUNDS)[public_train]
        active = np.ones(core.K, dtype=bool)
        weights = {m: core.compute_weights(Z_train, active, impl)[0]
                   for m, impl in BASE.items()}
        alpha, game_weight = core.game_combine([weights["entropy"], weights["critic"]])
        weights["game_raw"] = game_weight
        tasks = balanced_tasks(tasks_per_suite * len(SUITES), seed + 2000)
        X_test = perturb(X_base, np.random.default_rng(seed + 3000))
        rows, summaries = evaluate(X_test, public, tasks, weights)
        task_rows.extend({"trial": trial, **r} for r in rows)
        trial_rows.extend({"trial": trial, **r} for r in summaries)
        vis_rows.append({"trial": trial, "public_ratio": float(public.mean()),
                         "public_count": int(public.sum()),
                         "public_mean_size": float(meta["size"][public].mean()),
                         "hidden_mean_size": float(meta["size"][~public].mean())})
        for method in METHODS:
            weight_rows.append({"trial": trial, "method": method,
                                "alpha_E": float(alpha[0]) if method == "game_raw" else np.nan,
                                "alpha_C": float(alpha[1]) if method == "game_raw" else np.nan,
                                **{f"w_{name}": float(v)
                                   for name, v in zip(sc.INDICATORS, weights[method])}})
        print(f"local game stress trial {trial + 1}/{trials}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "task_rows.csv", task_rows); write_csv(OUT / "trial_summary.csv", trial_rows)
    write_csv(OUT / "weights.csv", weight_rows); write_csv(OUT / "visibility.csv", vis_rows)
    frame = pd.DataFrame(trial_rows); stats_rows = []
    for metric in ("mean_R_T", "p90_R_T", "cvar90_R_T"):
        wide = frame.pivot(index="trial", columns="method", values=metric)
        for baseline in ("entropy", "critic", "mean_combine", "equal"):
            result = st.paired_summary(wide["game_raw"].to_numpy(), wide[baseline].to_numpy(),
                                       rng=290000 + len(stats_rows), higher_is_better=False)
            stats_rows.append({"metric": metric, "baseline": baseline, **result})
    stats = pd.DataFrame(stats_rows)
    for metric, q in stats.groupby("metric", sort=False):
        adj = st.holm([float(x) for x in q.p.to_numpy()])
        stats.loc[q.index, "p_holm"] = [x["p_adj"] for x in adj]
    stats.to_csv(OUT / "statistics.csv", index=False)
    sha = hashlib.sha256((OUT / "trial_summary.csv").read_bytes()).hexdigest()
    (OUT / "protocol.json").write_text(json.dumps({**SCENARIO, "trials": trials,
        "nodes": nodes, "tasks_per_suite": tasks_per_suite,
        "candidate_set": "public feasible nodes",
        "oracle": "fastest feasible public node",
        "unknown_handling": "hidden nodes excluded for all weighting methods",
        "trial_summary_sha256": sha}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT / "trial_summary.csv")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--nodes", type=int, default=300); ap.add_argument("--tasks-per-suite", type=int, default=100)
    a = ap.parse_args(); run(a.trials, a.nodes, a.tasks_per_suite)


if __name__ == "__main__": main()
