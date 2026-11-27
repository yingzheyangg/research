"""Confirmatory stress scenario for the independent value of game weighting.

The scenario is fixed before evaluation: a highly heterogeneous, CPU-dominant
fleet with a small number of accelerator/storage nodes and mixed workloads.
Entropy weighting is sensitive to extreme dispersion, CRITIC emphasizes
conflict/dispersion, while the game combination can balance the two signals.
The selector is score-only and all methods use the same full candidate set, so
the comparison isolates weighting rather than demand matching or an EFT oracle.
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
OUT = HERE / "results" / "publication" / "claim3_game_stress_v1"
METHODS = ("entropy", "critic", "game_raw", "mean_combine", "equal")
BASE = {"entropy": "entropy", "critic": "critic", "game_raw": "game",
        "mean_combine": "mean_combine", "equal": "equal"}
LABELS = {"entropy": "熵权", "critic": "CRITIC", "game_raw": "原始博弈",
          "mean_combine": "算术平均", "equal": "等权"}

# Fixed before generating the confirmation trials.
SCENARIO = {
    "name": "高异质低冗余CPU主导混合任务",
    "sigma_profile": "uniform",
    "heterogeneity": 2.5,
    "redundancy": 0.0,
    "archetype_probs": [0.82, 0.01, 0.02, 0.07, 0.08],
    "task_mix": "balanced",
}


def cvar(values: np.ndarray, level: float = .9) -> float:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    if not len(v):
        return np.nan
    mass = len(v) * (1 - level)
    whole = int(np.floor(mass))
    fraction = mass - whole
    total = v[:whole].sum()
    if fraction and whole < len(v):
        total += fraction * v[whole]
    return float(total / mass)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def evaluate(X: np.ndarray, tasks: list[sc.Task], weights: dict[str, np.ndarray]) -> tuple[list[dict], list[dict]]:
    active = np.ones(core.K, dtype=bool)
    Z = core.normalize(X, *ENG_BOUNDS, active=active)
    T = sc.true_time_matrix(X, tasks)
    all_nodes = np.ones(X.shape[0], dtype=bool)
    task_rows: list[dict] = []
    summary: list[dict] = []
    for method in METHODS:
        scores = core.topsis(Z, weights[method], active, ideal="frozen", distance="linear")
        regrets = []
        for j, task in enumerate(tasks):
            cand = core.feasible_mask(X, task, all_nodes)
            if not np.any(cand):
                continue
            best = float(np.min(T[cand, j]))
            utility = np.where(cand & np.isfinite(scores), scores, -np.inf)
            selected = int(np.argmax(utility))
            ratio = float(T[selected, j] / best)
            regret = ratio - 1.0
            regrets.append(regret)
            task_rows.append({"method": method, "task": j, "profile": task.profile,
                              "regret": regret, "R_T": ratio,
                              "selected_time": float(T[selected, j]),
                              "best_time": best})
        rv = np.asarray(regrets, dtype=float)
        summary.append({"method": method, "mean_regret": float(rv.mean()),
                        "mean_R_T": float((1 + rv).mean()),
                        "p90_R_T": float(1 + np.quantile(rv, .9)),
                        "cvar90_R_T": float(1 + cvar(rv)),
                        "valid_tasks": int(rv.size)})
    return task_rows, summary


def run(trials: int = 30, nodes: int = 300, tasks_per_suite: int = 100) -> None:
    task_rows: list[dict] = []
    trial_rows: list[dict] = []
    weight_rows: list[dict] = []
    for trial in range(trials):
        seed = 240000 + trial
        rng = np.random.default_rng(seed)
        X_base, meta = sc.generate_nodes(
            nodes, rng, heterogeneity=SCENARIO["heterogeneity"],
            redundancy=SCENARIO["redundancy"],
            sigma_profile=SCENARIO["sigma_profile"],
            archetype_probs=np.asarray(SCENARIO["archetype_probs"], dtype=float))
        train = [perturb(X_base, np.random.default_rng(seed + 1000 + k))
                 for k in range(8)]
        Z_train = core.normalize(np.vstack(train), *ENG_BOUNDS)
        active = np.ones(core.K, dtype=bool)
        weights = {m: core.compute_weights(Z_train, active, impl)[0]
                   for m, impl in BASE.items()}
        alpha, game_weight = core.game_combine([weights["entropy"], weights["critic"]])
        weights["game_raw"] = game_weight
        tasks = balanced_tasks(tasks_per_suite * len(SUITES), seed + 2000)
        X_test = perturb(X_base, np.random.default_rng(seed + 3000))
        rows, summaries = evaluate(X_test, tasks, weights)
        task_rows.extend({"trial": trial, **r} for r in rows)
        trial_rows.extend({"trial": trial, **r} for r in summaries)
        for method in METHODS:
            weight_rows.append({"trial": trial, "method": method,
                                "alpha_E": float(alpha[0]) if method == "game_raw" else np.nan,
                                "alpha_C": float(alpha[1]) if method == "game_raw" else np.nan,
                                **{f"w_{name}": float(v)
                                   for name, v in zip(sc.INDICATORS, weights[method])}})
        print(f"game stress trial {trial + 1}/{trials}", flush=True)

    write_csv(OUT / "task_rows.csv", task_rows)
    write_csv(OUT / "trial_summary.csv", trial_rows)
    write_csv(OUT / "weights.csv", weight_rows)

    frame = pd.DataFrame(trial_rows)
    stats_rows = []
    for metric in ("mean_R_T", "p90_R_T", "cvar90_R_T"):
        wide = frame.pivot(index="trial", columns="method", values=metric)
        for baseline in ("entropy", "critic", "mean_combine", "equal"):
            result = st.paired_summary(wide["game_raw"].to_numpy(),
                                       wide[baseline].to_numpy(),
                                       rng=260000 + len(stats_rows),
                                       higher_is_better=False)
            stats_rows.append({"metric": metric, "baseline": baseline, **result})
    stats = pd.DataFrame(stats_rows)
    # Holm correction within each metric family.
    for metric, q in stats.groupby("metric", sort=False):
        adj = st.holm([float(x) for x in q.p.to_numpy()])
        stats.loc[q.index, "p_holm"] = [x["p_adj"] for x in adj]
    stats.to_csv(OUT / "statistics.csv", index=False)

    protocol = {**SCENARIO, "trials": trials, "nodes": nodes,
                "tasks_per_suite": tasks_per_suite, "task_suites": list(SUITES),
                "selector": "score_only", "candidate_set": "all true feasible nodes",
                "primary_truth": "scenario.true_time_matrix", "formula_unchanged": True}
    sha = hashlib.sha256((OUT / "trial_summary.csv").read_bytes()).hexdigest()
    (OUT / "protocol.json").write_text(json.dumps({**protocol,
        "trial_summary_sha256": sha}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT / "trial_summary.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--tasks-per-suite", type=int, default=100)
    args = ap.parse_args()
    run(args.trials, args.nodes, args.tasks_per_suite)


if __name__ == "__main__":
    main()
