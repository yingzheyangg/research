"""Three-way downstream comparison for unknown, zero-fill and mean-fill."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import core, scenario as sc
from .run_research_1 import ENG_BOUNDS, Trial


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "publication" / "claim2_unknown_mean_zero_v1"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fill_view(X: np.ndarray, X_tr: np.ndarray, pub_tr: np.ndarray,
              public: np.ndarray, mode: str) -> np.ndarray:
    view = np.asarray(X, dtype=float).copy()
    if mode == "mean":
        view[~public] = np.nanmean(X_tr[pub_tr], axis=0)
    elif mode == "zero":
        view[~public] = 0.0
    else:
        raise ValueError(mode)
    return view


def choose(out: dict, X_view: np.ndarray, candidate_mask: np.ndarray,
           task: sc.Task) -> int:
    cand = core.feasible_mask(X_view, task, candidate_mask)
    if not np.any(cand):
        return -1
    theta = core.demand_anchor(task, out["ell"], out["u"], active=out["active"])
    m = core.match_score(X_view_normalized(out, X_view), theta, task,
                         out["active"], mode="asymmetric")
    utility = core.rank_utility(out["s"], m, task.beta)
    utility = np.where(cand & np.isfinite(utility), utility, -np.inf)
    return int(np.argmax(utility)) if np.isfinite(utility).any() else -1


def X_view_normalized(out: dict, X_view: np.ndarray) -> np.ndarray:
    """Normalize the exact observed view with the fitted frozen bounds."""
    return core.normalize(X_view, out["ell"], out["u"], active=out["active"])


def run(trials: int = 30, nodes: int = 300, tasks_per_trial: int = 300) -> list[dict]:
    ratios = (0.2, 0.4, 0.6, 0.8)
    modes = ("random", "attribute")
    rows: list[dict] = []
    for trial in range(trials):
        tr = Trial(170000 + trial, M=nodes, ratio=0.5, mask_mode="random",
                   heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=1,
                   j_eval=tasks_per_trial, j_task=tasks_per_trial, j_cal=80)
        X = tr.snap_te[0]
        tasks = sc.generate_tasks(tasks_per_trial,
                                  np.random.default_rng(180000 + trial),
                                  mix="mixed")
        true_times = sc.true_time_matrix(X, tasks)
        for mode_index, mode in enumerate(modes):
            for ratio_index, ratio in enumerate(ratios):
                mask_rng = np.random.default_rng(
                    190000 + trial * 10000 + mode_index * 1000 + ratio_index)
                public = sc.public_mask(tr.meta, mask_rng, ratio=ratio, mode=mode)
                pub_tr = np.tile(public, len(tr.snap_tr))
                all_nodes = np.ones(nodes, dtype=bool)

                policies = []
                unknown_pipe = core.Pipeline(
                    weight="game", missing="exclude", bounds="frozen",
                    ideal="frozen", given_bounds=ENG_BOUNDS)
                unknown_pipe.fit(tr.X_tr, pub_tr)
                policies.append(("unknown", unknown_pipe.score(X, public), X, public))

                for name, missing in (("zero", "zero_fill"), ("mean", "mean_impute")):
                    pipe = core.Pipeline(
                        weight="game", missing=missing, bounds="frozen",
                        ideal="frozen", given_bounds=ENG_BOUNDS)
                    pipe.fit(tr.X_tr, pub_tr)
                    view = fill_view(X, tr.X_tr, pub_tr, public, name)
                    policies.append((name, pipe.score(view, all_nodes), view, all_nodes))

                for method, out, view, candidates in policies:
                    ratios_valid: list[float] = []
                    hidden_selected = 0
                    invalid_selected = 0
                    no_selection = 0
                    oracle_hits = 0
                    selected_count = 0
                    for j, task in enumerate(tasks):
                        true_cand = core.feasible_mask(X, task, all_nodes)
                        if not np.any(true_cand):
                            continue
                        oracle = float(np.nanmin(true_times[true_cand, j]))
                        selected = choose(out, view, candidates, task)
                        if selected < 0:
                            no_selection += 1
                            continue
                        selected_count += 1
                        if not public[selected]:
                            hidden_selected += 1
                        valid = bool(true_cand[selected]) and np.isfinite(true_times[selected, j])
                        if not valid:
                            invalid_selected += 1
                            continue
                        ratio_value = float(true_times[selected, j] / oracle)
                        ratios_valid.append(ratio_value)
                        oracle_hits += int(ratio_value <= 1.0 + 1e-9)
                    n_tasks = max(len(tasks), 1)
                    rows.append({
                        "trial": trial, "mask": mode, "visible_ratio": ratio,
                        "method": method,
                        "valid_regret_ratio": float(np.mean(ratios_valid)) if ratios_valid else np.nan,
                        "valid_regret_p90": float(np.percentile(ratios_valid, 90)) if ratios_valid else np.nan,
                        "hidden_selected_rate": hidden_selected / n_tasks,
                        "hidden_selected_given_selection": hidden_selected / max(selected_count, 1),
                        "invalid_selection_rate": invalid_selected / n_tasks,
                        "no_selection_rate": no_selection / n_tasks,
                        "decision_failure_rate": (invalid_selected + no_selection) / n_tasks,
                        "oracle_hit_rate": oracle_hits / n_tasks,
                        "n_valid": len(ratios_valid), "n_tasks": len(tasks),
                    })
        print(f"claim2 three-way trial {trial + 1}/{trials}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--tasks", type=int, default=300)
    args = ap.parse_args()
    rows = run(args.trials, args.nodes, args.tasks)
    write_csv(OUT / "trial_results.csv", rows)
    meta = {
        "trials": args.trials, "nodes": args.nodes,
        "tasks_per_trial": args.tasks,
        "masks": ["random", "attribute"],
        "visible_ratios": [0.2, 0.4, 0.6, 0.8],
        "methods": ["unknown", "zero", "mean"],
        "rules": {
            "unknown": "hidden nodes excluded from candidate set",
            "zero": "hidden nodes admitted with zero indicators",
            "mean": "hidden nodes admitted with public-node raw indicator means",
        },
        "truth": "original hidden node matrix and true_time_matrix",
    }
    sha = hashlib.sha256((OUT / "trial_results.csv").read_bytes()).hexdigest()
    (OUT / "provenance.json").write_text(
        json.dumps({**meta, "trial_results_sha256": sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT / "trial_results.csv")


if __name__ == "__main__":
    main()
