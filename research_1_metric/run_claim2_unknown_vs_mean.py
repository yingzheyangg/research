"""Downstream confirmation of unknown-state versus mean imputation.

The experiment gives the two missingness semantics different, explicit
decision rules:

* unknown: hidden nodes remain unavailable to the scheduler;
* mean: hidden nodes are admitted with public-node mean indicators.

The physical node matrix and task stream are shared.  Evaluation uses the
unobserved true matrix, so an imputed hidden node can be selected and then be
penalized when its true completion time is revealed.
"""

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
OUT = HERE / "results" / "publication" / "claim2_unknown_vs_mean_v1"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mask_for(meta: dict, rng: np.random.Generator, ratio: float, mode: str) -> np.ndarray:
    """Use the existing MCAR/random and attribute-biased mechanisms."""
    return sc.public_mask(meta, rng, ratio=ratio, mode=mode)


def mean_observed_view(X: np.ndarray, X_tr: np.ndarray, pub_tr: np.ndarray,
                       public: np.ndarray) -> np.ndarray:
    """Return the raw test view used by the mean-imputation policy."""
    mean_raw = np.nanmean(X_tr[pub_tr], axis=0)
    view = np.asarray(X, dtype=float).copy()
    view[~public] = mean_raw
    return view


def choose(out: dict, X_view: np.ndarray, candidate_mask: np.ndarray,
           task: sc.Task) -> int:
    """Select one node using the same utility rule as the thesis method."""
    cand = core.feasible_mask(X_view, task, candidate_mask)
    if not np.any(cand):
        return -1
    theta = core.demand_anchor(task, out["ell"], out["u"], active=out["active"])
    m = core.match_score(out["Z"], theta, task, out["active"], mode="asymmetric")
    utility = core.rank_utility(out["s"], m, task.beta)
    utility = np.where(cand & np.isfinite(utility), utility, -np.inf)
    if not np.isfinite(utility).any():
        return -1
    return int(np.argmax(utility))


def run(trials: int = 30, nodes: int = 300, tasks_per_trial: int = 300) -> list[dict]:
    ratios = (0.2, 0.4, 0.6, 0.8)
    modes = ("random", "attribute")
    rows: list[dict] = []
    for trial in range(trials):
        # One shared node population and task stream per trial.  Masks are
        # changed within the same trial so the comparison is paired.
        tr = Trial(140000 + trial, M=nodes, ratio=0.5, mask_mode="random",
                   heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=1,
                   j_eval=tasks_per_trial, j_task=tasks_per_trial, j_cal=80)
        X = tr.snap_te[0]
        tasks = sc.generate_tasks(tasks_per_trial,
                                  np.random.default_rng(150000 + trial),
                                  mix="mixed")
        true_times = sc.true_time_matrix(X, tasks)
        for mode_index, mode in enumerate(modes):
            for ratio_index, ratio in enumerate(ratios):
                mask_rng = np.random.default_rng(
                    160000 + trial * 10000 + mode_index * 1000 + ratio_index)
                public = mask_for(tr.meta, mask_rng, ratio, mode)
                pub_tr = np.tile(public, len(tr.snap_tr))

                unknown_pipe = core.Pipeline(
                    weight="game", missing="exclude", bounds="frozen",
                    ideal="frozen", given_bounds=ENG_BOUNDS)
                unknown_pipe.fit(tr.X_tr, pub_tr)
                unknown_out = unknown_pipe.score(X, public)

                mean_pipe = core.Pipeline(
                    weight="game", missing="mean_impute", bounds="frozen",
                    ideal="frozen", given_bounds=ENG_BOUNDS)
                mean_pipe.fit(tr.X_tr, pub_tr)
                mean_view = mean_observed_view(X, tr.X_tr, pub_tr, public)
                # All nodes are candidates for the mean policy.  Hidden nodes
                # carry only imputed values in mean_view, while true_times is
                # always computed from the original hidden resources.
                mean_out = mean_pipe.score(mean_view,
                                           np.ones(nodes, dtype=bool))

                for method, out, view, candidates in (
                    ("unknown", unknown_out, X, public),
                    ("mean", mean_out, mean_view, np.ones(nodes, dtype=bool)),
                ):
                    ratios_valid: list[float] = []
                    hidden_selected = 0
                    invalid_selected = 0
                    no_selection = 0
                    oracle_hits = 0
                    selected_count = 0
                    for j, task in enumerate(tasks):
                        true_cand = core.feasible_mask(
                            X, task, np.ones(nodes, dtype=bool))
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
                        "trial": trial,
                        "mask": mode,
                        "visible_ratio": ratio,
                        "method": method,
                        "valid_regret_ratio": float(np.mean(ratios_valid))
                        if ratios_valid else np.nan,
                        "valid_regret_p90": float(np.percentile(ratios_valid, 90))
                        if ratios_valid else np.nan,
                        "hidden_selected_rate": hidden_selected / n_tasks,
                        "hidden_selected_given_selection": hidden_selected / max(selected_count, 1),
                        "invalid_selection_rate": invalid_selected / n_tasks,
                        "no_selection_rate": no_selection / n_tasks,
                        "decision_failure_rate": (invalid_selected + no_selection) / n_tasks,
                        "oracle_hit_rate": oracle_hits / n_tasks,
                        "n_valid": len(ratios_valid),
                        "n_tasks": len(tasks),
                    })
        print(f"claim2 trial {trial + 1}/{trials}", flush=True)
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
        "trials": args.trials,
        "nodes": args.nodes,
        "tasks_per_trial": args.tasks,
        "masks": ["random", "attribute"],
        "visible_ratios": [0.2, 0.4, 0.6, 0.8],
        "methods": ["unknown", "mean"],
        "unknown_rule": "hidden nodes excluded from candidate set",
        "mean_rule": "hidden nodes admitted with public-node raw indicator means",
        "truth": "original hidden node matrix and true_time_matrix",
    }
    (OUT / "provenance.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    sha = hashlib.sha256((OUT / "trial_results.csv").read_bytes()).hexdigest()
    (OUT / "provenance.json").write_text(
        json.dumps({**meta, "trial_results_sha256": sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT / "trial_results.csv")


if __name__ == "__main__":
    main()
