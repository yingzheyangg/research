"""Scientific validation protocol for Research 1.

This runner adds outcome-based validation on top of the existing mechanism
experiments.  It deliberately keeps calibration, validation, and test data
separate: dimension budgets and learned weights are fitted on ``snap_tr``;
all reported task metrics use fresh benchmark tasks on ``snap_te``.

Outputs are written to ``results/scientific/`` and are intended to be plotted
by ``plot_research_1_scientific.py``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import core
from . import scenario as sc
from .run_research_1 import ENG_BOUNDS, Trial
from .run_research_1_revised import calibrate_dimensions, dimension_output, workload_tasks


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "archive" / "scientific"

DIMENSION_ARMS = ("C-only", "C+N", "C+S", "C+N+S")
WEIGHT_ARMS = ("equal", "entropy", "critic", "game")
ALL_ARMS = DIMENSION_ARMS + WEIGHT_ARMS
SUITES = ("cpu", "gpu", "npu", "network", "storage", "mixed")


def write_csv(name: str, rows: list[dict]) -> Path:
    if not rows:
        raise ValueError(f"no rows for {name}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_outputs(tr: Trial, record: core.CalibRecords) -> dict:
    """Fit all methods on training records and return test scoring outputs."""
    X_te, public = tr.snap_te[0], tr.pub
    outputs: dict = {}
    # All four dimension arms use the same calibration tasks and training
    # snapshot. Compute their true-time matrix once instead of four times.
    dimension_times = sc.true_time_matrix(tr.snap_tr[0], tr.tasks_cal)
    for arm in DIMENSION_ARMS:
        dims = {
            "C-only": ("C",),
            "C+N": ("C", "N"),
            "C+S": ("C", "S"),
            "C+N+S": ("C", "N", "S"),
        }[arm]
        profile = calibrate_dimensions(
            tr.snap_tr[0], public, tr.tasks_cal, dims, times=dimension_times)
        outputs[arm] = dimension_output(X_te, public, dims, profile)
    for arm in WEIGHT_ARMS:
        pipe = core.Pipeline(
            weight=arm, missing="exclude", bounds="frozen", ideal="frozen",
            given_bounds=ENG_BOUNDS, calib=record, label=arm,
        ).fit(tr.X_tr, tr.pub_tr)
        outputs[arm] = pipe.score(X_te, public)
    return outputs


def task_metrics(out: dict, X: np.ndarray, public: np.ndarray, tasks: tuple,
                 times: np.ndarray, trial: int, suite: str, arm: str) -> list[dict]:
    rows = []
    for j, task in enumerate(tasks):
        chosen, candidate, match = core.select_node(
            out, X, public, task, rule="utility", match_mode="asymmetric"
        )
        ids = np.flatnonzero(candidate & np.isfinite(times[:, j]))
        base = {
            "trial": trial, "suite": suite, "arm": arm, "task": j,
            "profile": task.profile, "candidate_count": int(ids.size),
        }
        if chosen < 0 or ids.size == 0 or not np.isfinite(times[chosen, j]):
            rows.append({**base, "selected_time": np.nan, "best_time": np.nan,
                         "regret": np.nan, "ndcg5": np.nan, "top5": np.nan,
                         "violation": np.nan, "best_violation": np.nan})
            continue
        best_time = float(times[ids, j].min())
        gains = best_time / times[ids, j]
        utility = core.rank_utility(out["s"], match, task.beta)[ids]
        selected_time = float(times[chosen, j])
        rows.append({
            **base,
            "selected_time": selected_time,
            "best_time": best_time,
            "regret": selected_time / best_time - 1.0,
            "ndcg5": core.st.ndcg_at_k(gains, utility, 5),
            "top5": core.st.topk_overlap(gains, utility, 5),
            "violation": float(selected_time > task.deadline),
            "best_violation": float(best_time > task.deadline),
        })
    return rows


def benchmark_validation(trials: int = 30, nodes: int = 300,
                          tasks_per_suite: int = 100) -> list[dict]:
    """Criterion validity: score-based choices versus true task outcomes."""
    rows: list[dict] = []
    for trial in range(trials):
        tr = Trial(
            61000 + trial, M=nodes, ratio=0.5, mask_mode="attribute",
            heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=2,
            j_eval=80, j_task=40, j_cal=120, sigma_profile="uniform",
        )
        record = tr.calib_records()
        outputs = make_outputs(tr, record)
        for suite_index, suite in enumerate(SUITES):
            tasks = tuple(workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(620000 + trial * 100 + suite_index),
            ))
            X, public = tr.snap_te[0], tr.pub
            times = sc.true_time_matrix(X, tasks)
            for arm, out in outputs.items():
                rows.extend(task_metrics(out, X, public, tasks, times,
                                         trial, suite, arm))
        print(f"benchmark trial {trial + 1}/{trials}", flush=True)
    return rows


def robustness_validation(trials: int = 12, nodes: int = 300,
                          tasks_per_suite: int = 40) -> list[dict]:
    """Stress test across visibility, heterogeneity, profile, and noise."""
    rows: list[dict] = []
    conditions = [
        (0.25, 0.6, "uniform", 0.00),
        (0.50, 1.0, "uniform", 0.00),
        (0.70, 1.4, "uniform", 0.05),
        (0.50, 1.4, "fleet", 0.10),
    ]
    for trial in range(trials):
        for cond_index, (ratio, heterogeneity, sigma_profile, noise) in enumerate(conditions):
            tr = Trial(
                63000 + trial * 100 + cond_index, M=nodes, ratio=ratio,
                mask_mode="attribute", heterogeneity=heterogeneity,
                redundancy=0.3, n_tr=8, n_te=2, j_eval=60, j_task=40,
                j_cal=100, sigma_profile=sigma_profile,
            )
            record = tr.calib_records()
            outputs = make_outputs(tr, record)
            X = tr.snap_te[0].copy()
            if noise > 0:
                rng = np.random.default_rng(640000 + trial * 100 + cond_index)
                X *= np.exp(noise * rng.standard_normal(X.shape))
                X = np.clip(X, 0.0, sc.CAPS)
            for suite_index, suite in enumerate(SUITES):
                tasks = tuple(workload_tasks(
                    suite, tasks_per_suite,
                    np.random.default_rng(650000 + trial * 100 + cond_index * 10 + suite_index),
                ))
                times = sc.true_time_matrix(X, tasks)
                for arm in ("C-only", "C+N+S", "equal", "entropy", "critic", "game"):
                    for row in task_metrics(outputs[arm], X, tr.pub, tasks, times,
                                            trial, suite, arm):
                        rows.append({
                            **row,
                            "visible_ratio": ratio,
                            "heterogeneity": heterogeneity,
                            "sigma_profile": sigma_profile,
                            "relative_noise": noise,
                        })
        print(f"robustness trial {trial + 1}/{trials}", flush=True)
    return rows


def construct_validity(trials: int = 12, nodes: int = 120,
                       tasks_per_group: int = 1, seed_base: int = 66000) -> list[dict]:
    """Controlled perturbation: resource increase versus score and true time."""
    rows: list[dict] = []
    groups = {
        "compute": ("c_cpu", "c_gpu", "c_npu"),
        "network": ("b_av", "q_net"),
        "storage": ("q_io", "d_av"),
    }
    for trial in range(trials):
        tr = Trial(seed_base + trial, M=nodes, ratio=1.0, mask_mode="random",
                   heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=1,
                   j_eval=20, j_task=20, j_cal=60)
        X = tr.snap_te[0].copy()
        public = np.ones(nodes, dtype=bool)
        pipe = core.Pipeline(weight="game", missing="exclude", bounds="frozen",
                             ideal="frozen", given_bounds=ENG_BOUNDS).fit(
                                 tr.X_tr, tr.pub_tr)
        tasks_by_group = {
            "compute": tuple(workload_tasks("gpu", tasks_per_group, np.random.default_rng(seed_base + 1000 + trial))),
            "network": tuple(workload_tasks("network", tasks_per_group, np.random.default_rng(seed_base + 2000 + trial))),
            "storage": tuple(workload_tasks("storage", tasks_per_group, np.random.default_rng(seed_base + 3000 + trial))),
        }
        for group, indicators in groups.items():
            tasks = tasks_by_group[group]
            observations = []
            for scale in (0.6, 0.8, 1.0, 1.25, 1.6):
                X_scaled = X.copy()
                for indicator in indicators:
                    X_scaled[:, sc.IDX[indicator]] *= scale
                out = pipe.score(X_scaled, public)
                times = sc.true_time_matrix(X_scaled, tasks)
                observations.append((scale, out["s"], times))
            # Keep the same nodes at every perturbation level, otherwise a
            # capacity change can alter the feasible cohort and fake a trend.
            for task_index in range(len(tasks)):
                finite = np.logical_and.reduce([
                    np.isfinite(score) & np.isfinite(times[:, task_index])
                    for _, score, times in observations])
                if finite.sum() < 4:
                    continue
                base_time = observations[2][2][finite, task_index]
                for scale, scores, times in observations:
                    score = scores[finite]
                    time = times[finite, task_index]
                    rows.append({
                        "trial": trial, "group": group, "task": task_index,
                        "scale": scale, "cohort_nodes": int(finite.sum()),
                        "score_mean": float(np.mean(score)),
                        "time_mean": float(np.mean(time)),
                        "time_ratio": float(np.mean(time / base_time)),
                        "score_time_spearman": core.st.spearman(score, -time),
                        "score_time_kendall": core.st.kendall_tau(score, -time),
                    })
        print(f"construct trial {trial + 1}/{trials}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("all", "benchmark", "robustness", "construct"),
                        default="all")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--nodes", type=int, default=300)
    parser.add_argument("--tasks-per-suite", type=int, default=100)
    args = parser.parse_args()
    if args.experiment in ("all", "benchmark"):
        rows = benchmark_validation(args.trials, args.nodes, args.tasks_per_suite)
        print(f"benchmark -> {write_csv('research_1_scientific_benchmark.csv', rows)}")
    if args.experiment in ("all", "robustness"):
        rows = robustness_validation(max(4, args.trials // 2), args.nodes,
                                     max(20, args.tasks_per_suite // 2))
        print(f"robustness -> {write_csv('research_1_scientific_robustness.csv', rows)}")
    if args.experiment in ("all", "construct"):
        rows = construct_validity(max(4, args.trials // 2), min(args.nodes, 120))
        print(f"construct -> {write_csv('research_1_scientific_construct.csv', rows)}")


if __name__ == "__main__":
    main()
