"""Focused validation for the three falsifiable claims of Research 1.

R1-A: incremental value of compute/network/storage indicator groups.
R1-B: unknown state exclusion versus zero filling under partial visibility.
R1-C: average and worst-case behavior of objective weighting combinations.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import core
from . import scenario as sc
from .run_research_1 import (
    ENG_BOUNDS,
    Trial,
    cond_accuracy,
    reversal_rate,
    task_outcome,
)


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "archive" / "revised"

# Physics-oriented grouping used only by the indicator ablation. Memory is part
# of the compute-node execution subsystem; q_io and disk capacity form storage.
PHYSICAL_DIMS = {
    "C": ("c_cpu", "c_gpu", "c_npu", "m_av", "q_mem"),
    "N": ("b_av", "q_net"),
    "S": ("q_io", "d_av"),
}
INDICATOR_ARMS = {
    "C+N+S": ("C", "N", "S"),
    "C+N": ("C", "N"),
    "C+S": ("C", "S"),
    "N+S": ("N", "S"),
    "C-only": ("C",),
}

SUITES = ("cpu", "gpu", "npu", "network", "storage", "mixed")

GAME_REGIMES = {
    "high-dispersion": dict(sigma_profile="uniform", heterogeneity=1.4,
                            redundancy=0.0, mix="mixed"),
    "high-redundancy": dict(sigma_profile="uniform", heterogeneity=1.0,
                            redundancy=0.9, mix="mixed"),
    "low-contrast-fleet": dict(sigma_profile="fleet", heterogeneity=1.0,
                               redundancy=0.3, mix="mixed"),
    "gpu-skew": dict(sigma_profile="uniform", heterogeneity=1.0,
                     redundancy=0.5, mix="gpu_train"),
    "etl-skew": dict(sigma_profile="uniform", heterogeneity=1.0,
                     redundancy=0.5, mix="data_etl"),
    "mixed-heterogeneous": dict(sigma_profile="uniform", heterogeneity=1.4,
                                redundancy=0.5, mix="mixed"),
}
WEIGHT_ARMS = ("equal", "entropy", "critic", "mean_combine", "game", "game_dq")


def write_csv(name, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    fields = list(rows[0])
    fields.extend(key for row in rows for key in row if key not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV -> {path}")
    return path


def dimension_weight(dimensions, profile=None):
    """Build indicator weights from a physical-dimension profile."""
    dimensions = tuple(dimensions)
    active = np.zeros(len(sc.INDICATORS), dtype=bool)
    weight = np.zeros(len(sc.INDICATORS), dtype=float)
    if profile is None:
        profile = np.full(len(dimensions), 1.0 / len(dimensions))
    for dimension, dimension_weight_value in zip(dimensions, profile):
        indices = [sc.IDX[name] for name in PHYSICAL_DIMS[dimension]]
        active[indices] = True
        weight[indices] = float(dimension_weight_value) / len(indices)
    return weight, active


def dimension_output(X, public, dimensions, profile=None):
    """Score a snapshot using a supplied physical-dimension profile."""
    weight, active = dimension_weight(dimensions, profile)
    ell, upper = ENG_BOUNDS
    Z = core.normalize(X, ell, upper, active=active)
    Z[~public] = np.nan
    score = core.topsis(Z, weight, active, ideal="frozen", distance="linear")
    score[~public] = np.nan
    return {
        "s": score,
        "Z": Z,
        "w": weight,
        "active": active,
        "ell": np.asarray(ell),
        "u": np.asarray(upper),
        "ideal": "frozen",
        "distance": "linear",
        "info": {},
    }


def calibrate_dimensions(X, public, tasks, dimensions, step=0.1, times=None):
    """Select dimension budgets on a disjoint calibration task set."""
    dimensions = tuple(dimensions)
    profiles = core.simplex_grid(step=step, dim=len(dimensions))
    weights = []
    active = None
    for profile in profiles:
        weight, active = dimension_weight(dimensions, profile)
        weights.append(weight)
    record = core.CalibRecords(
        X=X, pub=public, tasks=tuple(tasks),
        T=sc.true_time_matrix(X, tasks) if times is None else np.asarray(times))
    quality = core.weight_quality(
        np.asarray(weights), record, ENG_BOUNDS[0], ENG_BOUNDS[1], active,
        ideal="frozen", distance="linear")
    finite = np.isfinite(quality)
    if not finite.any():
        return np.full(len(dimensions), 1.0 / len(dimensions))
    selected = finite & (quality >= quality[finite].max() - 1e-9)
    return profiles[selected].mean(axis=0)


def _merge_score_and_match(score_out, match_out):
    """Use one output's score with another output's fixed matching state.

    This isolates the contribution of the metric score: both ``score_only`` and
    ``utility`` then see the same public nodes, hard-feasibility mask, demand
    anchor, and matching dimensions.
    """
    merged = dict(match_out)
    merged["s"] = np.asarray(score_out["s"], dtype=float)
    return merged


def workload_tasks(suite, count, rng):
    if suite in ("cpu", "gpu", "npu"):
        profile = {"cpu": "cpu_batch", "gpu": "gpu_train", "npu": "npu_infer"}[suite]
        return sc.generate_tasks(count, rng, mix=profile)
    if suite == "mixed":
        return sc.generate_tasks(count, rng, mix="mixed")

    tasks = sc.generate_tasks(count, rng, mix="cpu_batch")
    for task in tasks:
        if suite == "network":
            task.profile = "network_transfer"
            task.work_cpu = 2.0
            task.work_gpu = task.work_npu = 0.0
            task.bits_in = 6.0e11
            task.bits_out = 1.2e11
            task.io_mb = 20.0
            task.mem_traffic = 5.0
            task.mem_req = 4.0
            task.disk_req = 5.0
            task.deadline = 1800.0
            task.omega = {"b_av": 0.55, "q_net": 0.40, "c_cpu": 0.05}
        elif suite == "storage":
            task.profile = "storage_io"
            task.work_cpu = 2.0
            task.work_gpu = task.work_npu = 0.0
            task.bits_in = task.bits_out = 1.0e7
            task.io_mb = 2.0e5
            task.mem_traffic = 5.0
            task.mem_req = 4.0
            task.disk_req = 1200.0
            task.deadline = 2400.0
            task.omega = {"q_io": 0.70, "d_av": 0.25, "c_cpu": 0.05}
        else:
            raise ValueError(suite)
    return tasks


def indicator_validity(trials=30, nodes=300, tasks_per_suite=80):
    rows = []
    for trial in range(trials):
        tr = Trial(21000 + trial, M=nodes, ratio=0.5, mask_mode="attribute",
                   heterogeneity=1.0, redundancy=0.3, j_eval=80,
                   j_task=40, j_cal=80, sigma_profile="uniform")
        X = tr.snap_te[0]
        for suite_index, suite in enumerate(SUITES):
            calibration = workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(300000 + trial * 100 + suite_index))
            tasks = workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(310000 + trial * 100 + suite_index))
            times = sc.true_time_matrix(X, tasks)
            for arm, dimensions in INDICATOR_ARMS.items():
                profile = calibrate_dimensions(
                    tr.snap_tr[0], tr.pub, calibration, dimensions)
                out = dimension_output(X, tr.pub, dimensions, profile)
                result = task_outcome(out, X, tr.pub, tasks, times,
                                      rule="utility",
                                      rng=np.random.default_rng(410000 + trial))
                ranking = cond_accuracy(out, X, tr.pub, tasks, times)
                rows.append({
                    "trial": trial,
                    "suite": suite,
                    "arm": arm,
                    "dimensions": "+".join(dimensions),
                    "W_C": profile[dimensions.index("C")] if "C" in dimensions else 0.0,
                    "W_N": profile[dimensions.index("N")] if "N" in dimensions else 0.0,
                    "W_S": profile[dimensions.index("S")] if "S" in dimensions else 0.0,
                    "completion_ratio": result["cr"],
                    "completion_ratio_p90": result["cr_p90"],
                    "violation": result["viol"],
                    "hit": result["hit"],
                    "candidate_ndcg5": ranking["ndcg5_cond"],
                })
        print(f"indicator trial {trial + 1}/{trials}", flush=True)
    return rows


def visibility_semantics(trials=30, nodes=300, tasks=80):
    rows = []
    ratios = (0.2, 0.4, 0.6, 0.8)
    weights = ("entropy", "critic")
    modes = ("random", "attribute")
    for trial in range(trials):
        tr = Trial(22000 + trial, M=nodes, ratio=1.0, mask_mode="random",
                   heterogeneity=1.0, redundancy=0.3, j_eval=80,
                   j_task=tasks, j_cal=80, sigma_profile="uniform")
        X = tr.snap_te[0]
        all_train = np.ones(tr.X_tr.shape[0], dtype=bool)
        test_tasks = sc.generate_tasks(tasks, np.random.default_rng(510000 + trial), mix="mixed")
        times = sc.true_time_matrix(X, test_tasks)
        full_pipes = {
            weight: core.Pipeline(weight=weight, missing="exclude",
                                  bounds="frozen", ideal="frozen",
                                  given_bounds=ENG_BOUNDS).fit(tr.X_tr, all_train)
            for weight in weights
        }
        for mode_index, mode in enumerate(modes):
            for ratio in ratios:
                public = sc.public_mask(
                    tr.meta,
                    np.random.default_rng(520000 + trial * 1000 + mode_index * 100
                                          + int(ratio * 100)),
                    ratio=ratio, mode=mode)
                public_train = np.tile(public, len(tr.snap_tr))
                for weight in weights:
                    full_pipe = full_pipes[weight]
                    reference = full_pipe.score(X, public)
                    for missing, label in (("exclude", "unknown"), ("zero_fill", "zero")):
                        pipe = core.Pipeline(
                            weight=weight, missing=missing, bounds="frozen",
                            ideal="frozen", given_bounds=ENG_BOUNDS,
                        ).fit(tr.X_tr, public_train)
                        out = pipe.score(X, public)
                        visible = public & np.isfinite(reference["s"]) & np.isfinite(out["s"])
                        result = task_outcome(out, X, public, test_tasks, times,
                                              rng=np.random.default_rng(530000 + trial))
                        rows.append({
                            "trial": trial,
                            "mask": mode,
                            "ratio": ratio,
                            "weight": weight,
                            "arm": label,
                            "weight_error_full": float(np.abs(out["w"] - full_pipe.w).sum()),
                            "score_mae_full": float(np.mean(np.abs(
                                out["s"][visible] - reference["s"][visible]))),
                            "rank_reversal_full": reversal_rate(
                                out["s"][visible], reference["s"][visible]),
                            "completion_ratio": result["cr"],
                            "completion_ratio_p90": result["cr_p90"],
                            "violation": result["viol"],
                        })
        print(f"visibility trial {trial + 1}/{trials}", flush=True)
    return rows


def game_robustness(trials=30, nodes=300, tasks=80, calibration_tasks=120):
    rows = []
    for trial in range(trials):
        for regime_index, (regime, config) in enumerate(GAME_REGIMES.items()):
            tr = Trial(23000 + trial * 100 + regime_index, M=nodes, ratio=0.5,
                       mask_mode="attribute", heterogeneity=config["heterogeneity"],
                       redundancy=config["redundancy"], j_eval=80, j_task=tasks,
                       j_cal=calibration_tasks, sigma_profile=config["sigma_profile"],
                       mix=config["mix"])
            X = tr.snap_te[0]
            times = sc.true_time_matrix(X, tr.tasks)
            record = tr.calib_records()
            for arm in WEIGHT_ARMS:
                pipe = core.Pipeline(
                    weight=arm, missing="exclude", bounds="frozen",
                    ideal="frozen", given_bounds=ENG_BOUNDS, calib=record,
                ).fit(tr.X_tr, tr.pub_tr)
                out = pipe.score(X, tr.pub)
                result = task_outcome(out, X, tr.pub, tr.tasks, times,
                                      rule="utility",
                                      rng=np.random.default_rng(610000 + trial))
                ranking = cond_accuracy(out, X, tr.pub, tr.tasks, times)
                rows.append({
                    "trial": trial,
                    "regime": regime,
                    "arm": arm,
                    "completion_ratio": result["cr"],
                    "completion_ratio_p90": result["cr_p90"],
                    "violation": result["viol"],
                    "hit": result["hit"],
                    "candidate_ndcg5": ranking["ndcg5_cond"],
                    "alpha_E": pipe.info.get("alpha_E", np.nan),
                    "alpha_C": pipe.info.get("alpha_C", np.nan),
                })
        print(f"game trial {trial + 1}/{trials}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("all", "indicator", "visibility", "game", "supplementary"),
                        default="all")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--nodes", type=int, default=300)
    parser.add_argument("--tasks", type=int, default=80)
    parser.add_argument("--calibration-tasks", type=int, default=120)
    parser.add_argument("--supplement-output", type=Path,
                        default=HERE / "results" / "publication" / "supplementary")
    args = parser.parse_args()

    if args.experiment == "supplementary":
        from .run_research_1_supplementary import run
        run("all", args.trials, args.nodes, args.tasks, args.supplement_output)
        return

    if args.experiment in ("all", "indicator"):
        write_csv("research_1_r1_indicator_validity.csv",
                  indicator_validity(args.trials, args.nodes, args.tasks))
    if args.experiment in ("all", "visibility"):
        write_csv("research_1_r2_visibility_semantics.csv",
                  visibility_semantics(args.trials, args.nodes, args.tasks))
    if args.experiment in ("all", "game"):
        write_csv("research_1_r3_game_robustness.csv",
                  game_robustness(args.trials, args.nodes, args.tasks,
                                  args.calibration_tasks))


if __name__ == "__main__":
    main()
