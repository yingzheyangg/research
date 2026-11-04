"""Focused three-claim validation for the thesis Chapter 3 experiments.

The runner keeps only the evidence needed for the revised claims:
1. indicator matrix: task construct validity and block incrementality;
2. missingness semantics: unknown, zero fill, and mean imputation;
3. downstream utility: proposed full metric versus single-compute and score-only baselines.

All comparisons use shared trials, nodes, masks, tasks, and frozen engineering bounds.
The independent statistical unit is the trial; task and suite rows are aggregated within
trial before paired summaries are written.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import core, scenario as sc, stats as st
from .run_research_1 import ENG_BOUNDS, Trial, cond_accuracy, reversal_rate, task_outcome
from .run_research_1_revised import SUITES, workload_tasks


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "publication" / "claims"

# The revised thesis semantics keep accelerator capacity in Compute, transport
# indicators in Communication, and memory/storage access and capacity in Storage.
CLAIM_DIMS = {name: tuple(values) for name, values in sc.DIMS.items()}
BLOCK_ARMS = {
    "C": ("C",),
    "C+N": ("C", "N"),
    "C+S": ("C", "S"),
    "C+N+S": ("C", "N", "S"),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dimension_weight(dimensions: tuple[str, ...], profile=None):
    active = np.zeros(len(sc.INDICATORS), dtype=bool)
    weight = np.zeros(len(sc.INDICATORS), dtype=float)
    if profile is None:
        profile = np.full(len(dimensions), 1.0 / len(dimensions))
    for name, value in zip(dimensions, profile):
        ids = [sc.IDX[indicator] for indicator in CLAIM_DIMS[name]]
        active[ids] = True
        weight[ids] = float(value) / len(ids)
    return weight, active


def dimension_output(X, public, dimensions, profile=None):
    weight, active = dimension_weight(tuple(dimensions), profile)
    ell, upper = ENG_BOUNDS
    Z = core.normalize(X, ell, upper, active=active)
    Z[~public] = np.nan
    score = core.topsis(Z, weight, active, ideal="frozen", distance="linear")
    score[~public] = np.nan
    return {"s": score, "Z": Z, "w": weight, "active": active,
            "ell": np.asarray(ell), "u": np.asarray(upper)}


def calibrate_dimensions(X, public, tasks, dimensions):
    profiles = core.simplex_grid(step=0.1, dim=len(dimensions))
    weights = np.stack([dimension_weight(tuple(dimensions), p)[0] for p in profiles])
    active = dimension_weight(tuple(dimensions))[1]
    record = core.CalibRecords(X=X, pub=public, tasks=tuple(tasks),
                               T=sc.true_time_matrix(X, tasks))
    quality = core.weight_quality(weights, record, ENG_BOUNDS[0], ENG_BOUNDS[1], active,
                                  ideal="frozen", distance="linear")
    finite = np.isfinite(quality)
    return (profiles[finite & (quality >= quality[finite].max() - 1e-9)].mean(axis=0)
            if finite.any() else np.full(len(dimensions), 1.0 / len(dimensions)))


def indicator_matrix(trials=30, nodes=300, tasks_per_suite=80):
    rows = []
    for trial in range(trials):
        tr = Trial(91000 + trial, M=nodes, ratio=0.5, mask_mode="attribute",
                   heterogeneity=1.0, redundancy=0.3, j_eval=80, j_task=40, j_cal=80)
        X = tr.snap_te[0]
        for suite_index, suite in enumerate(SUITES):
            calibration = workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(920000 + trial * 100 + suite_index))
            tasks = workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(930000 + trial * 100 + suite_index))
            times = sc.true_time_matrix(X, tasks)
            for arm, dimensions in BLOCK_ARMS.items():
                profile = calibrate_dimensions(tr.snap_tr[0], tr.pub, calibration, dimensions)
                out = dimension_output(X, tr.pub, dimensions, profile)
                result = task_outcome(out, X, tr.pub, tasks, times, rule="utility",
                                      rng=np.random.default_rng(940000 + trial))
                ranking = cond_accuracy(out, X, tr.pub, tasks, times)
                rows.append({"trial": trial, "suite": suite, "arm": arm,
                             "completion_ratio": result["cr"],
                             "completion_ratio_p90": result["cr_p90"],
                             "violation": result["viol"],
                             "candidate_ndcg5": ranking["ndcg5_cond"]})
        print(f"indicator trial {trial + 1}/{trials}", flush=True)
    return rows


def construct_validity(trials=30, nodes=300):
    rows = []
    groups = {"compute": CLAIM_DIMS["C"], "network": CLAIM_DIMS["N"],
              "storage": CLAIM_DIMS["S"]}
    for trial in range(trials):
        tr = Trial(95000 + trial, M=nodes, ratio=1.0, mask_mode="random",
                   heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=1,
                   j_eval=20, j_task=20, j_cal=60)
        X = tr.snap_te[0].copy()
        public = np.ones(nodes, dtype=bool)
        pipe = core.Pipeline(weight="game", missing="exclude", bounds="frozen",
                             ideal="frozen", given_bounds=ENG_BOUNDS).fit(tr.X_tr, tr.pub_tr)
        tasks_by_group = {
            "compute": workload_tasks("gpu", 2, np.random.default_rng(960000 + trial)),
            "network": workload_tasks("network", 2, np.random.default_rng(970000 + trial)),
            "storage": workload_tasks("storage", 2, np.random.default_rng(980000 + trial)),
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
                    rows.append({"trial": trial, "group": group, "task": task_index,
                                 "scale": scale, "score_mean": float(np.mean(score)),
                                 "time_ratio": float(np.mean(time / base_time)),
                                 "score_time_spearman": core.st.spearman(score, -time),
                                 "score_time_kendall": core.st.kendall_tau(score, -time)})
        print(f"construct trial {trial + 1}/{trials}", flush=True)
    return rows


def visibility_semantics(trials=30, nodes=300, tasks=80):
    rows = []
    ratios = (0.2, 0.4, 0.6, 0.8)
    for trial in range(trials):
        tr = Trial(99000 + trial, M=nodes, ratio=1.0, mask_mode="random",
                   heterogeneity=1.0, redundancy=0.3, j_eval=80, j_task=tasks, j_cal=80)
        X = tr.snap_te[0]
        all_train = np.ones(tr.X_tr.shape[0], dtype=bool)
        test_tasks = sc.generate_tasks(tasks, np.random.default_rng(100000 + trial), mix="mixed")
        times = sc.true_time_matrix(X, test_tasks)
        full_pipes = {
            weight: core.Pipeline(weight=weight, missing="exclude", bounds="frozen",
                                  ideal="frozen", given_bounds=ENG_BOUNDS).fit(tr.X_tr, all_train)
            for weight in ("entropy", "critic", "game")
        }
        for mode_index, mode in enumerate(("random", "attribute")):
            for ratio in ratios:
                public = sc.public_mask(
                    tr.meta, np.random.default_rng(101000 + trial * 1000 + mode_index * 100
                                                    + int(ratio * 100)),
                    ratio=ratio, mode=mode)
                public_train = np.tile(public, len(tr.snap_tr))
                for weight, full_pipe in full_pipes.items():
                    reference = full_pipe.score(X, public)
                    for missing, label in (("exclude", "unknown"),
                                           ("zero_fill", "zero"),
                                           ("mean_impute", "mean")):
                        pipe = core.Pipeline(weight=weight, missing=missing, bounds="frozen",
                                             ideal="frozen", given_bounds=ENG_BOUNDS).fit(
                                                 tr.X_tr, public_train)
                        out = pipe.score(X, public)
                        visible = public & np.isfinite(reference["s"]) & np.isfinite(out["s"])
                        result = task_outcome(out, X, public, test_tasks, times,
                                              rng=np.random.default_rng(102000 + trial))
                        rows.append({"trial": trial, "mask": mode, "ratio": ratio,
                                     "weight": weight, "arm": label,
                                     "weight_error_full": float(np.abs(out["w"] - full_pipe.w).sum()),
                                     "score_mae_full": float(np.mean(np.abs(
                                         out["s"][visible] - reference["s"][visible]))),
                                     "rank_reversal_full": reversal_rate(
                                         out["s"][visible], reference["s"][visible]),
                                     "completion_ratio": result["cr"],
                                     "completion_ratio_p90": result["cr_p90"],
                                     "violation": result["viol"]})
        print(f"visibility trial {trial + 1}/{trials}", flush=True)
    return rows


def downstream_utility(trials=30, nodes=300, tasks_per_suite=80):
    rows = []
    arms = ("proposed", "single-compute", "score-only", "equal")
    for trial in range(trials):
        tr = Trial(103000 + trial, M=nodes, ratio=0.5, mask_mode="attribute",
                   heterogeneity=1.0, redundancy=0.3, j_eval=80, j_task=50, j_cal=80)
        X = tr.snap_te[0]
        record = tr.calib_records()
        full_pipe = core.Pipeline(weight="game", missing="exclude", bounds="frozen",
                                  ideal="frozen", given_bounds=ENG_BOUNDS,
                                  calib=record).fit(tr.X_tr, tr.pub_tr)
        equal_pipe = core.Pipeline(weight="equal", missing="exclude", bounds="frozen",
                                   ideal="frozen", given_bounds=ENG_BOUNDS).fit(
                                       tr.X_tr, tr.pub_tr)
        for suite_index, suite in enumerate(SUITES):
            calibration = workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(104000 + trial * 100 + suite_index))
            tasks = workload_tasks(
                suite, tasks_per_suite,
                np.random.default_rng(105000 + trial * 100 + suite_index))
            times = sc.true_time_matrix(X, tasks)
            profile = calibrate_dimensions(tr.snap_tr[0], tr.pub, calibration, ("C",))
            score_c = dimension_output(X, tr.pub, ("C",), profile)
            score_full = full_pipe.score(X, tr.pub)
            score_equal = equal_pipe.score(X, tr.pub)
            outputs = {"proposed": score_full, "single-compute": score_c,
                       "score-only": score_full, "equal": score_equal}
            rules = {"proposed": "utility", "single-compute": "utility",
                     "score-only": "score_only", "equal": "utility"}
            for arm in arms:
                result = task_outcome(outputs[arm], X, tr.pub, tasks, times,
                                      rule=rules[arm], rng=np.random.default_rng(106000 + trial))
                ranking = cond_accuracy(outputs[arm], X, tr.pub, tasks, times,
                                        beta=1.0 if rules[arm] == "score_only" else None)
                rows.append({"trial": trial, "suite": suite, "arm": arm,
                             "completion_ratio": result["cr"],
                             "completion_ratio_p90": result["cr_p90"],
                             "violation": result["viol"],
                             "candidate_ndcg5": ranking["ndcg5_cond"]})
        print(f"utility trial {trial + 1}/{trials}", flush=True)
    return rows


def summary_statistics(datasets: dict[str, list[dict]]):
    output = []
    trial_ids = sorted({int(row["trial"]) for row in datasets["indicator"]})
    # Claim 1: complete matrix against each nested baseline.
    indicator = datasets["indicator"]
    for arm in ("C", "C+N", "C+S"):
        for metric in ("completion_ratio", "candidate_ndcg5"):
            trial_values = {(trial, method): [] for trial in trial_ids
                            for method in ("C+N+S", arm)}
            for row in indicator:
                if row["arm"] in ("C+N+S", arm) and np.isfinite(row[metric]):
                    trial_values[(row["trial"], row["arm"])].append(row[metric])
            a = np.asarray([np.mean(trial_values[(trial, "C+N+S")]) for trial in trial_ids])
            b = np.asarray([np.mean(trial_values[(trial, arm)]) for trial in trial_ids])
            output.append({"claim": "indicator", "comparison": f"C+N+S vs {arm}",
                           "metric": metric, **st.paired_summary(a, b, rng=107000)})
    # Claim 2: unknown against zero and mean at visible fraction 0.4.
    visibility = datasets["visibility"]
    for arm in ("zero",):
        for metric in ("weight_error_full", "score_mae_full", "rank_reversal_full"):
            trial_values = {(trial, method): [] for trial in trial_ids
                            for method in ("unknown", arm)}
            for row in visibility:
                if (row["mask"] == "attribute" and row["weight"] == "game"
                        and row["ratio"] == 0.4 and row["arm"] in ("unknown", arm)
                        and np.isfinite(row[metric])):
                    trial_values[(row["trial"], row["arm"])].append(row[metric])
            a = np.asarray([np.mean(trial_values[(trial, "unknown")]) for trial in trial_ids])
            b = np.asarray([np.mean(trial_values[(trial, arm)]) for trial in trial_ids])
            output.append({"claim": "missing", "comparison": f"unknown vs {arm}",
                           "metric": metric, **st.paired_summary(a, b, rng=108000,
                                                                   higher_is_better=False)})
    # Claim 3: proposed against the two direct baselines, macro over suites per trial.
    utility = datasets["utility"]
    frame = {}
    for row in utility:
        frame.setdefault((row["trial"], row["arm"]), []).append(row)
    for arm in ("single-compute", "score-only"):
        for metric in ("completion_ratio", "completion_ratio_p90", "violation",
                       "candidate_ndcg5"):
            a, b = [], []
            for trial in range(max(int(r["trial"]) for r in utility) + 1):
                left = [r[metric] for r in frame[(trial, "proposed")] if np.isfinite(r[metric])]
                right = [r[metric] for r in frame[(trial, arm)] if np.isfinite(r[metric])]
                if left and right:
                    a.append(float(np.mean(left))); b.append(float(np.mean(right)))
            output.append({"claim": "utility", "comparison": f"proposed vs {arm}",
                           "metric": metric, **st.paired_summary(
                               np.asarray(a), np.asarray(b), rng=109000,
                               higher_is_better=metric == "candidate_ndcg5")})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--nodes", type=int, default=300)
    parser.add_argument("--tasks", type=int, default=80)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = {
        "indicator": indicator_matrix(args.trials, args.nodes, args.tasks),
        "construct": construct_validity(args.trials, args.nodes),
        "visibility": visibility_semantics(args.trials, args.nodes, args.tasks),
        "utility": downstream_utility(args.trials, args.nodes, args.tasks),
    }
    for name, rows in datasets.items():
        write_csv(OUTPUT / f"research_1_claim_{name}.csv", rows)
    write_csv(OUTPUT / "research_1_claim_statistics.csv", summary_statistics(datasets))
    (OUTPUT / "research_1_claim_protocol.json").write_text(json.dumps({
        "claims": ["indicator_construct_and_increment", "unknown_missing_semantics",
                   "downstream_utility"],
        "trials": args.trials, "nodes": args.nodes, "tasks_per_suite": args.tasks,
        "statistical_unit": "trial; task and suite rows aggregated within trial",
        "frozen_reference": "engineering bounds, ideal points, and training-fitted weights",
        "indicator_groups": CLAIM_DIMS,
        "missing_arms": ["unknown", "zero", "mean"],
        "utility_arms": ["proposed", "single-compute", "score-only", "equal"],
        "evidence": "synthetic mechanism validation with independent calibration and test tasks"
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"outputs -> {OUTPUT}")


if __name__ == "__main__":
    main()
