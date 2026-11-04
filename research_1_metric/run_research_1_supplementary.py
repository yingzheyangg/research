"""Controlled score/matching separation, indicator ablation and construct checks.

This runner keeps the revised A/B/C data unchanged. All fits use training
snapshots; paired outcomes use fresh tasks and a shared full-information hard
candidate filter. The complete nine-indicator matching term is fixed across
scoring ablations, so missing score indicators cannot change matching semantics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import core, scenario as sc, stats as st
from .run_research_1 import ENG_BOUNDS, Trial, cond_accuracy, reversal_rate, task_outcome
from .run_research_1_revised import (
    INDICATOR_ARMS, PHYSICAL_DIMS, SUITES, WEIGHT_ARMS,
    _merge_score_and_match, dimension_output, dimension_weight, workload_tasks,
)

OUTPUT = Path(__file__).resolve().parent / "results" / "publication" / "supplementary"
RULES = ("score_only", "utility", "match_only")
METRICS = ("completion_ratio", "completion_ratio_p90", "violation", "hit",
           "candidate_ndcg5", "candidate_spearman", "empty_rate")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def calibrate_score_dimensions(X, public, tasks, dimensions):
    """Calibrate once using score-only NDCG; reuse weights in both policy arms."""
    profiles = core.simplex_grid(step=0.1, dim=len(dimensions))
    weights = np.stack([dimension_weight(dimensions, p)[0] for p in profiles])
    active = dimension_weight(dimensions)[1]
    ell, upper = ENG_BOUNDS
    record = core.CalibRecords(X=X, pub=public, tasks=tuple(tasks),
                               T=sc.true_time_matrix(X, tasks))
    # Full hard candidates are shared; score-only targets have beta=1.  The
    # reduced active mask changes only the TOPSIS scoring matrix.
    _, items = core._decision_targets(record, ell, upper, np.ones(core.K, dtype=bool))
    targets = (core.normalize(X, ell, upper, active=active),
               [(candidate, gain, match, 1.0) for candidate, gain, match, _ in items])
    quality = core.weight_quality(weights, record, ell, upper, active, targets=targets)
    finite = np.isfinite(quality)
    if not finite.any():
        return np.full(len(dimensions), 1.0 / len(dimensions))
    return profiles[finite & (quality >= quality[finite].max() - 1e-9)].mean(axis=0)


def fixed_match_output(X, public):
    return dimension_output(X, public, tuple(PHYSICAL_DIMS))


def score_from_weights(X, public, weights, active):
    ell, upper = ENG_BOUNDS
    Z = core.normalize(X, ell, upper, active=active)
    Z[~public] = np.nan
    score = core.topsis(Z, weights, active, ideal="frozen", distance="linear")
    score[~public] = np.nan
    return {"s": score}


def evaluate_rules(score_out, match_out, X, public, tasks, times):
    """Evaluate identical scoring output with/without the common matching term."""
    out = _merge_score_and_match(score_out, match_out)
    outcomes = []
    for rule in RULES:
        beta = 1.0 if rule == "score_only" else 0.0 if rule == "match_only" else None
        result = task_outcome(out, X, public, tasks, times, rule=rule)
        ranking = cond_accuracy(out, X, public, tasks, times, beta=beta)
        outcomes.append({"rule": rule, "completion_ratio": result["cr"],
                         "completion_ratio_p90": result["cr_p90"],
                         "violation": result["viol"], "hit": result["hit"],
                         "empty_rate": result["empty"],
                         "candidate_ndcg5": ranking["ndcg5_cond"],
                         "candidate_spearman": ranking["rho_cond"]})
    return outcomes


def task_outcome_records(out, X, pub, tasks, T_all, trial, suite, arm):
    """Return one auditable row per task with raw selection quantities."""
    rows = []
    for rule in RULES:
        beta = 1.0 if rule == "score_only" else 0.0 if rule == "match_only" else None
        for j, task in enumerate(tasks):
            candidate = core.feasible_mask(X, task, pub)
            candidate_count = int(candidate.sum())
            i, _, _ = core.select_node(out, X, pub, task, rule=rule, beta=beta)
            finite = candidate & np.isfinite(T_all[:, j])
            if i < 0 or candidate_count == 0 or not np.isfinite(T_all[i, j]):
                rows.append({"trial": trial, "suite": suite, "arm": arm, "rule": rule,
                             "task": j, "candidate_count": candidate_count,
                             "selected_node": i, "best_node": np.nan, "valid_task": 0,
                             "best_time": np.nan, "selected_time": np.nan,
                             "completion_ratio": np.nan})
                continue
            best = float(np.min(T_all[finite, j]))
            best_node = int(np.flatnonzero(finite)[np.argmin(T_all[finite, j])])
            selected = float(T_all[i, j])
            rows.append({"trial": trial, "suite": suite, "arm": arm, "rule": rule,
                         "task": j, "candidate_count": candidate_count,
                         "selected_node": int(i), "best_node": best_node, "valid_task": 1,
                         "best_time": best, "selected_time": selected,
                         "completion_ratio": selected / best if best > 0 else np.nan})
    return rows


def audit_summary(audit):
    """Summarize raw audit rows and node-selection changes against full scoring."""
    frame = {}
    for row in audit:
        key = (row["trial"], row["suite"], row["rule"], row["arm"])
        frame.setdefault(key, []).append(row)
    full_nodes = {}
    for (trial, suite, rule, arm), rows in frame.items():
        if arm == "full":
            full_nodes[(trial, suite, rule)] = {r["task"]: r["selected_node"]
                                                for r in rows if r["valid_task"]}
    output = []
    for (trial, suite, rule, arm), rows in frame.items():
        valid = [r for r in rows if r["valid_task"] and np.isfinite(r["completion_ratio"])]
        ratios = np.asarray([r["completion_ratio"] for r in valid], dtype=float)
        baseline = full_nodes.get((trial, suite, rule), {})
        comparable = [r for r in valid if r["task"] in baseline]
        changes = [r["selected_node"] != baseline[r["task"]] for r in comparable]
        output.append({"trial": trial, "suite": suite, "rule": rule, "arm": arm,
                       "valid_tasks": len(valid),
                       "candidate_count_mean": float(np.mean([r["candidate_count"] for r in rows])),
                       "completion_ratio_p50": float(np.percentile(ratios, 50)) if len(ratios) else np.nan,
                       "completion_ratio_p90": float(np.percentile(ratios, 90)) if len(ratios) else np.nan,
                       "completion_ratio_p99": float(np.percentile(ratios, 99)) if len(ratios) else np.nan,
                       "completion_ratio_max": float(np.max(ratios)) if len(ratios) else np.nan,
                       "selection_change_rate": float(np.mean(changes)) if changes else np.nan})
    return output


def separation(trials=30, nodes=300, tasks_per_suite=80):
    rows = []
    for trial in range(trials):
        tr = Trial(71000 + trial, M=nodes, ratio=0.5, mask_mode="attribute",
                   n_te=1, j_eval=20, j_task=20, j_cal=20)
        X = tr.snap_te[0]
        common = fixed_match_output(X, tr.pub)
        for suite_index, suite in enumerate(SUITES):
            calibration = workload_tasks(suite, tasks_per_suite,
                np.random.default_rng(720000 + trial * 100 + suite_index))
            tasks = workload_tasks(suite, tasks_per_suite,
                np.random.default_rng(730000 + trial * 100 + suite_index))
            times = sc.true_time_matrix(X, tasks)
            outputs = {}
            for arm, dims in INDICATOR_ARMS.items():
                profile = calibrate_score_dimensions(tr.snap_tr[0], tr.pub,
                                                      calibration, dims)
                outputs[arm] = dimension_output(X, tr.pub, dims, profile)
            # Supervised combination uses an independent training task set,
            # with all calibration outcomes available (not production logs).
            record = core.CalibRecords(X=tr.snap_tr[0], pub=tr.pub,
                tasks=tuple(calibration), T=sc.true_time_matrix(tr.snap_tr[0], calibration))
            for arm in WEIGHT_ARMS:
                pipe = core.Pipeline(weight=arm, given_bounds=ENG_BOUNDS,
                                     calib=record).fit(tr.X_tr, tr.pub_tr)
                outputs[arm] = pipe.score(X, tr.pub)
            for arm, out in outputs.items():
                for result in evaluate_rules(out, common, X, tr.pub, tasks, times):
                    rows.append({"trial": trial, "suite": suite, "arm": arm,
                                 "tasks": len(tasks), **result})
        print(f"separation trial {trial + 1}/{trials}", flush=True)
    return rows


def single_indicator_ablation(trials=30, nodes=300, tasks_per_suite=80):
    """Remove each indicator from scoring only; renormalize frozen game weights.

    Capacity and compatibility gates remain intact. This does not test the
    necessity of capacity measurements for admission, nor re-fit weights after
    removal, so it estimates contribution within the fitted metric.
    """
    rows, redundancy, audit = [], [], []
    for trial in range(trials):
        tr = Trial(74000 + trial, M=nodes, ratio=0.5, n_te=1,
                   j_eval=20, j_task=20, j_cal=20)
        X = tr.snap_te[0]
        full = core.Pipeline(weight="game", given_bounds=ENG_BOUNDS).fit(tr.X_tr, tr.pub_tr)
        train_Z = core.normalize(tr.X_tr[tr.pub_tr], full.ell, full.u, active=full.active)
        for i, name in enumerate(sc.INDICATORS):
            for j in range(i + 1, core.K):
                redundancy.append({"trial": trial, "indicator_a": name,
                    "indicator_b": sc.INDICATORS[j],
                    "spearman": st.spearman(train_Z[:, i], train_Z[:, j])})
        common = fixed_match_output(X, tr.pub)
        outputs = {"full": full.score(X, tr.pub)}
        for name in sc.INDICATORS:
            active, weights = full.active.copy(), full.w.copy()
            active[sc.IDX[name]] = False
            weights[~active] = 0.0
            total = weights.sum()
            weights = weights / total if total > 0 else active / active.sum()
            outputs[f"drop_{name}"] = score_from_weights(X, tr.pub, weights, active)
        for suite_index, suite in enumerate(SUITES):
            tasks = workload_tasks(suite, tasks_per_suite,
                np.random.default_rng(750000 + trial * 100 + suite_index))
            times = sc.true_time_matrix(X, tasks)
            for arm, out in outputs.items():
                for result in evaluate_rules(out, common, X, tr.pub, tasks, times):
                    rows.append({"trial": trial, "suite": suite, "arm": arm,
                                 "tasks": len(tasks), **result})
                audit.extend(task_outcome_records(_merge_score_and_match(out, common),
                                                  X, tr.pub, tasks, times,
                                                  trial, suite, arm))
        print(f"indicator ablation trial {trial + 1}/{trials}", flush=True)
    return rows, redundancy, audit


def weight_stability(trials=30, nodes=300, bootstrap_reps=20):
    """Bootstrap weight and rank stability without using task completion times."""
    rows = []
    methods = ("equal", "entropy", "critic", "game")
    for trial in range(trials):
        tr = Trial(78000 + trial, M=nodes, ratio=0.5, n_te=1,
                   j_eval=20, j_task=20, j_cal=20)
        X, public = tr.snap_te[0], tr.pub
        pipes = {method: core.Pipeline(weight=method, given_bounds=ENG_BOUNDS).fit(
                 tr.X_tr, tr.pub_tr) for method in methods}
        visible = public & np.isfinite(pipes["game"].score(X, public)["s"])
        train_visible = tr.X_tr[tr.pub_tr]
        rng = np.random.default_rng(790000 + trial)
        for method, pipe in pipes.items():
            full_score = pipe.score(X, public)["s"]
            for rep in range(bootstrap_reps):
                sample = train_visible[rng.integers(0, len(train_visible), len(train_visible))]
                Z = core.normalize(sample, pipe.ell, pipe.u, active=pipe.active)
                weights, _ = core.compute_weights(Z, pipe.active, method=method)
                score = core.topsis(core.normalize(X, pipe.ell, pipe.u,
                                                   active=pipe.active), weights,
                                    pipe.active, ideal="frozen", distance="linear")
                score[~public] = np.nan
                rows.append({"trial": trial, "method": method, "replicate": rep,
                             "weight_l1": float(np.abs(weights - pipe.w).sum()),
                             "rank_reversal": reversal_rate(score[visible], full_score[visible]),
                             "weight_entropy": float(-np.sum(np.where(weights > 0,
                                                        weights * np.log(weights), 0.0)))})
        print(f"weight stability trial {trial + 1}/{trials}", flush=True)
    return rows


def paired_statistics(rows, experiment):
    """Aggregate suites within trial before inference; retain suite-specific checks."""
    arms = sorted({r["arm"] for r in rows})
    reference = "full" if experiment == "individual" else "C+N+S"
    by_key = {(r["trial"], r["suite"], r["arm"], r["rule"]): r for r in rows}
    pairs = []
    for rule in RULES:
        for arm in arms:
            if arm != reference:
                pairs.append((arm, rule, reference, rule))
    if experiment == "separation":
        pairs.extend((arm, "utility", arm, "score_only") for arm in arms)
        pairs.extend((arm, "utility", arm, "match_only") for arm in arms)
    results = []
    for scope in ("macro", *SUITES):
        suites = SUITES if scope == "macro" else (scope,)
        for arm, rule, ref, ref_rule in pairs:
            for metric in METRICS:
                a, b = [], []
                for trial in sorted({r["trial"] for r in rows}):
                    av, bv = [], []
                    for suite in suites:
                        left = by_key[(trial, suite, arm, rule)][metric]
                        right = by_key[(trial, suite, ref, ref_rule)][metric]
                        if np.isfinite(left) and np.isfinite(right):
                            av.append(left); bv.append(right)
                    if av:
                        a.append(np.mean(av)); b.append(np.mean(bv))
                if not a:
                    continue
                summary = st.paired_summary(a, b, rng=760000, n_boot=2000,
                    higher_is_better=metric in ("hit", "candidate_ndcg5", "candidate_spearman"))
                results.append({"experiment": experiment, "scope": scope,
                    "arm": arm, "rule": rule, "reference": ref,
                    "reference_rule": ref_rule, "metric": metric,
                    "n_trials": len(a), **summary})
    # One declared family per experiment includes every reported comparison.
    for row, corrected in zip(results, st.holm([r["p"] for r in results])):
        row.update(p_holm=corrected["p_adj"], reject_05=corrected["reject_05"])
    return results


def run(experiment, trials, nodes, tasks, output):
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "research_1_supplementary_protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"use a fresh output directory: {output}")
    protocol = {"experiment": experiment, "trials": trials, "nodes": nodes,
        "tasks_per_suite": tasks, "rules": RULES, "suites": SUITES,
        "status": "running", "evidence": "synthetic mechanism validation",
        "statistical_unit": "trial (aggregate tasks and suites within trial)",
        "multiple_comparison_family": "all reported paired tests per experiment",
        "separation": "fixed full nine-indicator matching and hard candidates",
        "dimension_calibration": "score-only NDCG on disjoint training tasks",
        "individual_ablation": "drop score indicator; renormalize frozen game weights",
        "capacity_gate": "full indicators retained; capacity necessity is not tested"}
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if experiment in ("all", "separation"):
        rows = separation(trials, nodes, tasks)
        write_csv(output / "research_1_score_matching_separation.csv", rows)
        write_csv(output / "research_1_separation_statistics.csv",
                  paired_statistics(rows, "separation"))
    if experiment in ("all", "individual"):
        rows, correlations, audit = single_indicator_ablation(trials, nodes, tasks)
        write_csv(output / "research_1_single_indicator_ablation.csv", rows)
        write_csv(output / "research_1_indicator_redundancy.csv", correlations)
        write_csv(output / "research_1_indicator_task_audit.csv", audit)
        write_csv(output / "research_1_indicator_audit_summary.csv", audit_summary(audit))
        write_csv(output / "research_1_ablation_statistics.csv",
                  paired_statistics(rows, "individual"))
    if experiment in ("all", "stability"):
        write_csv(output / "research_1_weight_stability.csv",
                  weight_stability(trials, nodes))
    if experiment in ("all", "construct"):
        # Reuse the existing controlled resource-perturbation experiment with
        # additional independent tasks and a fixed feasible cohort per task.
        from .run_research_1_scientific import construct_validity
        rows = construct_validity(trials, nodes, tasks_per_group=tasks, seed_base=77000)
        write_csv(output / "research_1_construct_validity.csv", rows)
    protocol["status"] = "complete"
    protocol["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(__file__).with_name("core.py"),
                  Path(__file__).with_name("scenario.py"),
                  Path(__file__).with_name("run_research_1_revised.py"),
                  Path(__file__).with_name("run_research_1_scientific.py"))}
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", "separation", "individual", "construct", "stability"), default="all")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--nodes", type=int, default=300)
    parser.add_argument("--tasks", type=int, default=80)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if min(args.trials, args.nodes, args.tasks) < 1:
        parser.error("trials, nodes and tasks must be positive")
    run(args.experiment, args.trials, args.nodes, args.tasks, args.output)


if __name__ == "__main__":
    main()
