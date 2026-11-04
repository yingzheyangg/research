"""Block-level confidence intervals and paired multiple-comparison report."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


METRICS = ("J0", "slowdown", "violation_rate", "V_ep", "CVaR_task", "reject_rate", "censor_rate",
           "belief_mae", "probes")
# True-completion metrics (environment metrics revision 2026-10-22).  Older
# episode tables lack them, so they are only analyzed when present.
TRUE_METRICS = ("J0_service", "J0_probe", "ontime_rate_all", "violation_rate_true",
                "slowdown_true", "V_ep_true", "CVaR_task_true", "CVaR_task_all",
                "unserved_rate", "overflow_rate", "post_horizon_rate",
                "misadmission_rate")
COMPARISONS = ("No-probe", "No-probe-K4", "Random-probe", "Fixed-VOI-probe",
               "Random-probe-K4", "Fixed-VOI-probe-K4", "Learned-probe-K4", "FF-PPO",
               "GRU-PPO", "Symmetric-match", "Shuffled-confidence",
               "Point-estimate", "No-chance")
PRIMARY_PAIRS = (
    ("Random-probe-K4", "No-probe-K4"),
    ("Fixed-VOI-probe-K4", "No-probe-K4"),
    ("Learned-probe-K4", "No-probe-K4"),
    ("Learned-probe-K4", "Random-probe-K4"),
    ("Learned-probe-K4", "Fixed-VOI-probe-K4"),
    ("Proposed", "GRU-PPO"),
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    # t(0.975) for n-1 = 4..; use the exact small-sample constants used by
    # this five-seed protocol without adding a scipy dependency.
    t = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}.get(len(values) - 1, 1.96)
    return mean, mean - t * se, mean + t * se


def sign_pvalue(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    nonzero = values[np.abs(values) > 1e-12]
    if len(nonzero) == 0:
        return 1.0
    k = int(np.sum(nonzero > 0))
    n = len(nonzero)
    probs = [math.comb(n, i) for i in range(n + 1)]
    denom = float(2 ** n)
    lower = sum(probs[:min(k, n - k) + 1]) / denom
    return float(min(1.0, 2.0 * lower))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(pvalues) - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def _family_holm(pending) -> list[float]:
    """Holm-adjust legacy and true-completion metrics as separate families."""
    adjusted = [None] * len(pending)
    for family in (METRICS, TRUE_METRICS):
        index = [i for i, item in enumerate(pending) if item[0] in family]
        for i, value in zip(index, holm([pending[i][2] for i in index])):
            adjusted[i] = value
    return adjusted


def analyze_rows(rows: list[dict]) -> list[dict]:
    methods = sorted({row["method"] for row in rows})
    metrics = METRICS + tuple(m for m in TRUE_METRICS if rows and m in rows[0])
    grouped = {}
    for row in rows:
        key = (row["method"], row["workload_seed"])
        grouped.setdefault(key, {metric: [] for metric in metrics})
        for metric in metrics:
            grouped[key][metric].append(float(row[metric]))
    block_values = {
        key: {metric: float(np.mean(values)) for metric, values in data.items()}
        for key, data in grouped.items()
    }
    output = []
    for method in methods:
        for metric in metrics:
            values = np.array([data[metric] for (m, _), data in block_values.items()
                               if m == method])
            mean, low, high = mean_ci(values)
            output.append({"kind": "summary", "method": method, "metric": metric,
                           "n_blocks": len(values), "mean": mean,
                           "ci_low": low, "ci_high": high})
    for baseline in COMPARISONS:
        if baseline not in methods or "Proposed" not in methods:
            continue
        pvalues, pending = [], []
        for metric in metrics:
            proposed = {block: data[metric] for (method, block), data in block_values.items()
                        if method == "Proposed"}
            control = {block: data[metric] for (method, block), data in block_values.items()
                       if method == baseline}
            blocks = sorted(set(proposed) & set(control))
            delta = np.array([proposed[b] - control[b] for b in blocks])
            p = sign_pvalue(delta)
            pvalues.append(p)
            pending.append((metric, delta, p, len(blocks)))
        for (metric, delta, p, n), padj in zip(pending, _family_holm(pending)):
            mean, low, high = mean_ci(delta)
            output.append({"kind": "paired", "baseline": baseline,
                           "metric": metric, "n_blocks": n,
                           "delta_proposed_minus_baseline": mean,
                           "ci_low": low, "ci_high": high,
                           "p_sign": p, "p_holm": padj})
    for left, right in PRIMARY_PAIRS:
        if left not in methods or right not in methods:
            continue
        pvalues, pending = [], []
        for metric in metrics:
            lhs = {block: data[metric] for (method, block), data in block_values.items()
                   if method == left}
            rhs = {block: data[metric] for (method, block), data in block_values.items()
                   if method == right}
            blocks = sorted(set(lhs) & set(rhs))
            delta = np.array([lhs[b] - rhs[b] for b in blocks])
            p = sign_pvalue(delta)
            pvalues.append(p)
            pending.append((metric, delta, p, len(blocks)))
        for (metric, delta, p, n), padj in zip(pending, _family_holm(pending)):
            mean, low, high = mean_ci(delta)
            output.append({"kind": "primary_paired", "method": left,
                           "baseline": right, "metric": metric, "n_blocks": n,
                           "delta_method_minus_baseline": mean,
                           "ci_low": low, "ci_high": high,
                           "p_sign": p, "p_holm": padj})
    return output


def write_report(rows: list[dict], path: Path) -> None:
    report = analyze_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in report for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = read_csv(args.episodes)
    write_report(rows, args.output)


if __name__ == "__main__":
    main()
