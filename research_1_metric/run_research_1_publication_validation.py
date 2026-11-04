"""Experiment G: independent benchmark-suite validation of Research 1."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import core
from . import scenario as sc
from . import stats as st
from .run_research_1 import ENG_BOUNDS, Trial


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "publication"
TRACE = HERE.parent / "CloudSimPy" / "playground" / "Non_DAG" / "jobs_files" / "jobs.csv"

ARMS = (
    ("game", "game", "utility"),
    ("game-dq", "game_dq", "utility"),
    ("dq-dim", "dq_dim", "utility"),
    ("entropy", "entropy", "utility"),
    ("equal", "equal", "utility"),
    ("score-only", "game", "score_only"),
    ("match-only", "game", "match_only"),
)


@lru_cache(maxsize=1)
def trace_rows():
    with TRACE.open(newline="", encoding="utf-8") as handle:
        return tuple(csv.DictReader(handle))


def alibaba_tasks(count, seed, rng):
    rows = trace_rows()
    start = seed % max(len(rows) - count, 1)
    tasks = sc.generate_tasks(count, rng, mix="mixed")
    for task, row in zip(tasks, rows[start:start + count]):
        duration = max(float(row["duration"]), 0.1)
        cpu = max(float(row["cpu"]), 0.05)
        memory = max(float(row["memory"]), 1e-4)
        instances = max(int(row["instances_num"]), 1)
        duration_scale = float(np.clip(duration / 80.0, 0.20, 5.0))
        parallel_scale = float(np.clip(np.log1p(instances) / 3.0, 0.35, 2.5))
        work_scale = duration_scale * np.sqrt(cpu) * np.sqrt(parallel_scale)
        for name in ("work_cpu", "work_gpu", "work_npu", "mem_traffic"):
            setattr(task, name, getattr(task, name) * work_scale)
        task.bits_in *= parallel_scale
        task.bits_out *= parallel_scale
        task.io_mb *= parallel_scale
        task.mem_req *= float(np.clip(memory / 0.01, 0.5, 2.5))
        task.deadline = max(task.deadline * np.sqrt(duration_scale), 2.0 * duration)
    return tasks


def benchmark_suites(count, seed):
    rng = np.random.default_rng(seed)
    return {
        "mixed-id": sc.generate_tasks(count, rng, mix="mixed"),
        "cpu-ood": sc.generate_tasks(count, rng, mix="cpu_batch"),
        "gpu-ood": sc.generate_tasks(count, rng, mix="gpu_train"),
        "npu-ood": sc.generate_tasks(count, rng, mix="npu_infer"),
        "etl-ood": sc.generate_tasks(count, rng, mix="data_etl"),
        "alibaba-calibrated": alibaba_tasks(count, seed + 500000, rng),
    }


def utility(out, task, match, rule):
    if rule == "score_only":
        return np.asarray(out["s"], dtype=float)
    if rule == "match_only":
        return np.asarray(match, dtype=float)
    return core.rank_utility(out["s"], match, task.beta)


def evaluate_suite(trial, X, public, suite, tasks, outputs):
    times = sc.true_time_matrix(X, tasks)
    rows = []
    for arm, _, rule in ARMS:
        out = outputs[arm]
        for j, task in enumerate(tasks):
            chosen, candidate, match = core.select_node(
                out, X, public, task, rule=rule, match_mode="asymmetric"
            )
            ids = np.flatnonzero(candidate & np.isfinite(times[:, j]))
            base = {"trial": trial, "suite": suite, "arm": arm,
                    "task": j, "profile": task.profile,
                    "candidate_count": int(ids.size)}
            if chosen < 0 or ids.size == 0 or not np.isfinite(times[chosen, j]):
                rows.append({**base, "selected_time": np.nan, "best_time": np.nan,
                             "regret": np.nan, "hit": np.nan, "ndcg5": np.nan,
                             "top5": np.nan, "violation": np.nan,
                             "best_violation": np.nan})
                continue
            best_time = float(times[ids, j].min())
            gains = best_time / times[ids, j]
            scores = utility(out, task, match, rule)[ids]
            regret = float(times[chosen, j] / best_time - 1.0)
            rows.append({
                **base,
                "selected_time": float(times[chosen, j]),
                "best_time": best_time,
                "regret": regret,
                "hit": int(np.isclose(times[chosen, j], best_time)),
                "ndcg5": st.ndcg_at_k(gains, scores, 5),
                "top5": st.topk_overlap(gains, scores, 5),
                "violation": int(times[chosen, j] > task.deadline),
                "best_violation": int(best_time > task.deadline),
            })
    return rows


def run(trials=30, tasks_per_suite=100, nodes=300):
    rows = []
    for trial in range(trials):
        tr = Trial(12000 + trial, M=nodes, ratio=0.5, mask_mode="attribute",
                   heterogeneity=1.0, redundancy=0.3, n_tr=8, n_te=4,
                   j_eval=120, j_task=50, j_cal=120, sigma_profile="uniform")
        record = tr.calib_records()
        pipes, outputs = {}, {}
        for arm, weight, _ in ARMS:
            if weight in pipes:
                pipe = pipes[weight]
            else:
                pipe = core.Pipeline(
                    weight=weight,
                    missing="exclude",
                    bounds="frozen",
                    ideal="frozen",
                    given_bounds=ENG_BOUNDS,
                    calib=record,
                    label=arm,
                ).fit(tr.X_tr, tr.pub_tr)
                pipes[weight] = pipe
            pipes[arm] = pipe
            outputs[arm] = pipe.score(tr.snap_te[0], tr.pub)
        # score-only and match-only deliberately reuse the exact game score.
        outputs["score-only"] = outputs["game"]
        outputs["match-only"] = outputs["game"]
        suites = benchmark_suites(tasks_per_suite, 800000 + trial * tasks_per_suite)
        for name, tasks in suites.items():
            rows.extend(evaluate_suite(trial, tr.snap_te[0], tr.pub, name, tasks, outputs))
        print(f"trial {trial + 1}/{trials}", flush=True)
    return rows


def write(rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "research_1_g_benchmark_validation.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--tasks-per-suite", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=300)
    args = parser.parse_args()
    rows = run(args.trials, args.tasks_per_suite, args.nodes)
    path = write(rows)
    print(f"rows={len(rows)} -> {path}")


if __name__ == "__main__":
    main()
