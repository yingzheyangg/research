"""Replay CloudSimPy Alibaba windows on CPU/GPU/NPU-like heterogeneous pools.

This is a real trace replay through the CloudSimPy event simulator, not a claim
of measurements from physical hardware.  The output is deliberately separate
from the POMDP experiment because this interface exposes cluster state to the
CloudSimPy heuristics.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CloudSimPy"))

from core.machine import MachineConfig  # noqa: E402
from playground.Non_DAG.algorithm.first_fit import FirstFitAlgorithm  # noqa: E402
from playground.Non_DAG.utils.csv_reader import CSVReader  # noqa: E402
from playground.Non_DAG.utils.episode import Episode  # noqa: E402
from torch_port import scenario as S  # noqa: E402
from torch_port import protocol as P  # noqa: E402
from torch_port import cpn  # noqa: E402
from torch_port.heuristics import (  # noqa: E402
    CongestionAware, CostAware, ShortestTaskFirst, SpeedAware,
)
from torch_port.metrics import average_completion, average_slowdown  # noqa: E402


METHODS = {
    "FirstFit": FirstFitAlgorithm,
    "SJF": ShortestTaskFirst,
    "SpeedAware": SpeedAware,
    "CostAware": CostAware,
    "CongestionAware": CongestionAware,
}


def profile(name: str):
    if name == "cpu":
        pool = [(S.CORE, 5, 64, 1.2, 1.0, None)]
        accel = 0
    elif name == "gpu":
        pool = S.DEFAULT_POOL
        accel = 1
    elif name == "npu":
        pool = [(S.CORE, 3, 64, 1.2, 1.0, None),
                (S.GPU, 2, 32, 0.6, 1.0, {2: 8.0}),
                (S.EDGE, 4, 16, 0.3, 0.5, None)]
        accel = 2
    else:
        raise ValueError(name)
    return pool, accel


def run_one(offset: int, jobs: int, profile_name: str, method: str,
            bandwidth: float) -> dict:
    pool, accel = profile(profile_name)
    configs = S.build_machines(pool)
    job_configs = CSVReader(str(ROOT / "CloudSimPy" / P.JOBS_CSV)).generate(offset, jobs)
    S.assign_data(job_configs, seed=cpn.DATA_SEED_BASE + offset)
    for job in job_configs:
        for task in job.task_configs:
            if accel:
                task.accel_class = accel
    topology = S.build_topology(bandwidth=bandwidth)
    episode = Episode(configs, job_configs, METHODS[method](), None,
                      topology_config=topology)
    episode.run()
    return {
        "profile": profile_name,
        "offset": offset,
        "jobs": jobs,
        "method": method,
        "makespan": float(episode.env.now),
        "avg_completion": float(average_completion(episode)),
        "avg_slowdown": float(average_slowdown(episode)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--start-offset", type=int, default=500)
    parser.add_argument("--bandwidth", type=float, default=120.0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "publication" / "research_2_real_replay.csv")
    args = parser.parse_args(argv)
    offsets = [args.start_offset + i * args.jobs for i in range(args.windows)]
    rows = []
    for profile_name in ("cpu", "gpu", "npu"):
        for offset in offsets:
            for method in METHODS:
                rows.append(run_one(offset, args.jobs, profile_name, method,
                                     args.bandwidth))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")
    for profile_name in ("cpu", "gpu", "npu"):
        for method in METHODS:
            values = [r["avg_slowdown"] for r in rows
                      if r["profile"] == profile_name and r["method"] == method]
            sd = np.std(values, ddof=1) if len(values) > 1 else 0.0
            print(f"{profile_name:>3} {method:<16} mean_slowdown={np.mean(values):.4f} "
                  f"sd={sd:.4f}")


if __name__ == "__main__":
    main()
