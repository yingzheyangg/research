"""Convert the Azure packing trace (VM requests) to the job schema used by the replay.

The replay reads ``duration``, ``cpu``, ``memory`` and ``instances_num`` per row
(``model._trace_calibrated_tasks``); the Alibaba file gives durations in seconds,
cpu in cores, memory as a machine fraction and the number of instances of a job.
The Azure trace is mapped as follows:

* a job is the set of VM requests of one tenant that start in the same minute
  (``instances_num`` = their number); VMs that started before the collection began
  and VMs without a recorded end are dropped;
* duration = mean VM lifetime of the job, cpu = core fraction and memory = memory
  fraction of the job's first VM type;
* Azure lifetimes, core fractions and memory fractions are far larger than the
  Alibaba values, so each is multiplied by one constant that matches its median on
  the first 60% of the (chronologically sorted) jobs, i.e. the training block, to
  the Alibaba median, and clipped to the Alibaba range.  Distribution shapes,
  including the heavier duration tail and the small instance counts, are kept;
* jobs are sorted by start time and thinned systematically to the size of the
  Alibaba file, so that the 60/20/20 train/validation/test row blocks are
  consecutive time segments of the 14 days.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALIBABA = HERE.parent / "CloudSimPy" / "playground" / "Non_DAG" / "jobs_files" / "jobs.csv"
DEFAULT_OUTPUT = HERE / "data" / "azure_packing_jobs.csv"
FIELDS = ("", "submit_time", "duration", "cpu", "memory", "job_id", "task_id",
          "instances_num", "disk")


def alibaba_reference(path=ALIBABA):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for key in ("duration", "cpu", "memory"):
        values = np.array([float(r[key]) for r in rows])
        out[key] = (float(np.median(values)), float(values.min()), float(values.max()))
    out["rows"] = len(rows)
    return out


def load_jobs(sqlite_path):
    con = sqlite3.connect(sqlite_path)
    cur = con.cursor()
    types = {}
    for vm_type, core, memory in cur.execute(
            "select vmTypeId, avg(core), avg(memory) from vmType group by vmTypeId"):
        types[vm_type] = (core, memory)
    groups = defaultdict(list)
    for tenant, vm_type, start, end in cur.execute(
            "select tenantId, vmTypeId, starttime, endtime from vm "
            "where starttime >= 0 and endtime is not null"):
        if vm_type in types and end > start:
            groups[(tenant, int(start * 1440))].append((start, (end - start) * 86400.0, vm_type))
    jobs = []
    for (tenant, minute), vms in groups.items():
        start = min(v[0] for v in vms)
        duration = float(np.mean([v[1] for v in vms]))
        core, memory = types[vms[0][2]]
        jobs.append((start, tenant, duration, core, memory, len(vms)))
    jobs.sort()
    return jobs


def convert(sqlite_path, output=DEFAULT_OUTPUT, reference=None):
    reference = reference or alibaba_reference()
    jobs = load_jobs(sqlite_path)
    stride = max(1, int(np.ceil(len(jobs) / reference["rows"])))
    jobs = jobs[::stride]
    fit = jobs[:int(0.6 * len(jobs))]
    scale = {}
    for name, column in (("duration", 2), ("cpu", 3), ("memory", 4)):
        scale[name] = reference[name][0] / float(np.median([j[column] for j in fit]))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for index, (start, tenant, duration, core, memory, count) in enumerate(jobs):
            clipped = {}
            for name, value in (("duration", duration), ("cpu", core), ("memory", memory)):
                _, low, high = reference[name]
                clipped[name] = min(max(value * scale[name], low), high)
            writer.writerow({"": index, "submit_time": start * 86400.0,
                             "duration": clipped["duration"], "cpu": clipped["cpu"],
                             "memory": clipped["memory"], "job_id": index, "task_id": 0,
                             "instances_num": count, "disk": 0})
    return {"jobs_before_thinning": len(jobs) * stride, "stride": stride, "rows": len(jobs),
            "scale": scale}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    summary = convert(args.sqlite, args.output)
    print(summary)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
