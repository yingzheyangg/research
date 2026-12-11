"""One-shot test-block run for PROTOCOL.md. Refuses to overwrite existing output."""
from __future__ import annotations

import csv
import itertools
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze_gap import boot
from .network import Config
from .run_diagnostic import run_one

OUT = Path(__file__).resolve().parent / "results" / "confirmation"
SEEDS = range(3000, 3048)
VIS = [0.0, 0.2, 0.45, 0.7, 1.0]
METHODS = ["prior-only", "zero-fill", "belief-mean", "robust", "oracle"]


def stress_config():
    return replace(Config(), flows_per_step=18.0, bg_link_jitter=0.3,
                   load_persistence=0.95, bg_sigma=0.2)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the test block has already been used")
    base = stress_config()
    jobs = [("visibility", v, s, replace(base, visibility=v), METHODS)
            for v, s in itertools.product(VIS, SEEDS)]
    with Pool(4) as pool:
        rows = [r for part in pool.imap_unordered(run_one, jobs) for r in part]
    OUT.mkdir(parents=True)
    path = OUT / "test_block.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    d = pd.DataFrame(rows)

    def piv(v, k):
        return d[d.value == v].pivot(index="seed", columns="method", values=k)

    def ci(x, level=97.5):
        rng = np.random.default_rng(20261130)
        x = np.asarray(x)
        m = rng.choice(x, size=(2000, len(x))).mean(axis=1)
        lo, hi = np.percentile(m, [100 - level, level])
        return x.mean(), lo, hi

    lines = []
    t = piv(0.7, "ratio_p95")
    for name, x in (("T1 belief-mean - prior-only @vis0.7", t["belief-mean"] - t["prior-only"]),
                    ("T2 robust - belief-mean @vis0.7", t["robust"] - t["belief-mean"])):
        m, lo, hi = ci(x, 98.75)
        lines.append(f"{name}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (Bonferroni 97.5%) pass={hi < 0}")
    lines.append("")
    lines.append("Reported (95% paired bootstrap), ratio_p95:")
    for v in VIS:
        t = piv(v, "ratio_p95")
        cells = []
        for a, b in (("belief-mean", "prior-only"), ("robust", "belief-mean"),
                     ("robust", "prior-only"), ("zero-fill", "prior-only"),
                     ("prior-only", "oracle"), ("belief-mean", "oracle"), ("robust", "oracle")):
            m, lo, hi = ci(t[a] - t[b], 97.5)
            cells.append(f"{a}-{b} {m:+.3f}[{lo:+.3f},{hi:+.3f}]")
        lines.append(f"vis={v}: " + "  ".join(cells))
    lines.append("")
    lines.append("Mean viol / inter_sat90 by method:")
    lines.append(d.groupby(["value", "method"])[["viol", "inter_sat90"]].mean().round(4).to_string())
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
