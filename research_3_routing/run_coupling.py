"""R3-H4 exploratory run on development seeds (1000-1999 only)."""
from __future__ import annotations

import argparse
import csv
import itertools
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from .analyze_gap import boot
from .coupling import SCHEDULERS, candidates, evaluate_e2e, route
from .network import Config, build_beliefs, generate_episode

OUT = Path(__file__).resolve().parent / "results"
REGIMES = {
    "default": dict(visibility=0.45),
    "stress": dict(visibility=0.7, bg_link_jitter=0.3, load_persistence=0.95, bg_sigma=0.2),
}
COMP = {"tight": (0.4, 0.9), "loose": (0.2, 0.7)}


def run_one(job):
    regime, comp_name, seed, cfg = job
    ep = generate_episode(seed, cfg)
    beliefs = build_beliefs(ep, seed)
    cands = candidates(ep, seed, COMP[comp_name])
    rows = []
    for s in SCHEDULERS:
        plans, chosen = route(ep, s, beliefs, cands, seed)
        rows.append({"regime": regime, "comp": comp_name, "seed": seed, "scheduler": s,
                     **evaluate_e2e(ep, plans, chosen)})
    return rows


def summarize(rows):
    d = pd.DataFrame(rows)
    f = lambda x: "{:+.4f} [{:+.4f}, {:+.4f}]".format(*boot(x))
    lines = []
    for (regime, comp), g in d.groupby(["regime", "comp"]):
        lines.append(f"[{regime}, compute={comp}] n_seeds={g.seed.nunique()}")
        m = g.groupby("scheduler")[["e2e_viol", "e2e_ratio_p95", "xfer_ratio_p95"]].mean().round(4)
        lines.append(m.loc[list(SCHEDULERS)].to_string())
        for metric in ("e2e_viol", "e2e_ratio_p95"):
            p = g.pivot(index="seed", columns="scheduler", values=metric)
            lines.append(f"  {metric}: coupled - node-level {f(p['coupled'] - p['node-level'])}"
                         f" | coupled-oracle - coupled {f(p['coupled-oracle'] - p['coupled'])}"
                         f" | node-level - nearest {f(p['node-level'] - p['nearest'])}")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="coupling")
    args = ap.parse_args()
    jobs = [(r, c, s, replace(Config(), flows_per_step=18.0, **REGIMES[r]))
            for r, c, s in itertools.product(REGIMES, COMP, range(1000, 1000 + args.seeds))]
    with Pool(args.workers) as pool:
        rows = [r for part in pool.imap_unordered(run_one, jobs) for r in part]
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{args.out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = summarize(rows)
    (OUT / f"{args.out}_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
