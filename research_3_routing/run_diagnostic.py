"""Information-gap diagnostic: development seeds only (1000-1999); test block 3000+ is reserved."""
from __future__ import annotations

import argparse
import csv
import itertools
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from .network import Config, build_beliefs, generate_episode
from .sim import METHODS, evaluate, route_episode

OUT = Path(__file__).resolve().parent / "results"
DEV_SEEDS = range(1000, 2000)

SWEEPS = {
    "visibility": ("visibility", [0.0, 0.2, 0.45, 0.7, 1.0]),
    "delay": ("report_delay", [0, 1, 3, 6]),
    "period": ("report_period", [1, 3, 6, 12]),
    "load": ("flows_per_step", [6.0, 12.0, 18.0, 24.0]),
    "k_paths": ("k_paths", [1, 2, 4, 6]),
    "coordination": ("coordination", ["central", "domain", "none"]),
    "domains": ("domains", [2, 3, 6]),
    "nodes": ("nodes_per_domain", [4, 6]),
    "jitter": ("bg_link_jitter", [0.08, 0.15, 0.25]),
    "sigma": ("bg_sigma", [0.12, 0.20, 0.30]),
}


def run_one(job):
    sweep, value, seed, cfg, methods = job
    ep = generate_episode(seed, cfg)
    beliefs = build_beliefs(ep, seed)
    rows = []
    for m in methods:
        res = evaluate(ep, route_episode(ep, m, beliefs, cfg), cfg)
        rows.append({"sweep": sweep, "value": value, "seed": seed, "method": m, **res})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="+", default=["visibility"], choices=list(SWEEPS))
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--out", default="diagnostic")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--flows", type=float, default=Config.flows_per_step)
    ap.add_argument("--set", nargs="*", default=[], help="Config overrides, e.g. bg_sigma=0.3")
    args = ap.parse_args()
    defaults = Config()
    extra = {}
    for item in args.set:
        key, val = item.split("=")
        extra[key] = type(getattr(defaults, key))(val)
    base = replace(defaults, flows_per_step=args.flows, **extra)
    jobs = []
    for sw in args.sweeps:
        field, values = SWEEPS[sw]
        for v, seed in itertools.product(values, range(args.seed_start, args.seed_start + args.seeds)):
            jobs.append((sw, v, seed, replace(base, **{field: v}), args.methods))
    with Pool(args.workers) as pool:
        rows = [r for part in pool.imap_unordered(run_one, jobs) for r in part]
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{args.out}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
