"""Pick the allocation objective on selection seeds 1000-1011 using a routing-only criterion:
the oracle must not lose to information-free ECMP. Information-value results are not used."""
from __future__ import annotations

import itertools
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from .network import Config, build_beliefs, generate_episode
from .sim import evaluate, route_episode

SEEDS = range(1000, 1012)
PERSIST = dict(bg_link_jitter=0.3, load_persistence=0.95, bg_sigma=0.2)
SETTINGS = {
    "abilene-default": dict(topology="Abilene", domains=3, flows_per_step=6.16, bits_scale=0.8556),
    "abilene-persistent": dict(topology="Abilene", domains=3, flows_per_step=6.16, bits_scale=0.8556, **PERSIST),
    "synthetic-persistent": dict(flows_per_step=18.0, **PERSIST),
}
VARIANTS = [("maxutil", 0.3), ("sqload", 0.3), ("sqload", 1.0), ("sqload", 3.0)]


def run(job):
    sname, obj, w, seed = job
    cfg = replace(Config(), visibility=0.7, objective=obj, util_weight=w, **SETTINGS[sname])
    ep = generate_episode(seed, cfg)
    b = build_beliefs(ep, seed)
    r = {m: evaluate(ep, route_episode(ep, m, b, cfg), cfg)["ratio_p95"] for m in ("ecmp", "oracle", "robust")}
    return sname, obj, w, seed, r


def main():
    jobs = [(s, o, w, seed) for s, (o, w), seed in itertools.product(SETTINGS, VARIANTS, SEEDS)]
    with Pool(4) as pool:
        res = pool.map(run, jobs)
    print(f"{'setting':22s} {'objective':8s} {'w':>4s}  oracle   robust   ecmp    oracle-ecmp")
    for s, (o, w) in itertools.product(SETTINGS, VARIANTS):
        rows = [r for (sn, on, wn, _, r) in res if (sn, on, wn) == (s, o, w)]
        m = {k: np.mean([r[k] for r in rows]) for k in ("oracle", "robust", "ecmp")}
        print(f"{s:22s} {o:8s} {w:4.1f}  {m['oracle']:.3f}   {m['robust']:.3f}   {m['ecmp']:.3f}   {m['oracle']-m['ecmp']:+.3f}")


if __name__ == "__main__":
    main()
