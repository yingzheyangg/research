"""R3-H4: destination choice (scheduling) coupled with path-aware transfer estimates."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

from research_1_metric.core import DEADLINE_SHARE

from .network import Episode, Flow
from .sim import allocate, estimate, evaluate, flow_delay, own_load, path_arrays

SCHEDULERS = ("random", "nearest", "node-level", "coupled", "coupled-oracle")
N_CAND = 3


def candidates(ep: Episode, seed: int, comp_range=(0.4, 0.9)):
    rng = np.random.default_rng(seed + 11_000_029)
    N = ep.cfg.domains * ep.cfg.nodes_per_domain
    out = []
    for step in ep.flows:
        row = []
        for f in step:
            others = [n for n in range(N) if n != f.src]
            dests = rng.choice(others, size=N_CAND, replace=False)
            comp = f.budget / DEADLINE_SHARE * rng.uniform(*comp_range, size=N_CAND)
            row.append((dests, comp))
        out.append(row)
    return out


def route(ep: Episode, scheduler: str, beliefs, cands, seed: int):
    cfg, topo = ep.cfg, ep.topo
    means, stds, seen = beliefs
    z = NormalDist().inv_cdf(1.0 - cfg.chance_epsilon)
    rng = np.random.default_rng(seed + 13_000_031)
    E, H = topo.n_edges, cfg.horizon
    est = "oracle" if scheduler == "coupled-oracle" else "robust"
    coupled = scheduler.startswith("coupled")
    active, plans, chosen = [], [], []
    for t in range(H):
        bg_est = estimate(est, cfg, ep, t, means, stds, seen, z)
        res = np.maximum(topo.cap * (1.0 - bg_est), cfg.residual_floor * topo.cap)
        step = []
        for flow, (dests, comp) in zip(ep.flows[t], cands[t]):
            dom = int(topo.domain[flow.src])
            mine = np.zeros(E)
            for end, d, load in active:
                if end > t and (cfg.coordination == "central"
                                or (cfg.coordination == "domain" and d == dom)):
                    mine += load
            base = bg_est * topo.cap + mine
            options = [path_arrays(topo, Flow(flow.src, int(d), flow.bits, flow.budget, flow.profile),
                                   cfg.k_paths) for d in dests]
            xs = None
            if scheduler == "random":
                k = int(rng.integers(len(dests)))
            elif scheduler == "nearest":
                k = int(np.argmin([props[0] for _, props in options]))
            elif scheduler == "node-level":
                k = int(np.argmin([props[0] + flow.bits / res[masks[0]].min() + c
                                   for (masks, props), c in zip(options, comp)]))
            else:
                xs = [allocate(cfg, topo, flow, m, p, base) for m, p in options]
                k = int(np.argmin([flow_delay(cfg, topo.cap, base, m, p, x, flow.bits)[0] + c
                                   for (m, p), x, c in zip(options, xs, comp)]))
            masks, props = options[k]
            x = xs[k] if xs is not None else allocate(cfg, topo, flow, masks, props, base)
            _, transfer = flow_delay(cfg, topo.cap, base, masks, props, x, flow.bits)
            hold, load = own_load(cfg, masks, x, flow.bits, transfer)
            active.append((t + hold, dom, load))
            step.append((x, masks, props))
            chosen.append((float(comp[k]), flow.budget / DEADLINE_SHARE))
        plans.append(step)
    return plans, chosen


def evaluate_e2e(ep: Episode, plans, chosen):
    res, delays = evaluate(ep, plans, per_flow=True)
    comp = np.array([c for c, _ in chosen])
    D = np.array([d for _, d in chosen])
    e2e = np.array(delays) + comp
    ratio = e2e / D
    return {
        "e2e_viol": float((e2e > D).mean()),
        "e2e_ratio_mean": float(ratio.mean()),
        "e2e_ratio_p95": float(np.percentile(ratio, 95)),
        "xfer_ratio_p95": res["ratio_p95"],
        "xfer_viol": res["viol"],
        "inter_sat90": res["inter_sat90"],
    }
