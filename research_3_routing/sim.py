from __future__ import annotations

from statistics import NormalDist

import numpy as np

from .network import Config, Episode, class_mean

U_CAP = 0.98


def path_arrays(topo, flow, k):
    paths = topo.candidate_paths(flow.src, flow.dst, k)
    return np.array([m for m, _ in paths]), np.array([p for _, p in paths])


def flow_delay(cfg, cap, D, masks, props, x, bits):
    """Delay of one flow under load D (bit/s) from others; a single link gives bits / residual capacity."""
    used = x > 0
    res = np.maximum(cap - D, cfg.residual_floor * cap)
    thr = np.where(masks[used], res, np.inf).min(axis=1)
    # A shared edge carries the aggregate fraction of the flow assigned to
    # every path using that edge.  Its residual capacity is therefore shared
    # proportionally, preventing two paths with a common bottleneck from each
    # receiving the full edge rate.
    own_fraction = (x[:, None] * masks).sum(axis=0)
    edge_rate = np.maximum(cap - D, cfg.residual_floor * cap)
    path_rate = np.where(masks[used], edge_rate / np.maximum(own_fraction, 1e-12), np.inf).min(axis=1)
    transfer = x[used] * bits / path_rate
    u = np.minimum(D / cap, U_CAP)
    queue = (masks[used] * (cfg.queue_scale * u / (1.0 - u))).sum(axis=1)
    per_path = props[used] + queue + transfer
    return float(per_path.max()), float(transfer.max())


def _compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def optimal_allocate(cfg, topo, flow, masks, props, base):
    """Enumerate the discrete chunk allocations used by the greedy solver."""
    best_score, best_x = np.inf, None
    for counts in _compositions(cfg.chunks, len(props)):
        x = np.asarray(counts, dtype=float) / cfg.chunks
        delay, transfer = flow_delay(cfg, topo.cap, base, masks, props, x, flow.bits)
        _, load = own_load(cfg, masks, x, flow.bits, transfer)
        used = masks[x > 0].any(axis=0)
        if cfg.objective == "sqload":
            pen = ((load / topo.cap) * ((base + load) / topo.cap)).sum()
        else:
            pen = ((base + load)[used] / topo.cap[used]).max()
        score = delay / flow.budget + cfg.util_weight * pen
        if score < best_score:
            best_score, best_x = score, x
    return best_x


def own_load(cfg, masks, x, bits, transfer):
    hold = max(1, int(np.ceil(transfer / cfg.delta)))
    return hold, (x * bits) @ masks / (hold * cfg.delta)


def allocate(cfg, topo, flow, masks, props, base):
    K, C = len(props), cfg.chunks
    cap = topo.cap
    x = np.zeros(K)
    for _ in range(C):
        best, best_p = np.inf, 0
        for p in range(K):
            x2 = x.copy()
            x2[p] += 1.0 / C
            delay, transfer = flow_delay(cfg, cap, base, masks, props, x2, flow.bits)
            _, load = own_load(cfg, masks, x2, flow.bits, transfer)
            used = masks[x2 > 0].any(axis=0)
            if cfg.objective == "sqload":
                pen = ((load / cap) * ((base + load) / cap)).sum()
            else:
                pen = ((base + load)[used] / cap[used]).max()
            score = delay / flow.budget + cfg.util_weight * pen
            if score < best:
                best, best_p = score, p
        x[best_p] += 1.0 / C
    return x


def single_path(cfg, topo, masks, base, widest):
    x = np.zeros(len(masks))
    if not widest:
        x[0] = 1.0
        return x
    res = np.maximum(topo.cap - base, 0.0)
    x[int(np.argmax([res[m].min() for m in masks]))] = 1.0
    return x


def predicted_single_path(cfg, topo, flow, masks, props, base):
    best, best_p = np.inf, 0
    for p in range(len(props)):
        x = np.zeros(len(props))
        x[p] = 1.0
        delay, _ = flow_delay(cfg, topo.cap, base, masks, props, x, flow.bits)
        if delay < best:
            best, best_p = delay, p
    x = np.zeros(len(props))
    x[best_p] = 1.0
    return x


METHODS = ("shortest", "ecmp", "widest", "prior-only", "zero-fill", "belief-mean", "robust", "oracle", "optimal")


def estimate(method, cfg, ep, t, means, stds, seen, z):
    prior = class_mean(cfg, ep.topo.inter)
    if method.startswith("sp-"):
        method = method[3:]
    if method == "oracle":
        return ep.bg[t]
    if method in ("prior-only", "widest-prior"):
        return prior
    if method == "zero-fill":
        return np.where(seen[t], means[t], 0.0)
    if method == "robust":
        return means[t] + z * stds[t]
    return means[t]


def route_episode(ep: Episode, method: str, beliefs, cfg: Config | None = None):
    cfg = cfg or ep.cfg
    topo = ep.topo
    means, stds, seen = beliefs
    z = NormalDist().inv_cdf(1.0 - cfg.chance_epsilon)
    E, H = topo.n_edges, cfg.horizon
    active = []
    plans = []
    for t in range(H):
        bg_est = estimate(method, cfg, ep, t, means, stds, seen, z)
        step_plans = []
        for flow in ep.flows[t]:
            masks, props = path_arrays(topo, flow, cfg.k_paths)
            dom = int(topo.domain[flow.src])
            mine = np.zeros(E)
            for end, d, load in active:
                if end > t and (cfg.coordination == "central" or (cfg.coordination == "domain" and d == dom)):
                    mine += load
            base = bg_est * topo.cap + mine
            if method in ("shortest", "widest", "widest-prior"):
                x = single_path(cfg, topo, masks, base, method != "shortest")
            elif method == "ecmp":
                x = np.full(len(props), 1.0 / len(props))
            elif method.startswith("sp-"):
                x = predicted_single_path(cfg, topo, flow, masks, props, base)
            elif method == "optimal":
                x = optimal_allocate(cfg, topo, flow, masks, props, base)
            else:
                x = allocate(cfg, topo, flow, masks, props, base)
            _, transfer = flow_delay(cfg, topo.cap, base, masks, props, x, flow.bits)
            hold, load = own_load(cfg, masks, x, flow.bits, transfer)
            active.append((t + hold, dom, load))
            step_plans.append((x, masks, props))
        plans.append(step_plans)
    return plans


def evaluate(ep: Episode, plans, cfg: Config | None = None, per_flow: bool = False):
    cfg = cfg or ep.cfg
    topo, H = ep.topo, cfg.horizon
    cap = topo.cap
    D = ep.bg * cap
    placed = []
    for t in range(H):
        for flow, (x, masks, props) in zip(ep.flows[t], plans[t]):
            _, transfer = flow_delay(cfg, cap, D[t], masks, props, x, flow.bits)
            hold, load = own_load(cfg, masks, x, flow.bits, transfer)
            D[t:t + hold] += load
            placed.append((t, flow, x, masks, props, load))
    delays, ratios, viol = [], [], []
    for t, flow, x, masks, props, load in placed:
        delay, _ = flow_delay(cfg, cap, D[t] - load, masks, props, x, flow.bits)
        delays.append(delay)
        ratios.append(delay / flow.budget)
        viol.append(delay > flow.budget)
    util = D / cap
    mean_u = util.mean(axis=0)
    inter = topo.inter
    mi = mean_u[inter]
    jain = float(mi.sum() ** 2 / (inter.sum() * (mi ** 2).sum())) if inter.any() and (mi ** 2).sum() > 0 else float("nan")
    ratios = np.array(ratios)
    out = {
        "delay_mean": float(np.mean(delays)),
        "ratio_mean": float(ratios.mean()),
        "ratio_p95": float(np.percentile(ratios, 95)),
        "ratio_p99": float(np.percentile(ratios, 99)),
        "viol": float(np.mean(viol)),
        "max_util": float(util.max()),
        "inter_sat90": float((util[:, inter] > 0.9).mean()) if inter.any() else float("nan"),
        "load_std": float(mean_u.std()),
        "jain_inter": jain,
        "flows": len(delays),
    }
    return (out, delays) if per_flow else out
