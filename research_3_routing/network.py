from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

from research_1_metric import scenario as r1_scenario
from research_1_metric.core import DEADLINE_SHARE

MAX_BG = 0.95
ZOO_DIR = Path(__file__).resolve().parent / "data" / "topologyzoo"
OC_RATES = {"OC-192": 9.953e9, "OC-48": 2.488e9, "OC-12": 622e6, "OC-3": 155e6}
FIBER_SPEED = 2.0e8
EARTH_R = 6.371e6


@dataclass(frozen=True)
class Config:
    domains: int = 4
    nodes_per_domain: int = 4
    horizon: int = 48
    flows_per_step: float = 6.0
    cross_domain_prob: float = 0.7
    intra_cap: float = 4e10
    inter_cap: float = 1e10
    cap_sigma: float = 0.3
    intra_prop: float = 0.002
    inter_prop: tuple[float, float] = (0.02, 0.06)
    bg_mean_intra: float = 0.30
    bg_mean_inter: float = 0.45
    bg_link_jitter: float = 0.08
    bg_sigma: float = 0.12
    load_persistence: float = 0.86
    visibility: float = 0.45
    mask_persistence: float = 0.82
    report_period: int = 1
    report_delay: int = 1
    obs_noise: float = 0.03
    k_paths: int = 4
    chance_epsilon: float = 0.15
    chunks: int = 8
    delta: float = 60.0
    util_weight: float = 0.3
    queue_scale: float = 0.002
    residual_floor: float = 0.02
    coordination: str = "domain"
    topology: str = "synthetic"
    bits_scale: float = 1.0
    objective: str = "maxutil"


@dataclass
class Topology:
    graph: nx.Graph
    edges: list
    cap: np.ndarray
    prop: np.ndarray
    inter: np.ndarray
    domain: np.ndarray
    _paths: dict = field(default_factory=dict)

    @property
    def n_edges(self):
        return len(self.edges)

    def candidate_paths(self, src, dst, k):
        key = (src, dst, k)
        if key not in self._paths:
            gen = nx.shortest_simple_paths(self.graph, src, dst, weight="w")
            out = []
            for nodes in itertools.islice(gen, k):
                eids = np.array([self.graph[a][b]["eid"] for a, b in zip(nodes[:-1], nodes[1:])])
                m = np.zeros(self.n_edges, dtype=bool)
                m[eids] = True
                out.append((m, float(self.prop[eids].sum())))
            self._paths[key] = out
        return self._paths[key]


def _xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def _geo_clusters(lat, lon, k):
    """Deterministic k-means on the sphere (farthest-point init) so domains are contiguous regions."""
    pts = _xyz(lat, lon)
    centers = [pts[int(np.argmin(lon))]]
    while len(centers) < k:
        d = np.min([np.linalg.norm(pts - c, axis=1) for c in centers], axis=0)
        centers.append(pts[int(np.argmax(d))])
    centers = np.array(centers)
    for _ in range(50):
        lab = np.argmin(np.linalg.norm(pts[:, None] - centers[None], axis=2), axis=1)
        new = np.array([pts[lab == j].mean(axis=0) if (lab == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return lab


@lru_cache(maxsize=None)
def _zoo(name, k):
    g = nx.read_gml(ZOO_DIR / f"{name}.gml", label="id")
    ids = sorted(g.nodes)
    lat = np.array([g.nodes[i]["Latitude"] for i in ids], dtype=float)
    lon = np.array([g.nodes[i]["Longitude"] for i in ids], dtype=float)
    lab = _geo_clusters(lat, lon, k)
    if np.bincount(lab, minlength=k).min() < 2:
        raise ValueError(f"{name}: a domain has fewer than 2 nodes for k={k}")
    index = {nid: j for j, nid in enumerate(ids)}
    xyz = _xyz(lat, lon)
    edges, cap, prop, inter = [], [], [], []
    for u, v, d in g.edges(data=True):
        if "LinkSpeedRaw" in d:
            c = float(d["LinkSpeedRaw"])
        elif d.get("LinkType") in OC_RATES:
            c = OC_RATES[d["LinkType"]]
        else:
            raise ValueError(f"{name}: no capacity for edge {u}-{v}")
        a, b = index[u], index[v]
        ang = float(np.arccos(np.clip(xyz[a] @ xyz[b], -1.0, 1.0)))
        edges.append((a, b))
        cap.append(c)
        prop.append(EARTH_R * ang / FIBER_SPEED)
        inter.append(bool(lab[a] != lab[b]))
    return edges, np.array(cap), np.array(prop), np.array(inter), lab


def build_zoo_topology(cfg: Config) -> Topology:
    edges, cap, prop, inter, lab = _zoo(cfg.topology, cfg.domains)
    g = nx.Graph()
    g.add_nodes_from(range(len(lab)))
    for eid, ((a, b), p) in enumerate(zip(edges, prop)):
        g.add_edge(a, b, eid=eid, w=float(p) + 0.001)
    return Topology(g, list(edges), cap.copy(), prop.copy(), inter.copy(), lab.copy())


def build_topology(cfg: Config, rng) -> Topology:
    if cfg.topology != "synthetic":
        return build_zoo_topology(cfg)
    n, D = cfg.nodes_per_domain, cfg.domains
    g = nx.Graph()
    g.add_nodes_from(range(D * n))
    pairs = []
    for d in range(D):
        base = d * n
        for i in range(n):
            pairs.append((base + i, base + (i + 1) % n, False))
        pairs.append((base, base + 2, False))
    for d in range(D if D > 1 else 0):
        e = (d + 1) % D
        pairs.append((d * n + 2, e * n + 0, True))
        pairs.append((d * n + 1, e * n + 3, True))
    if D >= 4:
        for d in range(D // 2):
            pairs.append((d * n + 3, (d + D // 2) * n + 1, True))
    edges, cap, prop, inter = [], [], [], []
    for u, v, is_inter in pairs:
        if g.has_edge(u, v):
            continue
        base = cfg.inter_cap if is_inter else cfg.intra_cap
        cap.append(base * float(np.exp(cfg.cap_sigma * rng.standard_normal())))
        p = float(rng.uniform(*cfg.inter_prop)) if is_inter else cfg.intra_prop
        prop.append(p)
        inter.append(is_inter)
        g.add_edge(u, v, eid=len(edges), w=p + 0.001)
        edges.append((u, v))
    domain = np.repeat(np.arange(D), n)
    return Topology(g, edges, np.array(cap), np.array(prop), np.array(inter), domain)


@dataclass
class Flow:
    src: int
    dst: int
    bits: float
    budget: float
    profile: str


@dataclass
class Episode:
    cfg: Config
    topo: Topology
    mu: np.ndarray
    bg: np.ndarray
    flows: list


def generate_episode_fixed(seed: int, cfg: Config, placements_path):
    """Generate the network state and replace flows with Research 2 placements."""
    import pandas as pd
    ep = generate_episode(seed, cfg)
    table = pd.read_csv(placements_path)
    rows = table[table.workload_seed == seed]
    flows = [[] for _ in range(cfg.horizon)]
    for row in rows.itertuples():
        t = int(row.arrival_step)
        if not 0 <= t < cfg.horizon:
            continue
        budget = max(float(row.deadline), 1e-6)
        flows[t].append(Flow(int(row.src_node), int(row.compute_node),
                             float(row.bits), budget, str(row.profile)))
    return Episode(cfg, ep.topo, ep.mu, ep.bg, flows)


def class_mean(cfg, inter):
    return np.where(inter, cfg.bg_mean_inter, cfg.bg_mean_intra)


def prior_std(cfg):
    return float(np.hypot(cfg.bg_sigma, cfg.bg_link_jitter))


def generate_episode(seed: int, cfg: Config) -> Episode:
    rng = np.random.default_rng(seed)
    topo = build_topology(cfg, rng)
    E, H = topo.n_edges, cfg.horizon
    mu = np.clip(class_mean(cfg, topo.inter) + cfg.bg_link_jitter * rng.standard_normal(E), 0.05, 0.85)
    rho, s = cfg.load_persistence, cfg.bg_sigma
    bg = np.empty((H, E))
    bg[0] = mu + s * rng.standard_normal(E)
    for t in range(1, H):
        bg[t] = mu + rho * (bg[t - 1] - mu) + s * np.sqrt(1 - rho ** 2) * rng.standard_normal(E)
    bg = np.clip(bg, 0.0, MAX_BG)

    counts = np.maximum(rng.poisson(cfg.flows_per_step, size=H), 1)
    tasks = r1_scenario.generate_tasks(int(counts.sum()), rng, mix="mixed")
    tasks = [tasks[i] for i in rng.permutation(len(tasks))]
    N = topo.graph.number_of_nodes()
    flows, i = [], 0
    for t in range(H):
        step = []
        for _ in range(counts[t]):
            tk = tasks[i]
            i += 1
            src = int(rng.integers(N))
            cross = rng.random() < cfg.cross_domain_prob and cfg.domains > 1
            while True:
                dst = int(rng.integers(N))
                same = topo.domain[dst] == topo.domain[src]
                if dst != src and (same != cross):
                    break
            step.append(Flow(src, dst, cfg.bits_scale * float(tk.bits_in + tk.bits_out),
                             float(DEADLINE_SHARE * tk.deadline), tk.profile))
        flows.append(step)
    return Episode(cfg, topo, mu, bg, flows)


def build_beliefs(ep: Episode, seed: int):
    """Per-step belief (mean, std, seen) of background load on each link; flows are not observed."""
    cfg, topo = ep.cfg, ep.topo
    E, H = topo.n_edges, cfg.horizon
    rng = np.random.default_rng(seed + 7_000_003)
    v, lam = cfg.visibility, cfg.mask_persistence
    stay, enter = v + (1 - v) * lam, v * (1 - lam)
    prior_m = class_mean(cfg, topo.inter)
    pstd = prior_std(cfg)
    rho = cfg.load_persistence
    mask = rng.random(E) < v
    obs_val = np.zeros(E)
    obs_time = np.full(E, -1)
    phase = np.arange(E) % cfg.report_period
    means, stds = np.empty((H, E)), np.empty((H, E))
    seen_hist = np.zeros((H, E), dtype=bool)
    for t in range(H):
        if t > 0:
            u = rng.random(E)
            mask = np.where(mask, u < stay, u < enter)
        measured = t - cfg.report_delay
        report = mask & ((t + phase) % cfg.report_period == 0) & (measured >= 0)
        noise = cfg.obs_noise * rng.standard_normal(E)
        if report.any():
            obs_val = np.where(report, ep.bg[max(measured, 0)] + noise, obs_val)
            obs_time = np.where(report, measured, obs_time)
        seen = obs_time >= 0
        age = np.where(seen, t - obs_time, 0)
        decay = np.where(seen, rho ** age, 0.0)
        means[t] = prior_m + decay * (obs_val - prior_m)
        var = pstd ** 2 * (1 - decay ** 2) + cfg.obs_noise ** 2 * decay ** 2
        stds[t] = np.sqrt(var)
        seen_hist[t] = seen
    return np.clip(means, 0.0, MAX_BG), stds, seen_hist
