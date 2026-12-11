"""Shared-bottleneck and discrete-optimal control experiments."""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
from .network import Config, generate_episode, build_beliefs
from .sim import route_episode, evaluate

OUT = Path(__file__).parent / "results" / "optimal_control"
BASE = Config(visibility=.7, flows_per_step=18, k_paths=4)
SCENARIOS = {
    "independent": replace(BASE, cross_domain_prob=.7),
    "persistent": replace(BASE, bg_link_jitter=.3, load_persistence=.95, bg_sigma=.2),
    "low_visibility": replace(BASE, visibility=.2, bg_link_jitter=.3, load_persistence=.95, bg_sigma=.2),
    "abilene": replace(BASE, topology="Abilene", domains=3, flows_per_step=6.16, bits_scale=.8556),
}
METHODS = ("ecmp", "belief-mean", "robust", "optimal", "oracle")

def one(job):
    scenario, seed = job
    cfg = SCENARIOS[scenario]
    ep = generate_episode(seed, cfg)
    beliefs = build_beliefs(ep, seed)
    rows = []
    for method in METHODS:
        rows.append({"scenario": scenario, "seed": seed, "method": method,
                     **evaluate(ep, route_episode(ep, method, beliefs, cfg), cfg)})
    return rows

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(scenario, seed) for scenario in SCENARIOS for seed in range(1500, 1516)]
    with Pool(6) as pool:
        rows = [row for batch in pool.imap_unordered(one, jobs) for row in batch]
    pd.DataFrame(rows).sort_values(["scenario", "seed", "method"]).to_csv(OUT / "episodes.csv", index=False)
    print(f"wrote {len(rows)} rows to {OUT / 'episodes.csv'}")
