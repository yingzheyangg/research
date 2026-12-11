"""Research 2 placement table replay in the Research 3 transport model."""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
from .network import Config, build_beliefs, generate_episode_fixed
from .sim import evaluate, route_episode

ROOT = Path(__file__).parent
PLACEMENTS = ROOT / "results" / "research2_fixed_placements.csv"
OUT = ROOT / "results" / "research2_fixed_replay"
METHODS = ("shortest", "ecmp", "sp-robust", "belief-mean", "robust", "optimal", "oracle")

def one(seed):
    cfg = Config(domains=4, nodes_per_domain=4, visibility=.7,
                 bg_link_jitter=.3, load_persistence=.95, bg_sigma=.2,
                 flows_per_step=18, k_paths=4)
    ep = generate_episode_fixed(seed, cfg, PLACEMENTS)
    beliefs = build_beliefs(ep, seed)
    return [{"seed": seed, "method": m,
             **evaluate(ep, route_episode(ep, m, beliefs, cfg), cfg)} for m in METHODS]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        rows = [r for batch in pool.imap_unordered(one, range(64)) for r in batch]
    pd.DataFrame(rows).sort_values(["seed", "method"]).to_csv(OUT / "episodes.csv", index=False)
    print(f"wrote {len(rows)} rows to {OUT / 'episodes.csv'}")
