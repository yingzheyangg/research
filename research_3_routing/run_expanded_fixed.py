"""Fixed endpoints, paired development seeds 1400–1463; run as a module."""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
from .network import Config, generate_episode, build_beliefs
from .sim import route_episode, evaluate

OUT = Path(__file__).parent / 'results/expanded_fixed'
BASE = Config(visibility=.7, flows_per_step=18, objective='maxutil')
STRESS = replace(BASE, bg_link_jitter=.3, load_persistence=.95, bg_sigma=.2)
SCENARIOS = {'regular': BASE, 'stress': STRESS,
             'limited': replace(STRESS, visibility=.2),
             'abilene': replace(STRESS, topology='Abilene', domains=3, flows_per_step=6.16, bits_scale=.8556)}
METHODS = ['shortest','widest','ecmp','sp-belief-mean','sp-robust','sp-oracle',
           'prior-only','zero-fill','belief-mean','robust','oracle']

def run(job):
    scenario, seed = job
    cfg = SCENARIOS[scenario]
    ep = generate_episode(seed, cfg)
    obs = build_beliefs(ep, seed)
    rows = []
    for k in (1,2,4,6):
        for method in METHODS if k == 4 else ['robust']:
            config = replace(cfg,k_paths=k)
            plans = route_episode(ep,method,obs,config)
            rows.append(dict(scenario=scenario, seed=seed, k=k, method=method, **evaluate(ep,plans,config)))
    return rows

if __name__ == '__main__':
    jobs = [(sc, s) for sc in SCENARIOS for s in range(1400,1464)]
    with Pool(7) as pool:
        rows = [r for batch in pool.imap_unordered(run,jobs) for r in batch]
    pd.DataFrame(rows).sort_values(['scenario','seed','k','method']).to_csv(OUT/'episodes.csv', index=False)
