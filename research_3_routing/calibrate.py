"""Method-independent load calibration: match a reference topology on two routing-free statistics."""
from dataclasses import replace

import numpy as np

from .network import Config, generate_episode
from .sim import path_arrays

SEEDS = range(1000, 1012)


def stats(cfg):
    inter_load, p90s = 0.0, []
    for s in SEEDS:
        t = generate_episode(s, cfg).topo
        ep = generate_episode(s, cfg)
        ratios, load = [], 0.0
        for step in ep.flows:
            for f in step:
                masks, _ = path_arrays(t, f, cfg.k_paths)
                load += f.bits * (masks[0] & t.inter).sum()
                ratios.append(f.bits / max(t.cap[m].min() for m in masks) / f.budget)
        inter_load += load / cfg.horizon / cfg.delta / t.cap[t.inter].sum()
        p90s.append(np.percentile(ratios, 90))
    return inter_load / len(SEEDS), float(np.mean(p90s))


if __name__ == "__main__":
    ref = replace(Config(), flows_per_step=18.0)
    ref_load, ref_p90 = stats(ref)
    print(f"reference synthetic 4x4, fps 18: inter_offered_util={ref_load:.4f} p90_xfer_ratio={ref_p90:.4f}")
    for name, k in (("Abilene", 3), ("Geant2009", 4)):
        cfg = replace(ref, topology=name, domains=k, flows_per_step=1.0)
        load1, p90 = stats(cfg)
        scale = min(1.0, ref_p90 / p90)
        fps = ref_load / (load1 * scale)
        print(f"{name}: unit-fps inter_util={load1:.4f} p90={p90:.4f} -> bits_scale={scale:.4f} flows_per_step={fps:.2f}")
