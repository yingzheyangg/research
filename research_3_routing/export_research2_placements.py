"""Export a reproducible task-to-compute-node table from Research 2.

The published Research 2 task CSV contains outcomes but not the selected node.
This replay uses its frozen test configuration and the registered
min-predicted-finish heuristic, then records the node actually selected.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research_2_active_probe.model import Config, fit_research_1_interface
from research_2_active_probe.environment import ActiveProbeEnv

R2 = ROOT / "research_2_active_probe"
PROTO = R2 / "results/publication/research_2_protocol.json"
OUT = Path(__file__).parent / "results" / "research2_fixed_placements.csv"

def choose(env, decision):
    n = env.cfg.nodes
    task = env.tasks[env.queue[0]] if env.queue else None
    options = []
    if task is not None:
        for rank, node in enumerate(decision.ranking):
            samples = env._estimated_finish_samples(int(node), task)
            samples = samples[np.isfinite(samples)]
            options.append((float(np.median(samples)) if samples.size else np.inf, rank))
        if bool(decision.schedule_mask[n + 2]):
            options.append((env._local_finish(task), n + 2))
    action = min(options)[1] if options else n
    if not decision.schedule_mask[action]:
        action = int(np.flatnonzero(decision.schedule_mask)[0])
    return action

def main():
    protocol = json.loads(PROTO.read_text())
    c = dict(protocol["config"])
    c["probe_delays"] = tuple(c["probe_delays"])
    cfg = Config(**c)
    frozen = fit_research_1_interface()
    rows = []
    for seed in range(0, 64):
        env = ActiveProbeEnv(cfg, frozen, seed=seed)
        decision = env.reset(seed)
        rng = np.random.default_rng(seed + 900_001)
        done = False
        while not done:
            if env.queue:
                task_id = int(env.queue[0])
                task = env.tasks[task_id]
                action = choose(env, decision)
                if action < len(decision.ranking):
                    node = int(decision.ranking[action])
                    rows.append({"workload_seed": seed, "task_id": task_id,
                                 "arrival_step": int(env.t), "compute_node": node,
                                 "bits": float(task.bits_in + task.bits_out),
                                 "deadline": float(task.deadline),
                                 "profile": task.profile})
            else:
                action = int(np.flatnonzero(decision.schedule_mask)[0])
            decision, _, done, _ = env.step(action, 0, current_decision=decision)
    df = pd.DataFrame(rows)
    # Research 2 has no source-node field. Preserve a deterministic source
    # mapping so the transport replay is repeatable and auditable.
    df["src_node"] = [int((r.workload_seed * 31 + r.task_id * 17) % 16)
                       for r in df.itertuples()]
    df.loc[df.src_node == df.compute_node, "src_node"] = (df.loc[
        df.src_node == df.compute_node, "src_node"] + 1) % 16
    df.to_csv(OUT, index=False)
    print(f"wrote {len(df)} fixed placements to {OUT}")

if __name__ == "__main__":
    main()
