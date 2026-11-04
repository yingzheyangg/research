"""Chance versus point-estimate admission at matched rejection, current environment.

No training.  Two fixed controllers are replayed while only the admission rule
changes: the chance level epsilon of belief-sample admission and a
multiplicative deadline safety margin for point-estimate admission.

* ``rule``: belief-fastest scheduling with a random probe every step.  It has no
  training distribution, so every admission rule is in distribution.
* ``gru``: the trained GRU scheduler (trained at epsilon 0.1); other admission
  rules are off its training distribution.

Each admission family traces a rejection-risk curve; the families are compared
by interpolating both curves at common rejection rates, with a workload-block
bootstrap (``run_admission_frontier.matched_comparison``).  A reliability table
checks whether the belief feasibility probability of placed nodes is calibrated.
Windows are the validation windows used for the trained-controller comparisons;
the test block is not used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .environment import ActiveProbeEnv
from .model import fit_research_1_interface
from .ppo import LearnedPolicy
from .run_admission_frontier import (CURVE_METRICS, matched_comparison, reliability_table,
                                     settings)
from .run_baseline_experiment import write_csv
from .run_heuristic_frontier import REGIMES
from .run_node_selection import Heuristic
from .run_publication_experiment import run_detailed
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
SEEDS = (101, 198, 295)


def admission_kwargs(family, value):
    if family == "point":
        return {"admission_mode": "point", "point_margin": value}
    if family == "none":
        return {"admission_mode": "none"}
    return {}


def reliability_records(make_policy, cfg, frozen, seed, admission_mode, random_probe):
    """Belief feasibility probability of each placed node and its true outcome."""
    env = ActiveProbeEnv(cfg, frozen, seed=seed, admission_mode=admission_mode)
    policy = make_policy()
    if hasattr(policy, "env"):
        policy.env = env
    decision, done, records = env.reset(seed), False, []
    policy.reset()
    while not done:
        schedule, probe = policy.act(decision)
        placed = bool(env.queue) and schedule < len(decision.ranking)
        if placed:
            node = int(decision.ranking[schedule])
            task = env.tasks[env.queue[0]]
            p_hard = env._hard_probability(node, task)
            samples = env._estimated_finish_samples(node, task)
            p_deadline = float(np.mean(samples <= task.deadline))
            before = env.misadmitted
        decision, _, done, _ = env.step(schedule, probe, random_probe=random_probe,
                                        current_decision=decision)
        if placed:
            records.append({"p_feasible": min(p_hard, p_deadline), "bad": env.misadmitted - before})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", required=True, choices=sorted(REGIMES))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--max-windows", type=int, default=None, help="smoke runs only")
    args = parser.parse_args(argv)
    spec = REGIMES[args.regime]
    output = args.output or HERE / "results" / "diagnostics" / f"admission_current_{args.regime}"
    if (output / "research_2_admission_protocol.json").exists():
        parser.error(f"{output} already contains results")
    output.mkdir(parents=True, exist_ok=True)
    windows = list(range(*spec["windows"]))[:args.max_windows]
    frozen = fit_research_1_interface()
    base_cfg = stage2_config(0.2, 0.1, **spec["over"])[1]
    models = {s: load_model(HERE / "results" / spec["gru"] / "vis0.2" / f"gru_annealB_seed{s}"
                            / f"research_2_stage2_gru_seed{s}.pt", base_cfg, frozen, args.device)
              for s in SEEDS}
    controllers = [("rule", -1, lambda: Heuristic("min-predicted-finish"), True)]
    controllers += [("gru", s, (lambda m=m: LearnedPolicy(m, args.device)), False)
                    for s, m in models.items()]

    rows = []
    for family, knob, value in settings():
        cfg = stage2_config(0.2, value if family == "chance" else 0.1, **spec["over"])[1]
        for controller, seed, make, random_probe in controllers:
            print(f"{args.regime}: {controller} {family} {knob}={value:g} seed={seed}", flush=True)
            for window in windows:
                metrics = run_detailed(make(), cfg, frozen, window,
                                       env_kwargs=admission_kwargs(family, value),
                                       random_probe=random_probe)[0]
                rows.append({"block": controller, "family": family, "knob": knob, "value": value,
                             "model_seed": seed, "workload_seed": window,
                             **{m: metrics[m] for m in ("reject_rate",) + CURVE_METRICS + ("J0",)}})
    write_csv(output / "research_2_admission_episodes.csv", rows)

    comparison, ranges = [], {}
    for controller in ("rule", "gru"):
        result, ranges[controller] = matched_comparison(rows, controller)
        comparison.extend({**r, "controller": controller} for r in result)
    write_csv(output / "research_2_admission_matched_rejection.csv", comparison)
    summary = []
    for controller in ("rule", "gru"):
        for family, value in sorted({(r["family"], r["value"]) for r in rows
                                     if r["block"] == controller}):
            group = [r for r in rows if r["block"] == controller and r["family"] == family
                     and r["value"] == value]
            summary.append({"controller": controller, "family": family, "value": value,
                            **{m: float(np.mean([r[m] for r in group]))
                               for m in ("reject_rate",) + CURVE_METRICS + ("J0",)}})
    write_csv(output / "research_2_admission_summary.csv", summary)

    reliability = []
    for mode in ("chance", "none"):
        cfg = stage2_config(0.2, 0.1, **spec["over"])[1]
        for controller, seed, make, random_probe in (controllers[0], controllers[1]):
            records = []
            for window in windows:
                records += reliability_records(make, cfg, frozen, window, mode, random_probe)
            reliability += [{**r, "controller": controller}
                            for r in reliability_table(records, mode)]
    write_csv(output / "research_2_admission_reliability.csv", reliability)
    protocol = {
        "purpose": "chance versus point admission at matched rejection, current environment; "
                   "no training", "regime": args.regime, "windows": list(spec["windows"]),
        "controllers": {"rule": "belief-fastest + random probe every step",
                        "gru": f"trained GRU (epsilon 0.1) seeds {list(SEEDS)}"},
        "matched_rejection_ranges": ranges, "test_block": "not used",
    }
    with (output / "research_2_admission_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2, default=str)
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
