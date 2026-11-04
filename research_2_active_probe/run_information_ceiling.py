"""P2 diagnostic: how much end-to-end value can probing information carry?

No training.  The GRU-PPO-K4 controllers are replayed with probing disabled
while the information available to the decision rule is raised step by step:

- ``reveal_state``: the belief is replaced by the current hidden node state
  before every decision (a perfect, instantaneous probe of every node);
- ``reveal_queue``: the planned queue is replaced by the true queue, which no
  probe can observe;
- both together.

A fixed rank-greedy rule is replayed under the same conditions because the
learned controller never saw revealed beliefs during training.  Separately the
three K=4 selectors are replayed with an ideal probe (success 1, one-step delay,
near-zero noise) to bound what four probes could deliver.  Paired differences
against the no-information arm use a workload-block bootstrap.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .model import Config, fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy
from .run_baseline_experiment import RankGreedy, write_csv
from .run_publication_experiment import run_detailed


HERE = Path(__file__).resolve().parent
REVEALS = {"none": {}, "state": {"reveal_state": True},
           "queue": {"reveal_queue": True},
           "state+queue": {"reveal_state": True, "reveal_queue": True}}
SELECTORS = ("random", "voi", "learned")
METRICS = ("J0_service", "ontime_rate_all", "violation_rate_true", "CVaR_task_all",
           "slowdown_true", "reject_rate", "misadmission_rate", "belief_mae")


def arms(k4_cfg, ideal_cfg):
    """(arm, family, cfg, run kwargs, env kwargs, uses learned model)."""
    no_probe = replace(k4_cfg, exact_probe_quota=False, probe_quota=None)
    for name, env_kwargs in REVEALS.items():
        yield f"K4-reveal-{name}", "learned_reveal", no_probe, {"disable_probe": True}, env_kwargs, True
        yield f"Greedy-reveal-{name}", "greedy_reveal", no_probe, {"disable_probe": True}, env_kwargs, False
    for probe_name, cfg in (("actual", k4_cfg), ("ideal", ideal_cfg)):
        for selector in SELECTORS:
            yield (f"K4-{selector}-{probe_name}-probe", f"{probe_name}_probe", cfg,
                   {"probe_quota": 4, "probe_selector": selector}, {}, True)


def paired_rows(rows, block, reference, draws=2000):
    sub = [row for row in rows if row["block"] == block]
    windows = sorted({row["workload_seed"] for row in sub})
    names = sorted({row["arm"] for row in sub})

    def block_means(arm):
        return np.array([[np.mean([row[m] for row in sub
                                   if row["arm"] == arm and row["workload_seed"] == w])
                          for m in METRICS] for w in windows])

    base = block_means(reference)
    rng = np.random.default_rng(20261022)
    index = rng.integers(len(windows), size=(draws, len(windows)))
    output = []
    for arm in names:
        if arm == reference:
            continue
        delta = block_means(arm) - base
        boot = delta[index].mean(axis=1)
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            output.append({"block": block, "arm": arm, "reference": reference,
                           "metric": metric, "delta": float(delta[:, j].mean()),
                           "ci_low": float(lo), "ci_high": float(hi),
                           "n_windows": len(windows), "bootstrap_draws": draws})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=HERE / "results" / "publication_p3_v4_exact_k")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "p2_information_ceiling")
    parser.add_argument("--validation-windows", type=int, nargs=2, default=(80, 180),
                        help="half-open range of unused validation window seeds")
    parser.add_argument("--test-windows", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)
    if (args.output / "research_2_p2_protocol.json").exists():
        parser.error("output already contains results; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)

    protocol = json.loads((args.source / "research_2_protocol.json").read_text(encoding="utf-8"))
    config = dict(protocol["config"])
    config["probe_delays"] = tuple(config["probe_delays"])
    test_cfg = Config(**config)
    used = set(protocol["checkpoint_validation_seeds"]) | set(protocol["validation"]["calibration_seeds"])
    validation_seeds = list(range(*args.validation_windows))
    if used & set(validation_seeds):
        parser.error("validation windows overlap checkpoint selection or calibration")
    start, end = trace_blocks(test_cfg.horizon)["validation"]
    validation_cfg = replace(test_cfg, trace_block_start=start, trace_block_end=end,
                             trace_block_name="validation")
    blocks = {"validation_unused": (validation_cfg, validation_seeds),
              "test_inspected": (test_cfg, list(range(args.test_windows)))}
    frozen = fit_research_1_interface()
    model_seeds = protocol["model_seeds"]
    k4_test = replace(test_cfg, probe_budget=4, probe_quota=4, exact_probe_quota=True)
    models = [load_model(args.source / f"research_2_gru_ppo_k4_seed{s}.pt", k4_test,
                         frozen, args.device) for s in model_seeds]

    rows = []
    for block, (cfg, seeds) in blocks.items():
        k4_cfg = replace(cfg, probe_budget=4, probe_quota=4, exact_probe_quota=True)
        ideal_cfg = replace(k4_cfg, probe_success=1.0, probe_delays=(1.0, 0.0, 0.0),
                            probe_noise=1e-3)
        for arm, family, arm_cfg, run_kwargs, env_kwargs, learned in arms(k4_cfg, ideal_cfg):
            print(f"{block}: {arm}")
            for model_seed, model in zip(model_seeds, models):
                if not learned and model_seed != model_seeds[0]:
                    continue  # the greedy rule has no model seed
                for seed in seeds:
                    policy = LearnedPolicy(model, args.device) if learned else RankGreedy(False)
                    metrics = run_detailed(policy, arm_cfg, frozen, seed,
                                           env_kwargs=env_kwargs, **run_kwargs)[0]
                    rows.append({"block": block, "arm": arm, "family": family,
                                 "model_seed": model_seed if learned else -1,
                                 "workload_seed": seed, **metrics})
    write_csv(args.output / "research_2_p2_ceiling_episodes.csv", rows)

    summary = []
    for block in blocks:
        for arm in sorted({row["arm"] for row in rows if row["block"] == block}):
            group = [row for row in rows if row["block"] == block and row["arm"] == arm]
            summary.append({"block": block, "arm": arm, "episodes": len(group),
                            "probes": float(np.mean([row["probes"] for row in group])),
                            **{m: float(np.mean([row[m] for row in group])) for m in METRICS}})
    write_csv(args.output / "research_2_p2_ceiling_summary.csv", summary)

    paired = []
    for block in blocks:
        for reference in ("K4-reveal-none", "Greedy-reveal-none"):
            family = reference.split("-")[0]
            subset = [row for row in rows if row["block"] == block
                      and (row["arm"].startswith(family) if family == "Greedy"
                           else row["arm"].startswith("K4"))]
            paired.extend(paired_rows(subset, block, reference))
    write_csv(args.output / "research_2_p2_ceiling_paired.csv", paired)

    record = {
        "purpose": "P2 diagnostic; information ceiling for probing",
        "source_run": str(args.source),
        "controller": "GRU-PPO-K4 (probing disabled for reveal arms)",
        "training": "none",
        "reveal_conditions": {k: v for k, v in REVEALS.items()},
        "ideal_probe": {"probe_success": 1.0, "probe_delays": [1.0, 0.0, 0.0],
                        "probe_noise": 1e-3, "probe_budget": 4},
        "probe_charge_per_probe": 0.08 / 4,
        "blocks": {name: {"trace_block": cfg.trace_block_name, "windows": seeds}
                   for name, (cfg, seeds) in blocks.items()},
        "caveat": "revealed beliefs are off the learned controller's training distribution; "
                  "the greedy rule is the distribution-free check",
    }
    with (args.output / "research_2_p2_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=str)
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
