"""P1 diagnostic: chance admission versus point admission at matched rejection.

No training.  The pre-registered Proposed controllers (GRU-CVaR at the selected
risk ratio) are replayed while only the admission rule changes: the chance
level epsilon for belief-sample admission and a multiplicative deadline safety
margin for point-estimate admission.  Each family traces a rejection-risk
curve; the families are compared by interpolating both curves at common
rejection rates, with a workload-block bootstrap.  A reliability table checks
whether the belief feasibility probability of the placed node is calibrated.

Primary windows are validation windows not used for checkpoint selection or
risk calibration; the already inspected test windows are reported alongside.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .environment import ActiveProbeEnv
from .model import Config, fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy
from .run_baseline_experiment import write_csv
from .run_publication_experiment import run_detailed


HERE = Path(__file__).resolve().parent
EPSILONS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02)
MARGINS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
CURVE_METRICS = ("violation_rate_true", "CVaR_task_true", "CVaR_task_all",
                 "ontime_rate_all", "misadmission_rate", "overflow_rate",
                 "J0_service", "slowdown_true")
BINS = np.array([0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0 + 1e-9])


def settings():
    """(family, knob, value); EPSILONS includes the pre-registered 0.02."""
    for eps in EPSILONS:
        yield "chance", "epsilon", eps
    for margin in MARGINS:
        yield "point", "margin", margin
    yield "none", "none", 0.0


def run_setting(model, cfg, frozen, family, value, seed, device):
    if family == "chance":
        cfg = replace(cfg, chance_epsilon=value)
        kwargs = {}
    elif family == "point":
        kwargs = {"admission_mode": "point", "point_margin": value}
    else:
        kwargs = {"admission_mode": "none"}
    return run_detailed(LearnedPolicy(model, device), cfg, frozen, seed,
                        env_kwargs=kwargs)[0]


def reliability_records(model, cfg, frozen, seed, device, admission_mode):
    """Belief feasibility probability of each placed node and its true outcome."""
    env = ActiveProbeEnv(cfg, frozen, seed=seed, admission_mode=admission_mode)
    policy = LearnedPolicy(model, device)
    decision, done, records = env.reset(seed), False, []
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
        decision, _, done, metrics = env.step(schedule, probe, current_decision=decision)
        if placed:
            records.append({"p_feasible": min(p_hard, p_deadline),
                            "bad": env.misadmitted - before})
    return records, metrics


def reliability_table(records, label):
    p = np.array([r["p_feasible"] for r in records])
    ok = 1.0 - np.array([r["bad"] for r in records], dtype=float)
    rows = []
    for low, high in zip(BINS[:-1], BINS[1:]):
        inside = (p >= low) & (p < high)
        if inside.any():
            rows.append({"admission": label, "p_low": low, "p_high": min(high, 1.0),
                         "placements": int(inside.sum()),
                         "mean_predicted": float(p[inside].mean()),
                         "observed_feasible": float(ok[inside].mean())})
    rows.append({"admission": label, "p_low": "all", "p_high": "all",
                 "placements": len(p), "mean_predicted": float(p.mean()),
                 "observed_feasible": float(ok.mean()),
                 "brier": float(np.mean((p - ok) ** 2))})
    return rows


def matched_comparison(rows, block, metrics=CURVE_METRICS, draws=2000, grid_points=5):
    """Chance minus point at common rejection rates; workload-block bootstrap."""
    sub = [row for row in rows if row["block"] == block and row["family"] in ("chance", "point")]
    windows = sorted({row["workload_seed"] for row in sub})
    keys = sorted({(row["family"], row["value"]) for row in sub})
    columns = ("reject_rate",) + tuple(metrics)
    # cube[setting, window, column]: model-seed mean within each workload block.
    cube = np.zeros((len(keys), len(windows), len(columns)))
    for k, key in enumerate(keys):
        for w, window in enumerate(windows):
            group = [row for row in sub if (row["family"], row["value"]) == key
                     and row["workload_seed"] == window]
            cube[k, w] = [np.mean([row[c] for row in group]) for c in columns]
    family = np.array([key[0] for key in keys])

    def curves(mean):
        out = {}
        for name in ("chance", "point"):
            points = mean[family == name]
            out[name] = points[np.argsort(points[:, 0])]
        return out

    center = curves(cube.mean(axis=1))
    low = max(center["chance"][0, 0], center["point"][0, 0])
    high = min(center["chance"][-1, 0], center["point"][-1, 0])
    if not low < high:
        return [], (low, high)
    grid = np.linspace(low, high, grid_points)

    def differences(mean):
        c = curves(mean)
        diff = np.array([np.interp(grid, c["chance"][:, 0], c["chance"][:, j])
                         - np.interp(grid, c["point"][:, 0], c["point"][:, j])
                         for j in range(1, len(columns))])
        return np.column_stack([diff, diff.mean(axis=1)])  # last column: range average

    estimate = differences(cube.mean(axis=1))
    rng = np.random.default_rng(20261022)
    boot = np.array([differences(cube[:, rng.integers(len(windows), size=len(windows))]
                                 .mean(axis=1)) for _ in range(draws)])
    output = []
    for j, metric in enumerate(metrics):
        for g, reject in enumerate(list(grid) + ["range_mean"]):
            lo, hi = np.quantile(boot[:, j, g], [0.025, 0.975])
            output.append({"block": block, "metric": metric, "reject_rate": reject,
                           "delta_chance_minus_point": float(estimate[j, g]),
                           "ci_low": float(lo), "ci_high": float(hi),
                           "n_windows": len(windows), "bootstrap_draws": draws})
    return output, (low, high)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=HERE / "results" / "publication_p3_v4_exact_k")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "p1_admission_frontier")
    parser.add_argument("--validation-windows", type=int, nargs=2, default=(80, 180),
                        help="half-open range of unused validation window seeds")
    parser.add_argument("--test-windows", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)
    if (args.output / "research_2_p1_protocol.json").exists():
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
    ratio = protocol["risk_grid"]["selected_reduction"]
    model_seeds = protocol["model_seeds"]
    models = [load_model(args.source / f"research_2_gru_cvar_r{ratio:g}_seed{s}.pt",
                         test_cfg, frozen, args.device) for s in model_seeds]

    rows = []
    for block, (cfg, seeds) in blocks.items():
        for family, knob, value in settings():
            print(f"{block}: {family} {knob}={value:g}")
            for model_seed, model in zip(model_seeds, models):
                for seed in seeds:
                    metrics = run_setting(model, cfg, frozen, family, value, seed, args.device)
                    rows.append({"block": block, "family": family, "knob": knob,
                                 "value": value, "model_seed": model_seed,
                                 "workload_seed": seed, **metrics})
    write_csv(args.output / "research_2_p1_admission_episodes.csv", rows)

    summary = []
    for block in blocks:
        for family, value in sorted({(r["family"], r["value"]) for r in rows if r["block"] == block}):
            group = [r for r in rows if r["block"] == block and r["family"] == family
                     and r["value"] == value]
            summary.append({"block": block, "family": family, "value": value,
                            "episodes": len(group),
                            **{m: float(np.mean([r[m] for r in group]))
                               for m in ("reject_rate",) + CURVE_METRICS + ("J0",)}})
    write_csv(args.output / "research_2_p1_admission_summary.csv", summary)

    comparison, ranges = [], {}
    for block in blocks:
        result, ranges[block] = matched_comparison(rows, block)
        comparison.extend(result)
    write_csv(args.output / "research_2_p1_matched_rejection.csv", comparison)

    reliability = []
    cfg, seeds = blocks["validation_unused"]
    for mode in ("chance", "none"):
        records = []
        for model in models:
            for seed in seeds:
                recs, _ = reliability_records(model, cfg, frozen, seed, args.device, mode)
                records.extend(recs)
        reliability.extend(reliability_table(records, mode))
    write_csv(args.output / "research_2_p1_reliability.csv", reliability)

    record = {
        "purpose": "P1 diagnostic; matched-rejection comparison of admission rules",
        "source_run": str(args.source),
        "controller": f"GRU-CVaR r{ratio:g} (Proposed), trained with chance_epsilon="
                      f"{test_cfg.chance_epsilon}",
        "training": "none",
        "epsilons": EPSILONS, "point_margins": MARGINS,
        "belief_samples": test_cfg.belief_samples,
        "note_epsilon_quantization": "with 32 samples, any epsilon below 1/32 requires all samples feasible",
        "blocks": {name: {"trace_block": cfg.trace_block_name, "windows": seeds}
                   for name, (cfg, seeds) in blocks.items()},
        "matched_rejection_ranges": ranges,
        "reliability": "validation_unused windows; placements on nodes only; outcome is the "
                       "environment misadmission flag (infeasible or late at placement)",
        "caveat": "admission rules other than epsilon=0.02 are off the training distribution",
    }
    with (args.output / "research_2_p1_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=str)
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
