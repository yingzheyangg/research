"""P3 diagnostic: is the CVaR controller's frontier below a cheap epsilon frontier?

No training.  Every controller of the source run's risk grid (unconstrained
GRU-PPO and GRU-CVaR at each ratio) is replayed while only the chance level
epsilon of the admission rule changes.  Each controller family then traces a
cost-risk curve: mean service cost J0_service versus episode CVaR of V_ep.
GRU-CVaR is compared with GRU-PPO by interpolating both curves at common cost
values, with a crossed model-seed x workload-block bootstrap.  Episode CVaR
is reported on the horizon-truncated V_ep (the trained and frozen metric) and
on the untruncated V_ep_true.

With 32 belief samples any epsilon below 1/32 demands every sample to be
feasible, so the trained epsilon 0.02 is already the most conservative end
reachable by this knob.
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
from .run_baseline_experiment import write_csv
from .run_publication_experiment import run_detailed


HERE = Path(__file__).resolve().parent
EPSILONS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02)
COST = "J0_service"
RISKS = ("V_ep", "V_ep_true")
EXTRA = ("J0", "ontime_rate_all", "reject_rate", "violation_rate_true")


def sorted_cvar(values, alpha):
    """Vectorized upper CVaR along the last axis; matches risk.upper_cvar."""
    ordered = np.sort(values, axis=-1)
    n = values.shape[-1]
    mass = (1 - alpha) * n
    full = int(np.floor(mass))
    fraction = mass - full
    total = ordered[..., n - full:].sum(axis=-1) if full else 0.0
    if fraction > 0 and full < n:
        total = total + fraction * ordered[..., n - full - 1]
    return total / mass


def frontier_curves(cube, columns, alpha, seeds_index=None, windows_index=None):
    """cube[controller, eps, seed, window, column] -> per-point (cost, cvar...)."""
    sub = cube
    if seeds_index is not None:
        sub = sub[:, :, seeds_index]
    if windows_index is not None:
        sub = sub[:, :, :, windows_index]
    cost = sub[..., columns.index(COST)].mean(axis=(2, 3))
    risks = [sorted_cvar(sub[..., columns.index(r)], alpha).mean(axis=2) for r in RISKS]
    return cost, risks


def compare(cube, columns, controllers, alpha, draws=2000, grid_points=5):
    base = controllers.index("GRU-PPO")
    cost, risks = frontier_curves(cube, columns, alpha)
    output = []
    rng = np.random.default_rng(20261022)
    n_seeds, n_windows = cube.shape[2], cube.shape[3]
    draws_idx = [(rng.integers(n_seeds, size=n_seeds), rng.integers(n_windows, size=n_windows))
                 for _ in range(draws)]
    boot = [frontier_curves(cube, columns, alpha, s, w) for s, w in draws_idx]
    for c, name in enumerate(controllers):
        if c == base:
            continue
        low = max(cost[c].min(), cost[base].min())
        high = min(cost[c].max(), cost[base].max())
        if not low < high:
            output.append({"controller": name, "note": "no cost overlap",
                           "cost_low": low, "cost_high": high})
            continue
        grid = np.linspace(low, high, grid_points)

        def delta(cst, rsk):
            out = []
            for r in rsk:
                a = np.argsort(cst[c]); b = np.argsort(cst[base])
                diff = (np.interp(grid, cst[c][a], r[c][a])
                        - np.interp(grid, cst[base][b], r[base][b]))
                out.append(np.append(diff, diff.mean()))
            return np.array(out)

        center = delta(cost, risks)
        samples = np.array([delta(bc, br) for bc, br in boot])
        for j, risk in enumerate(RISKS):
            for g, point in enumerate(list(grid) + ["range_mean"]):
                lo, hi = np.quantile(samples[:, j, g], [0.025, 0.975])
                output.append({"controller": name, "baseline": "GRU-PPO",
                               "risk": f"CVaR_{risk}", "cost": point,
                               "delta_cvar": float(center[j, g]),
                               "ci_low": float(lo), "ci_high": float(hi),
                               "cost_low": low, "cost_high": high,
                               "n_model_seeds": n_seeds, "n_windows": n_windows,
                               "bootstrap_draws": draws})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=HERE / "results" / "publication_p3_v4_exact_k")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "p3_epsilon_frontier")
    parser.add_argument("--validation-windows", type=int, nargs=2, default=(80, 180),
                        help="half-open range of unused validation window seeds")
    parser.add_argument("--test-windows", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)
    if (args.output / "research_2_p3_protocol.json").exists():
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
    ratios = protocol["risk_grid"]["reductions"]
    controllers = {"GRU-PPO": "gru_ppo"}
    controllers.update({f"GRU-CVaR-r{r:g}": f"gru_cvar_r{r:g}" for r in ratios})
    models = {name: [load_model(args.source / f"research_2_{stem}_seed{s}.pt", test_cfg,
                                frozen, args.device) for s in model_seeds]
              for name, stem in controllers.items()}

    columns = (COST,) + RISKS + EXTRA
    rows, comparison, summary = [], [], []
    for block, (cfg, windows) in blocks.items():
        cube = np.zeros((len(controllers), len(EPSILONS), len(model_seeds),
                         len(windows), len(columns)))
        for c, name in enumerate(controllers):
            for e, eps in enumerate(EPSILONS):
                print(f"{block}: {name} epsilon={eps:g}")
                eps_cfg = replace(cfg, chance_epsilon=eps)
                for s, (model_seed, model) in enumerate(zip(model_seeds, models[name])):
                    for w, window in enumerate(windows):
                        metrics = run_detailed(LearnedPolicy(model, args.device), eps_cfg,
                                               frozen, window)[0]
                        cube[c, e, s, w] = [metrics[k] for k in columns]
                        rows.append({"block": block, "controller": name, "epsilon": eps,
                                     "model_seed": model_seed, "workload_seed": window,
                                     **metrics})
        cost, risks = frontier_curves(cube, columns, test_cfg.cvar_alpha)
        for c, name in enumerate(controllers):
            for e, eps in enumerate(EPSILONS):
                summary.append({"block": block, "controller": name, "epsilon": eps,
                                COST: float(cost[c, e]),
                                **{f"CVaR_{r}": float(risks[j][c, e])
                                   for j, r in enumerate(RISKS)},
                                **{k: float(cube[c, e, ..., columns.index(k)].mean())
                                   for k in EXTRA}})
        comparison.extend(dict(row, block=block) for row in
                          compare(cube, columns, list(controllers), test_cfg.cvar_alpha))
    write_csv(args.output / "research_2_p3_epsilon_episodes.csv", rows)
    write_csv(args.output / "research_2_p3_epsilon_summary.csv", summary)
    write_csv(args.output / "research_2_p3_epsilon_frontier_comparison.csv", comparison)

    record = {
        "purpose": "P3 diagnostic; CVaR controllers versus the GRU-PPO epsilon frontier",
        "source_run": str(args.source),
        "training": "none",
        "controllers": list(controllers),
        "epsilons": EPSILONS,
        "cost_axis": COST,
        "risk_axes": [f"episode CVaR_{test_cfg.cvar_alpha} of {r}" for r in RISKS],
        "frozen_limits": dict(zip([f"GRU-CVaR-r{r:g}" for r in ratios],
                                  protocol["risk_grid"]["limits"])),
        "bootstrap": "crossed model seeds x workload windows; curves re-estimated per draw",
        "blocks": {name: {"trace_block": cfg.trace_block_name, "windows": windows}
                   for name, (cfg, windows) in blocks.items()},
        "caveat": "epsilon other than 0.02 is off the training distribution for all controllers",
    }
    with (args.output / "research_2_p3_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=str)
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
