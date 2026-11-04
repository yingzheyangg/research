"""Chance admission with a calibrated belief spread, against point admission at matched rejection.

No training.  The belief of ``run_admission_current`` is overconfident: placements it
predicts feasible with probability >= 0.99 are feasible only 86-92% of the time.  Here the
belief standard deviation is multiplied by a factor ``c`` when the chance admission rule
samples feasibility (observations and the trained policies' inputs are unchanged).  ``c``
is chosen per regime to minimise the Brier score of the predicted feasibility probability
on train-block windows, using the belief-fastest controller with admission off (so the
placements do not depend on ``c``).  The evaluation windows are the same validation
windows as ``run_admission_current``; the test block is not used.  Point-admission rows
and the uncalibrated chance rows are read from ``admission_current_<regime>``.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .environment import ActiveProbeEnv
from .model import fit_research_1_interface
from .ppo import LearnedPolicy
from .run_admission_current import SEEDS
from .run_admission_frontier import (CURVE_METRICS, EPSILONS, matched_comparison,
                                     reliability_table)
from .run_baseline_experiment import write_csv
from .run_heuristic_frontier import REGIMES
from .run_node_selection import Heuristic
from .run_publication_experiment import run_detailed
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
SCALES = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0)
METRICS = ("reject_rate",) + CURVE_METRICS + ("J0",)


def scaled_records(make_policy, cfg, frozen, seed, admission_mode, random_probe, scales,
                   env_kwargs=None):
    """Feasibility probability of each placed node under every scale, and its true outcome."""
    env = ActiveProbeEnv(cfg, frozen, seed=seed, admission_mode=admission_mode,
                         **(env_kwargs or {}))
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
            p = {s: min(env._hard_probability(node, task, s),
                        float(np.mean(env._estimated_finish_samples(node, task, s)
                                      <= task.deadline))) for s in scales}
            before = env.misadmitted
        decision, _, done, _ = env.step(schedule, probe, random_probe=random_probe,
                                        current_decision=decision)
        if placed:
            records.append({"p": p, "bad": env.misadmitted - before})
    return records


def fit_scale(records, scales):
    ok = 1.0 - np.array([r["bad"] for r in records], dtype=float)
    table = []
    for s in scales:
        p = np.array([r["p"][s] for r in records])
        top = p >= 0.99
        table.append({"scale": s, "placements": len(p), "brier": float(np.mean((p - ok) ** 2)),
                      "mean_predicted": float(p.mean()), "observed_feasible": float(ok.mean()),
                      "top_bin_placements": int(top.sum()),
                      "top_bin_gap": float(p[top].mean() - ok[top].mean()) if top.any() else ""})
    best = min(table, key=lambda r: (r["brier"], r["scale"]))
    return best["scale"], table


def load_rows(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            rows.append({"block": r["block"], "family": r["family"], "knob": r["knob"],
                         "value": float(r["value"]), "model_seed": int(r["model_seed"]),
                         "workload_seed": int(r["workload_seed"]),
                         **{m: float(r[m]) for m in METRICS}})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", required=True, choices=sorted(REGIMES))
    parser.add_argument("--fit-windows", type=int, nargs=2, default=(0, 100))
    parser.add_argument("--scales", type=float, nargs="+", default=list(SCALES))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--max-windows", type=int, default=None, help="smoke runs only")
    args = parser.parse_args(argv)
    spec = REGIMES[args.regime]
    output = args.output or HERE / "results" / "diagnostics" / f"admission_calibrated_{args.regime}"
    if (output / "research_2_calibrated_protocol.json").exists():
        parser.error(f"{output} already contains results")
    output.mkdir(parents=True, exist_ok=True)
    windows = list(range(*spec["windows"]))[:args.max_windows]
    fit_windows = list(range(*args.fit_windows))[:args.max_windows]
    frozen = fit_research_1_interface()
    train_cfg, base_cfg = stage2_config(0.2, 0.1, **spec["over"])
    rule = ("rule", -1, lambda: Heuristic("min-predicted-finish"), True)

    records = []
    for window in fit_windows:
        records += scaled_records(rule[2], train_cfg, frozen, window, "none", True, args.scales)
    scale, fit_table = fit_scale(records, args.scales)
    write_csv(output / "research_2_calibration_fit.csv", fit_table)
    print(f"{args.regime}: chosen scale {scale} "
          f"(Brier {[round(r['brier'], 4) for r in fit_table]})", flush=True)

    models = {s: load_model(HERE / "results" / spec["gru"] / "vis0.2" / f"gru_annealB_seed{s}"
                            / f"research_2_stage2_gru_seed{s}.pt", base_cfg, frozen, args.device)
              for s in SEEDS}
    controllers = [rule] + [("gru", s, (lambda m=m: LearnedPolicy(m, args.device)), False)
                            for s, m in models.items()]
    rows = []
    for eps in EPSILONS:
        cfg = replace(stage2_config(0.2, eps, **spec["over"])[1], admission_std_scale=scale)
        for controller, seed, make, random_probe in controllers:
            print(f"{args.regime}: {controller} chance eps={eps:g} seed={seed}", flush=True)
            for window in windows:
                metrics = run_detailed(make(), cfg, frozen, window, random_probe=random_probe)[0]
                rows.append({"block": controller, "family": "chance", "knob": "epsilon",
                             "value": eps, "model_seed": seed, "workload_seed": window,
                             **{m: metrics[m] for m in METRICS}})
    write_csv(output / "research_2_admission_episodes.csv", rows)

    summary = []
    for controller in ("rule", "gru"):
        for eps in EPSILONS:
            group = [r for r in rows if r["block"] == controller and r["value"] == eps]
            summary.append({"controller": controller, "family": "chance_calibrated",
                            "value": eps, **{m: float(np.mean([r[m] for r in group]))
                                             for m in METRICS}})
    write_csv(output / "research_2_admission_summary.csv", summary)

    old = [r for r in load_rows(HERE / "results" / "diagnostics"
                                / f"admission_current_{args.regime}"
                                / "research_2_admission_episodes.csv")
           if r["workload_seed"] in set(windows)]
    point = [r for r in old if r["family"] == "point"]
    raw_chance = [{**r, "family": "point"} for r in old if r["family"] == "chance"]
    vs_point, vs_raw, ranges = [], [], {}
    for controller in ("rule", "gru"):
        result, ranges[controller + "_vs_point"] = matched_comparison(rows + point, controller)
        vs_point += [{**r, "controller": controller} for r in result]
        result, ranges[controller + "_vs_raw_chance"] = matched_comparison(rows + raw_chance,
                                                                           controller)
        vs_raw += [{**r, "controller": controller} for r in result]
    write_csv(output / "research_2_admission_matched_rejection.csv", vs_point)
    write_csv(output / "research_2_admission_matched_vs_raw_chance.csv", vs_raw)

    reliability = []
    for mode in ("none", "chance"):
        cfg = replace(base_cfg, admission_std_scale=scale)
        for controller, seed, make, random_probe in (controllers[0], controllers[1]):
            recs = []
            for window in windows:
                recs += scaled_records(make, cfg, frozen, window, mode, random_probe,
                                       (1.0, scale))
            for s in sorted({1.0, scale}):
                table = reliability_table([{"p_feasible": r["p"][s], "bad": r["bad"]}
                                           for r in recs], mode)
                reliability += [{**r, "controller": controller, "scale": s} for r in table]
    write_csv(output / "research_2_admission_reliability.csv", reliability)

    protocol = {
        "purpose": "chance admission with calibrated belief spread versus point admission at "
                   "matched rejection; no training; post hoc (made after seeing the "
                   "overconfidence in admission_current)",
        "regime": args.regime, "chosen_scale": scale, "scales": args.scales,
        "fit": {"windows": list(args.fit_windows), "block": "train", "controller": "rule",
                "admission": "none", "criterion": "Brier score of predicted feasibility"},
        "eval_windows": list(spec["windows"]), "epsilons": list(EPSILONS),
        "matched_rejection_ranges": ranges, "test_block": "not used",
    }
    with (output / "research_2_calibrated_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2, default=str)
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
