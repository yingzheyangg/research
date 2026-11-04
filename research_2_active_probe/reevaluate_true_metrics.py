"""Re-evaluate saved publication checkpoints with the true-completion metrics.

No training happens here.  Checkpoints, the frozen risk limit, model seeds and
test windows are read from the source run's protocol, and every arm of the
source run is replayed on the same test windows.  Legacy metric columns must
reproduce the source episode table exactly; the new columns add the
untruncated completion metrics and the J0 service/probe split.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import torch

from .analyze_statistics import analyze_rows, holm, write_report
from .confirm_probe_budget import load_model as load_recurrent_model
from .environment import ActiveProbeEnv
from .model import Config, fit_research_1_interface
from .ppo import ActorCritic, pointer_spec
from .run_baseline_experiment import write_csv
from .run_publication_experiment import (
    constraint_summary, evaluate_main, frontier_cvar_intervals, risk_frontier,
    risk_frontier_summary,
)


HERE = Path(__file__).resolve().parent
LEGACY_COLUMNS = ("J0", "slowdown", "violation_rate", "V_ep", "CVaR_task", "probes",
                  "misadmission_rate", "censor_rate", "reject_rate", "belief_mae")


def load_ff_model(path, cfg, frozen, device):
    env = ActiveProbeEnv(cfg, frozen, seed=1)
    model = ActorCritic(env.observation_size, cfg.action_count,
                        cfg.probe_action_count, recurrent=False,
                        pointer=pointer_spec(cfg, env)).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reproduction_check(new_rows, source_path, keys) -> dict:
    """Maximum absolute difference of legacy columns against the source table."""
    source = {tuple(row[k] for k in keys): row for row in _read(source_path)}
    worst, missing = {column: 0.0 for column in LEGACY_COLUMNS}, 0
    for row in new_rows:
        old = source.get(tuple(str(row[k]) for k in keys))
        if old is None:
            missing += 1
            continue
        for column in LEGACY_COLUMNS:
            worst[column] = max(worst[column], abs(float(row[column]) - float(old[column])))
    return {"rows": len(new_rows), "missing_in_source": missing,
            "max_abs_diff": worst}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=HERE / "results" / "publication_p3_v4_exact_k")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "publication_p3_v4_exact_k_true_metrics")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args(argv)
    if (args.output / "research_2_protocol.json").exists():
        parser.error("output already contains a re-evaluation; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)

    protocol = json.loads((args.source / "research_2_protocol.json")
                          .read_text(encoding="utf-8"))
    config = dict(protocol["config"])
    config["probe_delays"] = tuple(config["probe_delays"])
    test_cfg = Config(**config)
    model_seeds = protocol["model_seeds"]
    workload_seeds = protocol["test_workload_seeds"]
    ratios = protocol["risk_grid"]["reductions"]
    selected = protocol["risk_grid"]["selected_reduction"]
    baseline_cvar = protocol["validation"]["unconstrained_gru_mean_cvar"]
    max_reject = protocol["max_validation_reject_rate"]
    frozen = fit_research_1_interface()
    k4_cfg = replace(test_cfg, probe_budget=4, probe_quota=4, exact_probe_quota=True)

    def path(name, seed):
        return args.source / f"research_2_{name}_seed{seed}.pt"

    ff = [load_ff_model(path("ff_ppo", s), test_cfg, frozen, args.device) for s in model_seeds]
    gru = [load_recurrent_model(path("gru_ppo", s), test_cfg, frozen, args.device)
           for s in model_seeds]
    gru_k4 = [load_recurrent_model(path("gru_ppo_k4", s), k4_cfg, frozen, args.device)
              for s in model_seeds]
    risk_models = {ratio: [load_recurrent_model(path(f"gru_cvar_r{ratio:g}", s), test_cfg,
                                                frozen, args.device)
                           for s in model_seeds]
                   for ratio in ratios}

    print(f"Re-evaluating {len(model_seeds)} model seeds x {len(workload_seeds)} windows")
    rows, tasks = evaluate_main(test_cfg, frozen, ff, gru, gru_k4, risk_models[selected],
                                model_seeds, workload_seeds, args.device)
    frontier_rows, frontier_constraints = risk_frontier(
        test_cfg, frozen, risk_models, gru, model_seeds, workload_seeds, args.device,
        baseline_cvar, max_reject)
    frontier_summary = risk_frontier_summary(frontier_constraints)

    write_csv(args.output / "research_2_episodes.csv", rows)
    write_csv(args.output / "research_2_tasks.csv", tasks)
    write_csv(args.output / "research_2_constraints.csv",
              constraint_summary(rows, test_cfg.cvar_alpha, test_cfg.cvar_limit, max_reject))
    write_csv(args.output / "research_2_risk_frontier_episodes.csv", frontier_rows)
    write_csv(args.output / "research_2_risk_frontier_constraints.csv", frontier_constraints)
    write_csv(args.output / "research_2_risk_frontier_summary.csv", frontier_summary)
    write_csv(args.output / "research_2_risk_frontier_cvar_intervals.csv",
              frontier_cvar_intervals(frontier_rows, test_cfg.cvar_alpha))
    # Same crossed bootstrap on the untruncated episode risk.
    write_csv(args.output / "research_2_risk_frontier_cvar_intervals_true.csv",
              [dict(row, metric="CVaR_episode_true") for row in frontier_cvar_intervals(
                  [dict(row, V_ep=row["V_ep_true"]) for row in frontier_rows],
                  test_cfg.cvar_alpha)])
    frontier_statistics = []
    for ratio in ratios:
        sub = [dict(row, method="Proposed" if row["method"] == "GRU-CVaR" else row["method"])
               for row in frontier_rows if row["risk_reduction"] == ratio]
        frontier_statistics.extend(dict(row, risk_reduction=ratio) for row in analyze_rows(sub))
    primary = [row for row in frontier_statistics if row["kind"] == "primary_paired"]
    for record, adjusted in zip(primary, holm([row["p_sign"] for row in primary])):
        record["p_holm_all_risk_ratios"] = adjusted
    write_csv(args.output / "research_2_risk_frontier_statistics.csv", frontier_statistics)
    write_report(rows, args.output / "research_2_statistics.csv")

    reproduction = {
        "episodes": reproduction_check(
            rows, args.source / "research_2_episodes.csv",
            ("method", "model_seed", "workload_seed")),
        "risk_frontier_episodes": reproduction_check(
            frontier_rows, args.source / "research_2_risk_frontier_episodes.csv",
            ("method", "risk_reduction", "model_seed", "workload_seed")),
    }
    record = {
        "metrics_revision": "true-completion-2026-10-22",
        "source_run": str(args.source),
        "source_protocol_revision": protocol["protocol_revision"],
        "training": "none; source checkpoints re-evaluated",
        "metric_definitions": {
            "J0_service": "J0 minus the probe charge 0.08 per probe / probe_budget",
            "ontime_rate_all": "share of all arrivals admitted and finished by the deadline",
            "violation_rate_true": "late share of admitted tasks using untruncated completion",
            "slowdown_true": "admitted-task slowdown using untruncated completion",
            "CVaR_task_true": "task CVaR of untruncated violation; rejected tasks are 0",
            "CVaR_task_all": "task CVaR with rejected tasks assigned violation 1.0",
            "V_ep_true": "episode max of untruncated violation (admitted tasks)",
            "drain_cap": "completions beyond 4x horizon, infeasible executions and never-"
                         "dispatched tasks are capped at 4x horizon and counted late",
            "unserved_rate": "admitted but never dispatched before the horizon",
            "overflow_rate": "dispatched but not complete by the drain cap",
            "post_horizon_rate": "dispatched and completed after the horizon within the cap",
        },
        "frozen_risk_limit": test_cfg.cvar_limit,
        "risk_frontier_summary": frontier_summary,
        "reproduction_of_legacy_columns": reproduction,
        "test_status": protocol["test_status"],
    }
    with (args.output / "research_2_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=str)
    for name, check in reproduction.items():
        worst = max(check["max_abs_diff"].values())
        print(f"{name}: rows={check['rows']} missing={check['missing_in_source']} "
              f"max legacy diff={worst:.3g}")
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
