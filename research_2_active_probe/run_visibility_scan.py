"""Stage-1 visibility scan: where is the information value of sensing large?

No training.  The fixed min-predicted-finish heuristic (full action set, reads
only belief estimates) is replayed on train-block windows under each
visibility while the information available to it is raised:

- ``base``: passive observations only;
- ``reveal-state``: perfect knowledge of every node's current state;
- ``reveal-state+queue``: additionally the true node queues;
- K=4 probes chosen by the handcrafted VOI rule or at random, with the actual
  and with an ideal probe (success 1, one-step delay, near-zero noise).

A heuristic is used because the learned controllers were trained at one
visibility only; train-block windows are acceptable because no learned model
is involved.  The scan selects candidate visibilities for stage-2 training;
it is not evidence for any proposition.  Paired differences against ``base``
use a workload-window bootstrap.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .model import Config, fit_research_1_interface, trace_blocks
from .run_baseline_experiment import write_csv
from .run_node_selection import Heuristic
from .run_publication_experiment import run_detailed


HERE = Path(__file__).resolve().parent
VISIBILITIES = (0.1, 0.2, 0.3, 0.45, 0.7, 1.0)
METRICS = ("ontime_rate_all", "J0_service", "violation_rate_true", "CVaR_task_all",
           "reject_rate", "misadmission_rate", "belief_mae", "probes")
PROBE_CHARGE = 0.08 / 4  # J0 charge per probe at probe_budget=4


def base_config(epsilon):
    start, end = trace_blocks(32)["train"]
    return Config(horizon=32, belief_samples=32, workload="alibaba-trace", cvar_limit=1.0,
                  chance_epsilon=epsilon, local_mode="queued-observed",
                  trace_block_start=start, trace_block_end=end, trace_block_name="train",
                  trace_window_stride=32)


def arms(cfg):
    """(arm, cfg, env kwargs, run kwargs)."""
    k4 = replace(cfg, probe_budget=4, probe_quota=4, exact_probe_quota=True)
    ideal = replace(k4, probe_success=1.0, probe_delays=(1.0, 0.0, 0.0), probe_noise=1e-3)
    # Same budget, quota off: the no-probe arms cannot be forced to probe.
    free = replace(k4, probe_quota=None, exact_probe_quota=False)
    no_probe = {"disable_probe": True}
    yield "base", free, {}, no_probe
    yield "reveal-state", free, {"reveal_state": True}, no_probe
    yield "reveal-state+queue", free, {"reveal_state": True, "reveal_queue": True}, no_probe
    for name, probe_cfg in (("actual", k4), ("ideal", ideal)):
        for selector in ("voi", "random"):
            yield (f"probe-{selector}-{name}", probe_cfg, {},
                   {"probe_quota": 4, "probe_selector": selector})


def paired(rows, draws=2000):
    output = []
    rng = np.random.default_rng(20261022)
    for visibility in sorted({r["visibility"] for r in rows}):
        sub = [r for r in rows if r["visibility"] == visibility]
        windows = sorted({r["workload_seed"] for r in sub})
        table = {(r["arm"], r["workload_seed"]): r for r in sub}
        index = rng.integers(len(windows), size=(draws, len(windows)))
        for arm in sorted({r["arm"] for r in sub} - {"base"}):
            for metric in METRICS:
                delta = np.array([table[(arm, w)][metric] - table[("base", w)][metric]
                                  for w in windows])
                lo, hi = np.quantile(delta[index].mean(axis=1), [0.025, 0.975])
                output.append({"visibility": visibility, "arm": arm, "metric": metric,
                               "delta_vs_base": float(delta.mean()),
                               "ci_low": float(lo), "ci_high": float(hi),
                               "n_windows": len(windows)})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--visibilities", type=float, nargs="+", default=list(VISIBILITIES))
    parser.add_argument("--windows", type=int, nargs=2, default=(0, 200),
                        help="half-open range of train-block window seeds")
    parser.add_argument("--chance-epsilon", type=float, default=0.1)
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "visibility_scan")
    args = parser.parse_args(argv)
    if (args.output / "research_2_visibility_protocol.json").exists():
        parser.error("output already contains results; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = fit_research_1_interface()
    windows = list(range(*args.windows))

    rows = []
    for visibility in args.visibilities:
        cfg = replace(base_config(args.chance_epsilon), visibility=visibility)
        for arm, arm_cfg, env_kwargs, run_kwargs in arms(cfg):
            print(f"visibility={visibility:g}: {arm}", flush=True)
            for window in windows:
                metrics = run_detailed(Heuristic("min-predicted-finish"), arm_cfg, frozen,
                                       window, env_kwargs=env_kwargs, **run_kwargs)[0]
                rows.append({"visibility": visibility, "arm": arm, "workload_seed": window,
                             **{m: metrics[m] for m in METRICS}})
    write_csv(args.output / "research_2_visibility_episodes.csv", rows)
    summary = []
    for visibility in args.visibilities:
        for arm in sorted({r["arm"] for r in rows}):
            group = [r for r in rows if r["visibility"] == visibility and r["arm"] == arm]
            summary.append({"visibility": visibility, "arm": arm,
                            **{m: float(np.mean([r[m] for r in group])) for m in METRICS}})
    write_csv(args.output / "research_2_visibility_summary.csv", summary)
    write_csv(args.output / "research_2_visibility_paired.csv", paired(rows))
    record = {
        "purpose": "stage-1 visibility scan; selects candidate regimes, not evidence",
        "policy": "H-min-predicted-finish (full action set, belief estimates only)",
        "training": "none", "trace_block": "train", "windows": windows,
        "chance_epsilon": args.chance_epsilon, "local_mode": "queued-observed",
        "probe_budget": 4, "probe_charge_per_probe": PROBE_CHARGE,
        "ideal_probe": {"probe_success": 1.0, "probe_delays": [1.0, 0.0, 0.0],
                        "probe_noise": 1e-3},
        "caveat": "a heuristic lower-bounds what a learned controller can extract; "
                  "the learned controllers are trained in stage 2",
    }
    with (args.output / "research_2_visibility_protocol.json").open("w", encoding="utf-8") as h:
        json.dump(record, h, indent=2, default=str)
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
