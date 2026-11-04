"""Where does the belief's overconfidence come from?  No training.

Belief-fastest scheduling with admission off on train-block windows; the feasibility
probability of each placed node is scored against its true outcome under three
information settings: the ordinary belief, the true queue revealed (``reveal_queue``), and
the true node state revealed (``reveal_state``).  Only the variance of the node-state
belief is touched by ``admission_std_scale``; if revealing the queue removes the
overconfidence, the error is in the planned queue, not in the node-state spread.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .model import fit_research_1_interface
from .run_admission_calibrated import scaled_records
from .run_baseline_experiment import write_csv
from .run_heuristic_frontier import REGIMES
from .run_node_selection import Heuristic
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
SETTINGS = (("belief", {}), ("reveal_queue", {"reveal_queue": True}),
            ("reveal_state", {"reveal_state": True}))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, nargs=2, default=(0, 100))
    parser.add_argument("--output", type=Path,
                        default=HERE / "results" / "diagnostics" / "calibration_queue_check")
    args = parser.parse_args(argv)
    if (args.output / "research_2_queue_check.csv").exists():
        parser.error(f"{args.output} already contains results")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = fit_research_1_interface()
    rows = []
    for regime in ("n5_gap2", "n5_gap3", "n10_scaled", "n20_scaled"):
        cfg = stage2_config(0.2, 0.1, **REGIMES[regime]["over"])[0]
        for name, kwargs in SETTINGS:
            records = []
            for window in range(*args.windows):
                records += scaled_records(lambda: Heuristic("min-predicted-finish"), cfg, frozen,
                                          window, "none", True, (1.0,), env_kwargs=kwargs)
            p = np.array([r["p"][1.0] for r in records])
            ok = 1.0 - np.array([r["bad"] for r in records], dtype=float)
            top = p >= 0.99
            rows.append({"regime": regime, "information": name, "placements": len(p),
                         "observed_feasible": float(ok.mean()), "top_bin_placements": int(top.sum()),
                         "top_bin_predicted": float(p[top].mean()),
                         "top_bin_observed": float(ok[top].mean()),
                         "brier": float(np.mean((p - ok) ** 2))})
            print(rows[-1], flush=True)
    write_csv(args.output / "research_2_queue_check.csv", rows)


if __name__ == "__main__":
    main()
