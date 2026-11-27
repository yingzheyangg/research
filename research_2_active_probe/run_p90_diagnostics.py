"""Add the P90 scheduler to crossed visibility and admission comparisons."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .model import fit_research_1_interface
from .run_admission_calibrated import METRICS as ADMISSION_METRICS, load_rows
from .run_admission_current import admission_kwargs
from .run_admission_frontier import matched_comparison
from .run_baseline_experiment import write_csv
from .run_heuristic_frontier import REGIMES
from .run_p90_comparisons import RESULTS, read_rows
from .run_publication_experiment import run_detailed
from .run_scheduler_trends import QuantileFinishGreedy
from .run_stage2 import stage2_config
from .run_visibility_scan import METRICS as VISIBILITY_METRICS, arms, base_config, paired

DIAGNOSTICS = RESULTS / "diagnostics"
P90 = "p90"


def visibility_replay(output, frozen):
    for study in ("visibility_scan", "supplement_visibility_scan_20261124"):
        source = DIAGNOSTICS / study
        protocol = json.loads((source / "research_2_visibility_protocol.json").read_text())
        episodes = read_rows(source / "research_2_visibility_episodes.csv")
        visibilities = sorted({float(row["visibility"]) for row in episodes})
        rows = [{k: row[k] if k == "arm" else float(row[k]) for k in row} for row in episodes]
        added = []
        for visibility in visibilities:
            cfg = replace(base_config(protocol["chance_epsilon"]), visibility=visibility)
            for arm, arm_cfg, env_kwargs, run_kwargs in arms(cfg):
                for window in protocol["windows"]:
                    metrics, _ = run_detailed(QuantileFinishGreedy(), arm_cfg, frozen, window,
                                              env_kwargs=env_kwargs, **run_kwargs)
                    added.append(dict(visibility=visibility, arm=f"p90-{arm}", workload_seed=window,
                                      **{m: metrics[m] for m in VISIBILITY_METRICS}))
            print(f"{study}: visibility={visibility}", flush=True)
        folder = output / study
        folder.mkdir()
        write_csv(folder / "episodes.csv", added)
        write_csv(folder / "paired.csv", paired(rows + added))
        summary = []
        for visibility in visibilities:
            for arm in sorted({r["arm"] for r in rows + added}):
                group = [r for r in rows + added if r["arm"] == arm and r["visibility"] == visibility]
                summary.append(dict(visibility=visibility, arm=arm,
                                    **{m: sum(r[m] for r in group)/len(group) for m in VISIBILITY_METRICS}))
        write_csv(folder / "summary.csv", summary)


def replay_admission(source, cfg, frozen):
    old = load_rows(source / "research_2_admission_episodes.csv")
    groups = {(r["family"], r["knob"], r["value"]) for r in old}
    windows = sorted({r["workload_seed"] for r in old})
    rows = []
    for family, knob, value in sorted(groups):
        setting = replace(cfg, chance_epsilon=value) if family == "chance" else cfg
        for window in windows:
            metrics, _ = run_detailed(QuantileFinishGreedy(), setting, frozen, window,
                                      random_probe=True, env_kwargs=admission_kwargs(family, value))
            rows.append(dict(block=P90, family=family, knob=knob, value=value, model_seed=-1,
                             workload_seed=window, **{m: metrics[m] for m in ADMISSION_METRICS}))
    return rows


def admission_replay(output, frozen):
    for source in sorted(DIAGNOSTICS.glob("admission_current_*")):
        regime = source.name.removeprefix("admission_current_")
        cfg = stage2_config(.2, .1, **REGIMES[regime]["over"])[1]
        current = replay_admission(source, cfg, frozen)
        calibrated_source = DIAGNOSTICS / f"admission_calibrated_{regime}"
        protocol = json.loads((calibrated_source / "research_2_calibrated_protocol.json").read_text())
        calibrated = replay_admission(calibrated_source, replace(
            cfg, admission_std_scale=protocol["chosen_scale"]
        ), frozen)
        folder = output / regime
        folder.mkdir()
        write_csv(folder / "episodes_current.csv", current)
        write_csv(folder / "episodes_calibrated.csv", calibrated)
        for name, rows in (("current", current), ("calibrated", calibrated + [
            row for row in current if row["family"] == "point"
        ])):
            comparison, _ = matched_comparison(rows, P90)
            write_csv(folder / f"matched_{name}.csv", comparison)
        summary = []
        for mode, rows, source_dir in (("current", current, source),
                                      ("calibrated", calibrated, calibrated_source)):
            old = load_rows(source_dir / "research_2_admission_episodes.csv")
            all_rows = old + rows
            for controller, family, value in sorted({(r["block"], r["family"], r["value"])
                                                      for r in all_rows}):
                group = [r for r in all_rows if (r["block"], r["family"], r["value"]) ==
                         (controller, family, value)]
                summary.append(dict(mode=mode, controller=controller, family=family, value=value,
                                    **{m: sum(r[m] for r in group) / len(group)
                                       for m in ADMISSION_METRICS}))
        write_csv(folder / "summary.csv", summary)
        print(f"{regime}: current and calibrated admission complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("visibility", "admission"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = visibility_replay if args.family == "visibility" else admission_replay
    run(args.output, fit_research_1_interface())


if __name__ == "__main__":
    main()
