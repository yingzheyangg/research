"""One-shot confirmation of the decoupled controller on the test block (no training).

Decoupled controller = the trained GRU scheduler (admission, local, reject, node)
with its learned probe head replaced by a fixed coverage rule: probe the stalest
node that has no probe in flight, once per time step, until the budget is used.
The rule was defined from the train-block probe diagnostics; swapping it into the
trained GRU is a post-hoc construction, so the claims below are registered
before any test episode is run and the script refuses to rerun on the test block.

Per regime (5 nodes with arrival gaps 2 and 3, 10 and 20 nodes at constant
per-node load), paired over windows, three trained models per regime:

* P1 (superiority): decoupled minus the matched baseline (belief-fastest rule,
  random probe each step, same budget, epsilon 0.1) on-time rate, 95% interval
  above 0.
* P2 (decoupling helps): decoupled minus the same GRU with its own learned probe
  head, on-time rate, 95% interval above 0.

Reported without a claim: violation rates, decoupled minus GRU with random
probes, and the comparison with the stalest-probe heuristic over the epsilon grid
(risk-matched by interpolation at the controller's violation rate, and against
the best epsilon chosen on the test windows themselves, which favours the
heuristic).  Intervals are also given at the Bonferroni level for the eight
registered tests.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .confirm_probe_budget import load_model
from .model import fit_research_1_interface, trace_blocks
from .ppo import LearnedPolicy
from .run_baseline_experiment import write_csv
from .run_heuristic_frontier import EPSILONS, REGIMES, StaleProbe, arms
from .run_node_headroom import METRICS, NodeOverride, run_episode
from .run_stage2 import stage2_config

HERE = Path(__file__).resolve().parent
SEEDS = (101, 198, 295)
ROOTS = {"n5_gap2": "stage2_n5g2_nofree", "n5_gap3": "stage2_n5g3_nofree",
         "n10_scaled": "stage2_n10s", "n20_scaled": "stage2_n20s"}
WINDOWS = {"n5_gap2": (300, 396), "n5_gap3": (300, 600), "n10_scaled": (0, 198),
           "n20_scaled": (0, 99)}
ALIBABA_REGIMES = tuple(ROOTS)
# Zero-shot transfer to the Azure trace: same Alibaba-trained models, Azure windows.
for _name in ALIBABA_REGIMES:
    ROOTS["az_" + _name.replace("_scaled", "")] = ROOTS[_name]
    WINDOWS["az_" + _name.replace("_scaled", "")] = REGIMES["az_" + _name.replace("_scaled", "")]["windows"]
ROOTS["az_n10_trained"] = "stage2_az_n10s"  # models trained on the Azure train block
WINDOWS["az_n10_trained"] = REGIMES["az_n10_trained"]["windows"]
GRU, DECOUPLED, GRU_RANDOM = "GRU-learned-probe", "GRU+stale-probe", "GRU+random-probe"
MATCHED = "H-fastest+random-probe"
TESTS = 8  # P1 and P2 in four regimes
Z_ALPHA = (0.025, 0.975)
Z_BONF = (0.025 / TESTS, 1 - 0.025 / TESTS)


class GruRuleProbe:
    """Trained GRU scheduling; probing by the learned head or by the coverage rule."""

    def __init__(self, policy, mode):
        self.policy, self.mode, self.env = policy, mode, None

    def reset(self):
        self.policy.reset()

    def act(self, decision):
        schedule, probe = self.policy.act(decision)
        if self.mode == "learned":
            return schedule, probe
        env = self.env
        if env.budget <= 0 or env._slot > 0:
            return schedule, 0
        score = env.age.astype(float).copy()
        score[[p.node for p in env.pending]] = -np.inf
        node = int(np.argmax(score))
        return schedule, (node + 1 if np.isfinite(score[node]) else 0)


def block_config(block, over, epsilon=0.1):
    train, validation = stage2_config(0.2, epsilon, **over)
    if block == "validation":
        return validation
    start, end = trace_blocks(32, over.get("trace_file"))["test"]
    return replace(validation, trace_block_start=start, trace_block_end=end,
                   trace_block_name="test")


def earlier_rows(folder, regime):
    """Episodes of an earlier run, converted back to numbers."""
    import csv
    rows = []
    with (Path(folder) / "research_2_decoupled_episodes.csv").open(newline="",
                                                                   encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["regime"] != regime:
                continue
            rows.append({k: (v if k in ("regime", "arm") else
                             int(float(v)) if k in ("model_seed", "window") else float(v))
                         for k, v in row.items()})
    return rows


def per_window(rows, arm, windows, **match):
    table = {}
    for e in rows:
        if e["arm"] == arm and all(e[k] == v for k, v in match.items()):
            table.setdefault(e["window"], []).append([e[m] for m in METRICS])
    return np.array([np.mean(table[w], axis=0) for w in windows])

def boot_ci(delta, index):
    """delta: per-window differences (windows,); returns mean and both intervals."""
    boot = delta[index].mean(axis=1)
    lo, hi = np.quantile(boot, Z_ALPHA)
    blo, bhi = np.quantile(boot, Z_BONF)
    return float(delta.mean()), float(lo), float(hi), float(blo), float(bhi)


def analyse(rows, regime, windows):
    n = len(windows)
    index = np.random.default_rng(20261023).integers(n, size=(2000, n))
    ont, viol = METRICS.index("ontime_rate_all"), METRICS.index("violation_rate_true")
    cell = {name: per_window(rows, name, windows) for name in
            (GRU, DECOUPLED, GRU_RANDOM, MATCHED, "H-fastest", "H-reveal-state")}
    out, verdict = [], {}
    for label, a, b in (("C1_decoupled_minus_matched", DECOUPLED, MATCHED),
                        ("C2_decoupled_minus_learned_probe", DECOUPLED, GRU),
                        ("C3_decoupled_minus_random_probe", DECOUPLED, GRU_RANDOM),
                        ("C4_learned_minus_matched", GRU, MATCHED)):
        for metric, j in (("ontime_rate_all", ont), ("violation_rate_true", viol)):
            mean, lo, hi, blo, bhi = boot_ci(cell[a][:, j] - cell[b][:, j], index)
            out.append({"regime": regime, "comparison": label, "metric": metric, "delta": mean,
                        "ci_low": lo, "ci_high": hi, "bonf_low": blo, "bonf_high": bhi,
                        "n_windows": n})
            if metric == "ontime_rate_all" and label[:2] in ("C1", "C2"):
                verdict["P1" if label[:2] == "C1" else "P2"] = {
                    "delta": mean, "ci_low": lo, "ci_high": hi, "pass": lo > 0.0,
                    "pass_bonferroni": blo > 0.0}
    curve = {eps: per_window(rows, f"H-stale-front@eps{eps}", windows) for eps in EPSILONS}
    diffs, outside = [], 0
    for draw in index:
        points = sorted((curve[e][draw].mean(axis=0)[viol], curve[e][draw].mean(axis=0)[ont])
                        for e in EPSILONS)
        xs, ys = zip(*points)
        target = cell[DECOUPLED][draw].mean(axis=0)[viol]
        outside += not (xs[0] <= target <= xs[-1])
        diffs.append(cell[DECOUPLED][draw].mean(axis=0)[ont] - float(np.interp(target, xs, ys)))
    lo, hi = np.quantile(diffs, Z_ALPHA)
    out.append({"regime": regime, "comparison": "S1_risk_matched_vs_stale_heuristic",
                "metric": "ontime_rate_all", "delta": float(np.mean(diffs)),
                "ci_low": float(lo), "ci_high": float(hi), "n_windows": n,
                "outside_range_share": outside / len(index)})
    best = max(EPSILONS, key=lambda e: curve[e][:, ont].mean())
    mean, lo, hi, _, _ = boot_ci(cell[DECOUPLED][:, ont] - curve[best][:, ont], index)
    out.append({"regime": regime, "comparison": f"S2_vs_stale_heuristic_best_eps_on_test={best}",
                "metric": "ontime_rate_all", "delta": mean, "ci_low": lo, "ci_high": hi,
                "n_windows": n})
    mean, lo, hi, _, _ = boot_ci(cell[DECOUPLED][:, viol] - curve[best][:, viol], index)
    out.append({"regime": regime, "comparison": f"S2_vs_stale_heuristic_best_eps_on_test={best}",
                "metric": "violation_rate_true", "delta": mean, "ci_low": lo, "ci_high": hi,
                "n_windows": n})
    return out, verdict


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("test", "validation"), default="test")
    parser.add_argument("--regimes", nargs="+", default=list(ALIBABA_REGIMES),
                        choices=list(ROOTS))
    parser.add_argument("--windows", type=int, nargs=2, default=None,
                        help="override the window range of every regime (validation runs only)")
    parser.add_argument("--max-windows", type=int, default=None,
                        help="dry runs only: use the first N windows of every regime")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--reuse", type=Path, default=None,
                        help="supplementary extension: reuse the episodes (rules and earlier "
                             "seeds) of this output directory, run only --seeds, and analyse "
                             "all seeds together")
    args = parser.parse_args(argv)
    if args.reuse is not None and args.output is None:
        parser.error("a supplementary extension needs its own --output")
    if args.block == "validation" and args.output is None:
        parser.error("a validation dry run needs an explicit --output (not the test directory)")
    if args.block == "test" and (args.max_windows is not None or args.windows is not None):
        parser.error("the test block runs on its registered windows only")
    output = args.output or HERE / "results" / "final_test_decoupled"
    protocol_path = output / "research_2_decoupled_protocol.json"
    if protocol_path.exists():
        parser.error(f"{output} already contains a protocol; the test block is used once")
    output.mkdir(parents=True, exist_ok=True)
    ranges = {r: tuple(args.windows) if args.windows else WINDOWS[r] for r in args.regimes}
    windows = {r: list(range(ranges[r][0], ranges[r][1] if args.max_windows is None
                             else ranges[r][0] + args.max_windows)) for r in args.regimes}
    protocol = {
        "purpose": "one-shot confirmation of the decoupled controller; written before any "
                   "episode is run",
        "block": args.block, "regimes": args.regimes,
        "windows": {r: [w[0], w[-1] + 1] for r, w in windows.items()},
        "controller": "trained GRU scheduler + stalest-node probe rule (post-hoc construction "
                      "from train-block diagnostics)",
        "models": {r: ROOTS[r] for r in args.regimes}, "model_seeds": args.seeds,
        "supplementary": None if args.reuse is None else {
            "reuses": str(args.reuse),
            "note": "post-hoc extension of the number of seeds after the registered 3-seed "
                    "result was seen; the registered result remains the earlier one"},
        "claims": {"P1": "decoupled minus matched baseline on-time rate: 95% interval above 0",
                   "P2": "decoupled minus GRU with learned probe head on-time rate: 95% "
                         "interval above 0",
                   "tests": TESTS, "bonferroni": "reported alongside the 95% interval"},
        "reported": ["violation rates", "decoupled minus GRU with random probes",
                     "risk-matched and best-epsilon comparison with the stalest-probe "
                     "heuristic over the epsilon grid"],
        "caveats": "test-block rows were already used by the 5-node confirmation in other "
                   "windows/regimes; 3 trained models per regime; windows per regime differ",
        "bootstrap": "2000 draws over windows, models averaged per window, seed 20261023",
    }
    with protocol_path.open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2)

    frozen = fit_research_1_interface()
    episodes, verdicts, analysis = [], {}, []
    for regime in args.regimes:
        over = REGIMES[regime]["over"]
        cfg = block_config(args.block, over)
        models = {s: load_model(HERE / "results" / ROOTS[regime] / "vis0.2"
                                / f"gru_annealB_seed{s}" / f"research_2_stage2_gru_seed{s}.pt",
                                cfg, frozen, args.device) for s in args.seeds}
        jobs = []
        for seed, model in models.items():
            for arm, mode, rnd in ((GRU, "learned", False), (DECOUPLED, "stale", False),
                                   (GRU_RANDOM, "learned", True)):
                jobs.append((arm, seed, cfg, rnd, not rnd and mode == "stale",
                             lambda m=model, md=mode: GruRuleProbe(LearnedPolicy(m, args.device),
                                                                   md), None))
        rules = arms(None)
        for name, key in (() if args.reuse is not None else
                          ((MATCHED, "H-random-probe"), ("H-fastest", "H-fastest"),
                           ("H-reveal-state", "H-reveal-state"),
                           ("H-probe-then-place-k2+ahead", "H-probe-then-place-k2+ahead"))):
            jobs.append((name, -1, cfg, rules[key].get("random_probe", False),
                         rules[key].get("force_probe", False), rules[key]["make"],
                         rules[key].get("env_kwargs")))
        for eps in () if args.reuse is not None else EPSILONS:
            jobs.append((f"H-stale-front@eps{eps}", -1, block_config(args.block, over, eps),
                         False, True, rules["H-stale-front"]["make"], None))
        for arm, seed, c, rnd, force, make, env_kwargs in jobs:
            print(f"{regime}: {arm} seed={seed}", flush=True)
            for window in windows[regime]:
                result = run_episode(make(), c, frozen, window, random_probe=rnd,
                                     force_probe=force, env_kwargs=env_kwargs)
                episodes.append({"regime": regime, "arm": arm, "model_seed": seed,
                                 "window": window, **result})
        rows = [e for e in episodes if e["regime"] == regime]
        if args.reuse is not None:
            rows += earlier_rows(args.reuse, regime)
            episodes += earlier_rows(args.reuse, regime)
        rows = [{**e, **{"model_seed": str(e["model_seed"])}} for e in rows]
        table, verdict = analyse(rows, regime, windows[regime])
        analysis += table
        verdicts[regime] = verdict

    write_csv(output / "research_2_decoupled_episodes.csv", episodes)
    write_csv(output / "research_2_decoupled_comparisons.csv", analysis)
    with (output / "research_2_decoupled_verdicts.json").open("w", encoding="utf-8") as handle:
        json.dump(verdicts, handle, indent=2)
    for regime, verdict in verdicts.items():
        for key, r in verdict.items():
            print(f"{regime} {key}: {r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
                  f"{'PASS' if r['pass'] else 'FAIL'} (Bonferroni "
                  f"{'pass' if r['pass_bonferroni'] else 'fail'})")
    for row in analysis:
        if row["comparison"][:2] in ("C3", "C4", "S1", "S2") or row["metric"] != "ontime_rate_all":
            print(f"{row['regime']} {row['comparison']} {row['metric']}: {row['delta']:+.4f} "
                  f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
