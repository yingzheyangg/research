"""Node-selection headroom diagnostic (no training).

Two questions, answered by replaying fixed policies:

* ``heuristics`` mode: under which arrival processes does a hand-written
  lookahead (probe the leading candidates, defer, then place) beat the closed
  form "fastest predicted node" rule at the same probe budget?  Arrival
  processes with idle steps (``arrival_gap``) or bursts (``burst_size``) are
  swept; the train block is the default so no validation window is spent
  (``--block validation`` is for confirming arms chosen on the train block).
* ``learned`` mode: keeping a trained controller's action types, how much does
  the node choice matter?  The node is replaced by the belief-fastest, the
  true-fastest (hindsight) and best-fit (slowest candidate that is still
  predicted early enough) candidate.

Every arm is paired window by window; differences are bootstrap intervals over
windows.  ``placed_on_queue`` is the share of placements that land on a node
with queued work, i.e. where choosing a node has an effect on later tasks.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .environment import ActiveProbeEnv, true_time_batch
from .model import Config, fit_research_1_interface
from .run_baseline_experiment import write_csv
from .run_node_selection import Heuristic
from .run_stage2 import stage2_config


HERE = Path(__file__).resolve().parent
METRICS = ("ontime_rate_all", "J0_service", "violation_rate_true", "CVaR_task_all",
           "reject_rate", "unserved_rate", "probes")
EXTRAS = ("placed_on_queue", "defers")
MATCHED_BASELINE = "H-fastest+random-probe"
NO_PROBE_BASELINE = "H-fastest"


def belief_medians(env, task, nodes):
    medians = []
    for node in nodes:
        samples = env._estimated_finish_samples(int(node), task)
        samples = samples[np.isfinite(samples)]
        medians.append(float(np.median(samples)) if samples.size else np.inf)
    return np.array(medians)


class ProbeThenPlace:
    """Fastest-predicted-node rule that spends probes on the nodes it is about to use.

    ``targets`` leading candidates (by predicted finish) of the head-of-queue
    task are probed one per step and the task is deferred until the probes
    return, at most ``max_wait`` steps and only while the deadline leaves
    ``slack_steps`` decision steps of slack and no other task is queued.
    ``ahead`` additionally probes the most uncertain node on idle steps.
    """

    def __init__(self, targets=0, ahead=False, slack_steps=4, max_wait=4):
        self.targets, self.ahead = targets, ahead
        self.slack_steps, self.max_wait = slack_steps, max_wait
        self.base = Heuristic("min-predicted-finish")
        self.env = None
        self.reset()

    def reset(self):
        self.head, self.since = None, None

    def act(self, decision):
        env = self.env
        self.base.env = env
        action, _ = self.base.act(decision)
        if not env.queue:
            self.head = None
            return action, self._probe_ahead()
        if env.queue[0] != self.head:
            self.head, self.since = env.queue[0], None
        waited = 0 if self.since is None else env.t - self.since  # in time steps
        if (self.targets <= 0 or len(env.queue) > 1 or action >= len(decision.ranking)
                or waited >= self.max_wait):
            return action, 0
        task = env.tasks[self.head]
        medians = belief_medians(env, task, decision.ranking)
        order = np.argsort(medians)
        if (not np.isfinite(medians[order[0]])
                or task.deadline - medians[order[0]] < self.slack_steps * env.cfg.delta):
            return action, 0
        targets = [int(decision.ranking[i]) for i in order[:self.targets]]
        pending = {p.node for p in env.pending}
        stale = [n for n in targets if n not in pending and env.age[n] >= 1.0]
        probe = stale[0] + 1 if stale and env.budget > 0 and env._slot == 0 else 0
        if probe == 0 and not pending & set(targets):
            return action, 0
        if self.since is None:
            self.since = env.t
        return env.cfg.nodes + 1, probe

    def _probe_ahead(self):
        env = self.env
        if not self.ahead or env.budget <= 0 or env._slot > 0:
            return 0
        blocked = {p.node for p in env.pending}
        variance = env.belief_var.mean(axis=1).copy()
        variance[list(blocked)] = -np.inf
        variance[env.age < 1.0] = -np.inf
        node = int(np.argmax(variance))
        return node + 1 if np.isfinite(variance[node]) else 0


class NodeOverride:
    """Keep a learned policy's action type; replace which candidate node is used."""

    def __init__(self, policy, mode):
        self.policy, self.mode, self.env = policy, mode, None

    def reset(self):
        self.policy.reset()

    def act(self, decision):
        schedule, probe = self.policy.act(decision)
        env = self.env
        if self.mode == "none" or not env.queue or schedule >= len(decision.ranking):
            return schedule, probe
        task = env.tasks[env.queue[0]]
        nodes = [int(n) for n in decision.ranking]
        medians = belief_medians(env, task, nodes)
        fastest = int(np.argmin(medians))
        if self.mode == "fastest":
            return fastest, probe
        if self.mode == "true-fastest":
            now = env.t * env.cfg.delta
            finish = (np.maximum(env.busy_until - now, 0.0)
                      + true_time_batch(env._current_raw(), task))[nodes]
            return int(np.argmin(finish)), probe
        fraction = int(self.mode.removeprefix("bestfit")) / 100.0
        early = np.flatnonzero(medians <= fraction * task.deadline)
        return (int(early[np.argmax(medians[early])]) if early.size else fastest), probe


def run_episode(policy, cfg, frozen, window, random_probe=False, force_probe=False,
                env_kwargs=None):
    env = ActiveProbeEnv(cfg, frozen, seed=window, **(env_kwargs or {}))
    if hasattr(policy, "env"):
        policy.env = env
    decision = env.reset(window)
    policy.reset()
    placements = queued = defers = 0
    done = False
    while not done:
        schedule, probe = policy.act(decision)
        if env.queue:
            if schedule < len(decision.ranking):
                node = int(decision.ranking[schedule])
                placements += 1
                queued += int(env.busy_until[node] - env.t * cfg.delta > 1e-9)
            elif schedule == cfg.nodes + 1:
                defers += 1
        decision, _, done, metrics = env.step(schedule, probe, random_probe=random_probe,
                                              force_probe=force_probe,
                                              current_decision=decision)
    return {**{m: metrics[m] for m in METRICS}, "placements": placements,
            "queued_placements": queued, "defers": defers}


def paired(episodes, reference, draws=2000):
    """Bootstrap over windows of arm - reference, averaging model seeds per window."""
    rows = []
    for setting in sorted({e["setting"] for e in episodes}):
        sub = [e for e in episodes if e["setting"] == setting]
        windows = sorted({e["window"] for e in sub})
        means = {}
        for arm in sorted({e["arm"] for e in sub}):
            means[arm] = np.array([[np.mean([e[m] for e in sub if e["arm"] == arm
                                             and e["window"] == w]) for m in METRICS]
                                   for w in windows])
        if reference not in means:
            continue
        index = np.random.default_rng(20261023).integers(len(windows),
                                                         size=(draws, len(windows)))
        for arm, value in means.items():
            if arm == reference:
                continue
            delta = value - means[reference]
            boot = delta[index].mean(axis=1)
            for j, metric in enumerate(METRICS):
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                rows.append({"setting": setting, "arm": arm, "reference": reference,
                             "metric": metric, "delta": float(delta[:, j].mean()),
                             "ci_low": float(lo), "ci_high": float(hi),
                             "n_windows": len(windows)})
    return rows


def summarize(episodes):
    rows = []
    keys = sorted({(e["setting"], e["arm"]) for e in episodes})
    for setting, arm in keys:
        sub = [e for e in episodes if e["setting"] == setting and e["arm"] == arm]
        placements = sum(e["placements"] for e in sub)
        rows.append({
            "setting": setting, "arm": arm, "episodes": len(sub),
            **{m: float(np.mean([e[m] for e in sub])) for m in METRICS},
            "placed_on_queue": sum(e["queued_placements"] for e in sub) / max(placements, 1),
            "defers": float(np.mean([e["defers"] for e in sub])),
        })
    return rows

def heuristic_arms():
    base = lambda: Heuristic("min-predicted-finish")  # noqa: E731
    return {
        NO_PROBE_BASELINE: {"make": base},
        MATCHED_BASELINE: {"make": base, "random_probe": True},
        "H-fastest+reveal-state": {"make": base, "env_kwargs": {"reveal_state": True}},
        "H-probe-ahead": {"make": lambda: ProbeThenPlace(0, ahead=True), "force_probe": True},
        "H-probe-then-place-k1": {"make": lambda: ProbeThenPlace(1), "force_probe": True},
        "H-probe-then-place-k2": {"make": lambda: ProbeThenPlace(2), "force_probe": True},
        "H-probe-then-place-k2+ahead": {"make": lambda: ProbeThenPlace(2, ahead=True),
                                        "force_probe": True},
    }


def learned_arms(models, device):
    from .ppo import LearnedPolicy
    arms = {}
    for label, mode in (("GRU", "none"), ("GRU+fastest-node", "fastest"),
                        ("GRU+true-fastest", "true-fastest"),
                        ("GRU+bestfit70", "bestfit70"), ("GRU+bestfit85", "bestfit85")):
        for seed, model in models.items():
            arms.setdefault(label, []).append(
                (seed, (lambda m=model, md=mode: NodeOverride(LearnedPolicy(m, device), md))))
    return arms


def parse_arrivals(items):
    out = []
    for item in items:
        gap, burst = (int(x) for x in item.split("x"))
        out.append((gap, burst))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", required=True, choices=("heuristics", "learned"))
    parser.add_argument("--visibility", type=float, default=0.2)
    parser.add_argument("--chance-epsilon", type=float, default=0.1)
    parser.add_argument("--arrivals", nargs="+", default=None,
                        help="GAPxBURST settings, e.g. 1x1 2x1 3x1 2x4")
    parser.add_argument("--windows", type=int, nargs=2, default=None)
    parser.add_argument("--block", choices=("train", "validation"), default=None,
                        help="trace block (default: train for heuristics, validation for learned)")
    parser.add_argument("--nodes", type=int, default=None,
                        help="override the node count")
    parser.add_argument("--arrival-rate", type=int, default=None,
                        help="tasks arriving together per arrival slot")
    parser.add_argument("--decisions-per-step", type=int, default=None)
    parser.add_argument("--probe-budget", type=int, default=None)
    parser.add_argument("--tag", default="annealB", help="learned mode: stage2 run tag")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[101, 198, 295])
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    learned = args.mode == "learned"
    windows = list(range(*(args.windows or ((80, 198) if learned else (0, 200)))))
    arrivals = parse_arrivals(args.arrivals or (["1x1"] if learned
                                                else ["1x1", "2x1", "3x1", "2x4", "1x4"]))
    suffix = f"_nodes{args.nodes}" if args.nodes else ""
    output = (args.output
              or HERE / "results" / "diagnostics" / f"node_headroom_{args.mode}{suffix}")
    if (output / "research_2_node_headroom_protocol.json").exists():
        parser.error(f"{output} already contains results")
    output.mkdir(parents=True, exist_ok=True)

    train_cfg, validation_cfg = stage2_config(args.visibility, args.chance_epsilon)
    block = args.block or ("validation" if learned else "train")
    base_cfg = validation_cfg if block == "validation" else train_cfg
    if args.nodes:
        base_cfg = replace(base_cfg, nodes=args.nodes)
    scaled = {k: v for k, v in (("arrival_rate", args.arrival_rate),
                                ("decisions_per_step", args.decisions_per_step),
                                ("probe_budget", args.probe_budget)) if v is not None}
    if scaled:
        base_cfg = replace(base_cfg, **scaled)
    frozen = fit_research_1_interface()
    models = {}
    if learned:
        from .confirm_probe_budget import load_model
        root = HERE / "results" / "stage2" / f"vis{args.visibility:g}"
        for seed in args.model_seeds:
            path = root / f"gru{('_' + args.tag) if args.tag else ''}_seed{seed}"
            path = path / f"research_2_stage2_gru_seed{seed}.pt"
            models[seed] = load_model(path, base_cfg, frozen, args.device)
        arms = learned_arms(models, args.device)

    episodes = []
    for gap, burst in arrivals:
        setting = f"gap{gap}_burst{burst}"
        cfg = replace(base_cfg, arrival_gap=gap, burst_size=burst, trace_window_stride=0)
        if learned:
            jobs = [(arm, seed, make, {}) for arm, variants in arms.items()
                    for seed, make in variants]
        else:
            jobs = [(arm, -1, spec["make"], spec) for arm, spec in heuristic_arms().items()]
        for arm, seed, make, spec in jobs:
            print(f"{setting}: {arm} seed={seed}", flush=True)
            for window in windows:
                result = run_episode(make(), cfg, frozen, window,
                                     random_probe=spec.get("random_probe", False),
                                     force_probe=spec.get("force_probe", False),
                                     env_kwargs=spec.get("env_kwargs"))
                episodes.append({"setting": setting, "arm": arm, "model_seed": seed,
                                 "window": window, **result})

    write_csv(output / "research_2_node_headroom_episodes.csv", episodes)
    write_csv(output / "research_2_node_headroom_summary.csv", summarize(episodes))
    references = ["GRU+fastest-node"] if learned else [MATCHED_BASELINE, NO_PROBE_BASELINE]
    write_csv(output / "research_2_node_headroom_paired.csv",
              [row for ref in references for row in paired(episodes, ref)])
    protocol = {
        "purpose": "node-selection headroom diagnostic; no training",
        "mode": args.mode, "visibility": args.visibility,
        "chance_epsilon": args.chance_epsilon,
        "block": block,
        "windows": [windows[0], windows[-1] + 1],
        "arrivals": [f"gap{g}_burst{b}" for g, b in arrivals],
        "arms": sorted({e["arm"] for e in episodes}),
        "references": references,
        "checkpoints": {"tag": args.tag, "model_seeds": args.model_seeds} if learned else None,
        "probe_then_place": {"slack_steps": 4, "max_wait": 4,
                             "waits only if no other task is queued": True},
        "config": base_cfg.__dict__,
        "test_block": "not used",
    }
    with (output / "research_2_node_headroom_protocol.json").open("w", encoding="utf-8") as h:
        json.dump(protocol, h, indent=2, default=str)
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
