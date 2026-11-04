"""Two-column publication figures for the multi-seed Research-2 protocol."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "publication"
FIGURES = RESULTS / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PINK = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#666666"
BLACK = "#111111"

COLORS = {
    "Oracle": BLACK,
    "Congestion-greedy": GRAY,
    "Bayes+VOI": SKY,
    "FF-PPO": BLUE,
    "GRU-PPO": "#332288",
    "Proposed": ORANGE,
    "Fixed-VOI-probe": "#AA4499",
    "Point-estimate": "#117733",
    "No-probe": GREEN,
    "Random-probe": PINK,
    "No-chance": "#E69F00",
    "Symmetric-match": "#009E73",
    "Shuffled-confidence": "#999999",
}

LABELS = {
    "Oracle": "Full-state oracle",
    "Congestion-greedy": "Congestion greedy",
    "Bayes+VOI": "Bayes + VOI",
    "FF-PPO": "Feed-forward PPO",
    "GRU-PPO": "GRU mean-cost control",
    "Proposed": "Proposed GRU-CVaR",
    "Fixed-VOI-probe": "Fixed VOI probe",
    "Point-estimate": "Point-estimate admission",
    "No-probe": "No probe",
    "Random-probe": "Random probe",
    "No-chance": "No chance admission",
    "Symmetric-match": "Symmetric matching",
    "Shuffled-confidence": "Shuffled confidence",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "#D8D8D8",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.75,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.dpi": 180,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def cvar(values, alpha=0.8):
    values = np.asarray(values, dtype=float)
    ordered = np.sort(values)
    tail_mass = max((1.0 - alpha) * len(ordered), 1.0)
    full = int(np.floor(tail_mass))
    fraction = tail_mass - full
    total = float(ordered[-full:].sum()) if full else 0.0
    if fraction > 1e-12 and full < len(ordered):
        total += fraction * float(ordered[-full - 1])
    return total / tail_mass


def outer_seed_stats(frame, metric, statistic=np.mean):
    if (frame.model_seed >= 0).any():
        values = np.array([statistic(group[metric].to_numpy())
                           for _, group in frame.groupby("model_seed")])
        center = float(values.mean())
        radius = 2.776 * float(values.std(ddof=1)) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        return center, max(center - radius, 0.0), center + radius
    values = frame[metric].to_numpy()
    rng = np.random.default_rng(7300 + len(values))
    samples = rng.choice(values, (5000, len(values)), replace=True)
    estimates = np.apply_along_axis(statistic, 1, samples)
    return float(statistic(values)), *np.quantile(estimates, [0.025, 0.975])


def panel(ax, label):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.14, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=9)


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png")
    fig.savefig(FIGURES / f"{stem}.pdf")
    plt.close(fig)
    print(f"FIG -> {FIGURES / stem}")


def main_effects(episodes):
    methods = ["Oracle", "Point-estimate", "No-chance", "FF-PPO", "GRU-PPO",
               "Proposed", "Fixed-VOI-probe", "No-probe", "Random-probe"]
    specs = [
        ("J0", np.mean, "$J_0$"),
        ("violation_rate", np.mean, "Violation rate"),
        ("V_ep", cvar, r"CVaR$_{0.8}(V_{ep})$"),
        ("reject_rate", np.mean, "Reject rate"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.75))
    y = np.arange(len(methods))[::-1]
    for j, (metric, statistic, title) in enumerate(specs):
        ax = axes[j]
        for i, method in enumerate(methods):
            frame = episodes[episodes.method == method]
            center, low, high = outer_seed_stats(frame, metric, statistic)
            ax.errorbar(center, y[i], xerr=[[center - low], [high - center]], fmt="o",
                        color=COLORS[method], ecolor=COLORS[method], capsize=2,
                        ms=4 if method == "Proposed" else 3.2, lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Mean and 95% CI")
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[m] for m in methods] if j == 0 else [])
        panel(ax, f"({chr(97+j)})")
    fig.subplots_adjust(wspace=0.22)
    save(fig, "research_2_fig_1_main_results")


def _ecdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def distributions(episodes, tasks):
    methods = ["Oracle", "FF-PPO", "Proposed", "No-probe", "Random-probe"]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.45))
    for method in methods:
        frame = tasks[(tasks.method == method) & (tasks.rejected == 0)]
        ratio = frame.finish_time.to_numpy() / frame.deadline.to_numpy()
        x, y = _ecdf(ratio)
        axes[0].plot(x, y, color=COLORS[method], lw=1.35, label=LABELS[method])
        frame_e = episodes[episodes.method == method]
        x, y = _ecdf(1.0 + frame_e.V_ep.to_numpy())
        axes[1].plot(x, y, color=COLORS[method], lw=1.35)
        x, y = _ecdf(frame.slowdown.to_numpy())
        axes[2].plot(x, y, color=COLORS[method], lw=1.35)
    axes[0].axvline(1.0, color=GRAY, ls="--", lw=0.8)
    axes[0].set_xlabel("Completion time / deadline")
    axes[0].set_ylabel("Empirical CDF")
    axes[0].set_xlim(0, min(8, tasks.finish_time.div(tasks.deadline).quantile(0.995)))
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$1+V_{ep}$ (log scale)")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Task slowdown (log scale)")
    for j, ax in enumerate(axes):
        ax.set_ylim(0, 1.01)
        if j:
            ax.set_yticklabels([])
        panel(ax, f"({chr(97+j)})")
    fig.subplots_adjust(wspace=0.22)
    save(fig, "research_2_fig_2_distributions")


def sensitivity_figure(sensitivity):
    scans = [
        ("visibility", "Base visibility"),
        ("load_level", "Mean hidden load"),
        ("probe_budget", "Probe budget"),
    ]
    metrics = [("J0", "$J_0$"), ("violation_rate", "Violation rate")]
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.3))
    for col, (scan, xlabel) in enumerate(scans):
        frame = sensitivity[sensitivity.scan == scan].copy()
        frame["value_num"] = pd.to_numeric(frame.value)
        values = sorted(frame.value_num.unique())
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            seed_means = frame.groupby(["model_seed", "value_num"])[metric].mean().reset_index()
            for _, group in seed_means.groupby("model_seed"):
                ax.plot(group.value_num, group[metric], color=ORANGE, alpha=0.18, lw=0.65)
            centers, lows, highs = [], [], []
            for value in values:
                x = seed_means.loc[seed_means.value_num == value, metric].to_numpy()
                center = x.mean()
                radius = 2.776 * x.std(ddof=1) / np.sqrt(len(x))
                centers.append(center); lows.append(max(center-radius, 0)); highs.append(center+radius)
            centers, lows, highs = map(np.asarray, (centers, lows, highs))
            ax.plot(values, centers, color=ORANGE, marker="o", ms=3.5, lw=1.4)
            ax.fill_between(values, lows, highs, color=ORANGE, alpha=0.16, linewidth=0)
            ax.set_xlabel(xlabel if row == 1 else "")
            ax.set_ylabel(ylabel if col == 0 else "")
            ax.set_xticks(values)
            panel(ax, f"({chr(97 + row*3 + col)})")
    fig.subplots_adjust(wspace=0.24, hspace=0.34)
    save(fig, "research_2_fig_3_sensitivity")


def ablations(episodes):
    variants = ["No-probe", "Random-probe", "Fixed-VOI-probe", "GRU-PPO",
                "Point-estimate", "No-chance", "Symmetric-match",
                "Shuffled-confidence"]
    specs = [("J0", np.mean, r"$\Delta J_0$"),
             ("violation_rate", np.mean, r"$\Delta$ violation rate"),
             ("V_ep", cvar, r"$\Delta$ CVaR$_{0.8}(V_{ep})$")]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.65))
    y = np.arange(len(variants))[::-1]
    for j, (metric, statistic, xlabel) in enumerate(specs):
        ax = axes[j]
        for i, variant in enumerate(variants):
            deltas = []
            for model_seed in sorted(episodes[episodes.method == "Proposed"].model_seed.unique()):
                prop = episodes[(episodes.method == "Proposed") &
                                (episodes.model_seed == model_seed)].sort_values("workload_seed")
                other = episodes[(episodes.method == variant) &
                                 (episodes.model_seed == model_seed)].sort_values("workload_seed")
                deltas.append(statistic(other[metric]) - statistic(prop[metric]))
            deltas = np.asarray(deltas)
            center = deltas.mean()
            radius = 2.776 * deltas.std(ddof=1) / np.sqrt(len(deltas))
            ax.scatter(deltas, np.full(len(deltas), y[i]), s=9, color=GRAY, alpha=0.45)
            ax.errorbar(center, y[i], xerr=radius, fmt="D", color=GREEN if center > 0 else PINK,
                        ms=4, capsize=2.5, lw=1.2)
        ax.axvline(0, color=GRAY, ls="--", lw=0.8)
        ax.set_xlabel(f"{xlabel}\npositive: ablation worse")
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[v] for v in variants] if j == 0 else [])
        panel(ax, f"({chr(97+j)})")
    fig.subplots_adjust(wspace=0.23)
    save(fig, "research_2_fig_4_ablations")


def risk_diagnostics(training, constraints):
    gru = training[training.model == "GRU-CVaR"]
    protocol = json.loads((RESULTS / "research_2_protocol.json").read_text())
    if "risk_reduction" in gru:
        gru = gru[np.isclose(gru.risk_reduction, protocol["risk_grid"]["selected_reduction"])]
    limit = protocol["config"]["cvar_limit"]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.4))
    for ax, metric, ylabel, label in [
        (axes[0], "cvar_batch", r"Batch CVaR$_{0.8}$", "(a)"),
        (axes[1], "lambda_R", r"Risk multiplier $\lambda_R$", "(b)"),
    ]:
        pivot = gru.pivot(index="update", columns="model_seed", values=metric)
        med = pivot.median(axis=1)
        lo, hi = pivot.quantile(0.10, axis=1), pivot.quantile(0.90, axis=1)
        ax.plot(pivot.index, med, color=ORANGE, lw=1.4, label="Median across 5 seeds")
        ax.fill_between(pivot.index, lo, hi, color=ORANGE, alpha=0.18, linewidth=0,
                        label="10th-90th percentile")
        ax.set_xlabel("PPO update")
        ax.set_ylabel(ylabel)
        if metric == "cvar_batch":
            ax.axhline(limit, color=BLACK, ls="--", lw=0.9, label=r"Frozen $\zeta$")
            ax.set_yscale("log")
        ax.legend(frameon=False, loc="best")
        panel(ax, label)

    ax = axes[2]
    x = np.arange(len(constraints))
    ax.bar(x, constraints.CVaR, color=ORANGE, width=0.65)
    ax.axhline(limit, color=BLACK, ls="--", lw=0.9, label=r"Frozen $\zeta$")
    ax.set_xticks(x)
    ax.set_xticklabels(constraints.model_seed.astype(int), rotation=0)
    ax.set_xlabel("Model seed")
    ax.set_ylabel(r"Test CVaR$_{0.8}(V_{ep})$")
    ax.legend(frameon=False)
    panel(ax, "(c)")
    fig.subplots_adjust(wspace=0.30)
    save(fig, "research_2_fig_5_risk_diagnostics")


def confirmation_figure(confirm):
    methods = ["Proposed-budget4", "No-probe", "Random-probe-budget4",
               "No-chance-budget4", "Symmetric-budget4"]
    labels = ["Proposed, B=4", "No probe", "Random probe, B=4",
              "No chance admission", "Symmetric matching"]
    specs = [("J0", "$J_0$"), ("violation_rate", "Violation rate"),
             ("belief_mae", "Belief MAE"), ("probes", "Probe count")]
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.45))
    y = np.arange(len(methods))[::-1]
    for j, (metric, title) in enumerate(specs):
        ax = axes[j]
        for i, method in enumerate(methods):
            seed_values = confirm[confirm.method == method].groupby("model_seed")[metric].mean()
            center = seed_values.mean()
            radius = 2.776 * seed_values.std(ddof=1) / np.sqrt(len(seed_values))
            color = ORANGE if method == "Proposed-budget4" else BLUE
            ax.errorbar(center, y[i], xerr=radius, fmt="o", color=color,
                        ecolor=color, ms=3.5, capsize=2, lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Mean and 95% CI")
        ax.set_yticks(y)
        ax.set_yticklabels(labels if j == 0 else [])
        panel(ax, f"({chr(97+j)})")
    fig.subplots_adjust(wspace=0.22)
    save(fig, "research_2_fig_6_holdout_confirmation")


def overhead(episodes):
    methods = ["Oracle", "FF-PPO", "GRU-PPO", "Proposed",
               "Fixed-VOI-probe", "No-probe", "Random-probe"]
    specs = [("decision_ms_p50", "Decision latency P50 (ms)"),
             ("decision_ms_p95", "Decision latency P95 (ms)"),
             ("belief_mae", "Belief-state MAE")]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.45))
    y = np.arange(len(methods))[::-1]
    for j, (metric, title) in enumerate(specs):
        ax = axes[j]
        for i, method in enumerate(methods):
            center, low, high = outer_seed_stats(episodes[episodes.method == method], metric)
            ax.errorbar(center, y[i], xerr=[[center-low], [high-center]], fmt="o",
                        color=COLORS[method], capsize=2, ms=3.5, lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Mean and 95% CI")
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[m] for m in methods] if j == 0 else [])
        panel(ax, f"({chr(97+j)})")
    fig.subplots_adjust(wspace=0.23)
    save(fig, "research_2_fig_7_overhead_and_belief")


def main():
    episodes = pd.read_csv(RESULTS / "research_2_episodes.csv")
    tasks = pd.read_csv(RESULTS / "research_2_tasks.csv")
    sensitivity = pd.read_csv(RESULTS / "research_2_sensitivity.csv")
    training = pd.read_csv(RESULTS / "research_2_training.csv")
    constraints = pd.read_csv(RESULTS / "research_2_constraints.csv")
    confirm = pd.read_csv(RESULTS / "research_2_confirmation_budget4.csv")
    main_effects(episodes)
    distributions(episodes, tasks)
    sensitivity_figure(sensitivity)
    ablations(episodes)
    risk_diagnostics(training, constraints)
    confirmation_figure(confirm)
    overhead(episodes)


if __name__ == "__main__":
    main()
