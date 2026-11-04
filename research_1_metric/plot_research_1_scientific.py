"""Readable, outcome-centred figures for the scientific Research-1 CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "archive" / "scientific"
FIGURES = RESULTS / "figures"

DIMENSION_METHODS = ["C-only", "C+N", "C+S", "C+N+S"]
WEIGHT_METHODS = ["equal", "entropy", "critic", "game"]
METHODS = DIMENSION_METHODS + WEIGHT_METHODS
COLORS = {
    "C-only": "#6B7280", "C+N": "#56B4E9", "C+S": "#009E73",
    "C+N+S": "#D55E00", "equal": "#E69F00", "entropy": "#0072B2",
    "critic": "#9CA3AF", "game": "#CC79A7",
}
LABELS = {
    "C-only": "Compute only", "C+N": "Compute + network",
    "C+S": "Compute + storage", "C+N+S": "All dimensions",
    "equal": "Equal", "entropy": "Entropy", "critic": "CRITIC", "game": "Game",
}
SUITE_LABELS = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU",
                "network": "Network", "storage": "Storage", "mixed": "Mixed"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.75,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#D9DEE7", "grid.linewidth": 0.5,
    "grid.alpha": 0.75, "figure.dpi": 180, "savefig.dpi": 400,
    "pdf.fonttype": 42, "axes.axisbelow": True,
})


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def ci(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    if x.size == 1:
        return float(x[0]), 0.0
    return float(x.mean()), float(2.045 * x.std(ddof=1) / np.sqrt(x.size))


def trial_metric(data, arm, metric, extra=()):
    return data[data.arm == arm].groupby(["trial", *extra])[metric].mean()


def forest(ax, data, methods, metric, title, lower_better=True, log=False):
    stats = []
    for method in methods:
        center, error = ci(trial_metric(data, method, metric))
        stats.append((method, center, error))
    stats.sort(key=lambda x: x[1], reverse=not lower_better)
    for i, (method, center, error) in enumerate(stats):
        ax.errorbar(center, i, xerr=error, fmt="o", ms=6,
                    color=COLORS[method], ecolor=COLORS[method],
                    elinewidth=1.5, capsize=3, zorder=3)
        if np.isfinite(center):
            ax.text(center + error + .012 * max(abs(center), 1.0), i,
                    f"{center:.3g}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(stats)))
    ax.set_yticklabels([LABELS[m] for m, _, _ in stats])
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x")


def paired_delta(data, reference, methods, metric="regret"):
    keys = ["trial", "suite", "task"]
    base = data[data.arm == reference][keys + [metric]].rename(columns={metric: "ref"})
    rows = []
    for method in methods:
        other = data[data.arm == method][keys + [metric]].rename(columns={metric: "value"})
        merged = other.merge(base, on=keys, how="inner").dropna()
        merged["delta"] = merged.value - merged.ref
        merged["arm"] = method
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def overview(data):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), gridspec_kw={"height_ratios": [1, 1.1]})
    forest(axes[0, 0], data, METHODS, "regret", "(a) Task regret: lower is better", True, True)
    forest(axes[0, 1], data, METHODS, "ndcg5", "(b) Conditional NDCG@5: higher is better", False, False)

    dim_delta = paired_delta(data, "C-only", ["C+N", "C+S", "C+N+S"])
    ax = axes[1, 0]
    for i, method in enumerate(["C+N", "C+S", "C+N+S"]):
        center, error = ci(dim_delta[dim_delta.arm == method].groupby("trial").delta.mean())
        ax.errorbar(center, i, xerr=error, fmt="o", color=COLORS[method], ecolor=COLORS[method], capsize=3, ms=6)
        ax.text(center + error + .02, i, f"{center:+.2f}", va="center", fontsize=8)
    ax.axvline(0, color="#111827", lw=.8, ls="--")
    ax.set_yticks(range(3)); ax.set_yticklabels([LABELS[m] for m in ["C+N", "C+S", "C+N+S"]])
    ax.set_xlabel("Paired Δ regret versus compute-only (negative is better)")
    ax.set_title("(c) Incremental value of extra dimensions", loc="left", fontweight="bold")
    ax.invert_yaxis(); ax.grid(axis="x")

    weight_delta = paired_delta(data, "equal", ["entropy", "critic", "game"])
    ax = axes[1, 1]
    for i, method in enumerate(["entropy", "critic", "game"]):
        center, error = ci(weight_delta[weight_delta.arm == method].groupby("trial").delta.mean())
        ax.errorbar(center, i, xerr=error, fmt="o", color=COLORS[method], ecolor=COLORS[method], capsize=3, ms=6)
        ax.text(center + error + .02, i, f"{center:+.2f}", va="center", fontsize=8)
    ax.axvline(0, color="#111827", lw=.8, ls="--")
    ax.set_yticks(range(3)); ax.set_yticklabels([LABELS[m] for m in ["entropy", "critic", "game"]])
    ax.set_xlabel("Paired Δ regret versus equal weight (negative is better)")
    ax.set_title("(d) Weighting methods: advantage is not assumed", loc="left", fontweight="bold")
    ax.invert_yaxis(); ax.grid(axis="x")
    fig.suptitle("Research 1 — task-level criterion validity", fontsize=12, fontweight="bold", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .97))
    save(fig, "research_1_scientific_fig_1_overview")


def workload_heatmap(data):
    methods, suites = METHODS, list(SUITE_LABELS)
    table = data.groupby(["arm", "suite"]).regret.mean().unstack().reindex(index=methods, columns=suites)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    im = axes[0].imshow(table.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=np.nanpercentile(table.to_numpy(), 95))
    axes[0].set_title("(a) Mean regret by workload", loc="left", fontweight="bold")
    axes[0].set_yticks(range(len(methods))); axes[0].set_yticklabels([LABELS[m] for m in methods])
    axes[0].set_xticks(range(len(suites))); axes[0].set_xticklabels([SUITE_LABELS[s] for s in suites], rotation=30, ha="right")
    for i in range(len(methods)):
        for j in range(len(suites)):
            value = table.iloc[i, j]
            if np.isfinite(value): axes[0].text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axes[0], label="Mean regret", fraction=.04, pad=.02)
    relative = table.divide(table.min(axis=0), axis=1) - 1
    im2 = axes[1].imshow(relative.to_numpy(), aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=max(.05, np.nanpercentile(relative.to_numpy(), 95)))
    axes[1].set_title("(b) Regret above workload winner", loc="left", fontweight="bold")
    axes[1].set_yticks(range(len(methods))); axes[1].set_yticklabels([])
    axes[1].set_xticks(range(len(suites))); axes[1].set_xticklabels([SUITE_LABELS[s] for s in suites], rotation=30, ha="right")
    for j, suite in enumerate(suites):
        winner = relative[suite].idxmin(); i = methods.index(winner)
        axes[1].add_patch(plt.Rectangle((j-.48, i-.48), .96, .96, fill=False, ec="#111827", lw=2))
    for i in range(len(methods)):
        for j in range(len(suites)):
            value = relative.iloc[i, j]
            if np.isfinite(value): axes[1].text(j, i, f"{100 * value:.0f}%", ha="center", va="center", fontsize=7)
    fig.colorbar(im2, ax=axes[1], label="Relative excess regret", fraction=.04, pad=.02)
    fig.suptitle("Workload dependence is visible instead of averaged away", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .96))
    save(fig, "research_1_scientific_fig_2_workload_heatmap")


def tail_and_winrate(data):
    methods = ["C-only", "C+N+S", "equal", "entropy", "critic", "game"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4))
    for method in methods:
        values = data.loc[data.arm == method, "regret"].dropna().to_numpy()
        x = np.sort(1 + values)
        axes[0].plot(x, np.arange(1, len(x) + 1) / len(x), color=COLORS[method], lw=1.5, label=LABELS[method])
        q = data[data.arm == method].groupby("trial").regret.quantile([.5, .9, .99]).unstack().mean()
        axes[1].plot([.5, .9, .99], 1 + q.to_numpy(), marker="o", ms=4, lw=1.5, color=COLORS[method])
    axes[0].set_xscale("log"); axes[0].set_xlabel("1 + task regret (log scale)"); axes[0].set_ylabel("Empirical CDF"); axes[0].set_ylim(0, 1.01)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].set_xticks([.5, .9, .99]); axes[1].set_xticklabels(["P50", "P90", "P99"]); axes[1].set_yscale("log"); axes[1].set_ylabel("1 + regret quantile")
    wins = []
    for method in methods:
        if method == "equal": continue
        delta = paired_delta(data, "equal", [method])
        center, error = ci(delta.assign(win=delta.delta < 0).groupby("trial").win.mean())
        wins.append((method, center, error))
    for i, (method, center, error) in enumerate(wins):
        axes[2].errorbar(center, i, xerr=error, fmt="o", ms=5, color=COLORS[method], ecolor=COLORS[method], capsize=3)
        axes[2].text(center + error + .01, i, f"{center:.0%}", va="center", fontsize=8)
    axes[2].axvline(.5, color="#111827", ls="--", lw=.8); axes[2].set_xlim(0, 1)
    axes[2].set_xlabel("Fraction of matched tasks better than equal"); axes[2].set_yticks(range(len(wins))); axes[2].set_yticklabels([LABELS[m] for m, _, _ in wins]); axes[2].invert_yaxis()
    axes[2].set_title("Task-level win rate", loc="left", fontweight="bold")
    fig.suptitle("Mean performance and tail behaviour", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, "research_1_scientific_fig_3_tail_and_winrate")


def robustness(data):
    group = data.groupby(["arm", "visible_ratio", "heterogeneity", "sigma_profile", "relative_noise"], as_index=False).regret.mean()
    group["condition"] = group.apply(lambda r: f"v={r.visible_ratio:g}, h={r.heterogeneity:g}, {r.sigma_profile}, σ={r.relative_noise:g}", axis=1)
    methods = ["C-only", "C+N+S", "equal", "entropy", "critic", "game"]
    table = group.pivot(index="arm", columns="condition", values="regret").reindex(methods)
    relative = table.divide(table.min(axis=0), axis=1) - 1
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    im = ax.imshow(relative.to_numpy(), aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=max(.05, np.nanpercentile(relative.to_numpy(), 95)))
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([LABELS[m] for m in methods]); ax.set_xticks(range(table.shape[1])); ax.set_xticklabels(table.columns, rotation=32, ha="right", fontsize=7)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = relative.iloc[i, j]
            if np.isfinite(value): ax.text(j, i, f"{100 * value:.0f}%", ha="center", va="center", fontsize=7)
    ax.set_title("Relative excess regret under stress conditions (0% = condition winner)", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Relative excess regret", fraction=.025, pad=.02); fig.tight_layout(); save(fig, "research_1_scientific_fig_4_robustness")


def construct(data):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for group, frame in data.groupby("group"):
        summary = frame.groupby("scale", as_index=False).agg(score=("score_mean", "mean"), time=("time_mean", "mean"), rho=("score_time_spearman", "mean"))
        axes[0].plot(summary.scale, summary.score, marker="o", lw=2, label=group); axes[1].plot(summary.scale, summary.time, marker="o", lw=2, label=group); axes[2].plot(summary.scale, summary.rho, marker="o", lw=2, label=group)
    axes[0].set_xlabel("Target resource scale"); axes[0].set_ylabel("Mean metric score"); axes[1].set_xlabel("Target resource scale"); axes[1].set_ylabel("Mean true completion time"); axes[2].set_xlabel("Target resource scale"); axes[2].set_ylabel("Spearman(score, −time)"); axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Controlled perturbation: construct validity", fontsize=12, fontweight="bold"); fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, "research_1_scientific_fig_5_construct_validity")


def main():
    benchmark_path = RESULTS / "research_1_scientific_benchmark.csv"
    if benchmark_path.exists():
        data = pd.read_csv(benchmark_path); overview(data); workload_heatmap(data); tail_and_winrate(data)
    robustness_path = RESULTS / "research_1_scientific_robustness.csv"
    if robustness_path.exists(): robustness(pd.read_csv(robustness_path))
    construct_path = RESULTS / "research_1_scientific_construct.csv"
    if construct_path.exists(): construct(pd.read_csv(construct_path))


if __name__ == "__main__":
    main()
