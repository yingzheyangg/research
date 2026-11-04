"""Publication figures combining Experiments A-F with benchmark validation G."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "archive" / "pilot"
PUB = HERE / "results" / "publication"
FIGURES = PUB / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PINK = "#CC79A7"
SKY = "#56B4E9"
YELLOW = "#E69F00"
GRAY = "#666666"
BLACK = "#111111"

ARM_LABEL = {
    "game": "Game-TOPSIS",
    "game-dq": "Game-DQ",
    "dq-dim": "DQ-dimension",
    "entropy": "Entropy",
    "equal": "Equal weight",
    "score-only": "Score only",
    "match-only": "Match only",
}
ARM_COLOR = {
    "game": ORANGE, "game-dq": BLUE, "dq-dim": GREEN,
    "entropy": SKY, "equal": YELLOW, "score-only": PINK,
    "match-only": GRAY,
}
SUITE_LABEL = {
    "mixed-id": "Mixed ID", "cpu-ood": "CPU OOD", "gpu-ood": "GPU OOD",
    "npu-ood": "NPU OOD", "etl-ood": "ETL OOD",
    "alibaba-calibrated": "Alibaba-cal.",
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
    "legend.fontsize": 7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.dpi": 180,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def panel(ax, label):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=9)


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png")
    fig.savefig(FIGURES / f"{stem}.pdf")
    plt.close(fig)
    print(f"FIG -> {FIGURES / stem}")


def trial_ci(frame, metric, group_cols=("trial",), statistic=np.mean):
    values = frame.groupby(list(group_cols))[metric].apply(lambda x: statistic(x.to_numpy())).to_numpy()
    center = float(values.mean())
    radius = 2.045 * float(values.std(ddof=1)) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return center, max(center - radius, 0.0), center + radius


def ecdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def benchmark_distributions(g):
    arms = list(ARM_LABEL)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.55))

    for arm in arms:
        x, y = ecdf(1.0 + g.loc[g.arm == arm, "regret"])
        axes[0].plot(x, y, color=ARM_COLOR[arm], lw=1.3, label=ARM_LABEL[arm])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("$1+$ task regret (log scale)")
    axes[0].set_ylabel("Empirical CDF")
    axes[0].set_ylim(0, 1.01)
    axes[0].legend(frameon=False, loc="lower right", ncol=1)
    panel(axes[0], "(a)")

    y = np.arange(len(arms))[::-1]
    quantile_markers = [(0, "o", "P50"), (1, "s", "P90"), (2, "^", "P99")]
    for i, arm in enumerate(arms):
        values = g.loc[g.arm == arm, "regret"]
        qs = values.quantile([0.50, 0.90, 0.99]).to_numpy()
        axes[1].plot(1.0 + qs, [y[i]] * 3, color=ARM_COLOR[arm], lw=1.0)
        for qidx, marker, _ in quantile_markers:
            axes[1].scatter(1.0 + qs[qidx], y[i], color=ARM_COLOR[arm],
                            marker=marker, s=18)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([ARM_LABEL[a] for a in arms])
    axes[1].set_xlabel("$1+$ regret quantile (P50-P90-P99)")
    axes[1].legend(
        [Line2D([], [], color=BLACK, marker=m, ls="none", ms=4) for _, m, _ in quantile_markers],
        [label for _, _, label in quantile_markers], frameon=False, ncol=3,
        loc="lower right", handletextpad=0.2, columnspacing=0.6,
    )
    panel(axes[1], "(b)")

    for arm in arms:
        points = g[g.arm == arm].groupby("suite").agg(
            ndcg=("ndcg5", "mean"), regret=("regret", "mean"))
        axes[2].scatter(points.ndcg, points.regret, color=ARM_COLOR[arm], s=18,
                        alpha=0.65, edgecolors="none")
        overall = g[g.arm == arm][["ndcg5", "regret"]].mean()
        axes[2].scatter(overall.ndcg5, overall.regret, color=ARM_COLOR[arm], s=45,
                        marker="D", edgecolors="white", linewidths=0.5)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("NDCG@5")
    axes[2].set_ylabel("Mean task regret (log scale)")
    panel(axes[2], "(c)")
    fig.subplots_adjust(wspace=0.34)
    save(fig, "research_1_fig_1_benchmark_distributions")


def workload_heatmaps(g):
    arms = list(ARM_LABEL)
    suites = list(SUITE_LABEL)
    regret = g.pivot_table(index="arm", columns="suite", values="regret", aggfunc="mean").loc[arms, suites]
    ndcg = g.pivot_table(index="arm", columns="suite", values="ndcg5", aggfunc="mean").loc[arms, suites]
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.45))
    im0 = axes[0].imshow(regret, aspect="auto", cmap="YlOrRd",
                         norm=LogNorm(vmin=max(regret.to_numpy().min(), 0.1),
                                      vmax=regret.to_numpy().max()))
    im1 = axes[1].imshow(ndcg, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    for ax, data, im, title, fmt in [
        (axes[0], regret, im0, "Mean task regret", ".1f"),
        (axes[1], ndcg, im1, "NDCG@5", ".2f"),
    ]:
        ax.grid(False)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(suites)))
        ax.set_xticklabels([SUITE_LABEL[s] for s in suites], rotation=35, ha="right")
        ax.set_yticks(np.arange(len(arms)))
        ax.set_yticklabels([ARM_LABEL[a] for a in arms])
        for i in range(len(arms)):
            for j in range(len(suites)):
                value = data.iloc[i, j]
                rgba = im.cmap(im.norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(j, i, format(value, fmt), ha="center", va="center",
                        fontsize=6.7, color="black" if luminance > 0.55 else "white")
    axes[0].text(-0.12, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold", fontsize=9)
    axes[1].text(-0.12, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold", fontsize=9)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "research_1_fig_2_workload_generalization")


def reference_and_missing(a, b):
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.5))
    a_arms = ["proposed-shared", "proposed-eng", "frozen-bounds+dyn-ideal",
              "classic-snapshot", "dq-per-subject"]
    a_labels = ["Shared frozen", "Engineering bounds", "Dynamic ideal",
                "Snapshot", "Per-subject DQ"]
    for j, (metric, title) in enumerate([
        ("drift_subj_max", "Cross-subject score drift"),
        ("reversal_subj", "Cross-subject rank reversal"),
    ]):
        ax = axes[j]
        y = np.arange(len(a_arms))[::-1]
        for i, arm in enumerate(a_arms):
            c, lo, hi = trial_ci(a[a.arm == arm], metric)
            ax.errorbar(c, y[i], xerr=[[c-lo], [hi-c]], fmt="o",
                        color=ORANGE if arm == "proposed-shared" else BLUE, capsize=2, ms=3.5)
        ax.set_yticks(y)
        ax.set_yticklabels(a_labels if j == 0 else [])
        ax.set_xlabel(title)
        panel(ax, f"({chr(97+j)})")

    b = b[b.weight == "game"]
    styles = [("exclude", ORANGE, "o", "$\\bot$ / exclude"),
              ("zero_fill", BLUE, "s", "Zero fill"),
              ("mean_impute", GREEN, "^", "Mean impute")]
    for k, (metric, title) in enumerate([
        ("ndcg5_cond", "Conditional NDCG@5"),
        ("w_l1_vs_exclude", r"Weight distortion $\|w-w^{\bot}\|_1$"),
    ], start=2):
        ax = axes[k]
        for arm, color, marker, label in styles:
            centers, lows, highs = [], [], []
            levels = sorted(b.ratio.unique())
            for level in levels:
                c, lo, hi = trial_ci(b[(b.arm == arm) & (b.ratio == level)], metric)
                centers.append(c); lows.append(lo); highs.append(hi)
            centers, lows, highs = map(np.asarray, (centers, lows, highs))
            ax.errorbar(levels, centers, yerr=[centers-lows, highs-centers],
                        color=color, marker=marker, ms=3.3, lw=1.1, capsize=2, label=label)
        ax.set_xlabel("Visible-node fraction")
        ax.set_ylabel(title)
        if k == 2:
            ax.legend(frameon=False, fontsize=6.5)
        panel(ax, f"({chr(97+k)})")
    fig.subplots_adjust(wspace=0.38)
    save(fig, "research_1_fig_3_reference_and_missingness")


def weighting_and_matching(c, d):
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.55))
    weight_arms = ["game", "game_dq", "entropy", "critic", "equal"]
    labels = ["Game", "Game-DQ", "Entropy", "CRITIC", "Equal"]
    for j, (metric, title) in enumerate([
        ("ndcg5_cond", "Conditional NDCG@5"),
        ("cr", "Completion-time ratio"),
    ]):
        ax = axes[j]
        for sigma, color, marker in [("uniform", ORANGE, "o"), ("fleet", BLUE, "s")]:
            stats = [trial_ci(c[(c.sigma == sigma) & (c.arm == arm)], metric)
                     for arm in weight_arms]
            means = np.array([v[0] for v in stats])
            lows = np.array([v[1] for v in stats])
            highs = np.array([v[2] for v in stats])
            ax.errorbar(np.arange(len(weight_arms)), means,
                        yerr=[means-lows, highs-means], color=color, marker=marker,
                        lw=1.1, ms=3.5, capsize=2, label=sigma)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel(title)
        if j == 0:
            ax.legend(frameon=False)
        panel(ax, f"({chr(97+j)})")

    d = d[d.weight == "game_dq"]
    match_arms = ["utility-asym", "score-only", "match-only", "utility-sym", "utility-under"]
    match_labels = ["Asym.", "Score", "Match", "Sym.", "Under"]
    for k, (metric, title) in enumerate([
        ("cr_p90", "Completion ratio P90"),
        ("seq_slowdown", "Sequential slowdown"),
    ], start=2):
        ax = axes[k]
        y = np.arange(len(match_arms))[::-1]
        for i, arm in enumerate(match_arms):
            c0, lo, hi = trial_ci(d[d.arm == arm], metric)
            ax.errorbar(c0, y[i], xerr=[[c0-lo], [hi-c0]], fmt="o",
                        color=ORANGE if arm == "utility-asym" else BLUE, capsize=2, ms=3.5)
        ax.set_yticks(y)
        ax.set_yticklabels(match_labels if k == 2 else [])
        ax.set_xlabel(title)
        panel(ax, f"({chr(97+k)})")
    fig.subplots_adjust(wspace=0.42)
    save(fig, "research_1_fig_4_weighting_and_matching")


def robustness_and_recovery(e, f):
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.45))
    sample = e[e.kind == "sample_size"].sort_values("n")
    axes[0].plot(sample.n, sample.w_l1_vs_full, color=ORANGE, marker="o", ms=3.5)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training records")
    axes[0].set_ylabel(r"$\|w^{(n)}-w^{(full)}\|_1$")
    panel(axes[0], "(a)")

    noise = e[e.kind == "noise_robustness"]
    levels = sorted(noise.noise.dropna().unique())
    for metric, color, marker, label in [("ndcg5", BLUE, "s", "Global NDCG"),
                                          ("ndcg5_cond", ORANGE, "o", "Conditional NDCG")]:
        stats = [trial_ci(noise[noise.noise == x], metric) for x in levels]
        means = np.array([v[0] for v in stats])
        lows = np.array([v[1] for v in stats])
        highs = np.array([v[2] for v in stats])
        axes[1].errorbar(levels, means, yerr=[means-lows, highs-means],
                         color=color, marker=marker, ms=3.5, lw=1.1,
                         capsize=2, label=label)
    axes[1].set_xlabel("Relative measurement noise")
    axes[1].set_ylabel("NDCG@5")
    axes[1].legend(frameon=False, fontsize=6.5)
    panel(axes[1], "(b)")

    f_arms = ["dq_dim", "game_dq", "game", "entropy", "critic", "equal"]
    f_labels = ["DQ-dim", "Game-DQ", "Game", "Entropy", "CRITIC", "Equal"]
    for k, (metric, title) in enumerate([
        ("dim_l1", r"Dimension error $\|W-W^*\|_1$"),
        ("ndcg5_cond", "Conditional NDCG@5"),
    ], start=2):
        ax = axes[k]
        y = np.arange(len(f_arms))[::-1]
        for i, arm in enumerate(f_arms):
            c0, lo, hi = trial_ci(f[f.arm == arm], metric)
            ax.errorbar(c0, y[i], xerr=[[c0-lo], [hi-c0]], fmt="o",
                        color=ORANGE if arm == "dq_dim" else BLUE, capsize=2, ms=3.5)
        ax.set_yticks(y)
        ax.set_yticklabels(f_labels if k == 2 else [])
        ax.set_xlabel(title)
        panel(ax, f"({chr(97+k)})")
    fig.subplots_adjust(wspace=0.43)
    save(fig, "research_1_fig_5_robustness_and_recovery")


def main():
    g = pd.read_csv(PUB / "research_1_g_benchmark_validation.csv")
    a = pd.read_csv(RESULTS / "research_1_a_refspace.csv")
    b = pd.read_csv(RESULTS / "research_1_b_missing.csv")
    c = pd.read_csv(RESULTS / "research_1_c_weighting.csv")
    d = pd.read_csv(RESULTS / "research_1_d_matching.csv")
    e = pd.read_csv(RESULTS / "research_1_e_robustness.csv")
    f = pd.read_csv(RESULTS / "research_1_f_recovery.csv")
    benchmark_distributions(g)
    workload_heatmaps(g)
    reference_and_missing(a, b)
    weighting_and_matching(c, d)
    robustness_and_recovery(e, f)


if __name__ == "__main__":
    main()
