"""Publication-style figures for the Research-2 experiment."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "archive" / "pilot"
FIGURES = RESULTS / "figures"

METHODS = [
    "Oracle-full",
    "Congestion-greedy",
    "Bayes-filter+VOI",
    "FF-PPO",
    "Proposed-GRU-CVaR",
    "No-probe",
    "Random-probe",
    "No-chance-admission",
    "Symmetric-match",
    "Shuffled-confidence",
]

LABELS = {
    "Oracle-full": "Full-state oracle",
    "Congestion-greedy": "Congestion greedy",
    "Bayes-filter+VOI": "Bayes filter + VOI",
    "FF-PPO": "Feed-forward PPO",
    "Proposed-GRU-CVaR": "Proposed GRU-CVaR",
    "No-probe": "No probe",
    "Random-probe": "Random probe",
    "No-chance-admission": "No chance admission",
    "Symmetric-match": "Symmetric matching",
    "Shuffled-confidence": "Shuffled confidence",
}

# Okabe-Ito colorblind-safe palette.
COLORS = {
    "oracle": "#000000",
    "baseline": "#0072B2",
    "proposed": "#D55E00",
    "ablation": "#009E73",
    "risk": "#CC79A7",
    "neutral": "#666666",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "axes.linewidth": 0.75,
    "axes.grid": True,
    "axes.grid.axis": "x",
    "grid.color": "#D0D0D0",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 160,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def upper_cvar(values: np.ndarray, alpha: float = 0.8) -> float:
    ordered = np.sort(np.asarray(values, dtype=float))
    tail_mass = max((1.0 - alpha) * len(ordered), 1.0)
    full = int(np.floor(tail_mass))
    fraction = tail_mass - full
    total = float(ordered[-full:].sum()) if full else 0.0
    if fraction > 1e-12 and full < len(ordered):
        total += fraction * float(ordered[-full - 1])
    return total / tail_mass


def bootstrap_stat(values, statistic=np.mean, seed=0, draws=4000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True)
    estimates = np.apply_along_axis(statistic, 1, samples)
    return float(statistic(values)), *np.quantile(estimates, [0.025, 0.975])


def paired_bootstrap(a, b, seed=0, draws=6000):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_stat(delta, np.mean, seed, draws)


def style_axis(ax, panel: str):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.12, 1.04, panel, transform=ax.transAxes, fontweight="bold",
            fontsize=10, va="bottom")


def method_color(method: str) -> str:
    if method == "Oracle-full":
        return COLORS["oracle"]
    if method == "Proposed-GRU-CVaR":
        return COLORS["proposed"]
    if method in {"Congestion-greedy", "Bayes-filter+VOI", "FF-PPO"}:
        return COLORS["baseline"]
    return COLORS["ablation"]


def save(fig, stem: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png")
    fig.savefig(FIGURES / f"{stem}.pdf")
    plt.close(fig)
    print(f"FIG -> {FIGURES / stem}")


def figure_main(episodes: pd.DataFrame):
    specs = [
        ("J0", np.mean, "$J_0$ (lower is better)"),
        ("violation_rate", np.mean, "Deadline violation rate"),
        ("V_ep", upper_cvar, r"Episode risk CVaR$_{0.8}$"),
        ("misadmission_rate", np.mean, "Candidate misadmission rate"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.7), sharey=True)
    y = np.arange(len(METHODS))[::-1]
    for j, (metric, statistic, title) in enumerate(specs):
        ax = axes[j]
        for i, method in enumerate(METHODS):
            values = episodes.loc[episodes.method == method, metric].to_numpy()
            center, low, high = bootstrap_stat(values, statistic, 1000 + j * 31 + i)
            yp = y[i]
            ax.errorbar(center, yp, xerr=[[center - low], [high - center]], fmt="o",
                        color=method_color(method), ecolor=method_color(method),
                        markersize=4.5 if method == "Proposed-GRU-CVaR" else 3.6,
                        elinewidth=1.2, capsize=2.2, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Mean with 95% bootstrap CI" if metric != "V_ep"
                      else "CVaR with 95% bootstrap CI")
        ax.set_yticks(y)
        if j == 0:
            ax.set_yticklabels([LABELS[m] for m in METHODS])
        else:
            ax.tick_params(axis="y", left=False)
        style_axis(ax, f"({chr(97 + j)})")
    fig.suptitle("Partial-observation scheduling: performance, tail risk, and admission quality",
                 fontsize=11, y=1.01)
    fig.subplots_adjust(wspace=0.18)
    save(fig, "research_2_fig_main_comparison")


def figure_ablations(episodes: pd.DataFrame):
    variants = ["No-probe", "Random-probe", "No-chance-admission",
                "Symmetric-match", "Shuffled-confidence"]
    metrics = [
        ("J0", r"Paired $\Delta J_0$"),
        ("violation_rate", "Paired $\Delta$ violation rate"),
        ("V_ep", r"Paired $\Delta V_{ep}$"),
    ]
    proposed = episodes[episodes.method == "Proposed-GRU-CVaR"].sort_values("seed")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    y = np.arange(len(variants))[::-1]
    for j, (metric, xlabel) in enumerate(metrics):
        ax = axes[j]
        all_bounds = []
        for i, variant in enumerate(variants):
            other = episodes[episodes.method == variant].sort_values("seed")
            if not np.array_equal(other.seed.to_numpy(), proposed.seed.to_numpy()):
                raise RuntimeError(f"unpaired evaluation blocks for {variant}")
            center, low, high = paired_bootstrap(
                other[metric], proposed[metric], seed=3000 + j * 37 + i
            )
            all_bounds.extend([low, high])
            color = COLORS["risk"] if center < 0 else COLORS["ablation"]
            ax.errorbar(center, y[i], xerr=[[center - low], [high - center]], fmt="o",
                        color=color, ecolor=color, markersize=4.2, capsize=2.5,
                        elinewidth=1.2, zorder=3)
        ax.axvline(0, color=COLORS["neutral"], lw=0.9, ls="--")
        ax.set_xlabel(f"{xlabel}\npositive = ablation is worse")
        ax.set_yticks(y)
        if j == 0:
            ax.set_yticklabels([LABELS[v] for v in variants])
        else:
            ax.tick_params(axis="y", left=False)
        pad = max(max(abs(np.asarray(all_bounds))) * 0.12, 0.01)
        ax.set_xlim(min(all_bounds) - pad, max(all_bounds) + pad)
        style_axis(ax, f"({chr(97 + j)})")
    fig.suptitle("Paired mechanism ablations relative to Proposed GRU-CVaR", fontsize=11, y=1.02)
    fig.subplots_adjust(wspace=0.16)
    save(fig, "research_2_fig_mechanism_ablations")


def figure_visibility(sweep: pd.DataFrame):
    levels = sorted(sweep.visibility.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.55))
    ax = axes[0]
    for method, color, marker in [
        ("Proposed-GRU-CVaR", COLORS["proposed"], "o"),
        ("No-probe", COLORS["baseline"], "s"),
    ]:
        centers, lows, highs = [], [], []
        for k, level in enumerate(levels):
            values = sweep.loc[(sweep.visibility == level) & (sweep.method == method), "J0"]
            c, lo, hi = bootstrap_stat(values, np.mean, 5000 + k + (0 if method.startswith("Proposed") else 20))
            centers.append(c); lows.append(lo); highs.append(hi)
        centers, lows, highs = map(np.asarray, (centers, lows, highs))
        ax.plot(levels, centers, color=color, marker=marker, lw=1.6, ms=4.5, label=LABELS[method])
        ax.fill_between(levels, lows, highs, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("Base visibility $v$")
    ax.set_ylabel("Mean $J_0$")
    ax.set_xticks(levels)
    ax.legend(frameon=False)
    style_axis(ax, "(a)")

    ax = axes[1]
    centers, lows, highs = [], [], []
    for k, level in enumerate(levels):
        prop = sweep[(sweep.visibility == level) &
                     (sweep.method == "Proposed-GRU-CVaR")].sort_values("seed")
        none = sweep[(sweep.visibility == level) &
                     (sweep.method == "No-probe")].sort_values("seed")
        c, lo, hi = paired_bootstrap(none.J0, prop.J0, 6000 + k)
        centers.append(c); lows.append(lo); highs.append(hi)
    centers, lows, highs = map(np.asarray, (centers, lows, highs))
    ax.axhspan(-0.10, 0.10, color=COLORS["neutral"], alpha=0.10,
               label="Equivalence margin at $v=1$ ($\pm0.10$)")
    ax.axhline(0, color=COLORS["neutral"], lw=0.9, ls="--")
    ax.errorbar(levels, centers, yerr=[centers - lows, highs - centers],
                color=COLORS["proposed"], marker="o", lw=1.5, capsize=3)
    ax.set_xlabel("Base visibility $v$")
    ax.set_ylabel(r"$\Delta(v)=J_{no\ probe}-J_{proposed}$")
    ax.set_xticks(levels)
    ax.legend(frameon=False, loc="upper right")
    ax.annotate("TOST $p=0.002$", xy=(1.0, centers[-1]), xytext=(0.74, 0.15),
                arrowprops=dict(arrowstyle="-", color=COLORS["neutral"], lw=0.8),
                fontsize=8)
    style_axis(ax, "(b)")
    fig.suptitle("Active-probing benefit declines as base visibility improves", fontsize=11, y=1.02)
    fig.subplots_adjust(wspace=0.30)
    save(fig, "research_2_fig_visibility_trend")


def figure_training(ff: pd.DataFrame, gru: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.35))
    ax = axes[0]
    ax.plot(ff["update"], ff.cvar_batch, color=COLORS["baseline"], lw=1.2,
            alpha=0.75, label="Feed-forward PPO")
    ax.plot(gru["update"], gru.cvar_batch, color=COLORS["proposed"], lw=1.4,
            label="GRU-CVaR PPO")
    ax.axhline(0.35, color=COLORS["neutral"], ls="--", lw=0.9,
               label=r"Constraint $\zeta=0.35$")
    ax.set_xlabel("PPO update")
    ax.set_ylabel(r"Batch CVaR$_{0.8}(V_{ep})$")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    style_axis(ax, "(a)")

    ax = axes[1]
    ax.plot(gru["update"], gru.lambda_R, color=COLORS["risk"], lw=1.6,
            label=r"Risk multiplier $\lambda_R$")
    ax.axhline(0.25, color=COLORS["neutral"], ls="--", lw=0.9,
               label="Configured upper bound")
    ax.set_xlabel("PPO update")
    ax.set_ylabel(r"$\lambda_R$")
    ax.set_ylim(-0.01, 0.28)
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax, "(b)")
    fig.suptitle("Risk-constraint optimization diagnostics", fontsize=11, y=1.02)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "research_2_fig_training_diagnostics")


def main():
    episodes = pd.read_csv(RESULTS / "research_2_episodes.csv")
    sweep = pd.read_csv(RESULTS / "research_2_visibility_sweep.csv")
    ff = pd.read_csv(RESULTS / "research_2_training_ff.csv")
    gru = pd.read_csv(RESULTS / "research_2_training_gru.csv")
    figure_main(episodes)
    figure_ablations(episodes)
    figure_visibility(sweep)
    figure_training(ff, gru)


if __name__ == "__main__":
    main()
