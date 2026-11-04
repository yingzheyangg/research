"""Publication plots for the revised three-claim validation of Research 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:  # supports both module and direct-script invocation
    from . import stats as st  # noqa: E402
except ImportError:  # pragma: no cover
    import stats as st  # type: ignore  # noqa: E402


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "archive" / "revised"
FIGURES = HERE / "results" / "publication" / "revised_figures"

ORANGE = "#D55E00"
BLUE = "#0072B2"
GREEN = "#009E73"
YELLOW = "#E69F00"
PURPLE = "#7A5195"
GRAY = "#6B6B6B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "figure.dpi": 180,
    "savefig.dpi": 400,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_axis(ax, panel):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.0, 1.02, panel, transform=ax.transAxes,
            ha="left", va="bottom", fontweight="bold", fontsize=10)


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)
    print(f"FIG -> {FIGURES / stem}")


def ci(values):
    values = np.asarray(values, dtype=float)
    center = float(values.mean())
    radius = 2.045 * float(values.std(ddof=1)) / np.sqrt(len(values))
    return center, radius


def ci_asym(values):
    """Trial-level percentile bootstrap interval for signed differences."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    center, lo, hi = st.bootstrap_ci(values, n_boot=4000, rng=20261010)
    return center, center - lo, hi - center


def trial_metric(frame, metric, extra=()):
    return frame.groupby(["trial", *extra])[metric].mean()


def indicator_figure(data):
    labels = {
        "C-only": "仅计算",
        "C+N": "计算+通信",
        "C+S": "计算+存储",
        "C+N+S": "计算+通信+存储",
    }
    arms = list(labels)
    colors = [GRAY, BLUE, GREEN, ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), constrained_layout=True)

    macro = data.groupby(["trial", "arm"])["completion_ratio"].mean().unstack()
    centers, errors = zip(*(ci(macro[arm]) for arm in arms))
    x = np.arange(len(arms))
    axes[0].bar(x, centers, yerr=errors, color=colors, capsize=3,
                edgecolor="white", linewidth=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[a] for a in arms], rotation=22, ha="right")
    axes[0].set_ylabel("完成时间比 $C$")
    axes[0].set_ylim(bottom=0)
    style_axis(axes[0], "(a)")

    comparisons = [
        ("计算任务", ("gpu", "npu"), "C-only", "C+N+S"),
        ("通信任务", ("network",), "C+S", "C+N+S"),
        ("存储任务", ("storage",), "C+N", "C+N+S"),
    ]
    baseline_values, extended_values = [], []
    baseline_err, extended_err = [], []
    for _, suites, baseline_arm, extended_arm in comparisons:
        subset = data[data.suite.isin(suites)]
        baseline = trial_metric(subset[subset.arm == baseline_arm], "completion_ratio")
        extended = trial_metric(subset[subset.arm == extended_arm], "completion_ratio")
        b_center, b_err = ci(baseline)
        e_center, e_err = ci(extended)
        baseline_values.append(b_center); baseline_err.append(b_err)
        extended_values.append(e_center); extended_err.append(e_err)
    x = np.arange(len(comparisons))
    width = 0.34
    axes[1].bar(x - width / 2, baseline_values, width, yerr=baseline_err,
                color=BLUE, capsize=3, edgecolor="white", linewidth=0.4,
                label="基线方案")
    axes[1].bar(x + width / 2, extended_values, width, yerr=extended_err,
                color=ORANGE, capsize=3, edgecolor="white", linewidth=0.4,
                label="扩展方案")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([item[0] for item in comparisons])
    axes[1].set_ylabel("完成时间比 $C$")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False, loc="upper right")
    style_axis(axes[1], "(b)")
    save(fig, "research_1_revised_fig_1_indicator_validity")


def visibility_figure(data):
    # Attribute-dependent visibility is the main case; both entropy and CRITIC
    # are averaged within each trial so the conclusion is not method-specific.
    data = data[data["mask"] == "attribute"]
    metrics = [
        ("weight_error_full", "权重误差"),
        ("score_mae_full", "节点评分误差"),
        ("rank_reversal_full", "秩反转率"),
    ]
    styles = [("unknown", ORANGE, "o", r"未知状态 $\bot$"),
              ("zero", BLUE, "s", "填充为0")]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), constrained_layout=True)
    for index, (metric, ylabel) in enumerate(metrics):
        ax = axes[index]
        for arm, color, marker, label in styles:
            subset = data[data.arm == arm].groupby(["trial", "ratio"])[metric].mean()
            ratios = sorted(data.ratio.unique())
            values, errors = [], []
            for ratio in ratios:
                center, error = ci(subset.xs(ratio, level="ratio"))
                values.append(center); errors.append(error)
            ax.errorbar(ratios, values, yerr=errors, color=color,
                        marker=marker, ms=4.5, lw=1.5, capsize=3, label=label)
        ax.set_xlabel("可见节点比例")
        ax.set_ylabel(ylabel)
        style_axis(ax, f"({chr(97 + index)})")
    axes[0].legend(frameon=False, loc="upper right")
    save(fig, "research_1_revised_fig_2_visibility_semantics")


def game_figure(data):
    regime_labels = {
        "high-dispersion": "高离散",
        "high-redundancy": "高冗余",
        "low-contrast-fleet": "低区分度",
        "gpu-skew": "GPU偏置",
        "etl-skew": "ETL偏置",
        "mixed-heterogeneous": "混合异构",
    }
    methods = ["equal", "entropy", "critic", "mean_combine", "game", "game_dq"]
    method_labels = {
        "equal": "等权", "entropy": "熵权", "critic": "CRITIC",
        "mean_combine": "算术平均", "game": "原始博弈",
        "game_dq": "历史质量标定",
    }
    colors = dict(zip(methods, [YELLOW, GREEN, GRAY, PURPLE, ORANGE, BLUE]))
    regimes = list(regime_labels)
    fig = plt.figure(figsize=(10.5, 4.0), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=(2.2, 1.0))
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]

    width = 0.82 / len(methods)
    x = np.arange(len(regimes))
    for index, method in enumerate(methods):
        centers, errors = [], []
        for regime in regimes:
            values = data[(data.arm == method) & (data.regime == regime)]["completion_ratio"]
            center, error = ci(values)
            centers.append(center); errors.append(error)
        offset = (index - (len(methods) - 1) / 2) * width
        axes[0].bar(x + offset, centers, width * 0.94, yerr=errors,
                    color=colors[method], capsize=2, edgecolor="white",
                    linewidth=0.35, label=method_labels[method])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([regime_labels[r] for r in regimes], rotation=20, ha="right")
    axes[0].set_ylabel("完成时间比 $C$")
    axes[0].legend(frameon=False, ncol=3, loc="upper left", fontsize=7.5)
    style_axis(axes[0], "(a)")

    macro = data.groupby(["trial", "arm"])["completion_ratio"].mean().unstack()
    worst = data.groupby(["trial", "arm"])["completion_ratio"].max().unstack()
    x = np.arange(len(methods))
    mean_stats = [ci(macro[m]) for m in methods]
    worst_stats = [ci(worst[m]) for m in methods]
    axes[1].bar(x - 0.18, [v[0] for v in mean_stats], 0.36,
                yerr=[v[1] for v in mean_stats], color=[colors[m] for m in methods],
                edgecolor="white", linewidth=0.4, capsize=2.5, label="场景均值")
    axes[1].bar(x + 0.18, [v[0] for v in worst_stats], 0.36,
                yerr=[v[1] for v in worst_stats], color=[colors[m] for m in methods],
                edgecolor="black", linewidth=0.7, alpha=0.55, capsize=2.5,
                label="最坏场景")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([method_labels[m] for m in methods], rotation=25, ha="right")
    axes[1].set_ylabel("完成时间比 $C$")
    axes[1].legend(frameon=False, loc="upper left")
    style_axis(axes[1], "(b)")
    save(fig, "research_1_revised_fig_3_game_robustness")


def game_advantage_figure(data):
    pivot = data.pivot_table(index=["trial", "regime"], columns="arm",
                             values="completion_ratio", aggfunc="mean")
    best_single = pivot[["entropy", "critic"]].min(axis=1)
    regimes = list({
        "high-dispersion": "高离散", "high-redundancy": "高冗余",
        "low-contrast-fleet": "低区分度", "gpu-skew": "GPU偏置",
        "etl-skew": "ETL偏置", "mixed-heterogeneous": "混合异构",
    })
    labels = ["高离散", "高冗余", "低区分度", "GPU偏置", "ETL偏置", "混合异构"]
    fig, ax = plt.subplots(figsize=(7.4, 3.7), constrained_layout=True)
    x = np.arange(len(regimes))
    for offset, method, label, color in [
        (-0.18, "game", "原始博弈", ORANGE),
        (0.18, "game_dq", "历史质量标定", BLUE),
    ]:
        centers, errors = [], []
        excess = 100.0 * (pivot[method] / best_single - 1.0)
        for regime in regimes:
            center, low_error, high_error = ci_asym(excess.xs(regime, level="regime"))
            centers.append(center); errors.append((low_error, high_error))
        asym_errors = np.asarray(errors).T
        ax.bar(x + offset, centers, 0.34, yerr=asym_errors, color=color,
               edgecolor="white", linewidth=0.4, capsize=3, label=label)
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("相对完成时间差（%）")
    ax.legend(frameon=False, loc="upper left")
    style_axis(ax, "(a)")
    save(fig, "research_1_revised_fig_4_game_advantage")


def main():
    indicator = pd.read_csv(RESULTS / "research_1_r1_indicator_validity.csv")
    visibility = pd.read_csv(RESULTS / "research_1_r2_visibility_semantics.csv")
    game = pd.read_csv(RESULTS / "research_1_r3_game_robustness.csv")
    indicator_figure(indicator)
    visibility_figure(visibility)
    game_figure(game)
    game_advantage_figure(game)


if __name__ == "__main__":
    main()
