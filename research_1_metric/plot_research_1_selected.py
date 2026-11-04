"""Generate the diagnostic result-figure set for Research 1.

The narrative has shifted from "which weighting method wins" to an honest
audit of the metric framework: what it can diagnose, where a single-objective
weighting collapses, and what the supervised extensions actually buy. Every
figure here is pure data visualisation -- no in-figure text beyond axis
labels/legends; interpretation belongs in the thesis body.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import stats as st  # noqa: E402


HERE = Path(__file__).resolve().parent
PILOT = HERE / "results" / "archive" / "pilot"
PUBLICATION = HERE / "results" / "publication"
OUTPUT = PUBLICATION / "selected_figures"

ORANGE = "#D55E00"
BLUE = "#0072B2"
GREEN = "#009E73"
PURPLE = "#7A5195"
GRAY = "#6B6B6B"
YELLOW = "#E69F00"
BLACK = "#1A1A1A"

METHODS = ["game", "game-dq", "dq-dim", "equal", "score-only", "match-only"]
METHOD_LABELS = {
    "game": "博弈-TOPSIS",
    "game-dq": "历史质量标定",
    "dq-dim": "需求维度标定",
    "equal": "等权",
    "score-only": "仅综合得分",
    "match-only": "仅需求匹配",
}
METHOD_COLORS = {
    "game": ORANGE,
    "game-dq": BLUE,
    "dq-dim": GREEN,
    "equal": YELLOW,
    "score-only": PURPLE,
    "match-only": GRAY,
}

# research_1_g_benchmark_validation.csv has 7 arms (adds entropy).
G_METHODS = ["game", "game-dq", "dq-dim", "entropy", "equal", "score-only", "match-only"]
G_METHOD_LABELS = dict(METHOD_LABELS, entropy="熵权")
G_METHOD_COLORS = dict(METHOD_COLORS, entropy=GREEN)
G_METHOD_COLORS["dq-dim"] = "#4DAF4A"  # keep entropy/dq-dim visually distinct

SUITE_LABELS = {
    "mixed-id": "混合(域内)",
    "cpu-ood": "CPU(域外)",
    "gpu-ood": "GPU(域外)",
    "npu-ood": "NPU(域外)",
    "etl-ood": "ETL(域外)",
    "alibaba-calibrated": "Alibaba校准",
}

# research_1_f_recovery.csv uses underscore arm names; align to the
# hyphenated names used in research_1_g_benchmark_validation.csv.
ARM_ALIAS = {"game_dq": "game-dq", "dq_dim": "dq-dim"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 180,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_axis(ax, label):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Descriptive text belongs in the thesis caption, not inside the figure.
    ax.text(0.0, 1.02, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="bold")


def save(fig, stem):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.png")
    plt.close(fig)
    print(f"FIG -> {OUTPUT / stem}")


def trial_ci(frame, metric, group_cols=("trial",), statistic=np.mean):
    values = (frame.groupby(list(group_cols))[metric]
              .apply(lambda x: statistic(x.to_numpy(dtype=float))).to_numpy())
    center = float(np.mean(values))
    radius = (2.045 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
              if len(values) > 1 else 0.0)
    return center, center - radius, center + radius


def ecdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def horizontal_estimates(ax, frame, arms, labels, metric, highlight):
    y = np.arange(len(arms))[::-1]
    for i, arm in enumerate(arms):
        center, low, high = trial_ci(frame[frame.arm == arm], metric)
        color = ORANGE if arm == highlight else BLUE
        ax.errorbar(center, y[i], xerr=[[center - low], [high - center]],
                    fmt="o", color=color, capsize=3, ms=4.5, lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.margins(x=0.08)


def figure_1_reference_and_missingness(a, b):
    """Mechanism evidence independent of the weighting-method dispute:
    shared frozen reference space and missing-state semantics."""
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.55), constrained_layout=True)

    ref_arms = ["proposed-shared", "proposed-eng", "frozen-bounds+dyn-ideal",
                "classic-snapshot", "dq-per-subject"]
    ref_labels = ["共享冻结（本文）", "工程边界", "动态理想点", "逐快照",
                  "分主体标定"]
    horizontal_estimates(
        axes[0], a, ref_arms, ref_labels, "drift_subj_max", "proposed-shared")
    axes[0].set_xlabel("最大得分差")
    style_axis(axes[0], "(a)")

    # The thesis adopts the unsupervised game weighting for this semantic test.
    missing = b[b.weight == "game"]
    ratios = sorted(missing.ratio.unique())
    missing_styles = [
        ("exclude", ORANGE, "o", r"未知状态 $\bot$（本文）"),
        ("zero_fill", BLUE, "s", "填充为 0"),
    ]
    for ax, metric, ylabel, label in [
        (axes[1], "ndcg5_cond", "条件 NDCG@5", "(b)"),
        (axes[2], "w_l1_vs_exclude", r"$\|w-w^{\bot}\|_1$", "(c)"),
    ]:
        for arm, color, marker, legend_label in missing_styles:
            stats = [trial_ci(missing[(missing.arm == arm) & (missing.ratio == ratio)], metric)
                     for ratio in ratios]
            centers = np.array([v[0] for v in stats])
            lows = np.array([v[1] for v in stats])
            highs = np.array([v[2] for v in stats])
            ax.errorbar(ratios, centers, yerr=[centers - lows, highs - centers],
                        color=color, marker=marker, lw=1.5, ms=4.5, capsize=3,
                        label=legend_label)
        ax.set_xlabel("公开节点比例")
        ax.set_ylabel(ylabel)
        style_axis(ax, label)
    axes[1].legend(frameon=False, loc="best")
    save(fig, "research_1_fig_1_reference_and_missingness")


def figure_2_corner_collapse(c):
    """Diagnostic evidence: the one-shot game combination systematically
    collapses to the pure-entropy corner, and the collapse rate is patterned
    by scenario heterogeneity rather than random noise."""
    game = c[c.arm == "game"].copy()
    corner = game.alpha_C.abs() < 1e-9

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7), constrained_layout=True)

    ax = axes[0]
    het_levels = sorted(game.heterogeneity.unique())
    sigma_colors = {"uniform": ORANGE, "fleet": BLUE}
    rng = np.random.default_rng(0)
    for i, het in enumerate(het_levels):
        for sigma, color in sigma_colors.items():
            sub = game[(game.heterogeneity == het) & (game.sigma == sigma)]
            if sub.empty:
                continue
            jitter = rng.uniform(-0.14, 0.14, size=len(sub))
            ax.scatter(np.full(len(sub), i) + jitter, sub.alpha_C,
                       color=color, s=10, alpha=0.5, edgecolors="none")
            ax.hlines(sub.alpha_C.median(), i - 0.22, i + 0.22,
                      color=color, lw=1.8, zorder=5)
    ax.axhline(0.0, color=GRAY, lw=0.9, ls="--", zorder=1)
    ax.set_xticks(range(len(het_levels)))
    ax.set_xticklabels([str(h) for h in het_levels])
    ax.set_xlabel("场景异质性")
    ax.set_ylabel(r"组合系数 $\alpha_C$")
    ax.legend(
        [Line2D([], [], color=c_, marker="o", ls="none", ms=5) for c_ in sigma_colors.values()],
        list(sigma_colors.keys()), frameon=False, loc="upper right",
    )
    style_axis(ax, "(a)")

    ax = axes[1]
    group_names = {"sigma": "分布类型", "heterogeneity": "场景异质性", "redundancy": "冗余度"}
    groups = [("sigma", sorted(game.sigma.unique())),
              ("heterogeneity", het_levels),
              ("redundancy", sorted(game.redundancy.unique()))]
    labels, rates, colors = [], [], []
    palette = [ORANGE, BLUE, GREEN]
    for gi, (col, levels) in enumerate(groups):
        for level in levels:
            sub_corner = corner[game[col] == level]
            labels.append(f"{col}={level}")
            rates.append(sub_corner.mean())
            colors.append(palette[gi])
    x = np.arange(len(labels))
    ax.bar(x, rates, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("角点塌缩比例")
    ax.set_ylim(0, 1.05)
    ax.legend(
        [Line2D([], [], color=c_, marker="s", ls="none", ms=7)
         for c_ in palette[:len(groups)]],
        [group_names[col] for col, _ in groups],
        frameon=False, loc="upper right", fontsize=7.5,
    )
    style_axis(ax, "(b)")

    total_rate = corner.mean()
    print(f"[Fig2] overall corner_rate={total_rate:.4f}")
    print(f"[Fig2] corner_rate by sigma: "
          f"{corner.groupby(game.sigma).mean().to_dict()}")
    print(f"[Fig2] corner_rate by heterogeneity: "
          f"{corner.groupby(game.heterogeneity).mean().to_dict()}")
    save(fig, "research_1_fig_2_corner_collapse")


def figure_3_rank_effect_mismatch(g):
    """Diagnostic evidence: ranking-quality metrics (NDCG) do not track
    end-to-end regret across methods."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0), constrained_layout=True)

    per_method = g.groupby("arm").agg(ndcg=("ndcg5", "mean"), regret=("regret", "mean"))
    per_method = per_method.reindex(G_METHODS)
    ax = axes[0]
    for arm in G_METHODS:
        row = per_method.loc[arm]
        ax.scatter(row.ndcg, row.regret, color=G_METHOD_COLORS[arm], s=60,
                  marker="D" if arm == "score-only" else "o",
                  edgecolors=BLACK if arm == "score-only" else "white", linewidths=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("NDCG@5（均值）")
    ax.set_ylabel("平均任务遗憾值（对数轴）")
    ax.legend(
        [Line2D([], [], color=G_METHOD_COLORS[a], marker="o", ls="none", ms=6) for a in G_METHODS],
        [G_METHOD_LABELS[a] for a in G_METHODS], frameon=False, fontsize=7.2, ncol=1,
        loc="upper left",
    )
    style_axis(ax, "(a)")

    ax = axes[1]
    marker_defs = [(0.50, "P50"), (0.90, "P90"), (0.99, "P99")]
    n_methods = len(G_METHODS)
    n_q = len(marker_defs)
    group_width = 0.72
    bar_width = group_width / n_q
    x = np.arange(n_methods)
    hatches = ["", "//", ".."]
    for j, (q, name) in enumerate(marker_defs):
        means, radii = [], []
        for arm in G_METHODS:
            trial_quantile = g[g.arm == arm].groupby("trial")["regret"].quantile(q)
            means.append(1.0 + float(trial_quantile.mean()))
            radii.append(2.045 * float(trial_quantile.std(ddof=1)) / np.sqrt(len(trial_quantile)))
        offset = (j - (n_q - 1) / 2) * bar_width
        colors = [G_METHOD_COLORS[arm] for arm in G_METHODS]
        ax.bar(x + offset, means, width=bar_width * 0.92, color=colors,
               edgecolor="white", linewidth=0.4, hatch=hatches[j],
               yerr=radii, error_kw=dict(elinewidth=1.0, capsize=2.5, ecolor=BLACK),
               label=name)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([G_METHOD_LABELS[a] for a in G_METHODS], rotation=25, ha="right")
    ax.set_ylabel(r"完成时间比分位数")
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=BLACK, hatch=h)
         for h in hatches],
        [name for _, name in marker_defs], frameon=False, ncol=3,
        loc="upper left", handletextpad=0.5, columnspacing=1.0,
    )
    style_axis(ax, "(b)")

    rho = st.spearman(per_method.ndcg.to_numpy(), per_method.regret.to_numpy())
    print(f"[Fig3] spearman(NDCG_mean, regret_mean) across methods = {rho:.4f}")
    print(f"[Fig3] per-method NDCG/regret:\n{per_method.round(4)}")
    save(fig, "research_1_fig_3_rank_effect_mismatch")


def figure_4_workload_heatmap(g):
    """Diagnostic evidence: no weighting method dominates every workload
    suite (Rodinia-style workload decomposition)."""
    regret = g.pivot_table(index="arm", columns="suite", values="regret",
                           aggfunc="mean").loc[G_METHODS, list(SUITE_LABELS)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), constrained_layout=True)

    ax = axes[0]
    im = ax.imshow(regret, aspect="auto", cmap="YlOrRd",
                   norm=LogNorm(vmin=max(regret.to_numpy().min(), 0.1),
                                vmax=regret.to_numpy().max()))
    ax.grid(False)
    ax.set_xticks(np.arange(len(SUITE_LABELS)))
    ax.set_xticklabels(list(SUITE_LABELS.values()), rotation=35, ha="right")
    ax.set_yticks(np.arange(len(G_METHODS)))
    ax.set_yticklabels([G_METHOD_LABELS[a] for a in G_METHODS])
    for i in range(len(G_METHODS)):
        for j in range(len(SUITE_LABELS)):
            value = regret.iloc[i, j]
            rgba = im.cmap(im.norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(j, i, format(value, ".1f"), ha="center", va="center",
                    fontsize=6.8, color="black" if luminance > 0.55 else "white")
    style_axis(ax, "(a)")

    ax = axes[1]
    champions = regret.idxmin(axis=0)
    suites = list(SUITE_LABELS)
    x = np.arange(len(suites))
    colors = [G_METHOD_COLORS[champions[s]] for s in suites]
    ax.bar(x, np.ones(len(suites)), color=colors, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SUITE_LABELS[s] for s in suites], rotation=35, ha="right")
    ax.set_yticks([])
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, facecolor=G_METHOD_COLORS[a]) for a in G_METHODS],
        [G_METHOD_LABELS[a] for a in G_METHODS], frameon=False, fontsize=7,
        ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.35),
    )
    style_axis(ax, "(b)")

    print(f"[Fig4] per-suite champion arm: {champions.to_dict()}")
    print(f"[Fig4] distinct champions: {champions.nunique()} across {len(suites)} suites")
    save(fig, "research_1_fig_4_workload_heatmap")


def figure_5_tail_risk(g):
    """Evaluation-integrity evidence: the method with the single best NDCG
    also has a catastrophic long tail and an order-of-magnitude higher
    deadline-violation rate."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0), constrained_layout=True)

    ax = axes[0]
    draw_order = [m for m in G_METHODS if m != "score-only"] + ["score-only"]
    for arm in draw_order:
        values = 1.0 + g.loc[g.arm == arm, "regret"].to_numpy()
        x, y = ecdf(values)
        if arm == "score-only":
            ax.plot(x, y, color=G_METHOD_COLORS[arm], lw=2.6, zorder=5)
        else:
            ax.plot(x, y, color=G_METHOD_COLORS[arm], lw=1.3, alpha=0.75, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"完成时间比 $T_{\rm sel}/T_{\rm best}$")
    ax.set_ylabel("经验累积分布")
    ax.set_ylim(0, 1.01)
    ax.legend(
        [Line2D([], [], color=G_METHOD_COLORS[arm],
                lw=2.6 if arm == "score-only" else 1.6) for arm in G_METHODS],
        [G_METHOD_LABELS[arm] for arm in G_METHODS], frameon=False, fontsize=7.2,
        ncol=2, loc="lower right", handlelength=1.8, columnspacing=0.8,
    )
    style_axis(ax, "(a)")

    ax = axes[1]
    viol = g.groupby("arm")["violation"].mean().reindex(G_METHODS)
    x = np.arange(len(G_METHODS))
    colors = [G_METHOD_COLORS[a] for a in G_METHODS]
    ax.bar(x, viol.to_numpy(), color=colors, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([G_METHOD_LABELS[a] for a in G_METHODS], rotation=25, ha="right")
    ax.set_ylabel("截止期违约率")
    style_axis(ax, "(b)")

    print(f"[Fig5] violation rate by arm: {viol.round(4).to_dict()}")
    save(fig, "research_1_fig_5_tail_risk")


def figure_6_matching(d):
    """Mechanism evidence independent of the weighting dispute: two-stage
    hard filtering + asymmetric demand matching compresses the long tail of
    the pure-score baseline (internal ablation, weighting held fixed)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.8), constrained_layout=True)
    matching = d[d.weight == "game_dq"]
    match_arms = ["utility-asym", "score-only", "match-only", "utility-sym", "utility-under"]
    match_labels = ["非对称匹配（本文）", "仅综合得分", "仅需求匹配", "对称匹配", "仅惩罚欠供"]
    for ax, metric, xlabel, label in [
        (axes[0], "cr_p90", "P90竞争比", "(a)"),
        (axes[1], "seq_slowdown", "含等待平均减速比", "(b)"),
    ]:
        horizontal_estimates(ax, matching, match_arms, match_labels, metric, "utility-asym")
        ax.set_xlabel(xlabel)
        style_axis(ax, label)
    save(fig, "research_1_fig_6_matching")


def figure_7_calibration_fragility(e):
    """Extensibility cost: the history-quality calibration coefficient is
    highly sensitive to logging coverage, while the downstream ranking
    metric masks how unstable the underlying calibration actually is."""
    sub = e[e.kind == "logging_sensitivity"]
    default_explore = sub[sub.explore == 0.2]
    coverages = sorted(default_explore.coverage.unique())

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.8), constrained_layout=True)

    ax = axes[0]
    raw = default_explore[default_explore.ipw.fillna(0) == 0]
    alpha_centers, lows, highs = [], [], []
    for cov in coverages:
        c, lo, hi = trial_ci(raw[raw.coverage == cov], "alpha_E")
        alpha_centers.append(c); lows.append(lo); highs.append(hi)
    alpha_centers, lows, highs = np.array(alpha_centers), np.array(lows), np.array(highs)
    ax.errorbar(coverages, alpha_centers, yerr=[alpha_centers - lows, highs - alpha_centers],
               color=ORANGE, marker="o", lw=1.5, ms=4.5, capsize=3, label="原始估计")
    ipw = default_explore[default_explore.ipw == 1]
    if not ipw.empty:
        ipw_cov = sorted(ipw.coverage.unique())
        ic, il, ih = [], [], []
        for cov in ipw_cov:
            c, lo, hi = trial_ci(ipw[ipw.coverage == cov], "alpha_E")
            ic.append(c); il.append(lo); ih.append(hi)
        ic, il, ih = np.array(ic), np.array(il), np.array(ih)
        ax.errorbar(ipw_cov, ic, yerr=[ic - il, ih - ic],
                   color=BLUE, marker="s", lw=1.5, ms=4.5, capsize=3, label="截断 IPW 校正")
    ax.set_xticks(coverages)
    ax.set_xlabel("训练日志覆盖率")
    ax.set_ylabel(r"组合系数 $\alpha_E$")
    ax.legend(frameon=False, loc="best")
    style_axis(ax, "(a)")

    ax = axes[1]
    centers, lows, highs = [], [], []
    for cov in coverages:
        c, lo, hi = trial_ci(raw[raw.coverage == cov], "ndcg5_cond")
        centers.append(c); lows.append(lo); highs.append(hi)
    centers, lows, highs = np.array(centers), np.array(lows), np.array(highs)
    ax.errorbar(coverages, centers, yerr=[centers - lows, highs - centers],
               color=ORANGE, marker="o", lw=1.5, ms=4.5, capsize=3)
    ax.set_xticks(coverages)
    ax.set_xlabel("训练日志覆盖率")
    ax.set_ylabel("条件 NDCG@5")
    style_axis(ax, "(b)")

    print(f"[Fig7] alpha_E by coverage (raw): "
          f"{dict(zip(coverages, [f'{c:.3f}' for c in alpha_centers]))}")
    save(fig, "research_1_fig_7_calibration_fragility")


def figure_8_dimension_limits(f, g):
    """Capability-boundary evidence: dimension calibration best recovers the
    demand-relevant weight profile in its own mechanism experiment, but that
    does not guarantee end-to-end regret optimality across the independent
    benchmark suites."""
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.8), constrained_layout=True)

    ax = axes[0]
    dimension_arms = ["dq_dim", "game_dq", "game", "entropy", "critic", "equal"]
    dimension_labels = ["需求维度标定（本文）", "历史质量标定", "博弈-TOPSIS",
                        "熵权", "CRITIC", "等权"]
    horizontal_estimates(ax, f, dimension_arms, dimension_labels, "dim_l1", "dq_dim")
    ax.set_xlabel(r"维度误差 $\|W-W^*\|_1$")
    style_axis(ax, "(a)")

    ax = axes[1]
    f_arms_common = ["game", "game_dq", "dq_dim", "entropy", "equal"]
    g_names = [ARM_ALIAS.get(a, a) for a in f_arms_common]
    per_suite = g.groupby(["arm", "suite"])["regret"].mean().unstack()
    labels = ["博弈-TOPSIS", "历史质量标定", "需求维度标定（本文）", "熵权", "等权"]
    x = np.arange(len(f_arms_common))
    for i, (f_arm, g_name) in enumerate(zip(f_arms_common, g_names)):
        vals = per_suite.loc[g_name]
        lo, hi, mean = vals.min(), vals.max(), vals.mean()
        color = ORANGE if f_arm == "dq_dim" else BLUE
        ax.vlines(i, lo, hi, color=color, lw=1.6)
        ax.scatter([i], [mean], color=color, s=30, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("跨 benchmark suite 的平均遗憾值范围")
    ax.set_yscale("log")
    style_axis(ax, "(b)")

    print(f"[Fig8] cross-suite regret range (min-mean-max) by method:")
    for f_arm, g_name in zip(f_arms_common, g_names):
        vals = per_suite.loc[g_name]
        print(f"  {g_name}: min={vals.min():.3f} mean={vals.mean():.3f} max={vals.max():.3f}")
    save(fig, "research_1_fig_8_dimension_limits")


def main():
    a = pd.read_csv(PILOT / "research_1_a_refspace.csv")
    b = pd.read_csv(PILOT / "research_1_b_missing.csv")
    c = pd.read_csv(PILOT / "research_1_c_weighting.csv")
    d = pd.read_csv(PILOT / "research_1_d_matching.csv")
    e = pd.read_csv(PILOT / "research_1_e_robustness.csv")
    f = pd.read_csv(PILOT / "research_1_f_recovery.csv")
    g = pd.read_csv(PUBLICATION / "research_1_g_benchmark_validation.csv")
    figure_1_reference_and_missingness(a, b)
    figure_2_corner_collapse(c)
    figure_3_rank_effect_mismatch(g)
    figure_4_workload_heatmap(g)
    figure_5_tail_risk(g)
    figure_6_matching(d)
    figure_7_calibration_fragility(e)
    figure_8_dimension_limits(f, g)


if __name__ == "__main__":
    main()
