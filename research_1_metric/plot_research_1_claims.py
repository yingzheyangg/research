"""Plot the three focused thesis-claim figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT = HERE / "results" / "publication" / "claims"
FIGURES = INPUT / "figures"
COLORS = {"C": "#666666", "C+N": "#0072B2", "C+S": "#009E73",
          "C+N+S": "#D55E00", "unknown": "#D55E00", "zero": "#0072B2",
          "mean": "#009E73", "proposed": "#D55E00", "single-compute": "#666666",
          "score-only": "#CC79A7", "equal": "#E69F00"}
LABELS = {"C": "计算", "C+N": "计算+通信", "C+S": "计算+存储",
          "C+N+S": "完整三维", "unknown": "未知 $\\bot$", "zero": "填 0",
          "mean": "均值填补", "proposed": "完整度量+匹配",
          "single-compute": "仅计算+匹配", "score-only": "仅度量得分",
          "equal": "等权+匹配"}
SUITE_LABELS = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU", "network": "通信",
                "storage": "存储", "mixed": "混合"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 180,
    "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def ci(frame, metric, group_cols, statistic="mean"):
    values = frame.groupby(group_cols)[metric].agg(statistic).dropna().to_numpy(dtype=float)
    if len(values) < 2:
        return float(np.nanmean(values)), 0.0
    radius = 2.045 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return float(np.mean(values)), float(radius)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"FIG -> {FIGURES / name}")


def panel(ax, label):
    ax.text(-0.12, 1.03, label, transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def figure_indicator():
    d = pd.read_csv(INPUT / "research_1_claim_indicator.csv")
    c = pd.read_csv(INPUT / "research_1_claim_construct.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)

    arms = ["C", "C+N", "C+S", "C+N+S"]
    macro = d.groupby(["trial", "arm"], as_index=False).completion_ratio.mean()
    values, errors = zip(*(ci(macro[macro.arm == arm], "completion_ratio", ["trial"])
                           for arm in arms))
    axes[0].bar(np.arange(4), values, yerr=errors, color=[COLORS[a] for a in arms], capsize=3)
    axes[0].set_xticks(np.arange(4), [LABELS[a] for a in arms], rotation=20, ha="right")
    axes[0].set_ylabel("完成时间比 $C$（越低越好）")
    axes[0].set_title("嵌套维度消融")
    panel(axes[0], "(a)")

    groups = [("compute", "计算"), ("network", "通信"), ("storage", "存储")]
    for group, label in groups:
        q = c[c.group == group].groupby(["trial", "scale"], as_index=False).score_mean.mean()
        means, errs = [], []
        for scale in sorted(q.scale.unique()):
            m, e = ci(q[q.scale == scale], "score_mean", ["trial"])
            means.append(m); errs.append(e)
        axes[1].errorbar(sorted(q.scale.unique()), means, yerr=errs, marker="o", capsize=3,
                         lw=1.5, label=label)
    axes[1].set_xlabel("资源倍率")
    axes[1].set_ylabel("平均综合得分")
    axes[1].set_title("构念方向一致性")
    axes[1].legend(frameon=False)
    panel(axes[1], "(b)")

    for group, label in groups:
        q = c[c.group == group].groupby(["trial", "scale"], as_index=False).score_time_spearman.mean()
        means, errs = [], []
        for scale in sorted(q.scale.unique()):
            m, e = ci(q[q.scale == scale], "score_time_spearman", ["trial"])
            means.append(m); errs.append(e)
        axes[2].errorbar(sorted(q.scale.unique()), means, yerr=errs, marker="o", capsize=3,
                         lw=1.5, label=label)
    axes[2].set_xlabel("资源倍率")
    axes[2].set_ylabel("评分与负完成时间 Spearman $\\rho$")
    axes[2].set_ylim(-0.05, 1.0)
    axes[2].set_title("独立任务效标相关性")
    panel(axes[2], "(c)")
    save(fig, "research_1_claim_1_indicator_validity")


def figure_missing():
    d = pd.read_csv(INPUT / "research_1_claim_visibility.csv")
    d = d[(d["mask"] == "attribute") & (d["weight"] == "game")]
    metrics = [("weight_error_full", "权重误差 $\\|w-w^*\\|_1$"),
               ("score_mae_full", "节点评分误差"),
               ("rank_reversal_full", "秩反转率")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), constrained_layout=True)
    for index, (metric, ylabel) in enumerate(metrics):
        ax = axes[index]
        for arm in ("unknown", "zero"):
            q = d[d.arm == arm].groupby(["trial", "ratio"], as_index=False)[metric].mean()
            levels = sorted(q.ratio.unique())
            values, errors = zip(*(ci(q[q.ratio == level], metric, ["trial"])
                                   for level in levels))
            ax.errorbar(levels, values, yerr=errors, color=COLORS[arm], marker="o",
                        lw=1.4, capsize=3, label=LABELS[arm])
        ax.set_xlabel("可见节点比例")
        ax.set_ylabel(ylabel)
        panel(ax, f"({chr(97 + index)})")
        if index == 0:
            ax.legend(frameon=False, fontsize=8)
    save(fig, "research_1_claim_2_unknown_semantics")


def figure_utility():
    d = pd.read_csv(INPUT / "research_1_claim_utility.csv")
    arms = ["proposed", "single-compute", "score-only", "equal"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)

    # Workload-stratified primary endpoint.
    x = np.arange(len(SUITE_LABELS))
    width = 0.2
    for i, arm in enumerate(arms):
        q = d[d.arm == arm].groupby(["trial", "suite"], as_index=False).completion_ratio.mean()
        values, errors = [], []
        for suite in SUITE_LABELS:
            m, e = ci(q[q.suite == suite], "completion_ratio", ["trial"])
            values.append(m); errors.append(e)
        axes[0].bar(x + (i - 1.5) * width, values, width, yerr=errors,
                    color=COLORS[arm], capsize=2, label=LABELS[arm])
    axes[0].set_xticks(x, [SUITE_LABELS[s] for s in SUITE_LABELS])
    axes[0].set_ylabel("完成时间比 $C$")
    axes[0].set_title("跨任务类型的下游效用")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    panel(axes[0], "(a)")

    macro = d.groupby(["trial", "arm"], as_index=False).agg(
        completion_ratio=("completion_ratio", "mean"),
        completion_ratio_p90=("completion_ratio_p90", "mean"),
        candidate_ndcg5=("candidate_ndcg5", "mean"),
        violation=("violation", "mean"))
    for index, metric, title, ylabel in [(1, "completion_ratio", "平均性能", "平均 $C$"),
                                         (2, "completion_ratio_p90", "尾部风险", "P90 $C$")]:
        values, errors = zip(*(ci(macro[macro.arm == arm], metric, ["trial"])
                               for arm in arms))
        axes[index].bar(np.arange(len(arms)), values, yerr=errors,
                        color=[COLORS[a] for a in arms], capsize=3)
        axes[index].set_xticks(np.arange(len(arms)), [LABELS[a] for a in arms],
                               rotation=25, ha="right")
        axes[index].set_ylabel(ylabel)
        axes[index].set_title(title)
        panel(axes[index], f"({chr(97 + index)})")
    save(fig, "research_1_claim_3_downstream_utility")


def main():
    figure_indicator()
    figure_missing()
    figure_utility()


if __name__ == "__main__":
    main()
