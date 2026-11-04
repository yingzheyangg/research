"""Plot supplementary validation using trial-level bootstrap intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter
import numpy as np
import pandas as pd

from . import stats as st
from .plot_research_1_revised import BLUE, ORANGE, GREEN, style_axis
from .run_research_1_supplementary import OUTPUT
from . import scenario as sc

LABELS = {"C-only": "仅计算", "C+N": "计算+通信", "C+S": "计算+存储",
          "N+S": "通信+存储", "C+N+S": "完整三维", "equal": "等权",
          "entropy": "熵权", "critic": "CRITIC", "mean_combine": "算术平均",
          "game": "原始博弈", "game_dq": "历史质量标定"}
INDICATORS = {"c_cpu": "CPU算力", "c_gpu": "GPU算力", "c_npu": "NPU算力",
              "b_av": "可用带宽", "q_net": "端到端吞吐", "q_io": "I/O吞吐",
              "m_av": "可用内存", "q_mem": "内存带宽", "d_av": "可用磁盘"}
SUITES = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU",
          "network": "通信", "storage": "存储", "mixed": "混合"}


def interval(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.nan, np.nan, np.nan
    return st.bootstrap_ci(finite, n_boot=4000, rng=790000)


def error_bars(values):
    stats = np.asarray([interval(v) for v in values])
    return stats[:, 0], np.stack([stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]])


def save(fig, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def separation_figure(data, directory):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    groups = [("C-only", "C+N", "C+S", "N+S", "C+N+S"),
              ("equal", "entropy", "critic", "mean_combine", "game", "game_dq")]
    for panel, (ax, arms) in enumerate(zip(axes, groups)):
        x = np.arange(len(arms))
        for offset, rule, color, label in [(-0.18, "score_only", BLUE, "仅度量得分"),
                                           (0.18, "utility", ORANGE, "得分+统一匹配")]:
            per_trial = data[data.rule == rule].groupby(["trial", "arm"]).completion_ratio.mean()
            values, errors = error_bars([per_trial.xs(a, level="arm") for a in arms])
            ax.bar(x + offset, values, 0.34, yerr=errors, color=color,
                   capsize=3, label=label)
        reference = data[data.rule == "match_only"].groupby("trial").completion_ratio.mean().mean()
        ax.axhline(reference, color=GREEN, ls="--", lw=1.2, label="仅统一匹配")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_ylabel("完成时间比 $C$")
        ax.set_xticks(x, [LABELS[a] for a in arms], rotation=25, ha="right")
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.19), ncol=2)
        style_axis(ax, f"({chr(97 + panel)})")
    save(fig, directory, "research_1_supplementary_fig_1_score_matching")


def ablation_figure(data, audit, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for ax, rule, panel in zip(axes, ("score_only", "utility"), ("(a)", "(b)")):
        # Use task-level paired absolute differences. The old percentage ratio
        # divided by tiny C_full values and produced misleading 37432% cells.
        full = audit[(audit.arm == "full") & (audit.rule == rule)].set_index(
            ["trial", "suite", "task"]).completion_ratio
        heat, counts = [], []
        for name in sc.INDICATORS:
            row, count_row = [], []
            drop = audit[(audit.arm == f"drop_{name}") & (audit.rule == rule)]
            for suite in SUITES:
                current = drop[drop.suite == suite].set_index(["trial", "suite", "task"]).completion_ratio
                joined = pd.concat([full.rename("full"), current.rename("drop")], axis=1).dropna()
                delta = (joined["drop"] - joined["full"]).to_numpy()
                row.append(float(np.nanmedian(delta)) if len(delta) else np.nan)
                count_row.append(len(delta))
            heat.append(row); counts.append(count_row)
        heat, counts = np.asarray(heat), np.asarray(counts)
        limit = max(float(np.nanmax(np.abs(heat))), 1.0)
        im = ax.imshow(heat, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(SUITES)), list(SUITES.values()))
        ax.set_yticks(range(len(sc.INDICATORS)), [INDICATORS[n] for n in sc.INDICATORS])
        ax.set_xlabel("任务类型")
        ax.set_ylabel("评分中删除的指标")
        ax.set_title("仅度量得分" if rule == "score_only" else "得分+统一匹配")
        for i in range(len(sc.INDICATORS)):
            for j in range(len(SUITES)):
                value = heat[i, j]
                ax.text(j, i, f"{value:.2f}\n(n={counts[i, j]})", ha="center", va="center", fontsize=6.2,
                        color="white" if abs(value) > .55 * limit else "black")
        fig.colorbar(im, ax=ax, label="完成时间比差值 $C_{drop}-C_{full}$", shrink=.9)
        style_axis(ax, panel)
    save(fig, directory, "research_1_supplementary_fig_2_indicator_ablation")


def construct_figure(data, directory):
    # Repeated tasks are first averaged within trial. They are not independent
    # replications for the confidence interval.
    metrics = [("score_mean", "平均度量得分"),
               ("time_ratio", "相对完成时间"),
               ("score_time_spearman", "评分—性能相关性")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
    groups = [("compute", "计算", BLUE), ("network", "通信", ORANGE), ("storage", "存储", GREEN)]
    for index, (ax, (metric, label)) in enumerate(zip(axes, metrics)):
        for group, name, color in groups:
            per_trial = data[data.group == group].groupby(["trial", "scale"])[metric].mean()
            scales = sorted(data.scale.unique())
            centers, errors = error_bars([per_trial.xs(s, level="scale") for s in scales])
            ax.errorbar(scales, centers, yerr=errors, color=color,
                        marker="o", ms=4, capsize=3, label=name)
        ax.set_xlabel("资源倍率")
        ax.set_ylabel(label)
        style_axis(ax, f"({chr(97 + index)})")
    axes[1].axhline(1, ls="--", color="gray", lw=.7)
    axes[2].set_ylim(-1, 1)
    axes[0].legend(frameon=False)
    save(fig, directory, "research_1_supplementary_fig_3_construct_validity")


def stability_figure(data, directory):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), constrained_layout=True)
    methods = ["equal", "entropy", "critic", "game"]
    labels = [LABELS[m] for m in methods]
    x = np.arange(len(methods))
    for ax, metric, ylabel in zip(axes, ("weight_l1", "rank_reversal"),
                                  (r"bootstrap 权重偏差 $\|w^*-w\|_1$", "排序反转率")):
        series = [data[data.method == m][metric].to_numpy() for m in methods]
        centers, errors = error_bars(series)
        ax.bar(x, centers, yerr=errors, color=[BLUE, GREEN, "#666666", ORANGE], capsize=3)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        style_axis(ax, "(a)" if metric == "weight_l1" else "(b)")
    save(fig, directory, "research_1_supplementary_fig_4_weight_stability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    args = parser.parse_args()
    directory = args.input / "figures"
    for filename, plot in [
        ("research_1_score_matching_separation.csv", separation_figure),
        ("research_1_construct_validity.csv", construct_figure),
    ]:
        path = args.input / filename
        if path.exists():
            plot(pd.read_csv(path), directory)
            print(f"FIG -> {directory}: {filename}")
    audit = args.input / "research_1_indicator_task_audit.csv"
    ablation = args.input / "research_1_single_indicator_ablation.csv"
    if audit.exists() and ablation.exists():
        ablation_figure(pd.read_csv(ablation), pd.read_csv(audit), directory)
    stability = args.input / "research_1_weight_stability.csv"
    if stability.exists():
        stability_figure(pd.read_csv(stability), directory)


if __name__ == "__main__":
    main()
