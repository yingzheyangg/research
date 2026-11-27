"""Draw paired scheduler effects alongside absolute on-time rates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from PIL import Image

from .plot_chapter4_polished import audit_layout, export_figure, pd, plt, style


MAIN = "GRU+coverage"
LABELS = {
    "H-rank-first+coverage": "匹配排序贪心",
    "H-fastest+coverage": "最早完工贪心",
    "H-p90-finish+coverage": "P90 Finish Greedy",
    "FF-PPO+coverage": "前馈 PPO",
    MAIN: "本文方法",
    "H-reveal-state": "状态揭示参照",
}


def plot(source, export, means_only=False):
    protocol = json.loads((source / "protocol.json").read_text())
    intervals = pd.read_csv(source / "intervals.csv")
    available = [arm for arm in LABELS if arm in protocol["arms"]]
    summary = intervals.set_index(["kind", "arm", "metric"])
    n_windows = len(protocol["windows"])
    style()
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(6.3, 2.65))
    fig.subplots_adjust(left=.23 if "H-p90-finish+coverage" in available else .20,
                        right=.975, bottom=.24, top=.84, wspace=.32)
    panels = (
        ("absolute", "ontime_rate_all", "(a) 准时完成率", "比例（%）"),
        ("gru_minus_baseline", "ontime_rate_all", "(b) 准时完成率差", "本文方法减基线（百分点）"),
        ("gru_minus_baseline", "violation_rate_true", "(c) 接纳任务违约率差", "本文方法减基线（百分点）"),
    )
    for ax, (kind, metric, title, xlabel) in zip(axes, panels):
        for y, arm in enumerate(available):
            if kind != "absolute" and arm in (MAIN, "H-reveal-state"):
                continue
            row = summary.loc[(kind, arm, metric)]
            if row.n_windows != n_windows:
                raise ValueError("Plot and protocol have different window counts")
            value, low, high = (100 * row[key] for key in ("mean", "ci_low", "ci_high"))
            color, marker = ("#D55E00", "D") if arm == MAIN else (
                ("#717171", "^") if arm == "H-reveal-state" else ("#0072B2", "o")
            )
            if arm == "H-p90-finish+coverage":
                color, marker = "#007F62", "v"
            if means_only:
                ax.plot(value, y, marker=marker, ms=4.5, color=color, zorder=3)
            else:
                ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt=marker, ms=4.5,
                            color=color, ecolor=color, capsize=2, elinewidth=1.1, zorder=3)
        if kind != "absolute":
            ax.axvline(0, color="#545454", linewidth=.7)
        else:
            ax.set_xlim(0, 100)
            ax.set_xticks(np.arange(0, 101, 25))
        ax.set_ylim(len(available)-.5, -.5)
        ax.set_yticks(range(len(available)), [LABELS[arm] for arm in available])
        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel, labelpad=6)
        ax.grid(axis="x")
    save(fig, source / "scheduler_comparison", export)


def plot_cross_scale(root, export, means_only=False):
    scenarios = {"r5_2": "R5-2", "r5_3": "R5-3", "r10_rules": "R10", "r20": "R20"}
    frames = {folder: pd.read_csv(root / folder / "intervals.csv") for folder in scenarios}
    arms = ["H-fastest+coverage", "H-rank-first+coverage"]
    if all("H-p90-finish+coverage" in set(data.arm) for data in frames.values()):
        arms.append("H-p90-finish+coverage")
    rows = []
    for folder, label in scenarios.items():
        data = frames[folder]
        rows.append(data[data.kind.eq("gru_minus_baseline") & data.arm.isin(arms)]
                    .assign(scenario=label))
    data = pd.concat(rows, ignore_index=True)
    style()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.3, 3.25))
    fig.subplots_adjust(left=.12, right=.98, bottom=.20, top=.73, wspace=.22)
    for ax, metric, title in zip(
        axes, ("ontime_rate_all", "violation_rate_true"),
        ("(a) 准时完成率差", "(b) 接纳任务违约率差"),
    ):
        for j, (arm, color, marker) in enumerate(zip(arms, ("#0072B2", "#D55E00", "#007F62"),
                                                   ("o", "s", "v"))):
            part = data[data.metric.eq(metric) & data.arm.eq(arm)]
            means, low, high = (100 * part[key].to_numpy() for key in ("mean", "ci_low", "ci_high"))
            y = np.arange(4) + (j - (len(arms) - 1) / 2) * .24
            if means_only:
                ax.plot(means, y, marker=marker, linestyle="none", color=color, ms=4, label=LABELS[arm])
            else:
                ax.errorbar(means, y, xerr=np.array([means - low, high - means]), fmt=marker,
                            color=color, capsize=2, ms=4, label=LABELS[arm])
        ax.set_yticks(range(4), list(scenarios.values()))
        ax.set_ylim(3.55, -.55)
        ax.axvline(0, color="#545454", linewidth=.7)
        ax.set_title(title, pad=8)
        ax.set_xlabel("本文方法减基线（百分点）")
        ax.grid(axis="x")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(arms), bbox_to_anchor=(.52, .985))
    save(fig, root / "cross_scale_comparison", export)
    data.to_csv(root / "cross_scale_comparison_data.csv", index=False)


def save(fig, stem, export):
    fig.canvas.draw()
    issues = audit_layout(fig)
    if issues:
        raise ValueError(f"Layout issues in {stem}: {issues}")
    preview_path = stem.with_name(f"{stem.name}_preview.png")
    fig.savefig(preview_path, dpi=170)
    with Image.open(preview_path) as preview:
        preview.convert("L").save(stem.with_name(f"{stem.name}_preview_gray.png"))
    if export:
        export_figure(fig, str(stem), formats=["pdf", "svg", "png"],
                      size_inches=tuple(fig.get_size_inches()), dpi=600,
                      tight=False, grayscale_preview=False)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="*")
    parser.add_argument("--cross-scale", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--means-only", action="store_true")
    args = parser.parse_args()
    for source in args.sources:
        plot(source, args.export, means_only=args.means_only)
    if args.cross_scale:
        plot_cross_scale(args.cross_scale, args.export, means_only=args.means_only)


if __name__ == "__main__":
    main()
