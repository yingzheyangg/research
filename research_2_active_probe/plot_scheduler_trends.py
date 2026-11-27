"""Draw algorithm trend figures from the task and node sweeps."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

from .plot_chapter4_polished import pd, plt, style
from .plot_scheduler_comparison import save


SERIES = (
    ("H-rank-first+coverage", "Match-Loss Greedy", "#777777", "o", ":"),
    ("H-fastest+coverage", "Earliest Predicted Finish", "#0072B2", "s", "--"),
    ("H-p90-finish+coverage", "P90 Finish Greedy", "#007F62", "v", "-."),
    ("FF-PPO+coverage", "Feedforward PPO", "#7B5094", "^", "-."),
    ("GRU+coverage", "GRU-PPO (Ours)", "#D55E00", "D", "-"),
)
PANELS = (
    ("completion_mean_s", "(a) 已完成任务平均用时", "完成时间（分钟）", 1 / 60),
    ("violation_rate_true", "(b) 接纳任务违约率", "违约率（%）", 100),
    ("reject_rate", "(c) 任务拒绝率", "拒绝率（%）", 100),
)
X_LABELS = {"tasks": "每回合到达任务数", "nodes": "可用远端节点数"}


def plot(table, sweep, output, export, zoom=False, means_only=False, panel=None):
    style()
    panels = PANELS if panel is None else (PANELS[panel],)
    if panel is None:
        fig, axes = plt.subplots(1, 3, figsize=(6.65, 3.55 if zoom else 3.08))
        fig.subplots_adjust(left=.107, right=.98, bottom=.19 if zoom else .21,
                            top=.76 if zoom else .74, wspace=.49)
    else:
        # The split figures use a near-portrait aspect so eight x-axis levels
        # have room without making the y-axis visually compressed.
        fig, ax = plt.subplots(figsize=(4.85, 4.35))
        axes = (ax,)
        fig.subplots_adjust(left=.18, right=.965, bottom=.15, top=.76 if zoom else .84)
    data = table[table.sweep == sweep]
    p90_available = "H-p90-finish+coverage" in set(data.arm)
    series = SERIES if p90_available else tuple(row for row in SERIES if row[0] != "H-p90-finish+coverage")
    if p90_available:
        if panel is not None:
            fig.subplots_adjust(top=.70)
        else:
            fig.subplots_adjust(top=.72 if zoom else .78)
    levels = sorted(data.x.unique())
    if len(levels) < 2:
        raise ValueError(f"At least two levels are required for {sweep}")
    for ax, (metric, title, ylabel, scale) in zip(axes, panels):
        metric_data = data[data.metric == metric]
        for arm, label, color, marker, line in series:
            subset = metric_data[metric_data.arm == arm].sort_values("x")
            if subset.x.tolist() != levels:
                raise ValueError(f"Missing or duplicated plotted points for {sweep}/{arm}/{metric}")
            value = scale * subset["mean"].to_numpy()
            is_ff = arm.startswith("FF")
            line_style = dict(label=label, color=color, linestyle=line, marker=marker,
                              linewidth=1.35, markersize=6.2 if is_ff else 4.7,
                              markeredgewidth=.85, markerfacecolor="white" if is_ff else color,
                              zorder=4 if arm.startswith("GRU") else 3)
            if means_only:
                ax.plot(levels, value, **line_style)
            else:
                low, high = (scale * subset[col].to_numpy() for col in ("ci_low", "ci_high"))
                ax.errorbar(levels, value, yerr=np.array([value - low, high - value]),
                            ecolor=to_rgba(color, .65) if zoom else color,
                            elinewidth=.75, capsize=2.3, capthick=.75, **line_style)
        if zoom:
            lower = scale * metric_data["mean" if means_only else "ci_low"].min()
            upper = scale * metric_data["mean" if means_only else "ci_high"].max()
            padding = .06 * (upper - lower or max(abs(upper), 1))
            bottom = max(0, lower - padding)
            ax.set_ylim(bottom, upper + padding)
            if bottom > 0:
                half_width = .016 if panel is None else .006
                for y in (.024, .048):
                    ax.plot([-half_width, half_width], [y - .009, y + .009], transform=ax.transAxes,
                            color="#333333", lw=.8, clip_on=False)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(levels)
        if panel is not None or len(levels) > 4:
            ax.tick_params(axis="x", labelsize=8.5 if panel is not None else 7)
        margin = (levels[1] - levels[0]) * .26
        ax.set_xlim(levels[0] - margin, levels[-1] + margin)
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel(X_LABELS[sweep], labelpad=5)
        ax.set_ylabel(ylabel, labelpad=4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    if p90_available:
        # Matplotlib fills columns first. Put the three heuristics above PPO.
        order = (0, 3, 1, 4, 2)
        handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="upper center", ncol=3 if p90_available else 4,
               bbox_to_anchor=(.5, .965 if panel is not None else .974),
               handlelength=1.8, columnspacing=1.15)
    suffix = "_zoom" if zoom else ""
    if means_only:
        suffix += "_means"
    if panel is not None:
        suffix += f"_{'abc'[panel]}"
    save(fig, output / f"scheduler_trends_{sweep}{suffix}", export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--zoom", action="store_true", help="zoom y axes to the plotted values")
    parser.add_argument("--means-only", action="store_true", help="plot means without error bars")
    parser.add_argument("--split", action="store_true", help="export each metric as a separate figure")
    args = parser.parse_args()
    table = pd.concat([pd.read_csv(args.source / sweep / "curves.csv")
                       for sweep in X_LABELS], ignore_index=True)
    for sweep in X_LABELS:
        for panel in range(len(PANELS)) if args.split else (None,):
            plot(table, sweep, args.source, args.export, zoom=args.zoom,
                 means_only=args.means_only, panel=panel)


if __name__ == "__main__":
    main()
