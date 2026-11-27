"""Compact three-panel core figure for the three missingness policies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SKILL = Path("/Users/sienna/.codex/skills/scipilot-figure-skill")
sys.path.insert(0, str(SKILL / "scripts"))
from setup_style import setup_style
from visual_qa import audit_layout, render_preview
from layout_tools import add_panel_labels
from export_figure import export_figure

from . import stats as st


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "publication" / "claim2_unknown_mean_zero_v1"
DATA = OUT / "trial_results.csv"
MM = 1 / 25.4
METHODS = ("unknown", "zero", "mean")
COLORS = {"unknown": "#D55E00", "zero": "#0072B2", "mean": "#009E73"}
LABELS = {"unknown": "未知排除", "zero": "零填充", "mean": "均值填补"}
FULL_LABELS = {"unknown": "未知状态", "zero": "填充为0", "mean": "均值填补"}
SELECTED = (
    ("attribute", 0.2, "公开节点比例=0.2"),
    ("attribute", 0.4, "公开节点比例=0.4"),
    ("attribute", 0.6, "公开节点比例=0.6"),
)


def ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    mean, lo, hi = st.bootstrap_ci(values, n_boot=10000, rng=20261107)
    return float(mean), float(lo), float(hi)


def main(export: bool = False) -> None:
    setup_style(journal="general", lang="zh", serif_for_zh=True,
                constrained_layout=False)
    plt.rcParams.update({
        "font.family": ["Songti SC", "Noto Sans CJK SC", "Times New Roman"],
        "font.serif": ["Songti SC", "Times New Roman"], "font.size": 8.5,
        "axes.labelsize": 8.5, "axes.titlesize": 8.6,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": .65, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "axes.grid": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Songti SC",
        "mathtext.it": "Times New Roman", "mathtext.bf": "Songti SC",
    })
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "qa").mkdir(exist_ok=True)
    data = pd.read_csv(DATA)
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 88 * MM), dpi=100)
    fig.subplots_adjust(left=.09, right=.985, bottom=.30, top=.74, wspace=.48)
    rows = []
    x = np.arange(len(METHODS), dtype=float)
    for panel, (mask, ratio, title) in enumerate(SELECTED):
        ax = axes[panel]
        centers, lows, highs = [], [], []
        for i, method in enumerate(METHODS):
            vals = data[(data["mask"] == mask)
                        & (data["visible_ratio"] == ratio)
                        & (data["method"] == method)]["valid_regret_ratio"].to_numpy()
            mean, lo, hi = ci(vals)
            centers.append(mean); lows.append(lo); highs.append(hi)
            rng = np.random.default_rng(20261107 + panel * 10 + i)
            ax.scatter(x[i] + rng.uniform(-.18, .18, len(vals)), vals,
                       s=7, color="#303030", alpha=.28, edgecolors="none", zorder=3)
            rows.append({"panel": panel, "mask": mask, "visible_ratio": ratio,
                         "method": method, "mean": mean, "ci_lo": lo,
                         "ci_hi": hi, "n_trials": len(vals)})
        ax.bar(x, centers, width=.64, color=[COLORS[m] for m in METHODS],
               alpha=.72, edgecolor="#333333", linewidth=.55,
               hatch=["", "///", "\\\\"], zorder=2)
        ax.errorbar(x, centers,
                    yerr=[np.asarray(centers) - np.asarray(lows),
                          np.asarray(highs) - np.asarray(centers)],
                    fmt="none", ecolor="#111111", capsize=2.5,
                    elinewidth=.85, capthick=.75, zorder=4)
        ax.set_xticks(x, [LABELS[m] for m in METHODS])
        ax.set_xlabel("缺失处理方式")
        ax.set_ylim(bottom=0)
        ax.set_title(title, pad=8)
        ax.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0)
        ax.set_axisbelow(True)
        if panel == 0:
            ax.set_ylabel(r"有效任务平均相对完成时间比（$R_T$）")
        else:
            ax.set_ylabel(r"有效任务平均相对完成时间比（$R_T$）")
    handles = [Patch(facecolor=COLORS[m], edgecolor="#333333",
                     hatch=["", "///", "\\\\"][i], label=FULL_LABELS[m])
               for i, m in enumerate(METHODS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .96),
               ncol=3, frameon=False, columnspacing=1.7)
    add_panel_labels(fig, axes=axes, style="ieee", fontsize=9,
                     x_offset_pt=0, y_offset_pt=9, ha="left", va="bottom")
    fig.text(.50, .025, "柱状图为30个独立 trial 的均值；误差线为 bootstrap 95%置信区间；散点为 trial 结果",
             ha="center", va="bottom", fontsize=7.5)
    fig.canvas.draw()
    issues = audit_layout(fig)
    (OUT / "qa" / "claim2_three_core_layout.json").write_text(
        json.dumps({"issues": issues}, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(level in ("FAIL", "WARN") for level, _ in issues):
        raise RuntimeError(f"layout issues: {issues}")
    render_preview(fig, str(OUT / "qa" / "claim2_three_core_preview.png"), dpi=180)
    pd.DataFrame(rows).to_csv(OUT / "plot_data" / "three_core_estimates.csv", index=False)
    (OUT / "three_core_selection.json").write_text(json.dumps({
        "selected_conditions": [
            {"mask": m, "visible_ratio": r, "label": label}
            for m, r, label in SELECTED
        ],
        "selection_rule": "three attribute-biased missingness conditions at visible ratios 0.2, 0.4 and 0.6",
        "metric": "valid task regret ratio relative to the true best feasible node",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if export:
        export_figure(fig, str(OUT / "figures" / "claim2_three_core"),
                      formats=["png", "pdf", "svg"], dpi=600,
                      size_inches=tuple(fig.get_size_inches()), tight=False,
                      grayscale_preview=False)
    plt.close(fig)
    print(OUT / "figures" / "claim2_three_core")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    main(args.export)
