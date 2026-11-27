"""Publication figure for the confirmatory game-weighting stress scenario."""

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
from matplotlib.ticker import ScalarFormatter, LogLocator

SKILL = Path("/Users/sienna/.codex/skills/scipilot-figure-skill")
sys.path.insert(0, str(SKILL / "scripts"))
from setup_style import setup_style
from visual_qa import audit_layout, render_preview
from layout_tools import add_panel_labels
from export_figure import export_figure

from . import stats as st


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "publication" / "claim3_game_stress_local_v2"
MM = 1 / 25.4
METHODS = ("entropy", "critic", "game_raw", "equal")
LABELS = {"entropy": "熵权", "critic": "CRITIC", "game_raw": "博弈组合",
          "mean_combine": "算术平均", "equal": "等权"}
SHORT_LABELS = {"entropy": "熵权", "critic": "CRITIC", "game_raw": "博弈组合",
                "mean_combine": "算术平均", "equal": "等权"}
COLORS = {"entropy": "#009E73", "critic": "#777777", "game_raw": "#D55E00",
          "mean_combine": "#7A5195", "equal": "#0072B2"}


def ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    return tuple(float(x) for x in st.bootstrap_ci(values, n_boot=10000, rng=270000))


def init_style() -> None:
    setup_style(journal="general", lang="zh", serif_for_zh=True,
                constrained_layout=False)
    plt.rcParams.update({
        "font.family": ["Songti SC", "Noto Sans CJK SC", "Times New Roman"],
        "font.serif": ["Songti SC", "Times New Roman"], "font.size": 8.2,
        "axes.labelsize": 8.2, "axes.titlesize": 8.6,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": .65,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "axes.grid": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Songti SC",
        "mathtext.it": "Times New Roman", "mathtext.bf": "Songti SC",
    })
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "qa").mkdir(exist_ok=True)


def draw_bars(ax, frame: pd.DataFrame, metric: str, ylabel: str,
              title: str, log: bool = True) -> None:
    x = np.arange(len(METHODS), dtype=float)
    width = .64
    centers, lows, highs = [], [], []
    for i, method in enumerate(METHODS):
        vals = frame[frame.method == method][metric].to_numpy()
        mean, lo, hi = ci(vals)
        centers.append(mean); lows.append(lo); highs.append(hi)
        rng = np.random.default_rng(270000 + i)
        ax.scatter(x[i] + rng.uniform(-.18, .18, len(vals)), vals,
                   s=6, color="#303030", alpha=.25, edgecolors="none", zorder=3)
    ax.bar(x, centers, width=width, color=[COLORS[m] for m in METHODS], alpha=.72,
           edgecolor="#333333", linewidth=.5, zorder=2)
    ax.errorbar(x, centers,
                yerr=[np.asarray(centers) - np.asarray(lows),
                      np.asarray(highs) - np.asarray(centers)],
                fmt="none", ecolor="#111111", capsize=2.2,
                elinewidth=.8, capthick=.7, zorder=4)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    ax.set_xticks(x, [SHORT_LABELS[m] for m in METHODS])
    ax.tick_params(axis="x", labelrotation=40)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ax.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0)
    ax.set_axisbelow(True)


def main(export: bool = False) -> None:
    init_style()
    data = pd.read_csv(OUT / "trial_summary.csv")
    stats = pd.read_csv(OUT / "statistics.csv")
    weights = pd.read_csv(OUT / "weights.csv")
    if data.trial.nunique() != 30:
        raise ValueError("expected 30 independent trials")

    fig, axes = plt.subplots(1, 3, figsize=(190 * MM, 100 * MM), dpi=100)
    fig.subplots_adjust(left=.09, right=.985, bottom=.48, top=.75, wspace=.68)

    draw_bars(axes[0], data, "mean_R_T",
              r"平均相对完成时间比（$R_T$）",
              "平均任务损失")

    # Two tail metrics per method, with hatch encoding the metric.
    ax = axes[1]
    x = np.arange(len(METHODS), dtype=float)
    width = .28
    for k, (metric, label, hatch) in enumerate(
            (("p90_R_T", "P90", "///"), ("cvar90_R_T", "CVaR90", "..."))):
        centers, lows, highs = [], [], []
        for method in METHODS:
            vals = data[data.method == method][metric].to_numpy()
            mean, lo, hi = ci(vals)
            centers.append(mean); lows.append(lo); highs.append(hi)
        pos = x + (k - .5) * width
        ax.bar(pos, centers, width=width * .92,
               color=[COLORS[m] for m in METHODS], alpha=.68,
               hatch=hatch, edgecolor="#333333", linewidth=.45, zorder=2)
        ax.errorbar(pos, centers,
                    yerr=[np.asarray(centers) - np.asarray(lows),
                          np.asarray(highs) - np.asarray(centers)],
                    fmt="none", ecolor="#111111", capsize=2.0,
                    elinewidth=.75, capthick=.65, zorder=4)
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    ax.set_xticks(x, [SHORT_LABELS[m] for m in METHODS])
    ax.tick_params(axis="x", labelrotation=40)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.set_xlabel("")
    ax.set_ylabel(r"尾部相对完成时间比（$R_T$）")
    ax.set_title("尾部任务损失", pad=8)
    ax.legend(handles=[Patch(facecolor="white", edgecolor="#333333", hatch=h, label=l)
                       for l, h in (("P90", "///"), ("CVaR90", "..."))],
              frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0); ax.set_axisbelow(True)

    # Paired game-minus-baseline differences; negative values favor game.
    ax = axes[2]
    baselines = ("entropy", "critic", "equal")
    q = stats[(stats.metric == "mean_R_T")
              & stats.baseline.isin(baselines)].set_index("baseline").loc[list(baselines)]
    x = np.arange(len(baselines), dtype=float)
    c = q.mean_diff.to_numpy(); lo = q.diff_lo.to_numpy(); hi = q.diff_hi.to_numpy()
    ax.bar(x, c, width=.62, color="#D55E00", alpha=.72,
           edgecolor="#333333", linewidth=.5, zorder=2)
    ax.errorbar(x, c, yerr=[c - lo, hi - c], fmt="none", ecolor="#111111",
                capsize=2.3, elinewidth=.8, capthick=.7, zorder=4)
    ax.axhline(0, color="#222222", linewidth=.75)
    ax.set_xticks(x, [SHORT_LABELS[m] for m in baselines])
    ax.tick_params(axis="x", labelrotation=40)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.set_xlabel("")
    ax.set_ylabel(r"博弈组合 − 基线的平均 $R_T$")
    ax.set_title("配对差值（负值更优）", pad=8)
    ax.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0); ax.set_axisbelow(True)

    alpha = weights[weights.method == "game_raw"].alpha_E
    fig.legend(handles=[Patch(facecolor=COLORS[m], edgecolor="#333333", label=LABELS[m])
                        for m in METHODS], loc="upper center",
               bbox_to_anchor=(.50, .96), ncol=5, frameon=False, columnspacing=1.4)
    add_panel_labels(fig, axes=axes, style="ieee", fontsize=9,
                     x_offset_pt=0, y_offset_pt=9, ha="left", va="bottom")
    fig.text(.50, .055,
             "局部感知：属性偏置缺失，公开节点比例=0.4", ha="center", va="bottom", fontsize=8)
    fig.text(.50, .025,
             f"30个独立 trial；柱高为均值，误差线为 bootstrap 95%置信区间；博弈组合 α_E={alpha.mean():.3f}±{alpha.std(ddof=1):.3f}",
             ha="center", va="bottom", fontsize=7.5)

    fig.canvas.draw()
    issues = audit_layout(fig)
    (OUT / "qa" / "claim3_game_stress_layout.json").write_text(
        json.dumps({"issues": issues}, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(level in ("FAIL", "WARN") for level, _ in issues):
        raise RuntimeError(f"layout issues: {issues}")
    render_preview(fig, str(OUT / "qa" / "claim3_game_stress_preview.png"), dpi=180)
    if export:
        export_figure(fig, str(OUT / "figures" / "claim3_game_stress"),
                      formats=["png", "pdf", "svg"], dpi=600,
                      size_inches=tuple(fig.get_size_inches()), tight=False,
                      grayscale_preview=False)
    plt.close(fig)
    print(OUT / "figures" / "claim3_game_stress")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--export", action="store_true")
    main(ap.parse_args().export)
