"""SciPilot figure for the three-way missingness experiment."""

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
from matplotlib.ticker import PercentFormatter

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
LABELS = {"unknown": "未知状态", "zero": "填充为0", "mean": "均值填补"}
MASK_LABELS = {"random": "随机缺失", "attribute": "属性偏置缺失"}


def ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    mean, lo, hi = st.bootstrap_ci(values, n_boot=10000, rng=20261107)
    return float(mean), float(lo), float(hi)


def init_style() -> None:
    setup_style(journal="general", lang="zh", serif_for_zh=True)
    plt.rcParams.update({
        "font.family": ["Times New Roman", "Songti SC", "Noto Sans CJK SC"],
        "font.serif": ["Times New Roman", "Songti SC"], "font.size": 8.2,
        "axes.labelsize": 8.2, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": .65,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "axes.grid": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "stix",
    })
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "qa").mkdir(exist_ok=True)
    (OUT / "plot_data").mkdir(exist_ok=True)


def summarise(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = ["valid_regret_ratio", "valid_regret_p90", "hidden_selected_rate",
               "decision_failure_rate"]
    rows = []
    for (mask, ratio, method), g in data.groupby(["mask", "visible_ratio", "method"]):
        for metric in metrics:
            mean, lo, hi = ci(g[metric].to_numpy())
            rows.append({"mask": mask, "visible_ratio": ratio, "method": method,
                         "metric": metric, "mean": mean, "ci_lo": lo,
                         "ci_hi": hi, "n_trials": len(g)})
    summary = pd.DataFrame(rows)
    rows = []
    for (mask, ratio), g in data.groupby(["mask", "visible_ratio"]):
        p = g.pivot(index="trial", columns="method")
        for metric in metrics:
            for method in ("zero", "mean"):
                delta = p[metric][method] - p[metric]["unknown"]
                mean, lo, hi = ci(delta.to_numpy())
                rows.append({"mask": mask, "visible_ratio": ratio,
                             "metric": metric, "comparison": f"{method}-unknown",
                             "mean_delta": mean, "ci_lo": lo, "ci_hi": hi,
                             "win_rate_worse": float(np.mean(delta > 0)),
                             "n_trials": len(delta)})
    return summary, pd.DataFrame(rows)


def draw_panel(ax, data: pd.DataFrame, mask: str, metric: str,
               ylabel: str, percent: bool = False) -> None:
    ratios = sorted(data["visible_ratio"].unique())
    x = np.arange(len(ratios), dtype=float)
    width = .25
    for k, method in enumerate(METHODS):
        centers, lows, highs = [], [], []
        for idx, ratio in enumerate(ratios):
            vals = data[(data["mask"] == mask) & (data["visible_ratio"] == ratio)
                        & (data["method"] == method)][metric].to_numpy()
            mean, lo, hi = ci(vals)
            centers.append(mean); lows.append(lo); highs.append(hi)
            rng = np.random.default_rng(20261107 + k * 10 + int(ratio * 100))
            ax.scatter(x[idx] + (k - 1) * width + rng.uniform(-.08, .08, len(vals)),
                       vals, s=5.5, color="#303030", alpha=.25,
                       edgecolors="none", zorder=3)
        pos = x + (k - 1) * width
        ax.bar(pos, centers, width * .92, color=COLORS[method], alpha=.70,
               edgecolor="#333333", linewidth=.5,
               hatch=("" if method == "unknown" else "///" if method == "zero" else "\\\\"),
               zorder=2, label=LABELS[method])
        ax.errorbar(pos, centers,
                    yerr=[np.asarray(centers) - np.asarray(lows),
                          np.asarray(highs) - np.asarray(centers)],
                    fmt="none", ecolor="#111111", capsize=2.1,
                    elinewidth=.8, capthick=.7, zorder=4)
    ax.set_xticks(x, [f"{r:.1f}" for r in ratios])
    ax.set_xlabel("公开节点比例")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(MASK_LABELS[mask], pad=8)


def main(export: bool = False) -> None:
    init_style()
    data = pd.read_csv(DATA)
    if set(data["mask"].unique()) != {"random", "attribute"}:
        raise ValueError("unexpected mask levels")
    if set(data["method"].unique()) != set(METHODS):
        raise ValueError("unexpected method levels")
    if data.trial.nunique() != 30:
        raise ValueError("the figure requires 30 independent trials")
    summary, deltas = summarise(data)
    summary.to_csv(OUT / "summary.csv", index=False)
    deltas.to_csv(OUT / "paired_deltas.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 125 * MM), dpi=100)
    fig.subplots_adjust(left=.085, right=.985, bottom=.16, top=.86,
                        wspace=.58, hspace=.78)
    specs = [("valid_regret_ratio", "有效任务 regret 比", False),
             ("valid_regret_p90", "有效任务 P90 regret 比", False),
             ("decision_failure_rate", "错误或无选择率", True)]
    for row, mask in enumerate(("random", "attribute")):
        for col, (metric, ylabel, percent) in enumerate(specs):
            draw_panel(axes[row, col], data, mask, metric, ylabel, percent)
    handles = [Patch(facecolor=COLORS[m], edgecolor="#333333",
                     hatch=("" if m == "unknown" else "///" if m == "zero" else "\\\\"),
                     label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .965),
               ncol=3, frameon=False, columnspacing=1.5)
    add_panel_labels(fig, axes=axes.ravel().tolist(), style="ieee", fontsize=9,
                     x_offset_pt=0, y_offset_pt=9, ha="left", va="bottom")
    fig.text(.015, .50, "缺失机制", rotation=90, va="center", ha="center", fontsize=8.5)
    fig.canvas.draw()
    issues = audit_layout(fig)
    (OUT / "qa" / "claim2_unknown_mean_zero_layout.json").write_text(
        json.dumps({"issues": issues}, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(level in ("FAIL", "WARN") for level, _ in issues):
        raise RuntimeError(f"layout issues: {issues}")
    render_preview(fig, str(OUT / "qa" / "claim2_unknown_mean_zero_preview.png"), dpi=180)
    if export:
        export_figure(fig, str(OUT / "figures" / "claim2_unknown_mean_zero"),
                      formats=["png", "pdf", "svg"], dpi=600,
                      size_inches=tuple(fig.get_size_inches()), tight=False,
                      grayscale_preview=False)
    plt.close(fig)
    print(OUT / "figures" / "claim2_unknown_mean_zero")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    main(args.export)
