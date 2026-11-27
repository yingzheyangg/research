"""Plot the newly replayed supplementary experiments for Research 2."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SKILL = Path(os.environ.get(
    "SCIPILOT_SCRIPTS_DIR",
    str(Path.home() / ".codex/skills/scipilot-figure-skill/scripts"),
))
sys.path.insert(0, str(SKILL))
from setup_style import setup_style
from visual_qa import audit_layout, render_preview
from export_figure import export_figure


OUT = HERE / "results" / "figures" / "supplement_20261124"
VIS_DIR = HERE / "results" / "diagnostics" / "supplement_visibility_scan_20261124"
PROBE_DIR = HERE / "results" / "diagnostics" / "supplement_probe_decomposition_n10_20261124"
VISIBILITIES = [0.1, 0.2, 0.4, 0.6, 1.0]
COLORS = {
    "base": "#6B6B6B",
    "probe-random-actual": "#0072B2",
    "probe-voi-actual": "#D55E00",
    "probe-random-ideal": "#009E73",
    "reveal-state+queue": "#7B3294",
    "GRU+stalest-probe": "#D55E00",
    "GRU-learned-probe": "#0072B2",
}


def configure() -> None:
    setup_style(journal="general", lang="zh", serif_for_zh=True, constrained_layout=False)
    plt.rcParams.update({
        "font.family": ["Times New Roman", "Songti SC"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E5E5E5",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 100,
        "savefig.dpi": 600,
        "savefig.bbox": None,
    })


def prepare_output() -> None:
    for name in ("figures", "data", "docs", "audit", "audit/previews", "audit/grayscale", "audit/layout"):
        (OUT / name).mkdir(parents=True, exist_ok=True)


def finish(fig: plt.Figure, name: str, caption: str, data: pd.DataFrame) -> None:
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.16, top=0.82, wspace=0.28)
    fig.canvas.draw()
    issues = audit_layout(fig)
    render_preview(fig, str(OUT / "audit" / "previews" / f"{name}_preview.png"), dpi=150)
    (OUT / "audit" / "layout" / f"{name}_layout.json").write_text(
        json.dumps(issues, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if issues:
        raise RuntimeError(f"Layout audit failed for {name}: {issues}")
    data.to_csv(OUT / "data" / f"{name}_data.csv", index=False)
    export_figure(
        fig,
        str(OUT / "figures" / name),
        formats=["pdf", "svg", "png"],
        size_inches=tuple(fig.get_size_inches()),
        dpi=600,
        tight=False,
        grayscale_preview=False,
    )
    plt.close(fig)
    (OUT / "docs" / f"{name}.md").write_text(
        f"# {name}\n\n{caption}\n\n数据文件：`data/{name}_data.csv`。\n",
        encoding="utf-8",
    )
    print(f"PASS {name}")


def visibility_figure() -> None:
    summary = pd.read_csv(VIS_DIR / "research_2_visibility_summary.csv")
    paired = pd.read_csv(VIS_DIR / "research_2_visibility_paired.csv")
    arms = [
        ("base", "无探测"),
        ("probe-random-actual", "实际随机探测"),
        ("probe-voi-actual", "实际VOI探测"),
        ("probe-random-ideal", "理想随机探测"),
        ("reveal-state+queue", "揭示状态与队列"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.9))
    ax = axes[0]
    rows = []
    for arm, label in arms:
        sub = summary[summary.arm == arm].sort_values("visibility")
        ax.plot(
            sub.visibility,
            sub.ontime_rate_all * 100,
            marker="o",
            markersize=4.5,
            linewidth=1.2,
            color=COLORS[arm],
            label=label,
        )
        rows.extend(sub.assign(metric="ontime_rate_all", label=label).to_dict("records"))
    ax.set_xlabel("基础可见率")
    ax.set_ylabel("全到达任务准时完成率（%）")
    ax.set_xlim(0.05, 1.05)
    ax.set_ylim(55, 100)
    ax.set_xticks(VISIBILITIES)
    ax.set_xticklabels(["0.1", "0.2", "0.4", "0.6", "1.0"])
    ax.set_title("可见率敏感性")
    ax.legend(loc="lower right", ncol=1, handlelength=1.8)

    ax = axes[1]
    compare_arms = [
        ("probe-random-actual", "实际随机探测"),
        ("probe-voi-actual", "实际VOI探测"),
        ("probe-random-ideal", "理想随机探测"),
    ]
    for arm, label in compare_arms:
        sub = paired[(paired.arm == arm) & (paired.metric == "J0_service")].sort_values("visibility")
        x = sub.visibility.to_numpy()
        y = sub.delta_vs_base.to_numpy()
        lo = y - sub.ci_low.to_numpy()
        hi = sub.ci_high.to_numpy() - y
        ax.errorbar(
            x,
            y,
            yerr=[lo, hi],
            marker="o",
            markersize=4.5,
            linewidth=1.1,
            capsize=2.2,
            color=COLORS[arm],
            label=label,
        )
        rows.extend(sub.assign(metric="delta_J0_service_vs_base", label=label).to_dict("records"))
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("基础可见率")
    ax.set_ylabel("相对无探测的 J0 差值")
    ax.set_xlim(0.05, 1.05)
    ax.set_xticks(VISIBILITIES)
    ax.set_xticklabels(["0.1", "0.2", "0.4", "0.6", "1.0"])
    ax.set_title("探测带来的成本变化")
    ax.legend(loc="best", handlelength=1.8)
    finish(
        fig,
        "supp4_3_可见率敏感性_20261124",
        "训练块上的探索性补充实验。固定 R10 任务负载，仅改变基础可见率。左图为启发式策略的准时完成率，右图为相对无探测策略的服务成本 J0 差值，误差线为窗口配对 bootstrap 95% 区间。该实验用于检验感知质量变化，不作为主命题的独立确认。",
        pd.DataFrame(rows),
    )


def probe_figure() -> None:
    paired = pd.read_csv(PROBE_DIR / "research_2_decomposition_paired.csv")
    sub = paired[
        (paired.reference == "GRU+random-probe")
        & (paired.arm.isin(["GRU+stalest-probe", "GRU-learned-probe"]))
        & (paired.metric.isin(["ontime_rate_all", "violation_rate_true"]))
    ].copy()
    labels = {
        "GRU+stalest-probe": "覆盖探测 − 随机探测",
        "GRU-learned-probe": "学习探测 − 随机探测",
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.6), sharey=True)
    data_rows = []
    for ax, metric, ylabel, scale in [
        (axes[0], "ontime_rate_all", "准时完成率差值（百分点）", 100),
        (axes[1], "violation_rate_true", "违约率差值（百分点）", 100),
    ]:
        local = sub[sub.metric == metric]
        for y, arm in enumerate(["GRU+stalest-probe", "GRU-learned-probe"]):
            row = local[local.arm == arm].iloc[0]
            mean = row.delta * scale
            low = row.ci_low * scale
            high = row.ci_high * scale
            ax.hlines(y, low, high, color=COLORS[arm], linewidth=2.0)
            ax.plot([low, high], [y, y], "|", color=COLORS[arm], markersize=6, markeredgewidth=0.8)
            ax.plot(mean, y, "D", color=COLORS[arm], markersize=5, markeredgecolor="white", markeredgewidth=0.4)
            data_rows.append({"metric": metric, "arm": arm, "label": labels[arm], "mean": mean, "ci_low": low, "ci_high": high, "n_windows": row.n_windows})
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_yticks([0, 1], [labels["GRU+stalest-probe"], labels["GRU-learned-probe"]])
        ax.set_xlabel(ylabel)
        ax.grid(axis="x")
        ax.set_title("准时完成率" if metric == "ontime_rate_all" else "真实违约率")
    axes[0].set_xlim(-2.0, 3.0)
    axes[1].set_xlim(-3.0, 2.0)
    finish(
        fig,
        "supp4_4_探测规则消融_20261124",
        "R10 验证窗口上的探索性探测规则消融。固定同一训练好的 GRU 调度器，仅替换探测规则。点为相对随机探测的窗口配对均值差，横线为 95% bootstrap 区间，n=118 个窗口。覆盖规则的准时率点估计高于随机探测约 1.2 个百分点，但区间接近跨零。学习探测与随机探测基本无差异。",
        pd.DataFrame(data_rows),
    )


def main() -> None:
    configure()
    prepare_output()
    visibility_figure()
    probe_figure()


if __name__ == "__main__":
    main()
