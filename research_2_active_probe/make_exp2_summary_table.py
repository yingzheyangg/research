# -*- coding: utf-8 -*-
"""生成实验二的论文风格主结果表（Alibaba 测试块）。"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE / "results" / "final_test_decoupled"
OUT = HERE / "results" / "figures" / "chapter4_polished" / "tables"
REGIMES = [
    ("n5_gap2", "R5-2"),
    ("n5_gap3", "R5-3"),
    ("n10_scaled", "R10"),
    ("n20_scaled", "R20"),
]
METHODS = [
    ("H-fastest+random-probe", "匹配基线\n（最快节点+随机探测）", False),
    ("GRU-learned-probe", "GRU（学习探测）", True),
    ("GRU+random-probe", "GRU（随机探测）", True),
    ("GRU+stale-probe", "解耦控制器\n（GRU+覆盖探测）", True),
    ("H-reveal-state", "全状态揭示\n（参考）", False),
]
METRICS = [
    ("ontime_rate_all", "准时率\n(%)", True),
    ("violation_rate_true", "真实违约率\n(%)", False),
    ("reject_rate", "拒绝率\n(%)", False),
]
MAIN_METHODS = [m[0] for m in METHODS[:4]]


def bootstrap_summary(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    index = rng.integers(values.size, size=(2000, values.size))
    boot = values[index].mean(axis=1)
    return float(values.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def load_summary() -> tuple[pd.DataFrame, dict[str, int]]:
    rng = np.random.default_rng(20261023)
    rows = []
    n_windows = {}
    for regime, label in REGIMES:
        source = SOURCE_ROOT / regime / "research_2_decoupled_episodes.csv"
        data = pd.read_csv(source)
        n_windows[label] = int(data.window.nunique())
        for arm, method_label, is_model in METHODS:
            part = data[data.arm.eq(arm)].copy()
            if part.empty:
                raise ValueError(f"Missing arm {arm} in {source}")
            # Model seeds are averaged within each window before bootstrap,
            # matching the registered comparison protocol.
            per_window = part.groupby("window", sort=True)[[m[0] for m in METRICS]].mean()
            for metric, _, _ in METRICS:
                mean, low, high = bootstrap_summary(per_window[metric].to_numpy(), rng)
                rows.append(dict(regime=label, arm=arm, method=method_label,
                                 metric=metric, mean=mean * 100,
                                 ci_low=low * 100, ci_high=high * 100,
                                 n_windows=len(per_window)))
    return pd.DataFrame(rows), n_windows


def format_cell(summary: pd.DataFrame, regime: str, arm: str, metric: str) -> str:
    row = summary[(summary.regime == regime) & (summary.arm == arm) & (summary.metric == metric)].iloc[0]
    return f"{row['mean']:.2f} [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"


def best_arm(summary: pd.DataFrame, regime: str, metric: str) -> str:
    rows = summary[(summary.regime == regime) & (summary.metric == metric) & summary.arm.isin(MAIN_METHODS)]
    return rows.loc[rows["mean"].idxmax() if metric == "ontime_rate_all" else rows["mean"].idxmin(), "arm"]


def write_text(summary: pd.DataFrame, n_windows: dict[str, int]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "表4_实验二主结果_数据.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# 表4-X 实验二 Alibaba 测试块主结果",
        "",
        "单元格为均值 [窗口 bootstrap 95% 区间]，单位为%。模型种子先按窗口平均；"
        "主结果使用登记种子101、198、295。粗体仅表示四个主方法中的均值最优，不表示显著性。",
        "",
        "| 方法 | " + " | ".join(f"{label} 准时率 | {label} 违约率 | {label} 拒绝率" for _, label in REGIMES) + " |",
        "|---|" + "---|" * (3 * len(REGIMES)),
    ]
    for arm, label, _ in METHODS:
        vals = []
        for _, regime_label in REGIMES:
            vals.extend(format_cell(summary, regime_label, arm, metric) for metric, _, _ in METRICS)
        lines.append("| " + label.replace("\n", "<br>") + " | " + " | ".join(vals) + " |")
    lines += [
        "",
        "注：R5-2、R5-3、R10、R20分别包含 " + ", ".join(f"{k}个窗口" for k in n_windows.values()) + "。",
        "准时率的分母为全部到达任务，拒绝和未服务计为不准时；真实违约率的分母为未拒绝任务。",
        "全状态揭示行是信息上限参考，不参与主方法比较。测试块只使用一次；区间只表示窗口抽样不确定性。",
    ]
    (OUT / "表4_实验二主结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw(summary: pd.DataFrame, n_windows: dict[str, int], export: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(13.6, 5.0))
    ax.axis("off")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.86, bottom=0.17)
    fig.text(0.5, 0.965, "表4-X  实验二 Alibaba 测试块主结果", ha="center", va="top",
             fontsize=13, fontproperties=FontProperties(family="Songti SC"))
    fig.text(0.5, 0.925, "均值 [窗口 bootstrap 95% 区间]，单位：%",
             ha="center", va="top", fontsize=9, fontproperties=FontProperties(family="Songti SC"))

    header_top = ["方法"] + [v for _, v in REGIMES for _ in range(3)]
    header_bottom = [""] + [m[1] for _ in REGIMES for m in METRICS]
    table_data = [header_top, header_bottom]
    bold_cells: set[tuple[int, int]] = set()
    for i, (arm, label, _) in enumerate(METHODS, start=2):
        row = [label]
        for _, regime_label in REGIMES:
            for metric, _, _ in METRICS:
                row.append(format_cell(summary, regime_label, arm, metric))
        table_data.append(row)
        for j, (_, regime_label) in enumerate(REGIMES):
            for k, (metric, _, _) in enumerate(METRICS):
                if arm == best_arm(summary, regime_label, metric):
                    bold_cells.add((i, 1 + j * 3 + k))

    col_widths = [0.205] + [0.0663] * (3 * len(REGIMES))
    table = ax.table(cellText=table_data, cellLoc="center", colWidths=col_widths,
                     loc="center", bbox=[0.005, 0.20, 0.99, 0.70])
    table.auto_set_font_size(False)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0.0)
        cell.PAD = 0.12
        cell.get_text().set_fontproperties(FontProperties(family="Songti SC"))
        cell.get_text().set_fontsize(7.4 if r >= 2 else 7.7)
        if r == 0:
            cell.get_text().set_text("")
        if r == 1:
            cell.get_text().set_fontsize(7.1)
        if r == 0 and c == 0:
            cell.get_text().set_text("方法")
        if r >= 2 and c == 0:
            cell.get_text().set_ha("left")
        if r == len(table_data) - 1:
            cell.set_facecolor("#F5F5F5")
            cell.get_text().set_color("#555555")
        if (r, c) in bold_cells:
            cell.get_text().set_fontweight("bold")

    # Group labels and publication-style rules.
    for j, (_, regime_label) in enumerate(REGIMES):
        group_width = sum(col_widths[1 + j * 3:1 + (j + 1) * 3])
        x = 0.005 + col_widths[0] + sum(col_widths[1:1 + j * 3]) + group_width / 2
        ax.text(x, 0.865, regime_label, ha="center", va="center", fontsize=8.7,
                fontproperties=FontProperties(family="Songti SC"), transform=ax.transAxes)
    x0, x1 = 0.005, 0.995
    ax.plot([x0, x1], [0.90, 0.90], color="black", lw=1.0, transform=ax.transAxes, clip_on=False)
    ax.plot([x0, x1], [0.80, 0.80], color="black", lw=0.65, transform=ax.transAxes, clip_on=False)
    ax.plot([x0, x1], [0.20, 0.20], color="black", lw=0.9, transform=ax.transAxes, clip_on=False)
    for j in range(1, len(REGIMES)):
        x = 0.005 + col_widths[0] + sum(col_widths[1:1 + j * 3])
        ax.plot([x, x], [0.20, 0.90], color="#BBBBBB", lw=0.35, transform=ax.transAxes, clip_on=False)

    note = ("注：" + "；".join(f"{label} n={n_windows[label]}窗口" for _, label in REGIMES) +
            "。粗体表示四个主方法中的均值最优，不表示显著性。全状态揭示为参考行，不参与主比较。")
    fig.text(0.015, 0.115, note, ha="left", va="top", fontsize=7.3,
             fontproperties=FontProperties(family="Songti SC"))
    fig.text(0.015, 0.075, "准时率：全部到达任务为分母，拒绝和未服务计为不准时；真实违约率：未拒绝任务为分母。",
             ha="left", va="top", fontsize=7.3, fontproperties=FontProperties(family="Songti SC"))

    base = OUT / "表4_实验二主结果"
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    if export:
        fig.savefig(base.with_suffix(".pdf"), facecolor="white")
        fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    summary, n_windows = load_summary()
    write_text(summary, n_windows)
    draw(summary, n_windows, args.export)
    print("PASS", OUT / "表4_实验二主结果.png")


if __name__ == "__main__":
    main()
