# -*- coding: utf-8 -*-
"""第四章（研究二）的图：全部读取已有的实验输出，不训练、不重跑回合。

图中文字为中文，数字与拉丁字母用 Times New Roman，中文用宋体（Songti SC）。区间均为
对评估窗口做配对自助法（2000 次，种子 20261023）的 95% 区间，模型种子先按窗口平均。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "figures" / "chapter4"
REGIMES = ("n5_gap2", "n5_gap3", "n10_scaled", "n20_scaled")
LABELS = {"n5_gap2": "R5-2", "n5_gap3": "R5-3", "n10_scaled": "R10", "n20_scaled": "R20"}
COLOR = {"none": "#BDBDBD", "matched": "#7F7F7F", "learned": "#0072B2", "decoupled": "#D55E00",
         "reveal": "#009E73", "random": "#CC79A7", "stale": "#E69F00", "oracle": "#56B4E9"}
HATCH = {"none": "", "matched": "//", "learned": "", "decoupled": "", "reveal": "xx",
         "random": "..", "stale": "", "oracle": "\\\\"}

plt.rcParams.update({
    "font.family": ["Times New Roman", "Songti SC", "DejaVu Serif"],
    "font.size": 10, "axes.unicode_minus": False, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#E5E5E5", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 100, "savefig.dpi": 300,
    "xtick.direction": "out", "ytick.direction": "out", "hatch.linewidth": 0.6,
})


def read(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def window_means(rows, arm, metric, windows=None):
    table = {}
    for row in rows:
        if row["arm"] == arm:
            table.setdefault(int(row["window"]), []).append(float(row[metric]))
    keys = sorted(table) if windows is None else windows
    return np.array([np.mean(table[w]) for w in keys])


def interval(values, draws=2000):
    """Mean and 95% bootstrap interval of a per-window array."""
    index = np.random.default_rng(20261023).integers(len(values), size=(draws, len(values)))
    boot = values[index].mean(axis=1)
    return float(values.mean()), *[float(x) for x in np.quantile(boot, [0.025, 0.975])]


def episodes(folder, regime):
    return read(RESULTS / folder / regime / "research_2_decoupled_episodes.csv")


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def bars(ax, groups, series, labels, metric_rows, ylabel, scale=100.0, width=0.8):
    """Grouped bars; metric_rows[regime][series] = (mean, low, high)."""
    n = len(series)
    step = width / n
    for k, name in enumerate(series):
        x = np.arange(len(groups)) - width / 2 + step * (k + 0.5)
        mean = np.array([metric_rows[g][name][0] for g in groups]) * scale
        low = np.array([metric_rows[g][name][1] for g in groups]) * scale
        high = np.array([metric_rows[g][name][2] for g in groups]) * scale
        ax.bar(x, mean, step * 0.92, yerr=[mean - low, high - mean], color=COLOR[name],
               edgecolor="black", linewidth=0.6, hatch=HATCH[name], label=labels[name],
               capsize=2, error_kw={"elinewidth": 0.8, "capthick": 0.8})
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([LABELS[g] for g in groups])
    ax.set_ylabel(ylabel)


def fig_information_gap():
    series = ("none", "matched", "decoupled", "reveal")
    arms = {"none": "H-fastest", "matched": "H-fastest+random-probe",
            "decoupled": "GRU+stale-probe", "reveal": "H-reveal-state"}
    labels = {"none": "无探测启发式", "matched": "匹配基线（随机探测）",
              "decoupled": "解耦控制器", "reveal": "揭示状态（上限）"}
    data = {}
    for g in REGIMES:
        rows = episodes("final_test_decoupled", g)
        data[g] = {s: interval(window_means(rows, arms[s], "ontime_rate_all")) for s in series}
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    bars(ax, REGIMES, series, labels, data, "准时率（%）")
    ax.set_ylim(55, 100)
    ax.set_xlabel("设置（测试块，Alibaba trace）")
    ax.legend(ncol=2, loc="upper left")
    save(fig, "fig4_1_信息缺口与探测价值")


def fig_main_result():
    series = ("matched", "learned", "decoupled")
    arms = {"matched": "H-fastest+random-probe", "learned": "GRU-learned-probe",
            "decoupled": "GRU+stale-probe"}
    labels = {"matched": "匹配基线", "learned": "GRU（学到的探测头）", "decoupled": "解耦控制器"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    for ax, metric, ylabel, ylim in ((axes[0], "ontime_rate_all", "准时率（%）", (60, 102)),
                                     (axes[1], "violation_rate_true", "真实违约率（%）", (0, 20))):
        data = {}
        for g in REGIMES:
            rows = episodes("final_test_decoupled", g)
            data[g] = {s: interval(window_means(rows, arms[s], metric)) for s in series}
        bars(ax, REGIMES, series, labels, data, ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlabel("设置（测试块）")
    axes[0].set_title("(a) 准时率", loc="left", fontsize=10)
    axes[1].set_title("(b) 真实违约率", loc="left", fontsize=10)
    axes[0].legend(loc="upper left", ncol=1)
    save(fig, "fig4_2_学到的联合调度器优于匹配基线")

def fig_epsilon_frontier():
    epsilons = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex=False, sharey=False)
    for ax, g in zip(axes.ravel(), REGIMES):
        rows = episodes("final_test_decoupled", g)

        def point(arm):
            return (window_means(rows, arm, "violation_rate_true").mean() * 100,
                    window_means(rows, arm, "ontime_rate_all").mean() * 100)

        curve = np.array([point(f"H-stale-front@eps{e}") for e in epsilons])
        ax.plot(curve[:, 0], curve[:, 1], "-o", color=COLOR["stale"], markersize=4.5,
                linewidth=1.2, label="覆盖探测启发式（ε 扫描）")
        for (x, y), e in zip(curve, epsilons):
            ax.annotate(f"{e:g}", (x, y), textcoords="offset points", xytext=(4, -9), fontsize=7.5,
                        color="#8A5A00")
        marker = {"matched": ("H-fastest+random-probe", "s", "匹配基线（ε=0.1）"),
                  "learned": ("GRU-learned-probe", "^", "GRU（学到的探测头）"),
                  "decoupled": ("GRU+stale-probe", "*", "解耦控制器")}
        for key, (arm, m, label) in marker.items():
            x, y = point(arm)
            ax.scatter([x], [y], marker=m, s=90 if m == "*" else 45, color=COLOR[key],
                       edgecolor="black", linewidth=0.6, zorder=5, label=label)
        ax.set_title(f"({'abcd'[REGIMES.index(g)]}) {LABELS[g]}", loc="left", fontsize=10)
        ax.set_xlabel("真实违约率（%）")
        ax.set_ylabel("准时率（%）")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=4, fontsize=8.5)
    save(fig, "fig4_3_ε前沿与控制器")


def fig_probe_decomposition():
    def deltas(reference, arm, regimes):
        out = {}
        for g in regimes:
            rows = read(RESULTS / "diagnostics" / f"probe_decomposition_{g}"
                        / "research_2_decomposition_paired.csv")
            hit = [r for r in rows if r["arm"] == arm and r["reference"] == reference
                   and r["metric"] == "ontime_rate_all"]
            out[g] = (float(hit[0]["delta"]), float(hit[0]["ci_low"]), float(hit[0]["ci_high"]))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [4, 2]})
    panels = ((axes[0], REGIMES, "GRU+random-probe",
               (("GRU-learned-probe", "learned", "学到的探测头"),
                ("GRU+stalest-probe", "stale", "覆盖规则")), "(a) 全预算探测，相对随机探测"),
              (axes[1], ("n5_gap2", "n5_gap3"), "GRU+random-probe@K7",
               (("GRU-learned-probe", "learned", "学到的探测头"),
                ("GRU+stalest-probe@K7", "stale", "覆盖规则（7 次）")),
               "(b) R5 探测次数匹配（7 次）"))
    for ax, regimes, reference, arms, title in panels:
        width = 0.34
        for k, (arm, key, label) in enumerate(arms):
            d = deltas(reference, arm, regimes)
            x = np.arange(len(regimes)) + (k - 0.5) * width
            mean = np.array([d[g][0] for g in regimes]) * 100
            low = np.array([d[g][1] for g in regimes]) * 100
            high = np.array([d[g][2] for g in regimes]) * 100
            ax.bar(x, mean, width * 0.92, yerr=[mean - low, high - mean], color=COLOR[key],
                   edgecolor="black", linewidth=0.6, label=label, capsize=2,
                   error_kw={"elinewidth": 0.8, "capthick": 0.8})
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(regimes)))
        ax.set_xticklabels([LABELS[g] for g in regimes])
        ax.set_ylabel("准时率差（pp）")
        ax.set_title(title, loc="left", fontsize=10)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.45 * (high - low))
        ax.legend(loc="upper left", ncol=1 if len(regimes) == 2 else 2)
    save(fig, "fig4_4_探测规则分解")

def fig_admission():
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2))
    for ax, g in zip(axes.ravel(), REGIMES):
        rows = read(RESULTS / "diagnostics" / f"admission_current_{g}"
                    / "research_2_admission_summary.csv")
        for controller, ls, mk in (("rule", "-", "o"), ("gru", "--", "s")):
            for family, color, name in (("chance", COLOR["learned"], "机会准入"),
                                        ("point", COLOR["matched"], "点估计准入")):
                sel = sorted((r for r in rows if r["controller"] == controller
                              and r["family"] == family), key=lambda r: float(r["reject_rate"]))
                x = [float(r["reject_rate"]) * 100 for r in sel]
                y = [float(r["violation_rate_true"]) * 100 for r in sel]
                label = f"{name}（{'规则' if controller == 'rule' else 'GRU'}）"
                ax.plot(x, y, ls, marker=mk, color=color, markersize=3.8, linewidth=1.1,
                        label=label)
        ax.set_title(f"({'abcd'[REGIMES.index(g)]}) {LABELS[g]}", loc="left", fontsize=10)
        ax.set_xlabel("拒绝率（%）")
        ax.set_ylabel("真实违约率（%）")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_5_准入方式的违约率与拒绝率")


def fig_calibration():
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), sharey=True)
    for ax, g in zip(axes, REGIMES):
        rows = read(RESULTS / "diagnostics" / f"admission_current_{g}"
                    / "research_2_admission_reliability.csv")
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle=":")
        for controller, color, name in (("rule", COLOR["matched"], "规则"),
                                        ("gru", COLOR["decoupled"], "GRU")):
            sel = [r for r in rows if r["controller"] == controller and r["admission"] == "none"
                   and r["p_low"] != "all"]
            ax.plot([float(r["mean_predicted"]) for r in sel],
                    [float(r["observed_feasible"]) for r in sel], "-o", color=color,
                    markersize=3.8, linewidth=1.1, label=name)
        ax.set_title(f"({'abcd'[REGIMES.index(g)]}) {LABELS[g]}", loc="left", fontsize=10)
        ax.set_xlabel("预测可行概率")
        ax.set_xlim(0.2, 1.02)
        ax.set_ylim(0.1, 1.02)
    axes[0].set_ylabel("实际按时比例")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_6_信念可靠性")

def fig_target_headroom():
    settings = (("n5_gap2_K4", "R5-2，K=4"), ("n5_gap2_K12", "R5-2，K=12"),
                ("n10_gap1_K4", "R10，K=4"), ("n10_gap1_K12", "R10，K=12"))
    arms = (("stale", "stale", "最久未探测"), ("uncertainty", "random", "最大不确定性"),
            ("oracle-error", "oracle", "真值误差最大（启发式 oracle）"))
    rows = read(RESULTS / "diagnostics" / "probe_target_headroom" / "research_2_target_paired.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    width = 0.26
    for k, (arm, key, label) in enumerate(arms):
        vals = []
        for setting, _ in settings:
            hit = [r for r in rows if r["setting"] == setting and r["arm"] == arm
                   and r["reference"] == "random" and r["metric"] == "ontime_rate_all"][0]
            vals.append([float(hit[c]) * 100 for c in ("delta", "ci_low", "ci_high")])
        mean, low, high = np.array(vals).T
        x = np.arange(len(settings)) + (k - 1) * width
        ax.bar(x, mean, width * 0.92, yerr=[mean - low, high - mean], color=COLOR[key],
               edgecolor="black", linewidth=0.6, hatch=HATCH[key], label=label, capsize=2,
               error_kw={"elinewidth": 0.8, "capthick": 0.8})
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(settings)))
    ax.set_xticklabels([name for _, name in settings])
    ax.set_ylabel("相对随机探测的准时率差（pp）")
    ax.set_xlabel("设置（训练块，规则调度器）")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "fig4_7_探测对象余量")


def fig_scale_and_transfer():
    sets = (("Alibaba（测试块）", "final_test_decoupled", REGIMES, "learned", ""),
            ("Azure 零样本迁移", "final_test_azure_zero_shot",
             ("az_n5_gap2", "az_n5_gap3", "az_n10", "az_n20"), "decoupled", ""),
            ("Azure 训练块重训", "final_test_azure_trained", ("az_n10_trained",), "reveal", "//"))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=False)
    for ax, comp, title in ((axes[0], "C1_decoupled_minus_matched", "(a) 解耦控制器减匹配基线（P1）"),
                            (axes[1], "C2_decoupled_minus_learned_probe",
                             "(b) 解耦控制器减自身探测头（P2）")):
        labels = ["R5-2", "R5-3", "R10", "R20"]
        for k, (name, folder, regimes, key, hatch) in enumerate(sets):
            vals = {}
            for g, lab in zip(regimes, labels if len(regimes) == 4 else ["R10"]):
                rows = read(RESULTS / folder / g / "research_2_decoupled_comparisons.csv")
                hit = [r for r in rows if r["comparison"] == comp
                       and r["metric"] == "ontime_rate_all"][0]
                vals[lab] = [float(hit[c]) * 100 for c in ("delta", "ci_low", "ci_high")]
            xs = np.array([labels.index(lab) for lab in vals]) + (k - 1) * 0.27
            mean, low, high = np.array(list(vals.values())).T
            ax.bar(xs, mean, 0.25, yerr=[mean - low, high - mean], color=COLOR[key],
                   edgecolor="black", linewidth=0.6, hatch=hatch, label=name, capsize=2,
                   error_kw={"elinewidth": 0.8, "capthick": 0.8})
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels)
        ax.set_ylabel("准时率差（pp）")
        ax.set_title(title, loc="left", fontsize=10)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.3 * (high - low))
    axes[0].legend(loc="upper right", fontsize=8)
    save(fig, "fig4_8_跨规模与跨trace")


FIGURES = {"1": fig_information_gap, "2": fig_main_result, "3": fig_epsilon_frontier,
           "4": fig_probe_decomposition, "5": fig_admission, "6": fig_calibration,
           "7": fig_target_headroom, "8": fig_scale_and_transfer}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=sorted(FIGURES))
    for key in parser.parse_args().only:
        FIGURES[key]()


if __name__ == "__main__":
    main()
