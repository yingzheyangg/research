"""Draw the updated cross-scenario scheduler comparisons and diagnostic curves."""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.ticker import MaxNLocator

from .plot_chapter4_polished import pd, plt, style
from .plot_scheduler_comparison import save

RESULTS = Path(__file__).resolve().parent / "results"
P90 = "H-p90-finish+coverage"
SCENARIOS = ("R5-2", "R5-3", "R10", "R20")
ARMS = {
    "H-fastest": ("Earliest Finish (No Probe)", "#777777", "o", ":"),
    "H-fastest+random-probe": ("Earliest Finish + Random Probe", "#0072B2", "s", "--"),
    "H-stale-front": ("Earliest Finish + Coverage", "#0072B2", "s", "--"),
    "H-reveal-state": ("Full-State Reference", "#3F8392", "p", ":"),
    "GRU+random-probe": ("GRU-PPO + Random Probe", "#7B5094", "^", "-."),
    "GRU-learned-probe": ("GRU-PPO + Learned Probe", "#7B5094", "^", "-."),
    "GRU+stale-probe": ("GRU-PPO (Ours)", "#D55E00", "D", "-"),
    P90: ("P90 Finish Greedy", "#007F62", "v", "-."),
}
METRICS = {
    "ontime_rate_all": ("准时完成率（%）", "ontime"),
    "violation_rate_true": ("接纳任务违约率（%）", "violation"),
    "reject_rate": ("任务拒绝率（%）", "rejection"),
}


def dataset_cases(dataset):
    if dataset in ("final_test_azure_trained", "azure_trained_validation"):
        return (("az_n10_trained", "R10"),)
    if "azure" in dataset:
        return tuple(zip(("az_n5_gap2", "az_n5_gap3", "az_n10", "az_n20"), SCENARIOS))
    return tuple(zip(("n5_gap2", "n5_gap3", "n10_scaled", "n20_scaled"), SCENARIOS))


def figure(ylabel, xlabel, title=None):
    style()
    fig, ax = plt.subplots(figsize=(6.25, 3.55))
    fig.subplots_adjust(left=.13, right=.97, bottom=.18, top=.73)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=8)
    ax.grid(axis="y")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    return fig, ax


def legend(fig, ax, ncol=2):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(.5, .98),
               columnspacing=1.15, handlelength=1.8)


def scene_figures(root, data, dataset, file, arms, export, metrics=METRICS):
    cases = dataset_cases(dataset)
    parts = []
    for regime, scene in cases:
        old = pd.read_csv(RESULTS / dataset / regime / "research_2_decoupled_episodes.csv")
        new = data[(data.dataset == dataset) & (data.regime == regime) & (data.epsilon == .1)]
        rows = pd.concat([old, new], ignore_index=True)
        selected = rows[rows.arm.isin(arms)].groupby(["arm", "window"])[list(METRICS)].mean()
        selected = selected.groupby("arm").mean().assign(scene=scene).reset_index()
        if set(selected.arm) != set(arms):
            raise ValueError(f"Missing methods for {dataset}/{regime}")
        parts.append(selected)
    values = pd.concat(parts, ignore_index=True)
    values.to_csv(root / f"{file}_data.csv", index=False)
    for metric in metrics:
        ylabel, name = METRICS[metric]
        fig, ax = figure(ylabel, "预定义实验场景", "Azure R10 重新训练" if len(cases) == 1 else None)
        if len(cases) == 1:
            fig.subplots_adjust(left=.38, bottom=.19, top=.82)
        for position, arm in enumerate(arms):
            label, color, marker, _ = ARMS[arm]
            part = values[values.arm == arm]
            if len(cases) == 1:
                ax.plot(part[metric]*100, [position], color=color, marker=marker, linestyle="none", ms=6)
            else:
                ax.plot(part.scene, part[metric]*100, color=color, marker=marker,
                        linestyle="none", ms=6, label=label)
        if len(cases) == 1:
            ax.set_ylabel("")
            ax.set_xlabel(ylabel)
            ax.set_xlim(left=0)
            ax.set_yticks(range(len(arms)), [ARMS[arm][0] for arm in arms])
            ax.set_ylim(len(arms)-.5, -.5)
            ax.grid(axis="x")
        else:
            ax.set_ylim(bottom=0)
            legend(fig, ax)
        save(fig, root / f"{file}_{name}", export)


def risk_curves(root, data, export):
    names = ("H-stale-front", P90, "GRU+stale-probe")
    for regime, label in dataset_cases("final_test_decoupled"):
        part = data[(data.regime == regime) & data.dataset.eq("final_test_decoupled")]
        fig, ax = figure("准时完成率（%）", "接纳任务违约率（%）", label)
        for arm in names:
            text, color, marker, dashed = ARMS[arm]
            rows = part[part.arm == arm].sort_values("epsilon")
            ax.plot(rows.violation_rate_true*100, rows.ontime_rate_all*100,
                    label=text, color=color, marker=marker, ms=5,
                    linestyle=dashed if len(rows) > 1 else "none")
        legend(fig, ax)
        save(fig, root / f"alibaba_epsilon_{regime}", export)


def diagnostics(root, export):
    for folder in sorted((root / "visibility").iterdir()):
        data = pd.read_csv(folder / "summary.csv")
        for metric, ylabel in (("ontime_rate_all", "准时完成率（%）"),
                               ("violation_rate_true", "接纳任务违约率（%）")):
            fig, ax = figure(ylabel, "基础观测可见率（%）")
            for arm, label, color, marker, dashed in (
                ("base", "Earliest Finish (No Probe)", "#777777", "o", ":"),
                ("probe-random-actual", "Earliest Finish + Random Probe", "#0072B2", "s", "--"),
                ("p90-base", "P90 Finish (No Probe)", "#A06B16", "^", "-."),
                ("p90-probe-random-actual", "P90 Finish + Random Probe", "#007F62", "v", "-"),
            ):
                rows = data[data.arm == arm].sort_values("visibility")
                ax.plot(rows.visibility*100, rows[metric]*100, label=label, color=color,
                        marker=marker, linestyle=dashed)
            legend(fig, ax)
            save(fig, folder / f"visibility_{metric}", export)
    for folder in sorted((root / "admission").iterdir()):
        data = pd.read_csv(folder / "summary.csv")
        for mode in ("current", "calibrated"):
            fig, ax = figure("接纳任务违约率（%）", "任务拒绝率（%）",
                             "机会准入" if mode == "current" else "经校准的机会准入")
            for controller, label, color, marker in (
                ("rule", "Earliest Predicted Finish", "#0072B2", "s"),
                ("p90", "P90 Finish Greedy", "#007F62", "v"),
                ("gru", "GRU-PPO", "#D55E00", "D"),
            ):
                rows = data[(data.controller == controller) & (data["mode"] == mode)
                            & data.family.eq("chance")].sort_values("value")
                ax.plot(rows.reject_rate*100, rows.violation_rate_true*100,
                        label=label, marker=marker, color=color, lw=1)
            legend(fig, ax)
            save(fig, folder / f"admission_{mode}", export)


def rule_figures(root, export):
    for folder in sorted(root.glob("heuristic_frontier_*")):
        original = pd.read_csv(RESULTS / "diagnostics" / folder.name / "research_2_frontier_episodes.csv")
        new = pd.read_csv(folder / "p90_episodes.csv")
        data = pd.concat([original[original.arm == "H-stale-front"], new], ignore_index=True)
        for block in ("tune", "eval"):
            rows = data[data.block == block]
            fig, ax = figure("准时完成率（%）", "机会准入阈值 ε",
                             "训练块" if block == "tune" else "验证块")
            for arm in ("H-stale-front", P90):
                label, color, marker, line = ARMS[arm]
                values = rows[rows.arm == arm].groupby("epsilon").ontime_rate_all.mean()
                ax.plot(values.index, values*100, label=label, color=color, marker=marker,
                        linestyle=line)
            legend(fig, ax)
            save(fig, folder / f"frontier_{block}", export)

    for folder in sorted(root.glob("node_headroom_*")) + [root / "final_test_n5"]:
        data = pd.read_csv(folder / "summary.csv")
        labels = {"H-fastest+random-probe": ("Earliest Finish + Random Probe", "#0072B2", "s"),
                  "H-p90-finish+random": ("P90 Finish + Random Probe", "#007F62", "v"),
                  "H-probe-then-place-k2+ahead": ("Probe Then Place", "#7B5094", "^"),
                  "GRU-PPO": ("GRU-PPO", "#D55E00", "D")}
        fig, ax = figure("准时完成率（%）", "预定义到达场景")
        for arm, (label, color, marker) in labels.items():
            rows = data[data.arm == arm]
            if not rows.empty:
                ax.plot(rows.setting, rows.ontime_rate_all*100, color=color, marker=marker,
                        linestyle="none", ms=5, label=label)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(bottom=0)
        legend(fig, ax)
        save(fig, folder / "placement_comparison", export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--rules", action="store_true")
    args = parser.parse_args()
    if args.diagnostics:
        diagnostics(args.root, args.export)
        return
    if args.rules:
        rule_figures(args.root / "rules", args.export)
        return
    main_arms = ("H-fastest", "H-fastest+random-probe", "GRU+random-probe",
                 P90, "GRU+stale-probe")
    registered_arms = ("H-fastest+random-probe", "GRU-learned-probe", P90, "GRU+stale-probe")
    for family in ("alibaba", "azure"):
        root = args.root / family
        data = pd.read_csv(root / "p90_episodes.csv")
        for dataset in data.dataset.unique():
            scene_figures(root, data, dataset, dataset,
                          main_arms if family == "alibaba" else registered_arms, args.export)
        if family == "alibaba":
            scene_figures(root, data, "final_test_decoupled", "alibaba_registered_methods",
                          registered_arms, args.export)
            gap_arms = ("H-fastest", "H-fastest+random-probe", P90,
                        "GRU+stale-probe", "H-reveal-state")
            scene_figures(root, data, "final_test_decoupled", "alibaba_information_gap",
                          gap_arms, args.export, ("ontime_rate_all",))
            risk_curves(root, pd.read_csv(root / "frontier.csv"), args.export)


if __name__ == "__main__":
    main()
