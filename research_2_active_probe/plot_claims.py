"""Bar and line figures for the three Research-2 propositions.

Only read the current protocol, episodes and training tables. Bootstrap intervals
resample model seeds and workload blocks separately, preserving the crossed design.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parent
COLORS = {"Proposed": "#D55E00", "Point-estimate": "#0072B2",
          "No-chance": "#999999", "No-probe": "#666666",
          "Random-probe": "#CC79A7", "Fixed-VOI-probe": "#009E73",
          "No-probe-K4": "#666666", "Random-probe-K4": "#CC79A7", "Fixed-VOI-probe-K4": "#009E73",
          "Learned-probe-K4": "#D55E00", "GRU-PPO": "#0072B2"}
LABELS = {"Proposed": "Proposed", "Point-estimate": "Point estimate",
          "No-chance": "No screening", "No-probe": "No probe",
          "Random-probe": "Random probe", "Fixed-VOI-probe": "Fixed VOI",
          "No-probe-K4": "No probe K=4", "Random-probe-K4": "Random K=4", "Fixed-VOI-probe-K4": "Fixed VOI K=4",
          "Learned-probe-K4": "Learned K=4", "GRU-PPO": "GRU-PPO"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": "#dddddd", "grid.linewidth": .6,
    "pdf.fonttype": 42, "savefig.dpi": 400,
})


def empirical_cvar(values, alpha):
    """Average exactly the empirical upper (1-alpha) probability mass."""
    ordered = np.sort(np.asarray(values, dtype=float), axis=-1)
    mass = (1 - alpha) * ordered.shape[-1]
    full = int(np.floor(mass))
    fraction = mass - full
    total = ordered[..., -full:].sum(axis=-1) if full else np.zeros(ordered.shape[:-1])
    if fraction > 1e-12:
        total += fraction * ordered[..., -full - 1]
    return total / mass


def estimate(frame, metric, alpha, tail=False, draws=5000):
    values = frame.pivot(index="model_seed", columns="workload_seed", values=metric).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or nonfinite paired data for {metric}")
    n_seed, n_block = values.shape
    rng = np.random.default_rng(20261013)
    seed_idx = rng.integers(n_seed, size=(draws, n_seed, 1))
    block_idx = rng.integers(n_block, size=(draws, 1, n_block))
    sampled = values[seed_idx, block_idx]
    if tail:
        center = empirical_cvar(values, alpha).mean()
        samples = empirical_cvar(sampled, alpha).mean(axis=1)
    else:
        center = values.mean()
        samples = sampled.mean(axis=(1, 2))
    low, high = np.quantile(samples, [.025, .975])
    return float(center), float(low), float(high)


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(directory / f"{name}.png")


def bars(episodes, methods, specs, alpha, directory, name, title, table):
    columns = 3 if len(specs) == 6 else 2
    fig, axes = plt.subplots(2, columns, figsize=(12, 7.1), layout="constrained")
    fig.suptitle(title, fontsize=14)
    for idx, (metric, caption, unit, tail) in enumerate(specs):
        ax = axes.flat[idx]
        stats = [estimate(episodes[episodes.method == method], metric, alpha, tail)
                 for method in methods]
        centers, lows, highs = np.asarray(stats).T
        # Percentile intervals need not straddle a biased nonlinear estimate.
        # Draw interval endpoints independently rather than altering their values.
        x = np.arange(len(methods))
        ax.bar(x, centers, width=.62, color=[COLORS[m] for m in methods])
        ax.vlines(x, lows, highs, color="#333333", lw=1.1)
        ax.hlines(lows, x-.08, x+.08, color="#333333", lw=1.1)
        ax.hlines(highs, x-.08, x+.08, color="#333333", lw=1.1)
        top = max(float(highs.max()), float(centers.max()), .001)
        ax.set_ylim(0, top * 1.24)
        for pos, center, high in zip(x, centers, highs):
            value = f"{center:.1%}" if unit == "percent" else f"{center:.3f}"
            if metric == "probes":
                value = f"{center:.2f}"
            ax.text(pos, max(high, center) + top * .025, value, ha="center", fontsize=9)
        ax.set_xticks(x, [LABELS[m].replace(" ", "\n", 1) for m in methods])
        ax.set_title(f"({chr(97 + idx)}) {caption}", loc="left", pad=9)
        ax.set_ylabel("Rate" if unit == "percent" else unit)
        if unit == "percent":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y")
        for method, (center, low, high) in zip(methods, stats):
            table.append({"figure": name, "method": method,
                          "metric": "CVaR_episode" if tail else metric,
                          "mean": center, "ci_low": low, "ci_high": high})
    save(fig, directory, name)


def risk_training(episodes, training, protocol, directory):
    alpha = protocol["config"]["cvar_alpha"]
    limit = protocol["config"]["cvar_limit"]
    if "risk_reduction" in training:
        selected = protocol["risk_grid"]["selected_reduction"]
        training = training[(training.model != "GRU-CVaR") |
                            np.isclose(training.risk_reduction.fillna(-1), selected)]
    methods = ["GRU-PPO", "Proposed"]
    seeds = sorted(episodes[episodes.method == "Proposed"].model_seed.unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), layout="constrained")
    fig.suptitle("Risk constraint: test feasibility and training activation", fontsize=14)
    for method in methods:
        values = [empirical_cvar(episodes[(episodes.method == method) &
                                        (episodes.model_seed == seed)].V_ep.to_numpy(), alpha)
                  for seed in seeds]
        axes[0].plot(np.arange(len(seeds)), values, marker="o", color=COLORS[method],
                     label=LABELS[method], linewidth=1.7)
    axes[0].axhline(limit, color="#333333", linestyle="--", label=f"Limit = {limit:.2f}")
    axes[0].set_xticks(np.arange(len(seeds)), [str(s) for s in seeds])
    axes[0].set_ylabel(r"CVaR$_{0.8}(V_{ep})$")
    axes[0].set_xlabel("Model seed")
    axes[0].set_title("(a) Test episode tail risk", loc="left")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=9)

    for model, method in [("GRU-PPO", "GRU-PPO"), ("GRU-CVaR", "Proposed")]:
        sub = training[training.model == model]
        pivot = sub.pivot(index="env_steps", columns="model_seed", values="cvar_batch")
        smoothed = pivot.rolling(15, min_periods=1).median()
        axes[1].plot(smoothed.index / 1e6, smoothed.median(axis=1),
                     color=COLORS[method], label=LABELS[method], linewidth=1.5)
    axes[1].axhline(limit, color="#333333", linestyle="--")
    axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("Environment steps (millions)")
    axes[1].set_ylabel("Batch CVaR")
    axes[1].set_title("(b) Training risk (15-update median)", loc="left")
    axes[1].legend(frameon=False, fontsize=9)

    for seed, sub in training[training.model == "GRU-CVaR"].groupby("model_seed"):
        axes[2].plot(sub.env_steps / 1e6, sub.lambda_R, label=str(seed), lw=1.2)
    axes[2].set_xlabel("Environment steps (millions)")
    axes[2].set_ylabel(r"Risk multiplier $\lambda_R$")
    axes[2].set_title("(c) Constraint activation by seed", loc="left")
    axes[2].legend(title="Model seed", frameon=False, fontsize=8, ncol=2)
    for ax in axes:
        ax.grid(alpha=.7)
    save(fig, directory, "research_2_risk_training_lines")


def sensitivity_lines(sensitivity, directory):
    scans = [("visibility", "Base visibility"), ("load_level", "Mean hidden load"),
             ("probe_budget", "Probe budget")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    fig.suptitle("Proposed policy: sensitivity to observation, load and budget", fontsize=14)
    for col, (scan, xlabel) in enumerate(scans):
        frame = sensitivity[sensitivity.scan == scan].copy()
        frame["number"] = pd.to_numeric(frame.value)
        for row, (metric, ylabel) in enumerate([("J0", r"Mean cost $J_0$"),
                                              ("violation_rate", "Violation rate")]):
            ax = axes[row, col]
            seed_means = frame.groupby(["model_seed", "number"])[metric].mean().unstack(0)
            for seed in seed_means:
                ax.plot(seed_means.index, seed_means[seed], color="#D55E00", alpha=.25, lw=.8)
            ax.plot(seed_means.index, seed_means.mean(axis=1), color="#D55E00",
                    marker="o", lw=1.8, label="Mean across model seeds")
            ax.set_title(f"({chr(97 + row*3 + col)}) {xlabel}", loc="left")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_xticks(seed_means.index)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.7)
            if row:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, directory, "research_2_sensitivity_lines")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "publication")
    args = parser.parse_args()
    directory = args.results / "figures" / "claims"
    directory.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(args.results / "research_2_episodes.csv")
    training = pd.read_csv(args.results / "research_2_training.csv")
    sensitivity = pd.read_csv(args.results / "research_2_sensitivity.csv")
    protocol = json.loads((args.results / "research_2_protocol.json").read_text())
    alpha = protocol["config"]["cvar_alpha"]
    table = []
    bars(episodes, ["Point-estimate", "No-chance", "Proposed"], [
        ("misadmission_rate", "Misadmission rate", "percent", False),
        ("violation_rate", "Deadline violation rate", "percent", False),
        ("V_ep", r"Episode CVaR$_{0.8}$", "Normalized risk", True),
        ("J0", "Total cost", r"$J_0$ (lower is better)", False),
        ("reject_rate", "Rejection rate", "percent", False),
        ("censor_rate", "Horizon censoring rate", "percent", False),
    ], alpha, directory, "research_2_claim_1_admission_bars",
         "Claim 1: admission reduces risk at a service cost", table)
    bars(episodes, ["No-probe", "Random-probe", "Fixed-VOI-probe", "Proposed"], [
        ("J0", "Total cost including probing", r"$J_0$ (lower is better)", False),
        ("belief_mae", "Belief estimation error", "MAE (lower is better)", False),
        ("probes", "Probe count per episode", "Number of probes", False),
        ("violation_rate", "Deadline violation rate", "percent", False),
    ], alpha, directory, "research_2_claim_2_probing_bars",
         "Claim 2: probe information and end-to-end outcomes", table)
    matched = ["No-probe-K4", "Random-probe-K4", "Fixed-VOI-probe-K4", "Learned-probe-K4"]
    if all(method in set(episodes.method) for method in matched):
        bars(episodes, matched, [
            ("J0", "Matched-budget total cost", r"$J_0$ (lower is better)", False),
            ("belief_mae", "Matched-budget belief error", "MAE (lower is better)", False),
            ("probes", "Actual probe count", "Number of probes", False),
            ("violation_rate", "Deadline violation rate", "percent", False),
        ], alpha, directory, "research_2_claim_2_matched_budget_bars",
             "Claim 2: matched-budget probe selection", table)
    bars(episodes, ["GRU-PPO", "Proposed"], [
        ("J0", "Total cost", r"$J_0$ (lower is better)", False),
        ("violation_rate", "Deadline violation rate", "percent", False),
        ("V_ep", r"Episode CVaR$_{0.8}$", "Normalized risk", True),
        ("reject_rate", "Rejection rate", "percent", False),
        ("censor_rate", "Horizon censoring rate", "percent", False),
        ("probes", "Probe count per episode", "Number of probes", False),
    ], alpha, directory, "research_2_claim_3_risk_bars",
         "Claim 3: GRU mean-cost control versus GRU-CVaR", table)
    risk_training(episodes, training, protocol, directory)
    sensitivity_lines(sensitivity, directory)
    pd.DataFrame(table).to_csv(directory / "figure_data.csv", index=False)
    seeds = episodes[episodes.method == "Proposed"].model_seed.nunique()
    blocks = episodes[episodes.method == "Proposed"].workload_seed.nunique()
    note = f"""# 研究二本次实验柱状图与折线图

数据来源为上级目录的本次 protocol、episodes、training 和 sensitivity CSV。
本次有 {seeds} 个模型种子，每个种子评价相同的 {blocks} 个 workload block；
共 {seeds * blocks} 个方法内 episode 记录，不能视为同样数量的独立工作负载。

## 柱状图

- `research_2_claim_1_admission_bars`：误纳、违约、episode CVaR、成本、拒绝和删失。
- `research_2_claim_2_probing_bars`：总成本、belief MAE、探测次数和违约。
- `research_2_claim_2_matched_budget_bars`：相同最多四次探测预算下的随机、手工 VOI 和学习选择。
- `research_2_claim_3_risk_bars`：GRU-PPO 与 Proposed 的成本、风险和服务代价。

柱高为跨模型种子和工作负载的均值。episode CVaR 先在每个模型种子的工作负载
上计算，再对种子取平均；它不是任务级 CVaR 或 episode 最大风险的简单均值。
误差线为 5000 次交叉 bootstrap 的 95% 百分位区间，分别重采样模型种子和工作负载；
误差线不表示显著性检验，也不表示策略间配对差值区间。

## 折线图

- `research_2_risk_training_lines`：各模型种子的测试 episode CVaR、训练 CVaR 和风险乘子。
  训练 CVaR 使用每个种子 15 update 的移动中位数后，再取跨种子中位数；风险乘子为原始值。
- `research_2_sensitivity_lines`：Proposed 在可见率、隐藏负载和预算扫描中的成本与违约率。
  粗线为跨种子均值，淡线为各模型种子；这些是单策略敏感性，不能证明相对基线收益。

## 解释限制

探测组的实际探测次数不相同，图2不能隔离探测对象选择的独立作用。准入和固定探测
组是同一个训练策略的执行时干预，未分别重新训练。风险柱状图仅在一个冻结阈值
下比较，不能视为风险—成本前沿扫描。完成时间仍采用现有环境的 horizon 截断口径，
删失任务的最终风险可能被低估。显示的概率是经验结果，不能作为机会约束理论保证。
历史 `research_2_fig_6_holdout_confirmation` 不属于本次训练结果，应另行标注。

PNG 为 400 dpi，PDF 为矢量格式。`figure_data.csv` 保存柱高及区间。
"""
    (directory / "FIGURE_CAPTIONS.md").write_text(note, encoding="utf-8")


if __name__ == "__main__":
    main()
