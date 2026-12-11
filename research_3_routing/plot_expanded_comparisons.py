from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).parent / "results/expanded_fixed"
data = pd.read_csv(out / "summary.csv")
scenes = {"regular": "常规", "stress": "压力", "limited": "低可见压力", "abilene": "Abilene 压力"}
metrics = {"ratio_p95": "归一化传输时延 P95", "viol": "传输预算违约率（%）"}
colors = ["#0072B2", "#D55E00", "#008264", "#8052A1"]
plt.rcParams.update({"font.family": "Noto Sans CJK SC", "pdf.fonttype": 42, "font.size": 10})

def estimates(rows, metric):
    scale = 100 if metric == "viol" else 1
    mean = rows["mean"].to_numpy() * scale
    return mean, np.vstack([mean - rows.ci_low * scale, rows.ci_high * scale - mean])

def panels():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    fig.subplots_adjust(left=.075, right=.98, bottom=.22, top=.75, wspace=.25)
    for ax, title in zip(axes, metrics.values()):
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes

def save(fig, axes, title, name):
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.suptitle(title, y=.99, fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.93), ncol=4, frameon=False)
    fig.text(.5,.014,"每个场景 64 个配对种子；误差线为种子均值的点态 95% 自助置信区间。",ha="center",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)

fig, axes = panels()
for ax, metric in zip(axes, metrics):
    for i, (scene, label) in enumerate(scenes.items()):
        rows = data.query("method=='robust' and scenario==@scene and metric==@metric").sort_values("k")
        mean, errors = estimates(rows, metric)
        ax.errorbar(rows.k, mean, yerr=errors, fmt=["o-", "s--", "^:", "D-."][i],
                    color=colors[i], label=label, capsize=2.5, markersize=5)
    ax.set_xticks([1,2,4,6])
    ax.set_xlabel("候选路径数 K")
save(fig, axes, "增加候选路径后，稳健多径的传输表现如何变化？", "path_trends")

fig, axes = panels()
methods = {"sp-robust":"稳健单路径择优","ecmp":"等分多径 ECMP","robust":"稳健多径分流"}
for ax, metric in zip(axes, metrics):
    for i, (method, label) in enumerate(methods.items()):
        rows = data.query("k==4 and method==@method and metric==@metric").set_index("scenario").loc[list(scenes)]
        mean, errors = estimates(rows, metric)
        ax.bar(np.arange(4)+(i-1)*.24, mean, .22, yerr=errors, color=colors[i], label=label,
               hatch=["","//",".."][i], edgecolor="white", error_kw={"lw":.8,"capsize":2})
    ax.set_xticks(np.arange(4), labels=scenes.values(),fontsize=9)
save(fig, axes, "同样的四条候选路径，哪种方法传得更快？", "method_bars")
