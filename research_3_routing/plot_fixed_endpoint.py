from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SKILL = Path('/Users/sienna/.codex/skills/scipilot-figure-skill/scripts')
sys.path.insert(0, str(SKILL))
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import render_preview, audit_layout

DATA = Path(__file__).parent / 'results' / 'fixed_endpoint_kpaths_stress_24.csv'
OUT = DATA.parent / 'fixed_endpoint_kpaths'
OUT.mkdir(exist_ok=True)

def bootstrap_ci(values, n=4000, seed=20261130):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return float(x.mean()), *np.percentile(means, [2.5, 97.5])

setup_style(journal='general', lang='zh')
plt.rcParams.update({
    'font.size': 8.5,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.unicode_minus': False,
})

df = pd.read_csv(DATA)
methods = ['shortest', 'ecmp', 'widest', 'prior-only', 'belief-mean', 'robust', 'oracle']
labels = {
    'shortest': 'Shortest', 'ecmp': 'ECMP', 'widest': 'Widest',
    'prior-only': 'Prior-only', 'belief-mean': 'Belief-mean',
    'robust': 'Robust', 'oracle': 'Oracle'
}
colors = dict(zip(methods, sns.color_palette('colorblind', n_colors=len(methods))))
colors['oracle'] = '#555555'
linestyles = {'shortest': ':', 'ecmp': '--', 'widest': '-.', 'prior-only': '-',
              'belief-mean': '-', 'robust': '-', 'oracle': '--'}
markers = {'shortest': 'v', 'ecmp': 's', 'widest': '^', 'prior-only': 'P',
           'belief-mean': 'o', 'robust': 'D', 'oracle': 'X'}

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
metrics = [('ratio_p95', '归一化传输时延 P95', '(a)'), ('viol', '传输预算违约率', '(b)')]
for ax, (metric, ylabel, panel) in zip(axes, metrics):
    for method in methods:
        means, lows, highs, xs = [], [], [], []
        for k in [1, 2, 4, 6]:
            vals = df[(df.value == k) & (df.method == method)].set_index('seed')[metric].sort_index()
            mean, lo, hi = bootstrap_ci(vals, seed=20261130 + k * 17 + methods.index(method))
            xs.append(k); means.append(mean); lows.append(mean-lo); highs.append(hi-mean)
        z = 2 if method == 'robust' else 1
        ax.errorbar(xs, means, yerr=[lows, highs], color=colors[method],
                    linestyle=linestyles[method], marker=markers[method],
                    linewidth=2.0 if method == 'robust' else 1.1,
                    markersize=4.5 if method == 'robust' else 3.7,
                    capsize=2.2, alpha=0.98 if method == 'robust' else 0.82,
                    label=labels[method], zorder=z)
    ax.set_xticks([1, 2, 4, 6])
    ax.set_xlabel('候选路径数 K')
    ax.set_ylabel(ylabel)
    ax.set_title(panel, loc='left', fontweight='bold')
    ax.grid(axis='y', color='#d9d9d9', linewidth=0.6, alpha=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False, ncol=2, loc='upper right', handlelength=2.4, columnspacing=0.8)
fig.suptitle('固定端点下候选路径数对传输性能的影响', fontsize=11, y=1.02)

# Save through the skill exporter after visual QA.
preview = OUT / '_preview.png'
render_preview(fig, preview)
print('audit:', audit_layout(fig))
export_figure(fig, basename=OUT / 'figure_fixed_endpoint_kpaths', formats=['pdf', 'svg', 'png'],
              size_inches=(7.2, 3.25), dpi=600, grayscale_preview=True)
print(f'wrote {OUT}')
