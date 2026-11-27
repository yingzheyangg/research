# -*- coding: utf-8 -*-
"""将图4-9的现有绘图CSV拆为三张独立图；默认预览，--export 导出正式图。

环境：/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python
"""
from __future__ import annotations

import argparse
import json

import plot_chapter4_polished as base


SPECS = [
    ('n5_gap2', '#0072B2', '-', 'o'),
    ('n5_gap3', '#D55E00', '--', 's'),
    ('n10_scaled', '#009E73', '-.', '^'),
    ('n20_scaled', '#CC79A7', ':', 'D'),
]
METRICS = [
    ('loss', '总训练损失', '总训练损失'),
    ('actor_loss', '策略损失', '策略损失'),
    ('cost_value_loss', '成本价值损失', '成本价值损失（对数刻度）'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    base.EXPORT = args.export
    base.style()
    source = base.OUT / 'data/fig4_9_训练损失变化_data.csv'
    data = base.read(source)
    assert not data.isna().any().any()
    caption = ('四组设置各含原登记模型种子101、198、295；PPO更新1–489。'
               '浅细线为3个种子的原始轨迹；粗线为各种子尾随20次更新滑动平均的算术均值，'
               '前19次使用已有更新；浅色带为3条平滑轨迹的最小值至最大值，不是置信区间。'
               '仅成本价值损失使用对数纵轴。训练损失用于过程诊断，不能直接排名测试性能。')
    for metric, title, ylabel in METRICS:
        subset = data.loc[data.metric.eq(metric)]
        fig, ax = base.plt.subplots(figsize=(6.3, 3.2))
        fig.subplots_adjust(left=.15, right=.97, bottom=.18, top=.78)
        fig._keep_layout = True
        for regime, color, ls, marker in SPECS:
            smoothed = []
            for seed in (101, 198, 295):
                frame = subset.loc[subset.regime.eq(regime) & subset.model_seed.eq(seed)].sort_values('update')
                assert frame['update'].tolist() == list(range(1, 490))
                smooth = frame.rolling_mean_20.to_numpy()
                base.np.testing.assert_allclose(
                    smooth, frame.raw_value.rolling(20, min_periods=1).mean(), rtol=1e-12)
                smoothed.append(smooth)
                ax.plot(frame['update'], frame.raw_value, color=color, lw=.4, alpha=.12, zorder=1)
            smoothed = base.np.stack(smoothed)
            x = frame['update'].to_numpy()
            ax.fill_between(x, smoothed.min(axis=0), smoothed.max(axis=0),
                            color=color, alpha=.09, linewidth=0, zorder=2)
            ax.plot(x, smoothed.mean(axis=0), color=color, ls=ls, marker=marker,
                    markevery=60, ms=3.2, lw=1.25, label=base.LABELS[regime], zorder=3)
        ax.set(xlabel='PPO 更新次数', ylabel=ylabel, title=title, xlim=(0, 500))
        ax.xaxis.set_major_locator(base.MultipleLocator(100))
        ax.grid(axis='y')
        if metric == 'loss':
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(base.MaxNLocator(4))
        elif metric == 'actor_loss':
            ax.axhline(0, color='#555555', lw=.65, zorder=0)
            ax.yaxis.set_major_formatter(base.matplotlib.ticker.FormatStrFormatter('%.3f'))
            ax.yaxis.set_major_locator(base.MaxNLocator(4))
        else:
            assert subset.raw_value.gt(0).all()
            ax.set_yscale('log')
            ax.yaxis.set_minor_formatter(base.matplotlib.ticker.NullFormatter())
        base.legend(fig, ax.get_legend_handles_labels()[0], 4, y=.995)
        base.DATA.extend(subset.to_dict('records'))
        base.save(fig, f'fig4_9_{"abc"[len(base.MANIFEST)]}_{title}', caption,
                  '独立训练损失折线图（原始轨迹＋20更新滑动均值及种子范围）',
                  [str(source.relative_to(base.HERE))])
    (base.OUT / 'audit/reports/fig4_9_split_manifest.json').write_text(
        json.dumps(base.MANIFEST, ensure_ascii=False, indent=2))
    lines = ['# 图4-9拆图', '', caption, '',
             '运行 `plot_fig4_9_split.py` 预览，增加 `--export` 导出600 dpi PNG、PDF及SVG。', '']
    for item in base.MANIFEST:
        name = item['name']
        lines.append(f'- {item["axes"][0]["title"]}：[PNG](../figures/{name}.png) · '
                     f'[PDF](../figures/{name}.pdf) · [SVG](../figures/{name}.svg)')
    (base.OUT / 'docs/fig4_9_拆图说明.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
