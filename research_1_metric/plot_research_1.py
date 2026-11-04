"""研究一试验结果作图：读 results/archive/pilot/*.csv，输出归档图形。

    research_1_metric/.venv-plot/bin/python research_1_metric/plot_research_1.py

图与实验一一对应：
  fig_a_refspace     参考空间冻结 -> 跨主体/跨时刻得分漂移与秩反转
  fig_b_missing      非公开节点记为 \\bot vs 0/均值填充（按公开比例扫描）
  fig_c_weighting    赋权方案比较（两档指标离散度）
  fig_c_cond_vs_global  全局平均能力排序 vs 需求条件排序：换尺子即换结论
  fig_c_alpha        组合系数 alpha 的分布：角点塌缩与标定后的修复
  fig_c_alpha_curve  决策质量随 alpha 的变化，以及逐单元最优 alpha 的分散程度
  fig_d_matching     需求锚定非对称匹配、beta 扫描与资源占用权衡
  fig_d_sequence     连续任务到达下的等待、吞吐与容量占用
  fig_e_complexity   样本规模收敛性与拟合耗时
  fig_e_noise_sensitivity  测量噪声/量化与 TOPSIS 距离权重敏感性
  fig_f_recovery     维度配比的可恢复性：目标配比随需求分布移动，客观赋权却不动
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results', 'archive', 'pilot')
FIGS = os.path.join(RES, 'figures')

plt.rcParams.update({
    # PingFang / Arial Unicode 同时具备中日韩字形与 U+2212 减号；
    # Hiragino Sans GB、Songti SC 缺 U+2212，会把对数轴指数的负号画成空框。
    'font.sans-serif': ['Arial Unicode MS', 'PingFang HK', 'Heiti TC'],
    'mathtext.fontset': 'dejavusans',
    'axes.unicode_minus': True,
    'figure.dpi': 160,
    'savefig.bbox': 'tight',
    'font.size': 9,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

C_MAIN = '#c2352b'      # 本文方法
C_OTHER = '#4477aa'     # 对照
C_THIRD = '#88ccee'


def load(name):
    path = os.path.join(RES, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def pick_weight(df, wname='game_dq'):
    """实验 B/D 现在按赋权口径各跑一遍，作图只取第三章拟采用的那一档。

    旧结果文件没有 weight 列，此时原样返回，保证图能照旧画出来。
    """
    if df is None or 'weight' not in df.columns:
        return df
    sub = df.loc[df['weight'] == wname]
    return sub if len(sub) else df


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    path = os.path.join(FIGS, name)
    fig.savefig(path)
    plt.close(fig)
    print('FIG ->', path)


def mean_ci(series):
    """均值与 95% 正态近似置信半径。"""
    v = np.asarray(series, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    if v.size < 2:
        return float(v[0]), 0.0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(v.size))


def bars(ax, labels, vals, errs, highlight=(), ylabel='', title='', logy=False):
    """条形图：highlight 中的 arm 用主色标出（本文方法）。"""
    x = np.arange(len(labels))
    cols = [C_MAIN if l in highlight else C_OTHER for l in labels]
    ax.bar(x, vals, yerr=errs, color=cols, capsize=2.5, width=0.68,
           error_kw=dict(lw=0.8, ecolor='0.3'))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logy:
        ax.set_yscale('log')


def arm_table(df, metric, order=None):
    # Scenario cells within a trial are repeated measurements, not independent
    # replicates. Aggregate them before plotting uncertainty for trial-based data.
    if 'trial' in df.columns and 'arm' in df.columns:
        grouped = (df.groupby(['trial', 'arm'], as_index=False, sort=False)[metric]
                     .mean())
    else:
        grouped = df
    arms = order or list(dict.fromkeys(df['arm']))
    arms = [a for a in arms if a in set(df['arm'])]
    out = [(a,) + mean_ci(grouped.loc[grouped['arm'] == a, metric]) for a in arms]
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]


# --------------------------------------------------------------------------
# 图 A：冻结参考空间的可比性
# --------------------------------------------------------------------------
A_ORDER = ['proposed-shared', 'proposed-eng', 'proposed-quant',
           'frozen-bounds+dyn-ideal', 'classic-snapshot',
           'dq-shared', 'dq-per-subject']
A_MAIN = ('proposed-shared', 'dq-shared')
FLOOR = 1e-4      # 对数轴上 0 的显示位置（0 漂移本身就是本文的结论）


def fig_a(df):
    """第四栏是组合系数的跨主体离散度：alpha 也必须平台级冻结，否则可比性白冻。

    固定归一化边界与冻结理想点只管住了 z 与 v^\\pm；alpha 由训练样本定，
    各主体自己标定就会各得一个 alpha，得分因此重新变得不可比。
    """
    panels = [
        ('drift_subj_max', '跨主体最大得分差 $\\max|s_i^{(u)}-s_i^{(u\')}|$'),
        ('drift_time_max', '跨时刻最大得分差（状态未变节点）'),
        ('reversal_subj', '跨主体秩反转率'),
        ('alpha_spread', '组合系数跨主体极差 $\\max\\alpha_E-\\min\\alpha_E$'),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6))
    for ax, (metric, title) in zip(axes, panels):
        labels, vals, errs = arm_table(df, metric, A_ORDER)
        keep = [i for i, v in enumerate(vals) if np.isfinite(v)]
        labels = [labels[i] for i in keep]
        vals = [vals[i] for i in keep]
        errs = [errs[i] for i in keep]
        vals_p = [max(v, FLOOR) for v in vals]
        bars(ax, labels, vals_p, errs, highlight=A_MAIN, title=title, logy=True)
        ax.set_ylim(FLOOR * 0.7, max(max(vals_p) * 3, FLOOR * 10))
        for i, v in enumerate(vals):
            if v <= 0:
                ax.text(i, FLOOR, ' 0 ', ha='center', va='bottom',
                        fontsize=8, color=C_MAIN)
    axes[0].set_ylabel('均值（对数轴，越小越好）')
    fig.suptitle('实验 A：共享冻结参考包保证跨主体、跨时刻得分可比（固定边界、理想点与 $\\alpha$）', y=1.03)
    save(fig, 'research_1_fig_a_refspace.png')


# --------------------------------------------------------------------------
# 图 B：非公开节点记为 \bot 还是 0
# --------------------------------------------------------------------------
B_LABEL = {'exclude': '$\\bot$（本文：从 $\\mathcal{K}^\\circ$ 剔除）',
           'zero_fill': '填 0（最劣水平）',
           'mean_impute': '填样本均值（与 $\\bot$ 数学等价，虚线）'}
B_COLOR = {'exclude': C_MAIN, 'zero_fill': C_OTHER, 'mean_impute': C_THIRD}
# 均值填充在熵权与 CRITIC 下给出与 \bot 剔除完全相同的权重，两条曲线必然重合；
# 先画它并用虚线+空心点，最后画 \bot，使重合关系在图上可见而不是被覆盖。
B_STYLE = {'exclude': dict(ls='-', marker='o', mfc=None, zorder=3),
           'zero_fill': dict(ls='-', marker='o', mfc=None, zorder=2),
           'mean_impute': dict(ls='--', marker='s', mfc='none', zorder=1)}
B_ORDER = ('mean_impute', 'zero_fill', 'exclude')


def fig_b(df):
    panels = [('rho_cond_s', '条件 Spearman $\\rho$（逐请求，越大越好）'),
              ('ndcg5_cond', '条件 NDCG@5（逐请求，越大越好）'),
              ('top5_cond', '条件 Top-5 重合率（逐请求，越大越好）'),
              ('rho_truth', '全局 Spearman $\\rho$ vs 平均通用算力'),
              ('cr', '竞争比 $T_{\\rm sel}/T_{\\rm best}$（越小越好）'),
              ('w_l1_vs_exclude', '权重畸变 $\\|w-w^{\\bot}\\|_1$（越小越好）')]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    ratios = sorted(df['ratio'].unique())
    for ax, (metric, title) in zip(axes.ravel(), panels):
        for arm in B_ORDER:
            m, e = [], []
            for pi in ratios:
                mu, ci = mean_ci(df.loc[(df['arm'] == arm) & (df['ratio'] == pi), metric])
                m.append(mu)
                e.append(ci)
            ax.errorbar(ratios, m, yerr=e, ms=4.5, capsize=2.5, lw=1.4,
                        color=B_COLOR[arm], label=B_LABEL[arm], **B_STYLE[arm])
        ax.set_xlabel('公开节点比例 $\\pi$')
        ax.set_title(title, fontsize=8.5)
    for r in (0, 1):
        axes[r][0].set_ylabel('均值')
    h, l = axes[0][0].get_legend_handles_labels()
    order = [l.index(B_LABEL[a]) for a in ('exclude', 'zero_fill', 'mean_impute')]
    axes[0][0].legend([h[i] for i in order], [l[i] for i in order],
                      fontsize=7.5, loc='best')
    fig.suptitle('实验 B：非公开节点记为 $\\bot$ 而非 0'
                 '（均值填充在本统计量下与排除等价；全局指标仅作语义诊断）', y=1.0)
    fig.tight_layout()
    save(fig, 'research_1_fig_b_missing.png')


# --------------------------------------------------------------------------
# 图 C：赋权方案比较
# --------------------------------------------------------------------------
C_ORDER = ['game_dq', 'game', 'game3', 'game_norm', 'mean_combine', 'entropy',
           'critic', 'hier_game', 'subjective', 'equal']
C_MAINARM = ('game', 'game_dq')
SIGMA_LABEL = {'uniform': '离散度齐一档 (uniform)', 'fleet': '同代机群档 (fleet)'}


def fig_c(df):
    profs = [p for p in ('uniform', 'fleet') if p in set(df['sigma'])]
    metrics = [('rho_cond_s', '条件 Spearman $\\rho$（逐请求，越大越好）', False),
               ('ndcg5_cond', '条件 NDCG@5（逐请求，越大越好）', False),
               ('cr', '竞争比（越小越好）', False),
               ('w_weak', '落在近乎不可区分指标上的权重（越小越好）', False)]
    fig, axes = plt.subplots(len(metrics), len(profs),
                             figsize=(4.6 * len(profs), 2.9 * len(metrics)),
                             squeeze=False)
    for r, (metric, title, logy) in enumerate(metrics):
        for c, prof in enumerate(profs):
            ax = axes[r][c]
            sub = df[df['sigma'] == prof]
            labels, vals, errs = arm_table(sub, metric, C_ORDER)
            bars(ax, labels, vals, errs, highlight=C_MAINARM, logy=logy)
            if r == 0:
                ax.set_title('%s\n%s' % (SIGMA_LABEL[prof], title), fontsize=9)
            else:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel('均值')
    fig.suptitle('实验 C：客观赋权比较与一次博弈组合的角点退化', y=1.004)
    fig.tight_layout()
    save(fig, 'research_1_fig_c_weighting.png')


def fig_c_cond(df):
    """同一批得分，用两把不同的尺子量：全局平均能力排序 vs 需求条件排序。"""
    profs = [p for p in ('uniform', 'fleet') if p in set(df['sigma'])]
    fig, axes = plt.subplots(1, len(profs), figsize=(5.2 * len(profs), 3.5),
                             squeeze=False)
    for c, prof in enumerate(profs):
        ax = axes[0][c]
        sub = df[df['sigma'] == prof]
        labels, g_v, g_e = arm_table(sub, 'rho_truth', C_ORDER)
        _, c_v, c_e = arm_table(sub, 'rho_cond_s', C_ORDER)
        x = np.arange(len(labels))
        ax.bar(x - 0.20, g_v, yerr=g_e, width=0.38, color=C_OTHER, capsize=2,
               error_kw=dict(lw=0.8, ecolor='0.3'), label='全局 $\\rho$ vs 平均通用算力')
        ax.bar(x + 0.20, c_v, yerr=c_e, width=0.38, color=C_MAIN, capsize=2,
               error_kw=dict(lw=0.8, ecolor='0.3'), label='条件 $\\rho$（逐请求候选集内）')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha='right')
        ax.set_title(SIGMA_LABEL[prof], fontsize=9)
        if c == 0:
            ax.set_ylabel('Spearman $\\rho$ 均值')
            ax.legend(fontsize=7.5, loc='lower left')
    fig.suptitle('实验 C：评价目标决定结论：全局能力排序与需求条件排序并不等价', y=1.02)
    fig.tight_layout()
    save(fig, 'research_1_fig_c_cond_vs_global.png')


def fig_c_alpha(df):
    """组合系数 alpha 的分布：报告原式角点塌缩与历史记录标定结果。"""
    profs = [p for p in ('uniform', 'fleet') if p in set(df['sigma'])]
    fig, axes = plt.subplots(1, len(profs), figsize=(4.4 * len(profs), 3.1),
                             squeeze=False)
    for c, prof in enumerate(profs):
        ax = axes[0][c]
        for arm, col, lab in (('game', C_MAIN, 'game（第三章式 (3.x) 原式）'),
                              ('game3', C_THIRD, 'game3（三方博弈）'),
                              ('game_norm', C_OTHER, 'game_norm（基权重先单位化）')):
            v = df.loc[(df['sigma'] == prof) & (df['arm'] == arm), 'alpha_E'].to_numpy()
            v = v[np.isfinite(v)]
            if v.size:
                ax.hist(v, bins=np.linspace(0, 1, 26), alpha=0.6, color=col, label=lab)
        ax.set_xlabel(r'$\alpha_{\rm E}$（熵权在组合中的系数）')
        ax.set_ylabel('场景单元计数')
        ax.set_title(SIGMA_LABEL[prof], fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(r'实验 C：原始博弈组合的角点退化与历史标定扩展', y=1.02)
    fig.tight_layout()
    save(fig, 'research_1_fig_c_alpha.png')


def fig_c_alpha_curve(curve, df):
    """alpha 的决策质量曲线与逐单元最优 alpha 的分布。

    上排回答"固定的 alpha 有没有用"：整条曲线在 alpha=1 处最高，因此任何**固定**的
    内部 alpha 都不如纯熵权；而逐单元标定所达到的水平高于整条曲线，说明增益只能来自
    随场景变化的 alpha。下排回答"变化在哪里"：最优 alpha 基本落在两个角点上，
    区别在于**落哪个角点由场景决定**，而第三章原式恒定落在同一个角点。
    """
    profs = [p for p in ('uniform', 'fleet') if p in set(curve['sigma'])]
    fig, axes = plt.subplots(2, len(profs), figsize=(4.8 * len(profs), 6.0),
                            squeeze=False)
    for c, prof in enumerate(profs):
        sub = curve[curve['sigma'] == prof].groupby('alpha')[
            ['ndcg5_cal', 'ndcg5_test']].mean().sort_index()
        dq = df[(df['sigma'] == prof) & (df['arm'] == 'game_dq')]

        ax = axes[0][c]
        ax.plot(sub.index, sub['ndcg5_test'], marker='o', ms=3.5, lw=1.5,
                color=C_OTHER, label='固定 $\\alpha$，测试时刻')
        ax.plot(sub.index, sub['ndcg5_cal'], marker='s', ms=3.5, lw=1.3, ls='--',
                color=C_THIRD, label='固定 $\\alpha$，标定时刻')
        ax.axhline(float(np.nanmean(dq['ndcg5_cond'])), color=C_MAIN, lw=1.4,
                   label='逐单元标定 $\\alpha$（game_dq）实际达到')
        ax.axhline(float(np.nanmean(dq['ndcg5_oracle'])), color='0.4', lw=1.0,
                   ls=':', label='逐单元最优 $\\alpha$（oracle 上界）')
        ax.set_xlabel(r'$\alpha_{\rm E}$（0 = 纯 CRITIC，1 = 纯熵权）')
        ax.set_title('%s：决策质量 NDCG@5 随 $\\alpha$ 的变化' % SIGMA_LABEL[prof],
                     fontsize=9)
        if c == 0:
            ax.set_ylabel('逐请求 NDCG@5 均值')
        ax.legend(fontsize=7, loc='lower right')

        ax = axes[1][c]
        bins = np.linspace(-0.025, 1.025, 22)
        ax.hist(dq['alpha_oracle'].to_numpy(), bins=bins, alpha=0.55,
                color='0.45', label=r'逐单元最优 $\alpha$（测试集，oracle）')
        ax.hist(dq['alpha_E'].to_numpy(), bins=bins, alpha=0.65, color=C_MAIN,
                label=r'标定所得 $\alpha$（game_dq）')
        ax.set_xlabel(r'$\alpha_{\rm E}$')
        ax.set_title('最优 $\\alpha$ 在两个角点之间随场景切换', fontsize=9)
        if c == 0:
            ax.set_ylabel('场景单元计数')
        ax.legend(fontsize=7)
    fig.suptitle('实验 C：历史执行记录标定组合系数 —— 报告角点选择与测试集间隙', y=1.01)
    fig.tight_layout()
    save(fig, 'research_1_fig_c_alpha_curve.png')


# --------------------------------------------------------------------------
# 图 D：需求锚定的非对称匹配
# --------------------------------------------------------------------------
D_ORDER = ['utility-asym', 'utility-sym', 'utility-under', 'match-only',
           'score-only', 'greedy-cpu', 'random-feasible']
D_MAIN = ('utility-asym',)


def fig_d(rows, sweep, lam=None):
    ncol = 3 if lam is None else 5
    fig, axes = plt.subplots(1, ncol, figsize=(3.7 * ncol, 3.4))
    for ax, (metric, title) in zip(axes[:2],
                                   [('cr', '竞争比 $T_{\\rm sel}/T_{\\rm best}$（越小越好）'),
                                    ('viol', '截止期违约率（越小越好）')]):
        labels, vals, errs = arm_table(rows, metric, D_ORDER)
        bars(ax, labels, vals, errs, highlight=D_MAIN, title=title)
    axes[0].set_ylabel('均值')

    ax = axes[2]
    betas = sorted(sweep['beta'].unique())
    cr = [mean_ci(sweep.loc[sweep['beta'] == b, 'cr']) for b in betas]
    hit = [mean_ci(sweep.loc[sweep['beta'] == b, 'hit']) for b in betas]
    ax.errorbar(betas, [c[0] for c in cr], yerr=[c[1] for c in cr], marker='o',
                ms=4, lw=1.5, capsize=2.5, color=C_MAIN, label='竞争比（左轴）')
    ax.set_xlabel(r'$\beta_j$（1 = 纯综合得分排序）')
    ax.set_ylabel('竞争比')
    ax2 = ax.twinx()
    ax2.errorbar(betas, [h[0] for h in hit], yerr=[h[1] for h in hit], marker='s',
                 ms=4, lw=1.5, capsize=2.5, color=C_OTHER, ls='--',
                 label='命中最优节点率（右轴）')
    ax2.set_ylabel('命中最优节点率')
    ax2.grid(False)
    ax.set_title(r'$\beta$ 扫描：需求匹配项的贡献')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc='upper left')

    if lam is not None:
        fig_d_lam_panel(axes[3], lam)
        labels, vals, errs = arm_table(rows, 'blocked_next', D_ORDER)
        bars(axes[4], labels, vals, errs, highlight=D_MAIN,
             title='下一任务容量阻塞率（越小越好）')
    fig.suptitle('实验 D：需求匹配的完成时间--资源占用 Pareto 权衡', y=1.03)
    fig.tight_layout()
    save(fig, 'research_1_fig_d_matching.png')


def fig_d_sequence(rows):
    """连续任务到达下的队列与容量占用结果。"""
    panels = [('seq_wait', '平均等待时间 / s'),
              ('seq_response_p90', 'P90 响应时间 / s'),
              ('seq_viol', '序列截止期违约率'),
              ('seq_throughput', '吞吐量 / task s$^{-1}$'),
              ('seq_mem_util', '内存容量时间利用率'),
              ('seq_slowdown', '平均减速比（含等待）')]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.5))
    for ax, (metric, title) in zip(axes.ravel(), panels):
        labels, vals, errs = arm_table(rows, metric, D_ORDER)
        bars(ax, labels, vals, errs, highlight=D_MAIN, title=title,
             logy=metric == 'seq_response_p90')
    fig.suptitle('实验 D：连续任务资源占用与释放的事件仿真', y=1.01)
    fig.tight_layout()
    save(fig, 'research_1_fig_d_sequence.png')


def fig_d_lam_panel(ax, lam):
    """lambda^+ 扫描：过供惩罚是一条单调的取舍曲线，没有内部最优点。

    左轴竞争比随 lambda^+ 单调变差，右轴选中节点的过供量随 lambda^+ 单调变好，
    两条曲线没有交叉出的极值，所以 3.3.3 的 (0.2,0.6) 不能由完成时间证成。
    阴影为该区间，散点为任务自带随机 lambda^+ 的实际落点。
    """
    grid = sorted(v for v in lam['lam_plus'].unique() if v >= 0)
    cr = [mean_ci(lam.loc[lam['lam_plus'] == v, 'cr']) for v in grid]
    ov = [mean_ci(lam.loc[lam['lam_plus'] == v, 'over']) for v in grid]
    ax.axvspan(0.2, 0.6, color='0.85', zorder=0, label='3.3.3 取值区间')
    ax.errorbar(grid, [c[0] for c in cr], yerr=[c[1] for c in cr], marker='o',
                ms=4, lw=1.5, capsize=2.5, color=C_MAIN, label='竞争比（左轴）')
    ax.set_xlabel(r'$\lambda^+$（过供惩罚，$\lambda^-\sim U(2,4)$ 不变）')
    ax.set_ylabel('竞争比')
    ax2 = ax.twinx()
    ax2.errorbar(grid, [o[0] for o in ov], yerr=[o[1] for o in ov], marker='s',
                 ms=4, lw=1.5, capsize=2.5, color=C_OTHER, ls='--',
                 label='选中节点过供量（右轴）')
    ax2.set_ylabel(r'$\omega$ 加权过供量')
    ax2.grid(False)
    ref = lam[lam['lam_plus'] < 0]
    if len(ref):
        m_cr, _ = mean_ci(ref['cr'])
        m_ov, _ = mean_ci(ref['over'])
        ax.plot([0.4], [m_cr], marker='*', ms=11, color=C_MAIN, ls='none',
                mec='k', mew=0.5, label='3.3.3 原设定实际水平')
        ax2.plot([0.4], [m_ov], marker='*', ms=11, color=C_OTHER, ls='none',
                 mec='k', mew=0.5)
    ax.set_title(r'$\lambda^+$ 扫描：完成时间与过供量的单调取舍')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='center right')


# --------------------------------------------------------------------------
# 图 E：样本规模与复杂度
# --------------------------------------------------------------------------
def fig_e(df):
    calib = df[df['kind'].isin(('timing_calib_alpha', 'timing_calib_dim'))]
    ncol = 2 if calib.empty else 3
    fig, axes = plt.subplots(1, ncol, figsize=(3.8 * ncol, 3.2))
    ss = df[df['kind'] == 'sample_size'].sort_values('n')
    axes[0].plot(ss['n'], ss['w_l1_vs_full'], marker='o', ms=4, color=C_MAIN)
    axes[0].set_xscale('log')
    axes[0].set_xlabel('参与赋权的训练记录数 $n$')
    axes[0].set_ylabel(r'$\|w^{(n)}-w^{(\rm full)}\|_1$')
    axes[0].set_title('权重随样本规模收敛')

    tm = df[df['kind'] == 'timing'].sort_values('n')
    axes[1].plot(tm['n'], tm['seconds'], marker='s', ms=4, color=C_OTHER,
                 label='实测拟合耗时')
    if len(tm) > 1:
        n0, t0 = float(tm['n'].iloc[0]), float(tm['seconds'].iloc[0])
        axes[1].plot(tm['n'], t0 * tm['n'] / n0, ls='--', color='0.5',
                     label=r'$O(nK)$ 参考线')
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('训练记录数 $n$（$K=9$ 固定）')
    axes[1].set_ylabel('拟合耗时 / s')
    axes[1].set_title('赋权与冻结边界的拟合复杂度')
    axes[1].legend(fontsize=7.5)

    if not calib.empty:
        # 标定开销与训练记录数 n 无关，只随标定请求数 J 增长，故单独一栏：
        # 两条曲线都是直线，但截距差一个数量级——单纯形有 231 个格点，alpha 只有 21 个。
        ax = axes[2]
        for kind, lab, col, mk in (
                ('timing_calib_alpha', r'$\alpha$ 网格标定（21 点）', C_MAIN, 'o'),
                ('timing_calib_dim', '维度配比单纯形搜索（231 点）', C_OTHER, 's')):
            sub = calib[calib['kind'] == kind].sort_values('n')
            ax.plot(sub['n'], sub['seconds'], marker=mk, ms=4, lw=1.5,
                    color=col, label=lab)
        base = df[df['kind'] == 'timing_base_fit']
        if not base.empty:
            ax.axhline(float(base['seconds'].iloc[0]), ls=':', color='0.5',
                       label='基权重拟合（同一快照）')
        ax.set_xscale('log')
        ax.set_yscale('log')
        js = sorted(calib['n'].unique())
        ax.set_xticks(js)
        ax.set_xticklabels([str(int(j)) for j in js])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel('标定请求数 $J_{\\rm cal}$')
        ax.set_ylabel('额外耗时 / s')
        ax.set_title('标定的额外开销（扣除基权重拟合）')
        ax.legend(fontsize=7.5)

    fig.suptitle('实验 E：样本规模收敛性与复杂度', y=1.04)
    fig.tight_layout()
    save(fig, 'research_1_fig_e_complexity.png')


def fig_e_noise(df):
    """多 seed 的噪声、距离、软锚点与行为日志敏感性。"""
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))
    axes = axes.ravel()
    sub = df[df['kind'] == 'noise_robustness'].sort_values('noise')
    if len(sub):
        noise = sorted(sub['noise'].dropna().unique())
        for metric, label, marker in (('rho_truth', 'Spearman rho', 'o'),
                                      ('ndcg5', 'NDCG@5', 's')):
            val = [mean_ci(sub.loc[sub['noise'] == x, metric]) for x in noise]
            axes[0].errorbar(noise, [v[0] for v in val], yerr=[v[1] for v in val],
                             marker=marker, capsize=2.5, label=label)
    axes[0].set_xlabel('相对测量噪声标准差')
    axes[0].set_ylabel('全局排序精度')
    axes[0].set_title('测量噪声与量化鲁棒性')
    axes[0].legend(fontsize=7)

    sub = df[df['kind'] == 'distance_sensitivity']
    if len(sub):
        labels = ['linear (v=wz)', 'sqrt (v=sqrt(w)z)']
        global_stat = [mean_ci(sub.loc[sub['distance'] == d, 'ndcg5'])
                       for d in ('linear', 'sqrt')]
        cond_stat = [mean_ci(sub.loc[sub['distance'] == d, 'ndcg5_cond'])
                     for d in ('linear', 'sqrt')]
        x = np.arange(len(labels))
        axes[1].bar(x - 0.19, [v[0] for v in global_stat],
                    yerr=[v[1] for v in global_stat], width=0.36,
                    color=C_OTHER, capsize=2.5, label='全局 NDCG@5')
        axes[1].bar(x + 0.19, [v[0] for v in cond_stat],
                    yerr=[v[1] for v in cond_stat], width=0.36,
                    color=C_MAIN, capsize=2.5, label='条件 NDCG@5')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=28, ha='right')
        axes[1].set_ylabel('NDCG@5')
        axes[1].set_title('TOPSIS 距离定义改变评价结论')
        axes[1].legend(fontsize=7)

    sub = df[df['kind'] == 'anchor_sensitivity']
    if len(sub):
        factors = sorted(sub['anchor_scale'].dropna().unique())
        cr = [mean_ci(sub.loc[sub['anchor_scale'] == x, 'cr']) for x in factors]
        ov = [mean_ci(sub.loc[sub['anchor_scale'] == x, 'over']) for x in factors]
        axes[2].errorbar(factors, [v[0] for v in cr], yerr=[v[1] for v in cr],
                         color=C_MAIN, marker='o', capsize=2.5, label='竞争比（左轴）')
        axes[2].set_xlabel('容量软目标 / 硬门槛倍率')
        axes[2].set_ylabel('竞争比')
        ax2 = axes[2].twinx()
        ax2.errorbar(factors, [v[0] for v in ov], yerr=[v[1] for v in ov],
                     color=C_OTHER, marker='s', ls='--', capsize=2.5,
                     label='过供量（右轴）')
        ax2.set_ylabel('过供量')
        ax2.grid(False)
        axes[2].axvline(1.25, color='0.5', ls=':', lw=1.0)
        axes[2].set_title('软锚点倍率消融')
        h1, l1 = axes[2].get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        axes[2].legend(h1 + h2, l1 + l2, fontsize=7)

    has_log = {'coverage', 'explore', 'ipw'}.issubset(df.columns)
    sub = (df[(df['kind'] == 'logging_sensitivity')
              & (df['coverage'] == 0.15) & (df['ipw'] == 0)]
           if has_log else df.iloc[0:0])
    if len(sub):
        explore = sorted(sub['explore'].dropna().unique())
        nd = [mean_ci(sub.loc[sub['explore'] == x, 'ndcg5_cond']) for x in explore]
        axes[3].errorbar(explore, [v[0] for v in nd], yerr=[v[1] for v in nd],
                         color=C_MAIN, marker='o', capsize=2.5,
                         label='未加权日志标定')
        ipw = df[(df['kind'] == 'logging_sensitivity')
                 & (df['coverage'] == 0.15) & (df['explore'] == 0.2)
                 & (df['ipw'] == 1)]
        if len(ipw):
            v = mean_ci(ipw['ndcg5_cond'])
            axes[3].errorbar([0.2], [v[0]], yerr=[v[1]], color=C_OTHER,
                             marker='s', capsize=2.5, label='截断 IPW 敏感性')
        axes[3].set_xlabel('行为策略探索率')
        axes[3].set_ylabel('测试集条件 NDCG@5')
        axes[3].set_title('历史日志选择偏差敏感性')
        axes[3].legend(fontsize=7)

    fig.suptitle('实验 E：观测、距离、软锚点与历史日志的多 seed 敏感性', y=1.01)
    fig.tight_layout()
    save(fig, 'research_1_fig_e_noise_sensitivity.png')


# --------------------------------------------------------------------------
# 图 F：维度配比的可恢复性
# --------------------------------------------------------------------------
F_ORDER = ['dq_dim', 'game_dq', 'game', 'hier_game', 'entropy', 'critic',
           'subjective', 'equal']
F_MAIN = ('dq_dim',)
F_MIXES = ['mixed', 'cpu_batch', 'gpu_train', 'npu_infer', 'data_etl']
F_MIXLAB = {'mixed': '均衡混合', 'cpu_batch': 'CPU 批处理', 'gpu_train': 'GPU 训练',
            'npu_infer': 'NPU 推理', 'data_etl': '数据 ETL'}
F_DIMCOL = {'C': '#c2352b', 'N': '#4477aa', 'S': '#117733'}
F_DIMLAB = {'C': '$W_{\\rm C}$（算力维）', 'N': '$W_{\\rm N}$（网络维）',
            'S': '$W_{\\rm S}$（存储维）'}
# 颜色编码维度，线型编码方案：目标配比 / 第三章一次博弈组合 / 按决策质量标定配比
F_STYLE = [('target', '目标 $W^*$（oracle）', dict(ls='-', marker='o', ms=5, lw=1.8)),
           ('game', 'game（第三章）', dict(ls='--', marker='s', ms=4, lw=1.2,
                                          mfc='none')),
           ('dq_dim', 'dq_dim（按决策质量标定）',
            dict(ls=':', marker='^', ms=4.5, lw=1.4, mfc='none'))]


def fig_f(df):
    """目标维度配比随需求分布移动，而客观赋权的配比与需求分布无关。

    上排把"本应给出的配比"（用测试时刻真实完成时间搜出的 W^*）与第三章一次博弈组合
    给出的配比画在同一张图上：后者是水平线，因为熵权/CRITIC 只看节点矩阵。中排是与
    目标配比的 L1 距离，下排是决策质量，虚线为该配比族内的 oracle 上界。
    """
    profs = [p for p in ('uniform', 'fleet') if p in set(df['sigma'])]
    mixes = [m for m in F_MIXES if m in set(df['mix'])]
    x = np.arange(len(mixes))
    fig, axes = plt.subplots(3, len(profs), figsize=(5.0 * len(profs), 9.2),
                             squeeze=False)
    for c, prof in enumerate(profs):
        sub = df[df['sigma'] == prof]
        ax = axes[0][c]
        for g in ('C', 'N', 'S'):
            for arm, _, style in F_STYLE:
                col = ('W_%s_star' % g) if arm == 'target' else ('W_%s' % g)
                sel = sub if arm == 'target' else sub[sub['arm'] == arm]
                v = [sel.loc[sel['mix'] == m, col].mean() for m in mixes]
                ax.plot(x, v, color=F_DIMCOL[g], **style)
        ax.set_xticks(x)
        ax.set_xticklabels([F_MIXLAB[m] for m in mixes], rotation=20, ha='right')
        ax.set_ylim(-0.05, 1.42)
        ax.set_title('%s：维度配比 vs 需求分布' % SIGMA_LABEL[prof], fontsize=9)
        if c == 0:
            ax.set_ylabel('维度权重 $W_g$')
        handles = [plt.Line2D([], [], color=F_DIMCOL[g], lw=2.2) for g in 'CNS']
        handles += [plt.Line2D([], [], color='0.35', **style)
                    for _, _, style in F_STYLE]
        ax.legend(handles, [F_DIMLAB[g] for g in 'CNS']
                  + [lab for _, lab, _ in F_STYLE],
                  fontsize=6.8, ncol=2, loc='upper center', framealpha=0.92)

        ax = axes[1][c]
        labels, vals, errs = arm_table(sub, 'dim_l1', F_ORDER)
        bars(ax, labels, vals, errs, highlight=F_MAIN,
             title='与目标配比的距离 $\\|W-W^*\\|_1$（越小越好）')
        if c == 0:
            ax.set_ylabel('均值')

        ax = axes[2][c]
        labels, vals, errs = arm_table(sub, 'ndcg5_cond', F_ORDER)
        bars(ax, labels, vals, errs, highlight=F_MAIN,
             title='条件 NDCG@5（越大越好）')
        ax.axhline(float(np.nanmean(sub['ndcg5_dim_oracle'])), color='0.4', lw=1.0,
                   ls=':', label='目标配比 $W^*$ 达到的水平（oracle）')
        ax.legend(fontsize=7, loc='lower right')
        if c == 0:
            ax.set_ylabel('均值')
    fig.suptitle('实验 F：维度贡献是描述性统计；需求适配需额外的决策质量标定', y=1.005)
    fig.tight_layout()
    save(fig, 'research_1_fig_f_recovery.png')


def main():
    a = load('research_1_a_refspace.csv')
    if a is not None:
        fig_a(a)
    b = load('research_1_b_missing.csv')
    if b is not None:
        fig_b(pick_weight(b))
    c = load('research_1_c_weighting.csv')
    if c is not None:
        fig_c(c)
        fig_c_cond(c)
        fig_c_alpha(c)
        cv = load('research_1_c_alpha_curve.csv')
        if cv is not None:
            fig_c_alpha_curve(cv, c)
    d, sw = load('research_1_d_matching.csv'), load('research_1_d_beta_sweep.csv')
    if d is not None and sw is not None:
        d_show = pick_weight(d)
        fig_d(d_show, sw, load('research_1_d_lam_sweep.csv'))
        if 'seq_wait' in d_show.columns:
            fig_d_sequence(d_show)
    e = load('research_1_e_robustness.csv')
    if e is not None:
        fig_e(e)
        fig_e_noise(e)
    f = load('research_1_f_recovery.csv')
    if f is not None:
        fig_f(f)


if __name__ == '__main__':
    main()
