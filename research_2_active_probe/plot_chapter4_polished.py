# -*- coding: utf-8 -*-
"""研究二论文图润色。只读现有结果，不训练、不重跑实验。

环境：/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python
先运行（PNG预览+版面审计），视觉检查通过后加 --export 导出 PDF/SVG/600dpi PNG。
默认另存 results/figures/chapter4_polished，原图不变。每个实验结果单独一张图，可包含子图，不生成总览拼图或合集PDF。
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
SKILL = Path(os.environ.get('SCIPILOT_SCRIPTS_DIR', str(Path.home() / '.codex/skills/scipilot-figure-skill/scripts')))
if not (SKILL / 'setup_style.py').is_file():
    raise RuntimeError('SciPilot helpers missing. See docs/FIGURE_WORKFLOW.md or set SCIPILOT_SCRIPTS_DIR.')
sys.path.insert(0, str(SKILL))
from setup_style import setup_style
from visual_qa import audit_layout, render_preview
from export_figure import export_figure
from layout_tools import add_panel_labels

REGIMES = ('n5_gap2', 'n5_gap3', 'n10_scaled', 'n20_scaled')
LABELS = dict(zip(REGIMES, ('R5-2', 'R5-3', 'R10', 'R20')))
PALETTE = {'none': '#A0A0A0', 'matched': '#555555', 'learned': '#0072B2',
           'decoupled': '#D55E00', 'reveal': '#009E73', 'stale': '#B87A00',
           'uncertainty': '#CC79A7', 'oracle': '#56B4E9'}
MARKERS = {'none': 'o', 'matched': 's', 'learned': '^', 'decoupled': 'D',
           'reveal': 'v', 'stale': 'o', 'uncertainty': '^', 'oracle': 's'}
ARMS = {'none': 'H-fastest', 'matched': 'H-fastest+random-probe',
        'learned': 'GRU-learned-probe', 'decoupled': 'GRU+stale-probe',
        'reveal': 'H-reveal-state'}
OUT = RESULTS / 'figures/chapter4_polished'
EXPORT = False
DATA = []
MANIFEST = []
HATCHES = {'none': '', 'matched': '//', 'learned': '', 'decoupled': '..', 'reveal': 'xx'}

def style():
    setup_style(journal='general', lang='zh', serif_for_zh=True, constrained_layout=False)
    # Western characters first; Songti used only when the Latin font lacks a glyph.
    plt.rcParams.update({
        'font.family': ['Times New Roman', 'Songti SC'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.linewidth': .65, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'axes.axisbelow': True, 'grid.color': '#E5E5E5',
        'grid.linewidth': .5, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.top': False, 'ytick.right': False, 'xtick.minor.visible': False,
        'ytick.minor.visible': False, 'xtick.major.size': 3, 'ytick.major.size': 3,
        'legend.frameon': False, 'axes.unicode_minus': False, 'hatch.linewidth': .4,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 100, 'savefig.dpi': 600, 'savefig.bbox': None,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
    })

def read(path):
    path = Path(path)
    if any(p == 'archive' or p.startswith('publication') for p in path.parts):
        raise ValueError(f'Historical data is excluded: {path}')
    return pd.read_csv(path)

def episode(folder, g):
    return read(RESULTS / folder / g / 'research_2_decoupled_episodes.csv')

def wm(df, arm, metric):
    return df.loc[df.arm == arm].groupby('window', sort=True)[metric].mean().to_numpy()

def interval(v):
    v = np.asarray(v)
    indices = np.random.default_rng(20261023).integers(len(v), size=(2000, len(v)))
    lo, hi = np.quantile(v[indices].mean(axis=1), [.025, .975])
    return np.array([v.mean(), lo, hi])

def record(**kw):
    DATA.append(kw)

def proxy(key, text, ls='None'):
    return Line2D([], [], marker=MARKERS[key], color=PALETTE[key], markersize=4.5,
                  linewidth=1, linestyle=ls, label=text)

def legend(fig, handles, ncol=3, y=.985):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, y),
               ncol=ncol, handlelength=1.8, columnspacing=1.3, handletextpad=.55)

def note(fig, text):
    """Keep explanatory prose outside the figure, in body-text metadata only."""
    fig._body_notes = getattr(fig, '_body_notes', []) + [text]

def panel_titles(fig, axes, titles):
    axes = np.asarray(axes).ravel()
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc='center', pad=8)
    add_panel_labels(fig, axes=axes.tolist(), style='ieee', fontsize=9,
                     x_offset_pt=0, y_offset_pt=6, ha='left', fontweight='normal')

def forest_point(ax, y, values, key, label=None, bonf=None):
    mean, low, high = np.asarray(values, dtype=float)
    color = PALETTE[key]
    if bonf is not None:
        ax.hlines(y, *bonf, color=color, linewidth=.65, zorder=2)
        ax.plot(bonf, [y, y], '|', color=color, ms=4, mew=.6)
    ax.hlines(y, low, high, color=color, linewidth=2 if bonf is not None else 1.15, zorder=3)
    ax.plot([low, high], [y, y], '|', color=color, ms=5, mew=.8, zorder=3)
    ax.plot(mean, y, marker=MARKERS[key], color=color, ms=4.7,
            mec='white', mew=.4, linestyle='None', label=label, zorder=4)

def group_axis(ax, labels, xlabel, xlim=None, zero=False):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('实验设置')
    ax.grid(axis='x')
    if xlim: ax.set_xlim(*xlim)
    if zero: ax.axvline(0, color='#303030', lw=.8, zorder=1)

def save(fig, name, caption, kind, sources):
    OUT.mkdir(parents=True, exist_ok=True)
    for directory in ('figures', 'data', 'docs', 'audit/layout', 'audit/previews', 'audit/grayscale', 'audit/reports'):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    # Reuse the former footnote area for the chart; no explanatory footer in the image.
    if not getattr(fig, '_keep_layout', False):
        fig.subplots_adjust(bottom=.15 if len(fig.axes) <= 2 else .105)
    assert not any(t.get_text().strip() for t in fig.texts), 'Explanatory prose must stay outside images'
    fig.set_dpi(100)
    fig.canvas.draw()
    issues = audit_layout(fig)
    # Preview is allowed to crop whitespace; final exports retain exact physical size.
    render_preview(fig, str(OUT / 'audit/previews' / f'{name}_preview.png'), dpi=150)
    (OUT / 'audit/layout' / f'{name}_layout.json').write_text(json.dumps(issues, ensure_ascii=False, indent=2))
    if issues:
        print(name, issues)
        raise RuntimeError(f'Layout audit must be clean: {name}')
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    assert min(t.get_fontsize() for t in texts) >= 7
    pd.DataFrame(DATA).to_csv(OUT / 'data' / f'{name}_data.csv', index=False)
    DATA.clear()
    size = fig.get_size_inches().tolist()
    if EXPORT:
        export_figure(fig, str(OUT / 'figures' / name), formats=['pdf', 'svg', 'png'],
                      size_inches=tuple(size), dpi=600, tight=False, grayscale_preview=False)
        # The helper's grayscale routine overwrites the PNG with tight bbox; preserve exact size instead.
        Image.open(OUT / 'figures' / f'{name}.png').convert('L').save(OUT / 'audit/grayscale' / f'{name}_grayscale.png', dpi=(600,600))
        gray=Image.open(OUT / 'audit/grayscale' / f'{name}_grayscale.png')
        gray.thumbnail((1100, 1300))
        gray.save(OUT / 'audit/previews' / f'{name}_gray_preview.png')
    marked_axes=[ax for ax in fig.axes if getattr(ax, '_is_data_axis', False)]
    data_axes=marked_axes or [ax for ax in fig.axes
                              if ax.get_subplotspec() is not None
                              and (ax.get_xlabel() or ax.get_ylabel() or ax.get_title())]
    MANIFEST.append(dict(name=name, kind=kind, caption=caption, size_inches=size,
                         width_mm=round(size[0]*25.4, 1), sources=sources, layout_issues=issues,
                         files={ext:f'figures/{name}.{ext}' for ext in ('png','pdf','svg')},
                         data_file=f'data/{name}_data.csv', grayscale_file=f'audit/grayscale/{name}_grayscale.png',
                         body_notes=getattr(fig, '_body_notes', []), axes=[dict(
                             panel=chr(97+i) if len(data_axes)>1 else '',
                             title=ax.get_title(), x_label=ax.get_xlabel(), y_label=ax.get_ylabel(),
                             x_scale=ax.get_xscale(), y_scale=ax.get_yscale(),
                             x_limits=list(ax.get_xlim()), y_limits=list(ax.get_ylim()),
                             x_tick_labels=[t.get_text() for t in ax.get_xticklabels()],
                             y_tick_labels=[t.get_text() for t in ax.get_yticklabels()]
                         ) for i,ax in enumerate(data_axes)]))
    plt.close(fig)
    print('PASS', name)

def bar_proxy(key, text):
    return Patch(facecolor=PALETTE[key], edgecolor='#333333',
                 linewidth=.55, hatch=HATCHES[key], label=text)

def summary_bar(ax, x, value, width, key, ci=None):
    ax.bar(x, value, width=width, color=PALETTE[key], edgecolor='#333333',
           linewidth=.55, hatch=HATCHES[key], zorder=2)
    if ci is not None:
        low, high = ci
        ax.errorbar(x, value, yerr=[[value-low], [high-value]], fmt='none',
                    ecolor='#202020', elinewidth=.8, capsize=2, capthick=.8, zorder=4)

def bar_axis(ax, ylabel, ylim):
    ax.set_xticks(range(4), list(LABELS.values()))
    ax.set_xlim(-.6, 3.6)
    ax.set_ylim(*ylim)
    ax.set_xlabel('实验设置')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y')

def fig1():
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    fig.subplots_adjust(left=.27, right=.97, bottom=.17, top=.79)
    series = ['none', 'matched', 'decoupled', 'reveal']
    names = ['无探测启发式', '匹配基线（随机探测）', '解耦控制器', '揭示状态（参照）']
    for i, g in enumerate(REGIMES):
        df = episode('final_test_decoupled', g)
        for k, key in enumerate(series):
            v = interval(wm(df, ARMS[key], 'ontime_rate_all'))*100
            forest_point(ax, i+(k-1.5)*.18, v, key)
            record(regime=g, arm=ARMS[key], mean=v[0], ci_low=v[1], ci_high=v[2],
                   n_windows=df.window.nunique())
    group_axis(ax, list(LABELS.values()), '全到达任务准时完成率（%）', (0,100))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    legend(fig, [proxy(key,n) for key,n in zip(series,names)], 2)
    note(fig, 'Alibaba 测试块；点为窗口均值，横线为 95% bootstrap 区间。模型先按窗口平均。')
    save(fig, 'fig4_1_信息缺口与探测价值',
         '探索性信息缺口比较。Alibaba 测试块，读取登记确认实验中的描述性结果，不构成新增登记检验。横向点区间图用点表示窗口均值，横线表示按窗口重采样2000次（种子20261023）的点态95%百分位区间，仅表示窗口抽样不确定性。四种设置是分类条件，不用折线连接。准时完成率分母含全部到达任务，拒绝和未服务计不准时。GRU含3个训练种子（101、198、295），先按窗口平均；揭示状态为信息参照，不是严格最优性能上界。',
         '横向分组点区间图＋95%区间', ['final_test_decoupled/<regime>/research_2_decoupled_episodes.csv'])

def fig2():
    fig, axes = plt.subplots(1,2,figsize=(6.3, 4.2))
    fig.subplots_adjust(left=.20, right=.98, bottom=.17, top=.77, wspace=.34)
    series = ['matched','learned','decoupled']
    names = ['匹配基线','GRU（学到的探测头）','解耦控制器']
    for ax, metric, xlabel, lim, title in zip(
            axes,
            ['ontime_rate_all','violation_rate_true'],
            ['全到达任务准时完成率（%）','接纳任务违约率（%）'],
            [(0,100),(0,25)],
            ['准时完成率','接纳任务违约率']):
        for i,g in enumerate(REGIMES):
            df=episode('final_test_decoupled',g)
            for k,key in enumerate(series):
                v=interval(wm(df,ARMS[key],metric))*100
                y=i+(k-1)*.22
                forest_point(ax,y,v,key)
                for j,(seed,part) in enumerate(df[df.arm==ARMS[key]].groupby('model_seed')):
                    if seed<0: continue
                    seedmean=part[metric].mean()*100
                    ax.plot(seedmean,y+(j-1)*.055,'o',ms=3.2,mfc='white',
                            mec=PALETTE[key],mew=.7,zorder=5)
                    record(regime=g, metric=metric, arm=ARMS[key],
                           statistic='seed_mean', model_seed=int(seed), mean=seedmean)
                record(regime=g, metric=metric, arm=ARMS[key],
                       statistic='window_mean_ci',mean=v[0],ci_low=v[1],ci_high=v[2])
        group_axis(ax,list(LABELS.values()),xlabel,lim)
        ax.xaxis.set_major_locator(MultipleLocator(20 if metric=='ontime_rate_all' else 5))
        ax.set_title(title, loc='center', pad=8)
    add_panel_labels(fig, axes=axes.tolist(), style='ieee', fontsize=9,
                     x_offset_pt=0, y_offset_pt=6, ha='left', fontweight='normal')
    legend(fig,[proxy(key,n) for key,n in zip(series,names)],2)
    note(fig,'Alibaba 测试块；实心点和横线为均值及窗口 bootstrap 95% 区间。小空心点为3个模型种子的各自均值，不作为独立窗口样本。')
    save(fig,'fig4_2_联合调度器主结果',
         'Alibaba 测试块上的三控制器描述性比较。双面板横向点区间图，点为窗口均值，横线为窗口bootstrap点态95%区间；小空心点为模型种子101、198、295分别在相同窗口上的均值。匹配基线没有模型种子。四种设置为分类条件，不用折线连接。接纳任务违约率的分母为未被拒绝任务，未服务和溢出计为违约；P1/P2配对差值及校正区间见图4-8。',
         '双面板横向点区间图＋种子均值', ['final_test_decoupled/<regime>/research_2_decoupled_episodes.csv'])

def zoom_marks(ax):
    # Explicitly mark cropped origin for the parameter-frontier close-up.
    kw=dict(transform=ax.transAxes,color='#555555',clip_on=False,lw=.7)
    ax.plot((-.009,.009),(-.016,.016),**kw)
    ax.plot((-.016,.016),(-.009,.009),**kw)

def fig3():
    fig, axes=plt.subplots(2,2,figsize=(6.3,5.4))
    fig.subplots_adjust(left=.11,right=.97,bottom=.16,top=.84,wspace=.30,hspace=.50)
    eps=[.02,.05,.1,.2,.3,.5]
    for ax,g in zip(axes.flat,REGIMES):
        df=episode('final_test_decoupled',g)
        def point(arm):
            return np.array([wm(df,arm,m).mean()*100 for m in ['violation_rate_true','ontime_rate_all']])
        curve=np.array([point(f'H-stale-front@eps{e}') for e in eps])
        ax.plot(curve[:,0],curve[:,1],'-o',color=PALETTE['stale'],ms=3.7,lw=1)
        for j,((x,y),e) in enumerate(zip(curve,eps)):
            # Label only three pre-specified anchors to avoid overlapping epsilon text.
            if j in [0,2,5]:
                off = (5,-12) if j==0 else ((3,6) if j==2 else (-17,-12))
                ax.annotate(f'ε={e:g}',(x,y),xytext=off,textcoords='offset points',fontsize=7,color='#805500')
            record(regime=g,arm='H-stale-front',epsilon=e,violation_rate=x,ontime_rate=y)
        points=[curve]
        for s in ['matched','learned','decoupled']:
            x,y=point(ARMS[s]); points.append(np.array([[x,y]]))
            ax.plot(x,y,marker=MARKERS[s],ms=5.2,color=PALETTE[s],mec='white',mew=.4,ls='None',zorder=4)
            record(regime=g,arm=ARMS[s],violation_rate=x,ontime_rate=y)
        allp=np.vstack(points); xmin,ymin=allp.min(axis=0); xmax,ymax=allp.max(axis=0)
        ax.set_xlim(max(0,xmin-.13*(xmax-xmin)),xmax+.15*(xmax-xmin))
        ax.set_ylim(ymin-.25*(ymax-ymin),min(100,ymax+.22*(ymax-ymin)))
        ax.set_xlabel('接纳任务违约率（%）'); ax.set_ylabel('全到达任务准时完成率（%）')
        ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(); zoom_marks(ax)
    panel_titles(fig,axes,list(LABELS.values()))
    legend(fig,[proxy('stale','覆盖规则（ε 扫描）','-'),proxy('matched','匹配基线'),proxy('learned','GRU 探测头'),proxy('decoupled','解耦控制器')],2)
    note(fig,'局部放大：各面板坐标范围不同，原点处斜线表示非零起点。\n连线仅为 ε 扫描路径；ε = 0.02、0.05、0.1、0.2、0.3、0.5，不表示拟合或置信带。')
    save(fig,'fig4_3_ε前沿与控制器','Alibaba 测试块的探索性风险—准时完成率权衡。每点为先按窗口平均模型种子后计算的窗口均值；覆盖规则按ε=0.02、0.05、0.1、0.2、0.3、0.5的顺序连线，仅表示参数扫描路径，既非时间轨迹、回归拟合，也非严格Pareto前沿。为可读性只标注ε=0.02、0.1、0.5。各面板为不同范围的局部放大，非零起点用斜线标示，相关范围和限制在正文说明中交代；不同面板距离和斜率不可直接比较。本图不含不确定性区间，不单独据此作显著性判断。','参数扫描折线＋控制器散点',['final_test_decoupled/<regime>/research_2_decoupled_episodes.csv'])

def fig4():
    fig,axes=plt.subplots(1,2,figsize=(6.3,3.6))
    fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.75,wspace=.34)
    for ax,groups,reference,suffix in [(axes[0],REGIMES,'GRU+random-probe',''),(axes[1],REGIMES[:2],'GRU+random-probe@K7','@K7')]:
        for i,g in enumerate(groups):
            df=read(RESULTS/'diagnostics'/f'probe_decomposition_{g}'/'research_2_decomposition_paired.csv')
            for k,(arm,key) in enumerate([('GRU-learned-probe','learned'),('GRU+stalest-probe'+suffix,'stale')]):
                r=df[(df.arm==arm)&(df.reference==reference)&(df.metric=='ontime_rate_all')].iloc[0]
                vals=r[['delta','ci_low','ci_high']].to_numpy(float)*100
                forest_point(ax,i+(k-.5)*.22,vals,key)
                record(regime=g,arm=arm,reference=reference,mean=vals[0],ci_low=vals[1],ci_high=vals[2],n_windows=int(r.n_windows))
        group_axis(ax,[LABELS[g] for g in groups],'相对随机探测的准时完成率差（pp）',(-3,4),True)
        ax.xaxis.set_major_locator(MultipleLocator(1))
    panel_titles(fig,axes,['全预算比较','R5 次数匹配（7 次）'])
    legend(fig,[proxy('learned','学到的探测头'),proxy('stale','覆盖规则')],2)
    note(fig,'验证块诊断；同一 GRU 调度器，仅替换探测规则。\n点为配对均值差，横线为 95% bootstrap 区间；零线表示与随机探测相同。')
    save(fig,'fig4_4_探测规则分解','探索性验证块诊断：同一训练好的GRU调度器替换探测头。左图各设置全预算随机参照；右图R5的随机和覆盖规则都限制为7次，学到的探测头保持原控制器。点为按窗口配对、模型种子先平均的准时完成率差（pp）；横线为已有输出的2000次bootstrap点态95%区间（种子20261023），n窗口数随设置为96、200、118、59，实际以同名data.csv为准。右图是预算匹配诊断，不是独立确认性检验。区间跨零不等于两方法等效。','双面板配对差值点区间图',['diagnostics/probe_decomposition_<regime>/research_2_decomposition_paired.csv'])

def fig5():
    fig,axes=plt.subplots(2,2,figsize=(6.3,5.4))
    fig.subplots_adjust(left=.11,right=.97,bottom=.17,top=.84,wspace=.30,hspace=.50)
    handles=[]
    for ax,g in zip(axes.flat,REGIMES):
        df=read(RESULTS/'diagnostics'/f'admission_current_{g}'/'research_2_admission_summary.csv')
        for controller,ls,mk in [('rule','-','o'),('gru','--','s')]:
            for family,color,name in [('chance',PALETTE['learned'],'机会准入'),('point',PALETTE['matched'],'点估计准入')]:
                part=df[(df.controller==controller)&(df.family==family)].sort_values('value')
                label=name+'（'+('规则' if controller=='rule' else 'GRU')+'）'
                line,=ax.plot(part.reject_rate*100,part.violation_rate_true*100,color=color,ls=ls,marker=mk,ms=3.6,lw=1,label=label)
                if g==REGIMES[0]: handles.append(line)
                for r in part.itertuples(): record(regime=g,controller=controller,family=family,value=r.value,reject_rate=r.reject_rate*100,violation_rate=r.violation_rate_true*100)
        ax.set_xlim(0,35); ax.set_ylim(0,35)
        ax.set_xlabel('拒绝率（%）');ax.set_ylabel('接纳任务违约率（%）');ax.grid()
        ax.xaxis.set_major_locator(MultipleLocator(10));ax.yaxis.set_major_locator(MultipleLocator(10))
    panel_titles(fig,axes,list(LABELS.values()));legend(fig,handles,2)
    note(fig,'验证块探索性诊断（未校准信念）；连线按准入参数顺序连接。\n此图为描述性权衡，不由曲线距离直接推断显著性；校准后的匹配拒绝率比较见补图 S4-1。')
    save(fig,'fig4_5_准入方式的违约率与拒绝率','验证块上机会准入与点估计准入的描述性权衡。每点为已有summary输出的均值，未画误差带。颜色区分准入方式，实线圆点为规则调度器，虚线方点为GRU；依准入参数顺序连线（不是按数据表现重排）。四面板使用相同尺度。模型种子先按窗口平均；n窗口数为96、200、118、59。该图不含今天新增的校准处理；已另列补图S4-1。尾部风险未在本图表示，不能把违约率改善外推为CVaR改善。','四面板参数权衡折线图',['diagnostics/admission_current_<regime>/research_2_admission_summary.csv'])

def fig6():
    fig,axes=plt.subplots(2,2,figsize=(6.3,5.5))
    fig.subplots_adjust(left=.11,right=.96,bottom=.17,top=.86,wspace=.30,hspace=.47)
    for ax,g in zip(axes.flat,REGIMES):
        df=read(RESULTS/'diagnostics'/f'admission_current_{g}'/'research_2_admission_reliability.csv')
        ax.plot([0,1],[0,1],':',color='#555555',lw=.85)
        for ctrl,key in [('rule','matched'),('gru','decoupled')]:
            p=df[(df.controller==ctrl)&(df.admission=='none')&(df.p_low!='all')].sort_values('mean_predicted')
            sizes=25+90*p.placements/p.placements.max()
            ax.scatter(p.mean_predicted,p.observed_feasible,s=sizes,
                       color=PALETTE[key],marker=MARKERS[key],alpha=.88,
                       edgecolor='white',linewidth=.35,
                       label='规则调度器' if ctrl=='rule' else 'GRU 调度器')
            for r in p.itertuples():
                record(regime=g,controller=ctrl,mean_predicted=r.mean_predicted,
                       observed_feasible=r.observed_feasible,placements=int(r.placements),
                       p_low=r.p_low,p_high=r.p_high)
        ax.set_xlim(0,1.02);ax.set_ylim(0,1.02)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('预测可行概率');ax.set_ylabel('实际可行比例')
        ax.grid()
        ax.xaxis.set_major_locator(MultipleLocator(.2));ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.set_title(LABELS[g],loc='center',pad=8)
    add_panel_labels(fig, axes=axes.ravel().tolist(), style='ieee', fontsize=9,
                     x_offset_pt=0, y_offset_pt=6, ha='left', fontweight='normal')
    legend(fig,[proxy('matched','规则调度器','None'),proxy('decoupled','GRU 调度器','None'),
                Line2D([],[],color='#555555',ls=':',lw=.85,label='理想校准')],3)
    note(fig,'验证块探索性诊断；关闭准入，使用未校准信念。点大小按该概率箱 placements 数量编码。')
    save(fig,'fig4_6_信念可靠性',
         '验证块、关闭准入时的未校准可靠性图。每点对应已有reliability.csv中的一个非空概率箱；横坐标为箱内平均预测可行概率，纵坐标为节点放置事件中未被判为错误接纳的比例。理想校准为 y=x 对角线。点大小按placements数量编码，连线不再用于表示概率箱之间的连续趋势；概率和比例的指标取值均为0–1，绘图边界留白至1.02。源数据没有分箱区间和独立重复区间，因此不编造误差棒。',
         '四面板可靠性散点图＋理想校准线', ['diagnostics/admission_current_<regime>/research_2_admission_reliability.csv'])

def fig7():
    fig,ax=plt.subplots(figsize=(6.3,3.6));fig.subplots_adjust(left=.25,right=.97,bottom=.21,top=.78)
    settings=['n5_gap2_K4','n5_gap2_K12','n10_gap1_K4','n10_gap1_K12']
    names=['R5-2，K=4','R5-2，K=12','R10，K=4','R10，K=12']
    df=read(RESULTS/'diagnostics/probe_target_headroom/research_2_target_paired.csv')
    for i,setting in enumerate(settings):
        for k,(arm,key) in enumerate([('stale','stale'),('uncertainty','uncertainty'),('oracle-error','oracle')]):
            r=df[(df.setting==setting)&(df.arm==arm)&(df.reference=='random')&(df.metric=='ontime_rate_all')].iloc[0]
            v=r[['delta','ci_low','ci_high']].to_numpy(float)*100
            forest_point(ax,i+(k-1)*.19,v,key)
            record(setting=setting,arm=arm,reference='random',mean=v[0],ci_low=v[1],ci_high=v[2],n_windows=int(r.n_windows))
    group_axis(ax,names,'相对随机探测的准时完成率差（pp）',(-5,6),True)
    ax.set_ylabel('实验设置与探测预算')
    ax.xaxis.set_major_locator(MultipleLocator(2))
    legend(fig,[proxy('stale','最久未探测'),proxy('uncertainty','最大不确定性'),proxy('oracle','真值误差最大（启发式 oracle）')],2)
    note(fig,'训练块探索性诊断；规则调度器，200 个配对窗口。\n点为均值差，横线为窗口 bootstrap 95% 区间；启发式 oracle 不是严格性能上界。')
    save(fig,'fig4_7_探测对象余量','训练块上的探索性探测目标余量分析。规则调度器，探测预算K=4或12；与同设置的随机探测按200个窗口配对。点为准时完成率差（pp），横线为2000次窗口bootstrap点态95%区间（种子20261023）。看真值误差最大的探测规则只是启发式oracle，不是最优策略也不是严格上界；其结果可能低于随机探测，不应删除负结果。','配对差值点区间图',['diagnostics/probe_target_headroom/research_2_target_paired.csv'])

def fig8():
    fig,axes=plt.subplots(1,2,figsize=(6.3,3.9));fig.subplots_adjust(left=.10,right=.98,bottom=.25,top=.72,wspace=.31)
    sets=[('Alibaba 测试','final_test_decoupled',REGIMES,'learned'),
          ('Azure 零样本','final_test_azure_zero_shot',('az_n5_gap2','az_n5_gap3','az_n10','az_n20'),'decoupled'),
          ('Azure 重训（仅 R10）','final_test_azure_trained',('az_n10_trained',),'reveal')]
    for ax,comp in zip(axes,['C1_decoupled_minus_matched','C2_decoupled_minus_learned_probe']):
        for k,(name,folder,groups,key) in enumerate(sets):
            for j,g in enumerate(groups):
                i=2 if len(groups)==1 else j
                df=read(RESULTS/folder/g/'research_2_decoupled_comparisons.csv')
                r=df[(df.comparison==comp)&(df.metric=='ontime_rate_all')].iloc[0]
                v=r[['delta','ci_low','ci_high']].to_numpy(float)*100
                bf=r[['bonf_low','bonf_high']].to_numpy(float)*100
                forest_point(ax,i+(k-1)*.21,v,key,bonf=bf)
                record(dataset=name,regime=g,comparison=comp,mean=v[0],ci_low=v[1],ci_high=v[2],bonf_low=bf[0],bonf_high=bf[1],n_windows=int(r.n_windows))
        group_axis(ax,list(LABELS.values()),'准时完成率差（pp）',zero=True)
        ax.set_xlim((-1,12) if comp=='C1_decoupled_minus_matched' else (-2,4))
        ax.xaxis.set_major_locator(MultipleLocator(2 if comp=='C1_decoupled_minus_matched' else 1))
    panel_titles(fig,axes,['P1：解耦 − 匹配基线','P2：解耦 − 自身探测头'])
    legend(fig,[proxy(key,name) for name,_,_,key in sets],2)
    note(fig,'测试块登记检验；粗线：95% 区间，细线：源表 Bonferroni 校正区间。\n模型种子先按窗口平均；Azure 重训复用了零样本实验的测试行，不是独立测试集。')
    save(fig,'fig4_8_跨规模与跨trace','P1与P2测试块配对准时完成率差（pp）。点为先平均3个模型种子后的窗口配对均值差；粗横线为2000次窗口bootstrap点态95%区间（种子20261023）；细横线为源comparison.csv的bonf_low/bonf_high（按协议8项检验Bonferroni校正）。未重新估计校正区间。不同面板横轴范围不同，不能比较视觉长度。Alibaba窗口数96/300/198/99，Azure零样本300/300/196/98，Azure重训R10为196，均见data.csv。Azure重训仅R10；同一批Azure测试行在重训实验中第二次使用，对象是新模型，不能当作独立数据复现。5种子事后补充未混入本图。','双面板配对差值点区间图（含多重比较校正）',['final_test_decoupled/<regime>/research_2_decoupled_comparisons.csv','final_test_azure_zero_shot/<regime>/research_2_decoupled_comparisons.csv','final_test_azure_trained/az_n10_trained/research_2_decoupled_comparisons.csv'])

def fig9():
    fig,axes=plt.subplots(2,2,figsize=(6.3,5.4));fig.subplots_adjust(left=.12,right=.97,bottom=.17,top=.86,wspace=.32,hspace=.50)
    titles=[]
    for ax,g in zip(axes.flat,REGIMES):
        folder=RESULTS/'diagnostics'/f'admission_calibrated_{g}'
        protocol=json.loads((folder/'research_2_calibrated_protocol.json').read_text())
        scale=protocol['chosen_scale'];titles.append(f'{LABELS[g]}（标准差 × {scale:g}）')
        df=read(folder/'research_2_admission_matched_rejection.csv')
        for ctrl,key,ls,offset in [('rule','matched','-',-.25),('gru','learned','--',.25)]:
            p=df[(df.controller==ctrl)&(df.metric=='violation_rate_true')&(df.reject_rate!='range_mean')].copy()
            p['r']=p.reject_rate.astype(float);p=p.sort_values('r')
            x=p.r.to_numpy()*100;v=p[['delta_chance_minus_point','ci_low','ci_high']].to_numpy(float)*100
            ax.errorbar(x,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],marker='o' if ctrl=='rule' else 's',ls=ls,color=PALETTE[key],ms=3.7,lw=1,elinewidth=.65,capsize=2,capthick=.65)
            for r in p.itertuples():record(regime=g,controller=ctrl,scale=scale,reject_rate=float(r.reject_rate)*100,mean=r.delta_chance_minus_point*100,ci_low=r.ci_low*100,ci_high=r.ci_high*100,n_windows=int(r.n_windows))
        ax.axhline(0,color='#303030',lw=.8);ax.grid();ax.set_xlim(0,35);ax.set_ylim(-20,5)
        ax.set_xlabel('匹配拒绝率（%）');ax.set_ylabel('接纳任务违约率差（pp）')
        ax.xaxis.set_major_locator(MultipleLocator(10));ax.yaxis.set_major_locator(MultipleLocator(5))
    panel_titles(fig,axes,titles)
    legend(fig,[Line2D([],[],color=PALETTE['matched'],marker='o',ls='-',ms=4,label='规则调度器'),Line2D([],[],color=PALETTE['learned'],marker='s',ls='--',ms=4,label='GRU 调度器')],2)
    note(fig,'事后校准诊断；差值 = 校准机会准入 − 点估计准入（负值表示违约率更低）。\n误差棒为配对 bootstrap 点态 95% 区间，非同时置信带；n = 96、200、118、59 个验证窗口。')
    save(fig,'supp4_1_校准后匹配拒绝率比较','最新事后诊断，不是登记确认性证据。仅标准差放大系数在训练块0–99窗口按规则调度器关闭准入的Brier分数选择，系数依次2、1.5、2、1，评估来自隔离的验证窗口，测试块未使用。R20最优系数为1，实际未放大。直接读取匹配拒绝率差值表，未重新拟合或把不同拒绝率硬比较。纵轴为校准机会准入减点估计准入的接纳任务违约率差（pp），负值更好；连线按拒绝率网格连接。误差棒为源表2000次窗口配对bootstrap点态95%区间（模型种子先平均），不是全曲线同时置信带、也未作多重校正；n=96/200/118/59。本图仅表示违约率，不支持CVaR尾部改善的结论。','四面板配对差值折线＋误差棒',['diagnostics/admission_calibrated_<regime>/research_2_admission_matched_rejection.csv','diagnostics/admission_calibrated_<regime>/research_2_calibrated_protocol.json'])

def fig10():
    fig,axes=plt.subplots(1,2,figsize=(6.3,4.1))
    fig.subplots_adjust(left=.18,right=.91,bottom=.27,top=.78,wspace=.34)
    fig._keep_layout=True
    for ax in axes:
        ax._is_data_axis=True
    df=read(RESULTS/'diagnostics/calibration_queue_check/research_2_queue_check.csv')
    infos=[('belief','普通信念'),('reveal_queue','揭示真实队列'),('reveal_state','揭示节点状态')]
    settings=list(REGIMES)
    labels=[LABELS[g] for g in settings]
    matrices=[]
    for metric in ['gap','brier']:
        matrix=np.zeros((len(settings),len(infos)))
        for i,g in enumerate(settings):
            for k,(info,label) in enumerate(infos):
                r=df[(df.regime==g)&(df.information==info)].iloc[0]
                matrix[i,k]=((r.top_bin_predicted-r.top_bin_observed)*100
                              if metric=='gap' else r.brier)
        matrices.append(matrix)
    # Preserve one row per setting × information condition in the existing data table.
    for g in settings:
        for info,label in infos:
            r=df[(df.regime==g)&(df.information==info)].iloc[0]
            record(regime=g,information=info,
                   top_bin_gap_pp=(r.top_bin_predicted-r.top_bin_observed)*100,
                   top_bin_predicted=r.top_bin_predicted,
                   top_bin_observed=r.top_bin_observed,
                   top_bin_placements=int(r.top_bin_placements),
                   placements=int(r.placements),brier=r.brier)
    for ax,matrix,title,cmap,label,fmt in zip(
            axes,matrices,
            ['预测概率 ≥ 0.99 的放置','所有放置的概率误差'],
            ['YlOrRd','YlGn'],
            ['校准偏差（pp）','Brier 分数'],
            ['{:.1f}','{:.3f}']):
        im=ax.pcolormesh(np.arange(matrix.shape[1]+1)-.5, np.arange(matrix.shape[0]+1)-.5, matrix, cmap=cmap, shading='flat')
        ax.set_xticks(range(len(infos)),['普通信念','真实队列','节点状态'],rotation=0)
        ax.set_yticks(range(len(settings)),labels)
        ax.set_xlabel('信息条件');ax.set_ylabel('实验设置')
        ax.set_title(title,loc='center',pad=8)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                norm=im.norm(matrix[i,j])
                text_color='white' if norm>.58 else '#222222'
                ax.text(j,i,fmt.format(matrix[i,j]),ha='center',va='center',
                        color=text_color,fontsize=8)
        cbar=fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
        cbar.set_label(label,fontsize=8)
    add_panel_labels(fig, axes=axes.tolist(), style='ieee', fontsize=9,
                     x_offset_pt=0, y_offset_pt=6, ha='left', fontweight='normal')
    note(fig,'训练块事后诊断；热力图单元格为聚合统计量，不构造误差棒。')
    save(fig,'supp4_2_队列等待与过度自信',
         '最新训练块事后来源诊断。规则调度器关闭准入；行表示实验设置，列表示普通信念、揭示真实队列和揭示节点状态。左面板为高置信度分箱校准偏差（预测概率减实际可行比例，正值表示过度自信），右面板为Brier分数（越低越好）。源CSV只有12条聚合记录，放置集合不是独立重复，因此不添加误差棒或显著性标记。',
         '双面板聚合热力图（数值标注，无虚构区间）',
         ['diagnostics/calibration_queue_check/research_2_queue_check.csv','run_calibration_queue_check.py'])

def fig11():
    """Independent training diagnostic; no test data or supplementary model seeds."""
    metrics=[('loss','总训练损失'),('actor_loss','策略损失'),
             ('cost_value_loss','成本价值损失（对数刻度）')]
    specs=[('n5_gap2','stage2_n5g2_nofree','#0072B2','-','o'),
           ('n5_gap3','stage2_n5g3_nofree','#D55E00','--','s'),
           ('n10_scaled','stage2_n10s','#009E73','-.','^'),
           ('n20_scaled','stage2_n20s','#CC79A7',':','D')]
    fig,axes=plt.subplots(3,1,figsize=(6.3,7.2),sharex=True)
    fig.subplots_adjust(left=.15,right=.97,top=.91,bottom=.105,hspace=.40)
    sources=[]
    for regime,folder,color,ls,marker in specs:
        frames=[]
        for seed in (101,198,295):
            path=RESULTS/folder/'vis0.2'/f'gru_annealB_seed{seed}'/'research_2_stage2_training.csv'
            df=read(path).sort_values('update').reset_index(drop=True)
            assert df['update'].tolist()==list(range(1,490))
            assert df.model_seed.eq(seed).all()
            assert np.isfinite(df[[m for m,_ in metrics]].to_numpy()).all()
            sources.append(str(path.relative_to(RESULTS)))
            frames.append((seed,df))
        for ax,(metric,ylabel) in zip(axes,metrics):
            smoothed=[]
            for seed,df in frames:
                # Trailing rolling mean, no future updates; warmup uses available observations.
                smooth=df[metric].rolling(window=20,min_periods=1).mean().to_numpy()
                smoothed.append(smooth)
                ax.plot(df['update'],df[metric],color=color,lw=.4,alpha=.12,zorder=1)
                for update,steps,raw,sm in zip(df['update'],df.env_steps,df[metric],smooth):
                    record(regime=regime,model_seed=seed,update=int(update),env_steps=int(steps),
                           metric=metric,raw_value=float(raw),rolling_mean_20=float(sm))
            smoothed=np.stack(smoothed)
            x=frames[0][1]['update'].to_numpy()
            ax.fill_between(x,smoothed.min(axis=0),smoothed.max(axis=0),color=color,
                            alpha=.09,linewidth=0,zorder=2)
            ax.plot(x,smoothed.mean(axis=0),color=color,ls=ls,marker=marker,
                    markevery=60,ms=3.2,lw=1.25,label=LABELS[regime],zorder=3)
    for ax,(_,ylabel) in zip(axes,metrics):
        ax.set_ylabel(ylabel)
        ax.set_xlim(0,500)
        ax.xaxis.set_major_locator(MultipleLocator(100))
        ax.grid(axis='y')
        ax.tick_params(labelbottom=True)
        ax.set_xlabel('PPO 更新次数')
    axes[0].set_ylim(bottom=0)
    axes[0].yaxis.set_major_locator(MaxNLocator(4))
    axes[1].axhline(0,color='#555555',lw=.65,zorder=0)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
    axes[1].yaxis.set_major_locator(MaxNLocator(4))
    axes[2].set_yscale('log')
    axes[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    panel_titles(fig,axes,['总训练损失','策略损失','成本价值损失'])
    handles=[Line2D([],[],color=color,ls=ls,marker=marker,ms=3.5,lw=1.25,label=LABELS[g])
             for g,_,color,ls,marker in specs]
    legend(fig,handles,4,y=.995)
    caption=('训练过程诊断，不是测试块性能证据。四个Alibaba设置R5-2、R5-3、R10、R20各使用原登记模型种子101、198、295，'
             '不含事后种子392、489或Azure模型。横轴为PPO 更新次数update=1–489，每条轨迹覆盖4,005,888个环境步。'
             '三个面板分别直接读取loss、actor_loss、cost_value_loss，均为每次更新的优化日志统计，不重新计算训练损失。'
             '浅细线为全部3个种子的原始轨迹；粗线为先对每个种子做尾随20次更新滑动平均、再对3种子求算术均值；'
             '前19次用实际已有更新数计算，不补值、不删去初期峰值。浅色带为3个已平滑种子的最小值至最大值，'
             '仅描述已观测种子范围，不是SD、SEM或置信区间。成本价值损失严格为正、跨数量级，故仅(c)用对数纵轴；'
             '(a)(b)用线性纵轴，策略损失允许负值。各设置训练目标尺度可能不同，绝对损失值不能直接用来排名策略性能。'
             '总损失含策略、多个价值/风险辅助损失及熵项，不等于(b)+(c)，也不是单一服务成本。学习率与熵系数随训练衰减；'
             '损失曲线及策略损失趋近零均不单独证明性能收敛、风险约束有效或测试优势。最终检查点由验证表现选择，'
             '不一定是最后一次更新或最低损失处；本图展示完整训练过程，不用损失重新选择检查点。')
    # Keep full external explanation; no footer prose inside the image.
    save(fig,'fig4_9_训练损失变化',caption,'三面板训练损失折线图（原始轨迹＋20更新滑动均值及种子范围）',sources)

FIGURES={str(i):f for i,f in enumerate([fig1,fig2,fig3,fig4,fig5,fig6,fig7,fig8,fig9,fig10,fig11],1)}

def axis_semantics(label):
    if label in ('实验设置','实验设置与探测预算','信息条件'):
        return '无（分类）','分类，不作连续数值解释'
    if label=='PPO 更新次数':
        return '次','正整数；本批训练实际记录1–489'
    if '（pp）' in label:
        return '百分点（pp）','−100–100（两个比例的差×100）'
    if '（%）' in label:
        return '百分比（%）','0–100'
    if '概率' in label or '实际可行比例' in label:
        return '无量纲','0–1'
    if label=='Brier 分数':
        return '无量纲','0–1（二分类）'
    if '成本价值损失' in label:
        return '损失值','≥0（均方误差）；对数轴仅显示>0'
    if '损失' in label:
        return '损失值','实数，可正可负'
    return '无量纲','按指标定义'


def write_coordinate_inventory(manifest):
    rows=[]
    for m in manifest:
        name=m['name']; data=read(OUT/'data'/f'{name}_data.csv')
        for ax in m['axes']:
            panel=ax['panel']; sub=data
            if name.startswith(('fig4_3','fig4_5','fig4_6','supp4_1')):
                sub=data[data.regime==REGIMES[ord(panel)-ord('a')]]
            elif name.startswith('fig4_2'):
                sub=data[(data.metric==('ontime_rate_all' if panel=='a' else 'violation_rate_true'))]
            elif name.startswith('fig4_4'):
                sub=data[data.reference==('GRU+random-probe' if panel=='a' else 'GRU+random-probe@K7')]
            elif name.startswith('fig4_8'):
                sub=data[data.comparison==('C1_decoupled_minus_matched' if panel=='a' else 'C2_decoupled_minus_learned_probe')]
            elif name.startswith('fig4_9'):
                sub=data[data.metric=={'a':'loss','b':'actor_loss','c':'cost_value_loss'}[panel]]
            xs=ys=None; direction='—'
            if name.startswith('fig4_1'): ys=sub['mean']
            elif name.startswith('fig4_2'): ys=sub['mean']
            elif name.startswith('fig4_3'): xs=sub.violation_rate;ys=sub.ontime_rate
            elif name.startswith(('fig4_4','fig4_7','fig4_8')):
                xs=sub['mean']
                direction=('当前探测规则 − 随机探测；正值表示准时完成率提高' if not name.startswith('fig4_8') else
                           ('解耦控制器 − 匹配基线；正值表示提高' if panel=='a' else '解耦控制器 − 自身探测头；正值表示提高'))
            elif name.startswith('fig4_5'):xs=sub.reject_rate;ys=sub.violation_rate
            elif name.startswith('fig4_6'):xs=sub.mean_predicted;ys=sub.observed_feasible
            elif name.startswith('fig4_9'):xs=sub['update'];ys=sub.raw_value
            elif name.startswith('supp4_1'):
                xs=sub.reject_rate;ys=sub['mean']
                direction='校准机会准入 − 点估计准入；负值表示违约率降低'
            elif name.startswith('supp4_2'):
                xs=None; ys=None
                direction='箱内平均预测概率 − 实际可行比例；正值表示过度自信' if panel=='a' else '越低表示概率预测误差越小'
            def observed(series):
                return '分类' if series is None else f"{series.min():.5g}–{series.max():.5g}"
            def display(label,limits,ticks):
                return '、'.join(ticks) if label in ('实验设置','实验设置与探测预算','信息条件') else f"{limits[0]:.4g}–{limits[1]:.4g}"
            xlab=ax['x_label']; ylab=ax['y_label']; xu,xd=axis_semantics(xlab);yu,yd=axis_semantics(ylab)
            rows.append(dict(文件=name,子图=panel or '单图',子图标题=ax['title'] or '—',
                横坐标=xlab,横坐标单位=xu,横坐标指标取值范围=xd,横坐标实际记录范围=observed(xs),
                横坐标绘图显示范围或类别=display(xlab,ax['x_limits'],ax['x_tick_labels']),横坐标尺度=ax['x_scale'],
                纵坐标=ylab,纵坐标单位=yu,纵坐标指标取值范围=yd,纵坐标实际记录范围=observed(ys),
                纵坐标绘图显示范围或类别=display(ylab,ax['y_limits'],ax['y_tick_labels']),纵坐标尺度=ax['y_scale'],
                差值定义或方向=direction))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'docs/实验结果图坐标汇总.csv',index=False,encoding='utf-8-sig')
    lines=['# 实验结果图横纵坐标汇总','',
           '共11个独立图、29个子图。以下分开列示指标允许取值、实际绘图数据记录、显示边界；后两者不等同。',
           '比例均值或差值表的“实际记录范围”仅列点估计（图4-2也含种子均值），不包含误差区间端点；显示边界覆盖全部区间。训练图列全部原始日志值，不是平滑值范围。',
           '全到达任务准时完成率：全部到达任务为分母，拒绝和未服务计不准时。接纳任务违约率：未被拒绝任务为分母，使用真实完成结果，未服务与溢出计为违约。',
           '实际可行比例：按节点放置事件的可行性判定统计，不等同于全到达任务端到端准时完成率。pp为百分点，不是相对百分比。',
           '图4-6概率/比例允许取值0–1；绘图区到1.02只是留白。图4-9实际更新记录1–489，显示0–500。图4-3各面板局部放大，范围不同，不宜直接比较距离和斜率。',
           '图4-4、4-7、4-8为横向点区间图：横轴为效应量，纵轴为分类设置。','']
    for axis in ('横','纵'):
        cols=['文件','子图',axis+'坐标',axis+'坐标单位',axis+'坐标指标取值范围',axis+'坐标实际记录范围',axis+'坐标绘图显示范围或类别',axis+'坐标尺度']
        lines += ['## '+axis+'坐标','', '| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
        for row in rows:lines.append('| '+' | '.join(str(row[c]).replace('|','/') for c in cols)+' |')
        lines.append('')
    cols=['文件','子图','差值定义或方向']
    lines+=['## 差值定义与方向','', '| '+' | '.join(cols)+' |','|---|---|---|']
    for row in rows:
        if row['差值定义或方向']!='—':lines.append('| '+' | '.join(str(row[c]) for c in cols)+' |')
    (OUT/'docs/实验结果图坐标汇总.md').write_text('\n'.join(lines)+'\n')


def main():
    global OUT,EXPORT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',nargs='+',choices=list(FIGURES),default=list(FIGURES))
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args();OUT=args.output;EXPORT=args.export
    style()
    for k in args.only: FIGURES[k]()
    existing_path=OUT/'manifest.json'
    existing=json.loads(existing_path.read_text()) if existing_path.exists() else []
    updated={m['name']:m for m in existing}
    updated.update({m['name']:m for m in MANIFEST})
    MANIFEST[:]=sorted(updated.values(),key=lambda m: (m['name'].startswith('supp'),m['name']))
    (OUT/'manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2))
    caption=['# 研究二：图型分析与配图说明','',
        '使用 scipilot-figure-skill；中文学位论文风格，宽160 mm（6.3 in），按最终尺寸排版。',
        '只读现有结果，不训练、不重跑实验；原8张图及原绘图脚本保持不变。',
        '每个实验结果单独导出一张图，可包含(a)、(b)等子图，不生成总览拼图或合集PDF。',
        '图内不放统计解释段落；样本量、区间口径、数据块和限制等放在本文档或正文中。',
        '普通95%区间只含窗口抽样不确定性，不能称作跨种子区间。无显著性星号；确认性差值图同时显示Bonferroni区间。',
        '最终图为PDF/SVG矢量与600 dpi PNG；灰度图用于检查。SVG保留可编辑文字，跨机器需有Times New Roman和Songti SC，正式插文优先PDF。',
        '', '## 逐图图注','']
    for m in MANIFEST:
        caption += [f"### {m['name']}",f"- 图型：{m['kind']}；尺寸：{m['size_inches'][0]} × {m['size_inches'][1]} in。",
                    '- 正文说明（不嵌入图片）：'+m['caption'],'- 来源：'+ '; '.join('`'+s+'`' for s in m['sources']),'']
    (OUT/'docs/图型分析与图注.md').write_text('\n'.join(caption))
    write_coordinate_inventory(MANIFEST)
    index=['# 独立结果图索引','',
           '共11个独立结果图：图4-1至4-9，以及补图S4-1、S4-2。每个结果单独一个图文件；同一结果内可含(a)、(b)等子图。',
           '不生成总览拼图或合集PDF，图内不放底部解释段落。',
           '图4-9为训练损失变化，含总训练损失、策略损失、成本价值损失三个子图。',
           '', '| 图文件 | 图型 | 查看与下载 |','|---|---|---|']
    for m in MANIFEST:
        n=m['name']
        index.append(f"| **{n}** | {m['kind']} | [PNG](figures/{n}.png) · [PDF](figures/{n}.pdf) · [SVG](figures/{n}.svg) |")
    index += ['', '坐标与统计口径：[坐标汇总](docs/实验结果图坐标汇总.md) · [正文说明](docs/图型分析与图注.md) · [目录说明](README.md)']
    (OUT/'独立结果图索引.md').write_text('\n'.join(index)+'\n')



if __name__=='__main__':main()
