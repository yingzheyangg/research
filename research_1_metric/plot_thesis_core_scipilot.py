"""Replot three thesis figures from frozen result tables, with SciPilot QA.

Run with /Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python.
No simulations or baseline selections are changed. Figure 3 explicitly uses
static confirmation trials (n=60) and dynamic_v2 trials (n=30), not the erroneous
confirmation dynamic report. All per-trial plotted inputs are exported.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter,MaxNLocator
from PIL import Image

SKILL=Path('/Users/sienna/.codex/skills/scipilot-figure-skill')
sys.path.insert(0,str(SKILL/'scripts'))
from setup_style import setup_style
from visual_qa import audit_layout,render_preview
from layout_tools import add_panel_labels
from export_figure import export_figure
from . import stats as st

HERE=Path(__file__).resolve().parent
PUB=HERE/'results/publication'
OUT=PUB/'thesis_core_scipilot_20261101'
SOURCES={
 'indicator':PUB/'claims/research_1_claim_indicator.csv',
 'construct':PUB/'claims/research_1_claim_construct.csv',
 'visibility':PUB/'claims/research_1_claim_visibility.csv',
 'static':PUB/'claim3_confirmation_v1/static_summary.csv',
 'dynamic':PUB/'claim3_dynamic_v2/summary.csv',
 'dynamic_stats':PUB/'claim3_dynamic_v2/statistics.csv',
}
COLORS={'entropy':'#009E73','critic':'#777777','game_raw':'#D55E00','mean_combine':'#7A5195','equal':'#0072B2',
        'compute':'#0072B2','network':'#D55E00','storage':'#009E73'}
METHODS=['entropy','critic','game_raw','mean_combine','equal']
NAMES={'entropy':'熵权','critic':'CRITIC','game_raw':'原始博弈','mean_combine':'算术平均','equal':'等权'}
MM=1/25.4


def ci(v):
    v=np.asarray(v,float)
    if not np.isfinite(v).all():raise ValueError('nonfinite plotted observations')
    mean,lo,hi=st.bootstrap_ci(v,n_boot=10000,rng=20261101)
    return float(mean),float(lo),float(hi)


def init():
    setup_style(journal='general',lang='zh',serif_for_zh=True,constrained_layout=False)
    # Latin glyphs use Times; Chinese falls back to Songti on this host.
    plt.rcParams.update({'font.family':['Times New Roman','Songti SC','Noto Sans CJK SC'],
        'font.serif':['Times New Roman','Songti SC'],'font.size':8.5,'axes.labelsize':8.5,
        'axes.titlesize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
        'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.top':False,'ytick.right':False,'xtick.minor.top':False,'ytick.minor.right':False,
        'xtick.direction':'out','ytick.direction':'out',
        'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':100,
        'savefig.bbox':None,'axes.unicode_minus':False,'axes.grid':False,
        'mathtext.fontset':'stix','lines.linewidth':1.1,'pdf.fonttype':42,'svg.fonttype':'none'})
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'qa').mkdir(exist_ok=True);(OUT/'plot_data').mkdir(exist_ok=True)


def panel_title(ax,title):
    ax.set_title(title,pad=9)
    ax.grid(axis='x',color='#dddddd',linewidth=.45,zorder=0)
    ax.set_axisbelow(True)


def distributions(ax,series,labels,colors,log=False):
    """Horizontal IQR + every trial + arithmetic mean and bootstrap CI."""
    for i,(values,color) in enumerate(zip(series,colors)):
        v=np.asarray(values,float);rng=np.random.default_rng(800+i)
        ax.boxplot([v],positions=[i],orientation='horizontal',widths=.47,patch_artist=True,showfliers=False,
                   manage_ticks=False,boxprops={'facecolor':color,'alpha':.14,'edgecolor':color,'linewidth':.7},
                   whiskerprops={'color':color,'linewidth':.6},capprops={'color':color,'linewidth':.6},
                   medianprops={'color':color,'linewidth':1})
        ax.scatter(v,i+rng.uniform(-.19,.19,len(v)),s=7,color=color,alpha=.38,edgecolors='none',zorder=2)
        mean,lo,hi=ci(v)
        ax.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt='D',ms=3.3,color=color,
                    markeredgecolor='white',markeredgewidth=.45,elinewidth=1.3,capsize=2.2,zorder=4)
    ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.55,-.6)
    if log:
        ax.set_xscale('log');ax.xaxis.set_major_formatter(ScalarFormatter())
    else:
        ax.set_xlim(left=0);ax.xaxis.set_major_locator(MaxNLocator(4))


def layout_labels(fig,axes):
    add_panel_labels(fig,axes=axes,style='ieee',fontsize=9,
                     x_offset_pt=0,y_offset_pt=9,ha='left',va='bottom')


def save(fig,stem,export=False):
    fig.set_dpi(100);fig.canvas.draw()
    issues=audit_layout(fig)
    print(stem,'layout',issues)
    if any(level in ('FAIL','WARN') for level,_ in issues):
        (OUT/'qa'/f'{stem}_layout.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2))
        raise RuntimeError(f'layout issues: {stem}')
    (OUT/'qa'/f'{stem}_layout.json').write_text(json.dumps({'status':'PASS','issues':issues},indent=2))
    render_preview(fig,str(OUT/'qa'/f'{stem}_preview.png'),dpi=180)
    if export:
        export_figure(fig,str(OUT/stem),formats=['pdf','svg','png'],dpi=600,
                      size_inches=tuple(fig.get_size_inches()),tight=False,grayscale_preview=False)
        # Skill grayscale helper crops and rewrites the color PNG; preserve exact
        # physical dimensions by converting the already exported PNG ourselves.
        with Image.open(OUT/f'{stem}.png') as im:
            im.convert('L').save(OUT/'qa'/f'{stem}_grayscale.png',dpi=(600,600))
    plt.close(fig)


def trend(ax,data,metric,draw_legend=False):
    handles=[]
    for g,label,marker,ls in [('compute','计算','o','-'),('network','通信','s','--'),('storage','存储','^','-.')]:
        sub=data[data.group==g];levels=sorted(sub.scale.unique())
        arr=np.array([ci(sub[sub.scale==k][metric]) for k in levels]);mean,lo,hi=arr.T
        ax.errorbar(levels,mean,yerr=[mean-lo,hi-mean],color=COLORS[g],marker=marker,
                    linestyle=ls,ms=3.4,capsize=2,elinewidth=.7,label=label)
        handles.append(Line2D([],[],color=COLORS[g],marker=marker,linestyle=ls,label=label,ms=3.5))
    ax.set_xticks([.6,1.,1.6]);ax.set_xlim(.53,1.67);ax.set_xlabel('资源倍率')
    ax.grid(False);ax.grid(axis='y',color='#dddddd',lw=.45);ax.set_axisbelow(True)
    return handles


def fig1(export):
    source=pd.read_csv(SOURCES['indicator']);construct=pd.read_csv(SOURCES['construct'])
    macro=source.groupby(['trial','arm'],as_index=False).completion_ratio.mean()
    construct=construct.groupby(['trial','group','scale'],as_index=False)[['score_mean','time_ratio','score_time_spearman']].mean()
    macro.to_csv(OUT/'plot_data/fig1a.csv',index=False);construct.to_csv(OUT/'plot_data/fig1bc.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(170*MM,80*MM),dpi=100)
    fig.subplots_adjust(left=.115,right=.985,bottom=.24,top=.79,wspace=.75)
    arms=['C','C+N','C+S','C+N+S'];colors=['#777777','#0072B2','#009E73','#D55E00']
    distributions(axes[0],[macro[macro.arm==m].completion_ratio for m in arms],
                  ['仅计算','计算+通信','计算+存储','完整三维'],colors,log=True)
    axes[0].set_xlabel('完成时间比 C（对数轴）');panel_title(axes[0],'维度增量价值')
    axes[0].set_xticks([1,10,100]);axes[0].set_xticklabels(['1','10','100'])
    # Limits include every individual trial; no tail clipping.
    axes[0].set_xlim(.9,max(110,macro.completion_ratio.max()*1.12))
    handles=trend(axes[1],construct,'score_mean');axes[1].set_ylabel('平均综合评分');panel_title(axes[1],'资源变化响应')
    axes[1].set_ylim(0,.27);axes[1].set_yticks([0,.1,.2])
    trend(axes[2],construct,'score_time_spearman');axes[2].set_ylabel(r'Spearman $\rho(s,-T)$')
    axes[2].set_ylim(0,1);axes[2].set_yticks([0,.5,1]);panel_title(axes[2],'合成效标关联')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.68,1.0),ncol=3,frameon=False,columnspacing=1.5)
    layout_labels(fig,axes);save(fig,'fig1_indicator_validity',export)


def fig2(export,short_labels=False):
    d=pd.read_csv(SOURCES['visibility'])
    d=d[(d['mask']=='attribute')&(d.weight=='game')]
    cols=['weight_error_full','score_mae_full','rank_reversal_full']
    trial=d.groupby(['trial','ratio','arm'],as_index=False)[cols].mean()
    trial.to_csv(OUT/'plot_data/fig2.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(170*MM,73*MM),dpi=100)
    fig.subplots_adjust(left=.105,right=.98,bottom=.27,top=.80,wspace=.65)
    styles=[('mean','均值填补','#009E73','s','--',6.,'none',2),
            ('zero','填 0','#0072B2','^',':',4.,'#0072B2',3),
            ('unknown','未知排除 ⊥','#D55E00','o','-',3.3,'#D55E00',4)]
    metrics=[(cols[0],r'权重 L1 误差','权重估计偏差'),(cols[1],'评分平均绝对误差','节点评分偏差'),(cols[2],'秩反转率','节点排序偏差')]
    if short_labels:
        metrics=[(cols[0],'权重偏差（L1）','权重估计偏差'),
                 (cols[1],'评分偏差（MAE）','节点评分偏差'),
                 (cols[2],'秩反转率','节点排序偏差')]
    for ax,(metric,ylabel,title) in zip(axes,metrics):
        for arm,label,color,marker,ls,ms,fill,zorder in styles:
            sub=trial[trial.arm==arm];xs=sorted(sub.ratio.unique())
            arr=np.array([ci(sub[sub.ratio==x][metric]) for x in xs]);c,lo,hi=arr.T
            ax.errorbar(xs,c,yerr=[c-lo,hi-c],color=color,ls=ls,marker=marker,
                        markersize=ms,markerfacecolor=fill,markeredgewidth=.9,capsize=2,elinewidth=.7,zorder=zorder)
        ax.set_xlim(.15,.85);ax.set_xticks([.2,.4,.6,.8]);ax.set_xlabel('公开节点比例' if short_labels else '训练节点可见比例')
        ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(MaxNLocator(4));ax.set_ylabel(ylabel);panel_title(ax,title)
        ax.grid(False);ax.grid(axis='y',color='#ddd',lw=.45)
    handles=[Line2D([],[],color=color,ls=ls,marker=mk,ms=ms,markerfacecolor=fill,label=label)
             for arm,label,color,mk,ls,ms,fill,z in [styles[2],styles[1],styles[0]]]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,columnspacing=2)
    layout_labels(fig,axes);save(fig,'fig2_unknown_semantics',export)


def fig3(export):
    static=pd.read_csv(SOURCES['static'])
    macro=static.groupby(['trial','method'],as_index=False)[['mean_regret','p90','cvar90']].mean()
    dynamic=pd.read_csv(SOURCES['dynamic'])
    dynamic=dynamic[(dynamic.layer=='closed')&(dynamic.target==.6)&(dynamic['mode']=='queue_compete_noise')&dynamic.method.isin(METHODS)]
    macro.to_csv(OUT/'plot_data/fig3_static.csv',index=False);dynamic.to_csv(OUT/'plot_data/fig3_dynamic.csv',index=False)
    forest=[];pivot=macro.pivot(index='trial',columns='method',values='mean_regret')
    for m in ['entropy','critic','mean_combine','equal']:
        a=pivot.game_raw.to_numpy();b=pivot[m].to_numpy()
        b=np.where(np.isclose(a,b,rtol=1e-10,atol=1e-12),a,b)
        forest.append(dict(baseline=m,**st.paired_summary(a,b,rng=20261101,n_boot=10000,higher_is_better=False)))
    for row,adj in zip(forest,st.holm([r['p'] for r in forest])):row['p_holm']=adj['p_adj']
    pd.DataFrame(forest).to_csv(OUT/'plot_data/fig3_static_pairs_reanalysis.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(170*MM,132*MM),dpi=100)
    fig.subplots_adjust(left=.115,right=.98,bottom=.13,top=.90,hspace=.65,wspace=.62)
    aa=axes.ravel()
    distributions(aa[0],[1+macro[macro.method==m].mean_regret for m in METHODS],[NAMES[m] for m in METHODS],[COLORS[m] for m in METHODS],log=True)
    aa[0].set_xlabel('1 + 平均 regret（对数轴）');panel_title(aa[0],'静态任务选择（n = 60）')
    aa[0].set_xticks([1,10,100,1000]);aa[0].set_xticklabels(['1','10','100','1000']);aa[0].set_xlim(.9,1100)
    for i,row in enumerate(forest):
        c=row['mean_diff'];lo=row['diff_lo'];hi=row['diff_hi'];m=row['baseline']
        aa[1].errorbar(c,i,xerr=[[c-lo],[hi-c]],fmt='D',ms=4,color=COLORS[m],capsize=3,elinewidth=1.15)
    aa[1].set_yticks(range(4),[NAMES[r['baseline']] for r in forest]);aa[1].set_ylim(3.6,-.6)
    aa[1].axvline(0,color='#555555',ls='--',lw=.8);aa[1].set_xlabel('原始博弈 − 对照的平均 regret')
    aa[1].xaxis.set_major_locator(MaxNLocator(4));panel_title(aa[1],'静态配对差值（95% CI）')
    distributions(aa[2],[dynamic[dynamic.method==m].mean_wait for m in METHODS],[NAMES[m] for m in METHODS],[COLORS[m] for m in METHODS])
    aa[2].set_xlabel('平均等待时间 / s');panel_title(aa[2],'动态等待时间（n = 30）')
    distributions(aa[3],[dynamic[dynamic.method==m].mean_ratio for m in METHODS],[NAMES[m] for m in METHODS],[COLORS[m] for m in METHODS])
    aa[3].set_xlabel('平均响应时间比（静态服务参照）');panel_title(aa[3],'动态总体响应（n = 30）')
    layout_labels(fig,list(aa));save(fig,'fig3_game_comparison',export)


def documentation():
    files={key:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for key,path in SOURCES.items()}
    (OUT/'provenance.json').write_text(json.dumps(dict(operation='replot only, no simulation rerun',sources=files,
        skill=str(SKILL/'SKILL.md'),font='Times New Roman + Songti SC fallback',
        sizes_mm={'fig1':[170,80],'fig2':[170,73],'fig3':[170,132]},png_dpi=600,
        estimand='arithmetic mean on original scale, bootstrap resample independent trial 10000 times, seed 20261101',
        new_stats='fig3 static macro paired difference descriptive reanalysis, Holm over four baselines, not a new preregistered test'),ensure_ascii=False,indent=2))
    static=pd.read_csv(OUT/'plot_data/fig3_static.csv');dyn=pd.read_csv(OUT/'plot_data/fig3_dynamic.csv')
    pairs=pd.read_csv(OUT/'plot_data/fig3_static_pairs_reanalysis.csv')
    dstats=pd.read_csv(SOURCES['dynamic_stats'])
    lines=['# 正文核心图重绘说明与可直接使用的图注','',
        '本次仅重绘已存档的结果表，不改变实验、方法、任务或随机种子。图1、图2使用claims目录的30次试验快照，图3上排使用静态独立确认摘要60次试验，下排使用已通过事件核验的dynamic_v2闭环结果30次试验。不同样本数分别标明，不能把它们合并视为同一次实验。','',
        '## 图形规范','',
        '按中文学位论文正文宽170 mm设计。图1高80 mm、图2高73 mm、图3高132 mm。建议Word按上述厘米尺寸插入；PDF优先用于矢量排版，PNG为600 dpi，SVG可编辑。字为Times New Roman与宋体类Songti混排，轴标8.5 pt、刻度8 pt。颜色采用Okabe–Ito系，辅以线型、点形；灰度审阅文件保存在qa目录。','',
        '数据剖析发现指标消融和静态regret明显右偏，组间比较采用水平箱线、逐trial散点叠加算术均值及bootstrap区间；对数轴只改变显示，统计均值与区间仍在原始尺度上计算。所有试验点都保留。资源倍率和可见比例是有序连续变量，使用线型和点形冗余编码；不连接无序方法类别。备选图型为分组柱叠加试验点或纯配对差值图；因偏态和尾部跨度，当前选择更能显示数据分布。','',
        '## 图1 多维指标体系的增量价值与评分响应','',
        '图注：（a）仅计算、计算加通信、计算加存储和完整三维方案的trial内跨任务类型平均完成时间比C=T_selected/T_best，横轴为对数轴；（b）分别改变计算、通信或存储资源倍率时的平均综合评分；（c）综合评分与负任务完成时间的Spearman相关系数。每组n=30个独立trial，倍率实验先在trial内聚合重复任务。箱体为25%—75%分位数，中线为中位数，须线为1.5 IQR范围内观测值；散点显示全部trial；菱形或折线为算术均值，误差线为trial bootstrap 95%区间。图中无显著性星号。','',
        '解读：完整三维的平均C为3.397，仅计算为20.755，计算加通信为3.576，计算加存储为4.413。完整三维相对计算加通信的平均时间差异不确定，不能宣称显著优于所有双维方案。倍率响应检验方向一致性，评分—负完成时间相关性检验合成效标联系；通信相关性低于其他维度。完成时间模型仍使用相同资源变量，因此不是独立硬件实测验证。计算倍率组使用GPU任务，不外推为全部计算范式均获同强度验证。','',
        '## 图2 不同训练可见度下的缺失处理偏差','',
        '图注：（a）相对于完整信息参考权重的L1误差；（b）共同可见节点评分的平均绝对误差；（c）相对于参考排序的秩反转率。图示属性相关可见机制、原始博弈赋权；各可见比例分别用训练可见样本拟合权重，冻结后在测试快照评价；工程边界和理想点构造规则固定。n=30独立trial，点为均值，误差线为trial bootstrap 95%区间。均值填补与未知排除曲线在数值精度内重合，空心方框与实心圆共同显示该重合；不能据此宣称未知优于所有插补。','',
        '解读：可见比例0.4时，未知排除的权重/评分/排序误差为0.0531、0.00735、0.0192，填零为0.3870、0.06035、0.1714。支持未知与零资源语义区别，不能证明恢复了隐藏信息或消除了非随机公开导致的选择偏差。不是部署时重新计算冻结权重的实验。','',
        '## 图3 原始博弈组合的静态效用与动态表现','',
        '图注：（a）五种赋权方法的静态平均任务regret，先trial内对四个资源结构等权平均，再比较60个独立trial；横轴显示1+regret的对数尺度。（b）原始博弈相对四个赋权基线的trial配对平均regret差值和95%bootstrap区间，负值有利；该面板是对存档摘要的描述性重分析，四个基线采用Holm校正，完整统计见plot_data/fig3_static_pairs_reanalysis.csv。（c）（d）dynamic_v2中先导目标0.6、排队+竞争+噪声条件的平均等待和平均响应时间比，n=30独立trial。五种赋权共用同一队列感知匹配规则；此图只比较赋权模块，EFT和最小积压两个不同选择策略仍完整保留于原dynamic_v2报告及统计表，不以本图证明优于全部调度算法。上下排为不同实验，不合并统计。','',
        '| 方法 | 静态平均regret（n=60） | 动态平均等待/s（n=30） | 动态响应时间比（n=30） |','|---|---:|---:|---:|']
    for m in METHODS:
        a=static[static.method==m].mean_regret.mean();b=dyn[dyn.method==m]
        lines.append(f'| {NAMES[m]} | {a:.3f} | {b.mean_wait.mean():.3f} | {b.mean_ratio.mean():.3f} |')
    lines+=['','静态差值的重分析：','', '| 对照 | 原始博弈−对照 | 95%配对区间 | Holm p |','|---|---:|---|---:|']
    for _,row in pairs.iterrows():lines.append(f'| {NAMES[row.baseline]} | {row.mean_diff:.3f} | [{row.diff_lo:.3f}, {row.diff_hi:.3f}] | {row.p_holm:.4g} |')
    dr=dstats[(dstats.layer=='closed')&(dstats.target==.6)&(dstats['mode']=='queue_compete_noise')&(dstats.baseline=='entropy')&(dstats.metric=='mean_wait')].iloc[0]
    lines+=['',f'动态等待的原始统计表显示，原始博弈相对熵权差值为{dr.mean_diff:.3f}s，未调整的配对95%区间为[{dr.diff_lo:.3f}, {dr.diff_hi:.3f}]s，原报告家族内Holm p={dr.p_holm:.4g}。但其等待时间仍高于CRITIC、算术平均和等权，总体响应也未显示普遍优势。因此只报告条件性的局部改善；不以静态优势和动态局部优势拼接成全面最优结论。','',
        '## 来源审计与先前文字更正','',
        '上一轮confirmation_v1/REPORT.md把动态差值方向写反：CSV定义为原始博弈减去基线，原始博弈等待230.307秒，高于CRITIC184.186秒、算术平均200.982秒和等权189.309秒，不能写为相对三者等待降低。本次图3不采用该动态确认报告。其脚本到达间隔由先导样本间隔公式换算，并未调用EFT忙碌比例标定，故也不采用其“0.6已标定利用率”解释。','',
        '旧claims报告泛称DIMS统一前需重跑；本次仅使用其中指标分组明确为C=(CPU,GPU,NPU)、N=(带宽,网络吞吐)、S=(内存,内存带宽,本地I/O,磁盘)的图1快照，以及逐指标无监督game赋权的图2快照。后者的逐指标熵权/CRITIC/game、TOPSIS及匹配函数不读取维度分组来改变指标权重，分组调整并不等于其所有评分数值必然变化。当前没有声称旧文件已按新代码重新执行。各输入哈希和确切来源见provenance.json。','',
        '## 插入正文建议','',
        '正文保留三张图；图1论证多维信息的增量价值与合成任务关联，图2论证未知语义相对填零的保真度，图3论证原始博弈相对部分基线的条件性收益与局限。没有额外筛选有利试验、删除不利权重基线或新造显著性星号。建议论文命题三表述为“原始博弈在指定条件和比较对象下具有局部效用”，不能称为“已经证明组合必要或对所有方法最优”。','',
        '复现重绘：','', '```bash',
        '/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python -m research_1_metric.plot_thesis_core_scipilot --export','```']
    (OUT/'图注与结果说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--export',action='store_true');a=parser.parse_args()
    init();fig1(a.export);fig2(a.export);fig3(a.export);documentation()

if __name__=='__main__':main()
