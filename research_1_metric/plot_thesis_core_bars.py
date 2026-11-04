"""User-approved mean bars + trial points for the original three core figures.

Replot only. fig3 restores shared-state replay / closed-loop response / measured
busy fraction, all from the same frozen dynamic_v2 dataset (n=30). No experiment
or method definition is imported from mutable simulation runners.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter,MaxNLocator
from PIL import Image
from . import plot_thesis_core_scipilot as base

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/publication/thesis_core_bars_20261101'
DYNAMIC=HERE/'results/publication/claim3_dynamic_v2/summary.csv'
METHODS=['entropy','critic','game_raw','mean_combine','equal','eft','least_backlog']
COLORS={**base.COLORS,'eft':'#222222','least_backlog':'#56B4E9'}
NAMES={**base.NAMES,'eft':'最小预计\n完成时间','least_backlog':'最小预计\n积压'}
MM=base.MM


def mean_bar(ax,x,values,width,color,hatch='',log=False,seed=1):
    """Bar endpoint equals arithmetic mean; log bars start at one, never zero."""
    v=np.asarray(values,float)
    if not np.isfinite(v).all():raise ValueError('nonfinite plotted data')
    if log and (v<=0).any():raise ValueError('nonpositive log data')
    mean,lo,hi=base.ci(v)
    bottom=1 if log else 0
    ax.bar(x,mean-bottom,width,bottom=bottom,facecolor=color,alpha=.70,
           edgecolor='#333333',linewidth=.55,hatch=hatch,zorder=2)
    jitter=np.random.default_rng(seed).uniform(-.30*width,.30*width,len(v))
    ax.scatter(x+jitter,v,s=6,color='#303030',alpha=.24,linewidths=0,zorder=3)
    ax.errorbar(x,mean,yerr=[[mean-lo],[hi-mean]],fmt='none',ecolor='#111111',
                capsize=2.5,elinewidth=.9,capthick=.85,zorder=4)
    return dict(mean=mean,ci_lo=lo,ci_hi=hi,n=len(v))


def figure1(export):
    source=pd.read_csv(base.SOURCES['indicator']);construct=pd.read_csv(base.SOURCES['construct'])
    macro=source.groupby(['trial','arm'],as_index=False).completion_ratio.mean()
    construct=construct.groupby(['trial','group','scale'],as_index=False)[['score_mean','time_ratio','score_time_spearman']].mean()
    macro.to_csv(OUT/'plot_data/fig1a.csv',index=False);construct.to_csv(OUT/'plot_data/fig1bc.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(170*MM,83*MM),dpi=100)
    fig.subplots_adjust(left=.09,right=.985,bottom=.27,top=.77,wspace=.70)
    arms=['C','C+N','C+S','C+N+S'];colors=['#777777','#0072B2','#009E73','#D55E00']
    estimates=[]
    for i,(arm,color,hatch) in enumerate(zip(arms,colors,['','///','...','xx'])):
        vals=macro[macro.arm==arm].completion_ratio
        estimates.append(dict(arm=arm,**mean_bar(axes[0],i,vals,.66,color,hatch,log=True,seed=70+i)))
    axes[0].set_yscale('log');axes[0].set_ylim(1,max(100,macro.completion_ratio.max()*1.12))
    axes[0].set_xticks(range(4),['仅计算','计算\n+通信','计算\n+存储','完整\n三维'])
    axes[0].tick_params(axis='x',labelsize=8)
    axes[0].set_yticks([1,3,10,30,100]);axes[0].set_yticklabels(['1','3','10','30','100'])
    axes[0].set_xlabel('指标组合',labelpad=5)
    axes[0].set_ylabel('平均完成时间比');axes[0].set_title('维度增量价值',pad=9)
    axes[0].grid(axis='y',color='#dddddd',lw=.45,zorder=0);axes[0].set_axisbelow(True)
    handles=base.trend(axes[1],construct,'score_mean');axes[1].set_ylabel('平均综合评分')
    axes[1].set_ylim(0,.27);axes[1].set_yticks([0,.1,.2]);axes[1].set_title('资源变化响应',pad=9)
    base.trend(axes[2],construct,'score_time_spearman');axes[2].set_ylabel('Spearman相关系数')
    axes[2].set_ylim(0,1);axes[2].set_yticks([0,.5,1]);axes[2].set_title('合成效标关联',pad=9)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.68,1),ncol=3,frameon=False,columnspacing=1.5)
    base.layout_labels(fig,axes);pd.DataFrame(estimates).to_csv(OUT/'plot_data/fig1_estimates.csv',index=False)
    base.save(fig,'fig1_indicator_validity_bars',export)


def figure3(export):
    d=pd.read_csv(DYNAMIC)
    present=set(d.method.unique())
    if present!=set(METHODS):raise ValueError(f'dataset methods changed: {present}')
    if d.trial.nunique()!=30:raise ValueError('unexpected trial count')
    d=d[d.method.isin(METHODS)]
    replay=d[d.layer=='replay'].copy()
    closed=d[(d.layer=='closed')&(d['mode']=='queue_compete_noise')].copy()
    replay.to_csv(OUT/'plot_data/fig3a.csv',index=False)
    closed.to_csv(OUT/'plot_data/fig3bc.csv',index=False)
    fig,axes=plt.subplots(3,1,figsize=(170*MM,210*MM),dpi=100)
    fig.subplots_adjust(left=.13,right=.98,bottom=.065,top=.925,hspace=.62)
    x=np.arange(len(METHODS));width=.33;all_estimates=[]
    configs=[
        (axes[0],['equal','eft'],replay,'reference','mean_ratio','共同状态单步回放',
         '平均响应时间比',['等权策略轨迹','最小预计完成时间策略轨迹'],True),
        (axes[1],[.3,.6],closed,'target','mean_ratio','同一到达流的闭环响应',
         '平均响应时间比',['先导目标 0.3','先导目标 0.6'],True),
        (axes[2],[.3,.6],closed,'target','node_busy_fraction','到达窗口内的实测负载',
         '节点忙碌占比',['先导目标 0.3','先导目标 0.6'],False),
    ]
    for panel,(ax,groups,frame,key,metric,title,ylabel,leglabels,log) in enumerate(configs):
        for k,group in enumerate(groups):
            for i,method in enumerate(METHODS):
                sub=frame[(frame[key]==group)&(frame.method==method)].sort_values('trial')
                if len(sub)!=30 or sub.trial.nunique()!=30:raise ValueError('pseudo replication or missing trials')
                summary=mean_bar(ax,i+(k-.5)*width,sub[metric],width*.95,COLORS[method],
                                 hatch='' if k==0 else '///',log=log,seed=1000+100*panel+i+10*k)
                all_estimates.append(dict(panel=panel,group=group,method=method,metric=metric,**summary))
        if log:
            ax.set_yscale('log');ax.set_ylim(1,max(120,frame[metric].max()*1.25))
            ticks=[t for t in [1,3,10,30,100,300] if t<ax.get_ylim()[1]]
            ax.set_yticks(ticks);ax.set_yticklabels([str(t) for t in ticks])
        else:
            ax.set_ylim(0,1);ax.set_yticks([0,.2,.4,.6,.8,1])
            for target in (.3,.6):ax.axhline(target,color='#666666',ls='--',lw=.7,zorder=1)
        ax.set_xlim(-.6,len(METHODS)-.4)
        ax.set_xticks(x,[NAMES[m] for m in METHODS]);ax.set_ylabel(ylabel)
        ax.set_xlabel('节点选择方案',labelpad=5)
        ax.set_title(title,pad=10);ax.grid(axis='y',color='#dddddd',lw=.45,zorder=0);ax.set_axisbelow(True)
        handles=[Patch(facecolor='white',edgecolor='#333333',hatch='' if k==0 else '///',label=label)
                 for k,label in enumerate(leglabels)]
        # Fixed figure-level gutters keep legend separate from title/data.
        box=ax.get_position();fig.legend(handles=handles,loc='lower right',bbox_to_anchor=(.98,box.y1+.048),
                                         ncol=2,frameon=False,fontsize=7.5,columnspacing=1.5)
    base.layout_labels(fig,axes)
    pd.DataFrame(all_estimates).to_csv(OUT/'plot_data/fig3_estimates.csv',index=False)
    base.save(fig,'fig3_dynamic_comparison_bars',export)


def docs():
    source={k:v for k,v in base.SOURCES.items() if k in ['indicator','construct','visibility']}
    source['dynamic']=DYNAMIC
    manifest=dict(operation='replot only: original three figures, approved bar/line forms',
        sources={k:dict(path=str(v),sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for k,v in source.items()},
        skill=str(base.SKILL/'SKILL.md'),sizes_mm={'fig1':[170,83],'fig2':[170,73],'fig3':[170,210]},
        dpi=600,bootstrap=dict(unit='trial',resamples=10000,seed=20261101),
        styles='mean bars + 95% CI + all trial points; original fig1b/c and fig2 line plots',
        display='logarithmic bars begin at 1, not zero; busy fraction starts at zero; no data winsorization',
        label_revision='short labels: definitions and logarithmic scale kept in captions')
    (OUT/'provenance.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    lines=['# 正文核心图 柱状图版','',
      '本版严格对应此前选定的三张核心图：图1为指标维度消融、评分响应和合成效标关联；图2为未知、填零和均值填补对照；图3为共同状态回放、闭环响应及实测忙碌比例。仅改变表现形式和布局，不修改原始实验或数值。旧箱线图版保留于thesis_core_scipilot_20261101。','',
      '## 排版与导出','',
      '使用scipilot-figure-skill。正文图宽统一17 cm，图1高8.3 cm、图2高7.3 cm；图3高21 cm，三个子图上下排列，每个面板均保留七种方法与两组结果。坐标轴标题8.5 pt、刻度8 pt、图例7.5—8 pt。中文宋体类字体与Times New Roman混排，PNG为600 dpi，另提供矢量PDF和可编辑SVG。请按所列厘米尺寸插入论文。','',
      '组间比较采用均值柱、trial级bootstrap 95%置信区间，并叠加全部独立试验点。颜色标识方法，斜纹标识第二组条件。图1(a)、图3(a)(b)为对数轴且柱底为1：柱顶才是平均响应/完成时间比，不按柱面积比较；全部trial点和区间保留。图2与图1(b)(c)横轴连续有序，保留折线＋点形/线型冗余编码。','',
      '## 简短坐标标签','',
      '| 子图 | 横坐标 | 纵坐标 |','|---|---|---|',
      '| 图1(a) | 指标组合 | 平均完成时间比 |',
      '| 图1(b) | 资源倍率 | 平均综合评分 |',
      '| 图1(c) | 资源倍率 | Spearman相关系数 |',
      '| 图2(a) | 公开节点比例 | 权重偏差（L1） |',
      '| 图2(b) | 公开节点比例 | 评分偏差（MAE） |',
      '| 图2(c) | 公开节点比例 | 秩反转率 |',
      '| 图3(a) | 节点选择方案 | 平均响应时间比 |',
      '| 图3(b) | 节点选择方案 | 平均响应时间比 |',
      '| 图3(c) | 节点选择方案 | 节点忙碌占比 |','',
      '以上是图内标签。公开节点比例特指训练阶段公开节点数占全节点数的比例；L1为权重差向量的L1范数，MAE为共同可见节点评分相对完整信息参考的平均绝对偏差；Spearman相关系数比较综合评分与负合成任务完成时间。节点忙碌占比为到达窗口内公开节点执行槽占用时间的节点/时间平均，包含网络阶段、本地执行和初始背景占用，不等同CPU/GPU利用率或真实硬件实测。图1(a)、图3(a)(b)仍使用对数刻度，省略轴名中的说明仅为缩短文字，尺度和数据未改变。','',
      '## 图1图注','',
      '图1 多维指标体系的增量价值与评分响应。（a）仅计算、计算加通信、计算加存储及完整三维方案的平均完成时间比C，分母为相同公开且硬可行集合中的最短任务完成时间；纵轴为对数轴，柱底为1。（b）计算、通信和存储资源倍率变化下的平均综合评分。（c）综合评分与负合成任务完成时间的Spearman相关系数。每组n=30个独立trial，重复任务先trial内聚合；柱高/折线点为算术均值，误差线为trial bootstrap 95%CI，淡色点为全部trial均值。无显著性星号。','',
      '图1原始数据保持完整三维3.397、仅计算20.755、计算加通信3.576、计算加存储4.413。存储扩展相对计算加通信的平均时间差异不确定，不改写为显著优于所有低维方案。评分响应是方向检验；合成效标仍共享资源变量，不等同真实硬件验证。','',
      '## 图2图注','',
      '图2 不同训练可见度下缺失处理对度量结果的影响。（a）完整信息参考权重与局部估计权重的L1误差；（b）共同可见节点的评分平均绝对误差；（c）参考排序与局部排序的秩反转率。图示属性相关可见机制、原始博弈赋权；各比例单独使用训练可见样本拟合权重后冻结，工程边界固定，在测试快照上比较。n=30独立trial，点为均值，误差线为trial bootstrap 95%CI。空心方框与实心圆显示均值填补和未知排除曲线重合。','',
      '图2支持未知与零资源语义区分及相对填零的评分保真度；均值填补重合不能解释为未知优于所有插补；不将离线标定实验写成部署时改变冻结权重。','',
      '## 图3图注','',
      '图3 共同状态回放、闭环节点选择和实际负载。（a）先导目标0.6、排队+竞争+噪声条件下，从等权和最小预计完成时间两种参考策略轨迹抽取共同状态，各方法单步回放的平均响应时间比；每个trial先对18个检查点聚合。（b）同一扰动条件下，两种独立先导标定到达率对应的闭环平均响应时间比。（c）对应测试到达窗口的实际节点忙碌比例，水平虚线为先导参考目标0.3、0.6，不是所有方法测试时实际利用率。各组n=30独立trial；七种对照均保留。柱高是算术均值，误差线为trial bootstrap 95%CI，淡色点为全部trial；空白/斜纹分别表示两组参考来源或到达率。图（a）（b）对数轴柱底为1，图（c）线性轴从0开始。','',
      '响应时间比以无排队、无竞争、无噪声的静态最优服务时间为分母，不是动态调度Oracle regret。单步回放不包含未来到达，闭环包含完整共同到达流，两类结果不合并解释。原始博弈和其他赋权共用匹配规则，EFT及最小积压是另外的选择策略。','',
      '本图恢复原dynamic_v2比较，不再混入静态确认集。原始博弈相对熵权的等待时间局部改善需另引用等待统计表，不能从响应时间图直接推断；也不能隐去等权、平均组合、EFT较好的响应结果。统计仍以原始配对检验和Holm校正为准，无新增显著性筛选。','',
      '## 来源和复现','',
      '图1/2使用claims目录原始数据快照；分组及保存值不变，本次没有重跑实验。图3使用claim3_dynamic_v2/summary.csv原始30trial结果。确切源文件及哈希、逐trial绘图数据、均值/区间、EDA和视觉QA均随附，来源版本边界承接旧版图注与结果说明.md。','',
      '```bash',
      '/Users/sienna/.codex/skill-envs/scipilot-figure-skill/bin/python -m research_1_metric.plot_thesis_core_bars --export','```']
    (OUT/'图注与排版说明.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--export',action='store_true');a=parser.parse_args()
    base.OUT=OUT;base.init()
    figure1(a.export);base.fig2(a.export,short_labels=True);figure3(a.export);docs()

if __name__=='__main__':main()
