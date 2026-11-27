# -*- coding: utf-8 -*-
"""研究二验证图：训练稳定性、训练效率和场景性能。只读已有结果。"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
OUT=RESULTS/'figures/chapter4_validation'
SKILL=Path(os.environ.get('SCIPILOT_SCRIPTS_DIR',str(Path.home()/'.codex/skills/scipilot-figure-skill/scripts')))
sys.path.insert(0,str(SKILL))
from setup_style import setup_style
from visual_qa import audit_layout,render_preview
from export_figure import export_figure
from layout_tools import add_panel_labels

REGIMES=('n5_gap2','n5_gap3','n10_scaled','n20_scaled')
LABELS=dict(zip(REGIMES,('R5-2','R5-3','R10','R20')))
FOLDERS={'n5_gap2':'stage2_n5g2_nofree','n5_gap3':'stage2_n5g3_nofree','n10_scaled':'stage2_n10s','n20_scaled':'stage2_n20s'}
COLORS={'n5_gap2':'#0072B2','n5_gap3':'#D55E00','n10_scaled':'#009E73','n20_scaled':'#CC79A7'}
SEEDS=(101,198,295)
ARMS={'matched':'H-fastest+random-probe','learned':'GRU-learned-probe','decoupled':'GRU+stale-probe'}
ARM_LABELS={'matched':'匹配基线','learned':'GRU（学到的探测头）','decoupled':'解耦控制器'}
ARM_COLORS={'matched':'#555555','learned':'#0072B2','decoupled':'#D55E00'}
DATA=[];MANIFEST=[];EXPORT=False

def style():
    setup_style(journal='general',lang='zh',serif_for_zh=True,constrained_layout=False)
    plt.rcParams.update({'font.family':['Times New Roman','Songti SC'],'font.size':9,
        'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'axes.linewidth':.65,'axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':False,'axes.axisbelow':True,
        'grid.color':'#E5E5E5','grid.linewidth':.5,'xtick.direction':'out',
        'ytick.direction':'out','legend.frameon':False,'axes.unicode_minus':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.dpi':100,
        'savefig.dpi':600,'savefig.bbox':None,'figure.facecolor':'white','axes.facecolor':'white'})

def read(path): return pd.read_csv(path)
def training_df(regime,seed): return read(RESULTS/FOLDERS[regime]/'vis0.2'/f'gru_annealB_seed{seed}'/'research_2_stage2_training.csv')
def episodes(regime): return read(RESULTS/'final_test_decoupled'/regime/'research_2_decoupled_episodes.csv')
def interval(values,draws=2000):
    v=np.asarray(values,float);idx=np.random.default_rng(20261023).integers(len(v),size=(draws,len(v)))
    lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);return float(v.mean()),float(lo),float(hi)
def note(fig,text): fig._body_notes=getattr(fig,'_body_notes',[])+[text]

def save(fig,name,caption,kind,sources):
    OUT.mkdir(parents=True,exist_ok=True)
    for d in ('figures','data','docs','audit/layout','audit/previews','audit/grayscale','audit/reports'):
        (OUT/d).mkdir(parents=True,exist_ok=True)
    fig.canvas.draw();issues=audit_layout(fig)
    render_preview(fig,str(OUT/'audit/previews'/f'{name}_preview.png'),dpi=150)
    (OUT/'audit/layout'/f'{name}_layout.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2))
    if issues: raise RuntimeError(f'{name}: {issues}')
    pd.DataFrame(DATA).to_csv(OUT/'data'/f'{name}_data.csv',index=False);DATA.clear()
    if EXPORT:
        export_figure(fig,str(OUT/'figures'/name),formats=['pdf','svg','png'],size_inches=tuple(fig.get_size_inches()),dpi=600,tight=False,grayscale_preview=False)
        Image.open(OUT/'figures'/f'{name}.png').convert('L').save(OUT/'audit/grayscale'/f'{name}_grayscale.png',dpi=(600,600))
    data_axes=[ax for ax in fig.axes if getattr(ax,'_is_data_axis',True) and ax.get_subplotspec() is not None]
    MANIFEST.append(dict(name=name,kind=kind,caption=caption,sources=sources,
        files={e:f'figures/{name}.{e}' for e in ('png','pdf','svg')},data_file=f'data/{name}_data.csv',
        axes=[dict(panel=chr(97+i) if len(data_axes)>1 else '',title=ax.get_title(),x_label=ax.get_xlabel(),y_label=ax.get_ylabel(),
                   x_scale=ax.get_xscale(),y_scale=ax.get_yscale(),x_limits=list(ax.get_xlim()),y_limits=list(ax.get_ylim()),
                   x_tick_labels=[t.get_text() for t in ax.get_xticklabels()],y_tick_labels=[t.get_text() for t in ax.get_yticklabels()]) for i,ax in enumerate(data_axes)]))
    plt.close(fig);print('PASS',name)

def fig_stability():
    fig,axes=plt.subplots(3,1,figsize=(6.3,7.0),sharex=True);fig.subplots_adjust(left=.14,right=.97,bottom=.10,top=.91,hspace=.40)
    metrics=[('val_J0','验证 J0',1.0),('val_CVaR','验证 CVaR',1.0),('val_reject_rate','验证拒绝率（%）',100.0)]
    for ax,(metric,ylabel,scale) in zip(axes,metrics):
        for regime in REGIMES:
            curves=[]
            for seed in SEEDS:
                d=training_df(regime,seed);d=d[d.val_J0.notna()].sort_values('update');x=d['update'].to_numpy();y=d[metric].to_numpy(float)*scale;curves.append(y)
                ax.plot(x,y,color=COLORS[regime],alpha=.14,lw=.55)
                for u,val in zip(x,y):DATA.append(dict(regime=regime,model_seed=seed,update=int(u),metric=metric,value=float(val)))
            arr=np.stack(curves);med=np.median(arr,axis=0);ax.fill_between(x,arr.min(axis=0),arr.max(axis=0),color=COLORS[regime],alpha=.10,lw=0);ax.plot(x,med,color=COLORS[regime],lw=1.35,label=LABELS[regime])
        ax.set_ylabel(ylabel);ax.grid(axis='y');ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[-1].set_xlabel('PPO 更新次数');axes[-1].set_xlim(0,500);axes[-1].xaxis.set_major_locator(MultipleLocator(100))
    add_panel_labels(fig,axes=axes.tolist(),style='ieee',fontsize=9,x_offset_pt=0,y_offset_pt=6,ha='left',fontweight='normal')
    fig.legend(handles=[Line2D([],[],color=COLORS[g],lw=1.4,label=LABELS[g]) for g in REGIMES],loc='upper center',bbox_to_anchor=(.52,.995),ncol=4)
    note(fig,'训练稳定性诊断；浅线为单个登记种子，粗线为三种子的中位数，阴影为种子最小—最大范围，不是置信区间。拒绝率已换算为百分比。')
    save(fig,'fig4_10_训练稳定性','训练稳定性诊断。四个Alibaba设置使用登记种子101、198、295；横轴为PPO更新次数，三个面板分别为验证J0、验证CVaR和验证拒绝率。验证记录来自独立验证窗口，不是测试块。该图用于判断训练过程是否进入稳定区间，不能单独证明理论收敛。','三面板训练稳定性折线图（中位数＋种子范围）',[f'results/{FOLDERS[g]}/vis0.2/gru_annealB_seed{{101,198,295}}/research_2_stage2_training.csv' for g in REGIMES])

def fig_efficiency():
    fig,axes=plt.subplots(1,3,figsize=(7.1,3.5));fig.subplots_adjust(left=.10,right=.98,bottom=.22,top=.76,wspace=.35);x=np.arange(len(REGIMES))
    scale_regimes=('n5_gap2','n10_scaled','n20_scaled')
    node_counts=(5,10,20)
    x=np.arange(len(scale_regimes))
    specs=[('update_seconds','单次PPO更新耗时（s）',1.0,'单次更新耗时'),('env_steps_per_second','环境步吞吐率（步/s）',1.0,'环境步吞吐率'),('elapsed_seconds','累计训练墙钟时间（h）',1/3600,'累计墙钟时间')]
    for ax,(metric,ylabel,scale,title) in zip(axes,specs):
        seed_curves=[]
        seed_colors=['#0072B2','#D55E00','#009E73']
        for seed in SEEDS:
            vals=[]
            for g in scale_regimes:
                d=training_df(g,seed);val=(d[metric].median() if metric!='elapsed_seconds' else d[metric].iloc[-1])*scale;vals.append(float(val));DATA.append(dict(regime=g,model_seed=seed,metric=metric,value=float(val),unit_scale=scale))
            seed_curves.append(vals)
        seed_curves=np.asarray(seed_curves)
        for j,seed in enumerate(SEEDS):ax.plot(x,seed_curves[j],marker='o',ms=3.8,lw=.85,alpha=.65,color=seed_colors[j],label=f'种子 {seed}')
        ax.plot(x,np.median(seed_curves,axis=0),marker='D',ms=4.2,lw=1.4,color='#222222',label='种子中位数')
        ax.set_xticks(x,[str(n) for n in node_counts]);ax.set_xlabel('节点数 N');ax.set_ylabel(ylabel);ax.set_title(title,pad=8);ax.grid(axis='y')
    axes[0].legend(loc='upper left',fontsize=7,ncol=2)
    note(fig,'训练效率诊断；横轴为节点数，使用R5-2、R10、R20三个同等每节点负载场景。细线为登记种子，粗线为种子中位数；R5-3较轻负载场景不混入节点规模曲线。')
    save(fig,'fig4_11_训练效率','训练效率诊断。三面板分别展示单次PPO更新耗时、环境步吞吐率和累计训练墙钟时间。横轴为节点数N=5、10、20，对应R5-2、R10、R20；R5-3是较轻负载场景，保留在场景性能图中，不用于节点规模因果比较。细线为登记种子，粗线为种子中位数。指标直接读取训练日志，不重新运行训练。该图反映当前实现和硬件环境下的训练开销，不是算法渐近复杂度证明。','三面板训练开销折线图（随节点规模）',[f'results/{FOLDERS[g]}/vis0.2/gru_annealB_seed{{101,198,295}}/research_2_stage2_training.csv' for g in scale_regimes])

def forest(ax,y,vals,color):
    mean,lo,hi=vals;ax.hlines(y,lo,hi,color=color,lw=1.3,zorder=2);ax.plot([lo,hi],[y,y],'|',color=color,ms=5,mew=.8,zorder=3);ax.plot(mean,y,'o',color=color,mec='white',mew=.4,ms=4.8,zorder=4)

def fig_performance():
    fig,axes=plt.subplots(1,3,figsize=(8.2,3.9));fig.subplots_adjust(left=.18,right=.98,bottom=.20,top=.77,wspace=.32)
    x=np.arange(len(REGIMES))
    # Localized ranges make small method gaps readable; titles and caption identify the zoom.
    specs=[('ontime_rate_all','全到达任务准时完成率（%）',(64,94)),('violation_rate_true','接纳任务违约率（%）',(2,24)),('reject_rate','拒绝率（%）',(1,24))]
    for ax,(metric,xlabel,xlim) in zip(axes,specs):
        for key in ('matched','learned','decoupled'):
            means=[];los=[];his=[]
            for g in REGIMES:
                d=episodes(g);arm=ARMS[key];part=d[d.arm==arm];v=np.asarray(interval(part.groupby('window')[metric].mean().to_numpy()))*100;means.append(v[0]);los.append(v[1]);his.append(v[2]);DATA.append(dict(regime=g,arm=arm,metric=metric,mean=float(v[0]),ci_low=float(v[1]),ci_high=float(v[2])))
            means=np.asarray(means);los=np.asarray(los);his=np.asarray(his)
            ax.plot(x,means,marker='o',ms=4.2,lw=1.15,color=ARM_COLORS[key],label=ARM_LABELS[key])
            ax.errorbar(x,means,yerr=[means-los,his-means],fmt='none',ecolor=ARM_COLORS[key],elinewidth=.65,capsize=2,capthick=.65,zorder=2)
        ax.set_xticks(x,LABELS.values());ax.set_xlabel('实验设置（预定义场景）');ax.set_ylabel(xlabel);ax.set_xlim(-.2,len(REGIMES)-.8);ax.set_ylim(*xlim);ax.grid(axis='y');ax.yaxis.set_major_locator(MultipleLocator(20 if xlim[1]==100 else 5))
    for ax,title in zip(axes,['准时完成率（局部放大）','接纳任务违约率（局部放大）','拒绝率（局部放大）']):ax.set_title(title,pad=8)
    add_panel_labels(fig,axes=axes.tolist(),style='ieee',fontsize=9,x_offset_pt=0,y_offset_pt=6,ha='left',fontweight='normal')
    fig.legend(handles=[Line2D([],[],marker='o',color=ARM_COLORS[k],ls='None',ms=4.5,label=ARM_LABELS[k]) for k in ('matched','learned','decoupled')],loc='upper center',bbox_to_anchor=(.55,.995),ncol=3)
    note(fig,'Alibaba测试块；点为窗口均值，误差棒为95%窗口bootstrap区间。折线仅连接四个预定义场景，便于比较场景顺序，不表示连续插值或单因素因果趋势。三种控制器使用同一批测试窗口。')
    save(fig,'fig4_12_场景性能总览','Alibaba测试块场景性能总览。三个面板分别展示全到达任务准时完成率、接纳任务违约率和拒绝率。点为窗口均值，误差棒为按窗口重采样2000次（种子20261023）的点态95%区间。折线仅连接四个预定义场景，便于比较场景顺序，不表示连续插值或单因素因果趋势；三种控制器使用同一批测试窗口。具体登记P1/P2差值和Bonferroni区间仍以图4-8和comparison.csv为准。','三面板场景折线图＋95%区间',['results/final_test_decoupled/<regime>/research_2_decoupled_episodes.csv'])

def fig_four_methods():
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.9));fig.subplots_adjust(left=.11,right=.98,bottom=.20,top=.77,wspace=.32)
    x=np.arange(len(REGIMES))
    # Localized ranges make small method gaps readable; titles and caption identify the zoom.
    specs=[('ontime_rate_all','全到达任务准时完成率（%）',(64,94)),('violation_rate_true','接纳任务违约率（%）',(2,24)),('reject_rate','拒绝率（%）',(1,24))]
    arms=[('H-fastest','无探测贪心','#777777','o'),('H-fastest+random-probe','匹配启发式','#0072B2','s'),('GRU+random-probe','GRU＋随机探测','#7A5195','^'),('GRU+stale-probe','本文方法（解耦控制器）','#D55E00','D')]
    for ax,(metric,ylabel,ylim) in zip(axes,specs):
        for arm,label,color,marker in arms:
            means=[];los=[];his=[]
            for g in REGIMES:
                d=episodes(g);part=d[d.arm==arm];v=np.asarray(interval(part.groupby('window')[metric].mean().to_numpy()))*100;means.append(v[0]);los.append(v[1]);his.append(v[2]);DATA.append(dict(regime=g,arm=arm,metric=metric,mean=float(v[0]),ci_low=float(v[1]),ci_high=float(v[2])))
            means=np.asarray(means);los=np.asarray(los);his=np.asarray(his)
            ax.plot(x,means,marker=marker,ms=4.1,lw=1.1,color=color,label=label)
            ax.errorbar(x,means,yerr=[means-los,his-means],fmt='none',ecolor=color,elinewidth=.6,capsize=2,capthick=.6,zorder=2)
        ax.set_xticks(x,LABELS.values());ax.set_xlabel('实验设置（预定义场景）');ax.set_ylabel(ylabel);ax.set_ylim(*ylim);ax.set_xlim(-.2,len(REGIMES)-.8);ax.grid(axis='y');ax.yaxis.set_major_locator(MultipleLocator(20 if ylim[1]==100 else 5))
    for ax,title in zip(axes,['准时完成率（局部放大）','接纳任务违约率（局部放大）','拒绝率（局部放大）']):ax.set_title(title,pad=8)
    add_panel_labels(fig,axes=axes.tolist(),style='ieee',fontsize=9,x_offset_pt=0,y_offset_pt=6,ha='left',fontweight='normal')
    fig.legend(handles=[Line2D([],[],color=c,marker=m,ls='-',ms=4,label=l) for a,l,c,m in arms],loc='upper center',bbox_to_anchor=(.53,.995),ncol=4,fontsize=7.5)
    note(fig,'Alibaba测试块；四方法使用相同测试窗口。点为窗口均值，误差棒为95%窗口bootstrap区间；纵轴采用局部放大范围，面板标题已明确标注，不以零为基线比较绝对高度。折线仅连接预定义场景，不表示连续插值。')
    save(fig,'fig4_13_四方法场景对比','四方法场景对比。无探测贪心、匹配启发式、GRU＋随机探测和本文解耦控制器在四个Alibaba测试设置下的准时完成率、接纳任务违约率和拒绝率。点为窗口均值，误差棒为2000次窗口bootstrap点态95%区间。四个设置是分类场景，折线用于比较场景顺序，不表示单因素连续趋势。普通前馈PPO不纳入本图，因为现有FF结果属于旧的10节点、每步一个任务协议，不能与当前四设置直接合并。','三面板四方法场景折线图＋95%区间（局部放大）',['results/final_test_decoupled/<regime>/research_2_decoupled_episodes.csv'])

FIGURES={'1':fig_stability,'2':fig_efficiency,'3':fig_performance,'4':fig_four_methods}

def main():
    global EXPORT
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--only',nargs='+',choices=list(FIGURES),default=list(FIGURES));ap.add_argument('--export',action='store_true');args=ap.parse_args();EXPORT=args.export;style()
    for key in args.only:FIGURES[key]()
    (OUT/'manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2))
    index=['# 研究二验证图索引','','这组三张图验证训练稳定性、训练效率和各场景调度性能。均读取已有训练日志或测试块结果，不重跑训练和测试。','','| 图 | 图型 | 文件 |','|---|---|---|']
    for m in MANIFEST:
        n=m['name'];index.append(f"| **{n}** | {m['kind']} | [PNG]({m['files']['png']}) · [PDF]({m['files']['pdf']}) · [SVG]({m['files']['svg']}) |")
    (OUT/'README.md').write_text('\n'.join(index)+'\n')
    (OUT/'docs/图型与口径.md').write_text('\n'.join([f"## {m['name']}\n\n{m['caption']}\n\n来源：{'; '.join(m['sources'])}" for m in MANIFEST])+'\n')

if __name__=='__main__':main()
