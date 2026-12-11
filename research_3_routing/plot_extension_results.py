from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
OUT=ROOT/'results'/'extension_figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False})

def ci(x):
    x=np.asarray(x,float); rng=np.random.default_rng(20261130)
    b=rng.choice(x,(4000,len(x))).mean(1)
    return x.mean(),np.percentile(b,[2.5,97.5])

def plot(df, group_col, scenes, scene_labels, methods, labels, title, stem):
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#555555','#E69F00','#56B4E9']
    fig,axs=plt.subplots(1,2,figsize=(9.0,3.8),layout='constrained')
    for ax,metric,ylab,scale in zip(axs,['ratio_p95','viol'],['归一化传输时延 P95','传输预算违约率（%）'],[1,100]):
        vals=[]; errs=[]
        for sc in scenes:
            for m in methods:
                x=df[(df[group_col]==sc)&(df.method==m)][metric]
                mean, interval=ci(x); vals.append(mean*scale); errs.append((mean-interval[0])*scale)
        arr=np.array(vals).reshape(len(scenes),len(methods)); err=np.array(errs).reshape(len(scenes),len(methods))
        width=.76/len(methods); xpos=np.arange(len(scenes))
        for j,m in enumerate(methods):
            ax.bar(xpos+(j-(len(methods)-1)/2)*width,arr[:,j],width,yerr=err[:,j],capsize=2,
                   color=colors[j],label=labels[m],edgecolor='white',linewidth=.4)
        ax.set_xticks(xpos,scene_labels,fontsize=8); ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False)
    fig.suptitle(title,fontsize=13)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=len(methods),frameon=False)
    fig.text(.5,.04,'误差线为种子均值的点态 95% 自助置信区间。',ha='center',fontsize=8)
    for ext in ('png','pdf'): fig.savefig(OUT/f'{stem}.{ext}',dpi=300)
    plt.close(fig)

# Four scenario optimal-control experiment
x=pd.read_csv(ROOT/'results/optimal_control/episodes.csv')
sc={'independent':'常规','persistent':'持久压力','low_visibility':'低可见压力','abilene':'Abilene压力'}
plot(x,'scenario',list(sc.keys()),list(sc.values()),['ecmp','belief-mean','robust','optimal','oracle'],
     {'ecmp':'ECMP','belief-mean':'均值多径','robust':'稳健多径','optimal':'离散最优','oracle':'Oracle'},
     '共享瓶颈修正后，五种多径策略的性能比较','optimal_control')
# Research 2 fixed placement replay
x=pd.read_csv(ROOT/'results/research2_fixed_replay/episodes.csv')
sc={'all':'研究二固定放置回放'}; x['all']='all'
plot(x,'all',['all'],['研究二固定放置回放'],['shortest','sp-robust','ecmp','belief-mean','robust','optimal','oracle'],
     {'shortest':'最短路径','sp-robust':'稳健单路径','ecmp':'ECMP','belief-mean':'均值多径','robust':'稳健多径','optimal':'离散最优','oracle':'Oracle'},
     '研究二固定计算节点下的研究三路由回放','research2_fixed_replay')
