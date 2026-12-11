"""Summaries and seed-paired contrasts for the expanded fixed-endpoint study."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).parent / 'results/expanded_fixed'
data = pd.read_csv(out / 'episodes.csv')
keys = ['scenario','k','method']
metrics = ['delay_mean','ratio_p95','viol','inter_sat90']
assert not data.duplicated(keys + ['seed']).any()
assert np.isfinite(data[metrics]).all().all()
assert len(data) == 3584 and (data.groupby(keys).seed.nunique() == 64).all()
assert data.groupby(['scenario','seed']).flows.nunique().eq(1).all()
idx = np.random.default_rng(20261130).integers(64,size=(10000,64))
def interval(values):
    x = np.asarray(values)
    return (x.mean(), *np.quantile(x[idx].mean(axis=1), [.025,.975]))
summary = []
pairs = []
for sc, group in data.groupby('scenario'):
    for (k,m), arm in group.groupby(['k','method']):
        for metric in metrics:
            summary.append((sc,k,m,metric,*interval(arm.sort_values('seed')[metric])))
    for metric in metrics:
        pivot = group.pivot(index='seed',columns=['k','method'],values=metric)
        contrasts = [((4,'robust'),(4,m)) for m in ['sp-robust','ecmp','belief-mean','prior-only','shortest']]
        contrasts += [((4,'belief-mean'),(4,'prior-only')),((4,'zero-fill'),(4,'prior-only'))]
        contrasts += [((k,'robust'),(j,'robust')) for k,j in [(2,1),(4,2),(6,4)]]
        for (k,m),(j,ref) in contrasts:
            pairs.append((sc,k,m,j,ref,metric,*interval(pivot[k,m]-pivot[j,ref])))
cols = ['metric','mean','ci_low','ci_high']
summary = pd.DataFrame(summary,columns=['scenario','k','method']+cols)
summary.to_csv(out/'summary.csv',index=False)
pairs = pd.DataFrame(pairs,columns=['scenario','k','method','ref_k','reference']+cols)
pairs.to_csv(out/'paired.csv',index=False)

plt.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False})
scenes = ['regular','stress','limited','abilene']
labels = ['常规','压力','低可见压力','Abilene 压力']
colors = ['#1675a4','#b85719','#007b64','#594690']
fig, axes = plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained')
for ax,metric,title in zip(axes,['ratio_p95','viol'],['归一化传输时延 P95 差值','传输违约率差值（百分点）']):
    ax.axvline(0,color='.55',lw=1)
    for i,(sc,label,color) in enumerate(zip(scenes,labels,colors)):
        for j,(ref,marker) in enumerate([('sp-robust','o'),('ecmp','s')]):
            row = pairs.query('scenario==@sc and metric==@metric and reference==@ref and k==4').iloc[0]
            factor = 100 if metric=='viol' else 1
            x,lo,hi = np.array([row['mean'],row.ci_low,row.ci_high])*factor
            ax.errorbar(x,3-i+(.13 if j==0 else -.13),xerr=[[x-lo],[hi-x]],fmt=marker,
                        mfc=color if j==0 else 'white',color=color,capsize=3)
    ax.set(yticks=range(4),yticklabels=labels[::-1],xlabel=title,ylim=(-.5,3.5))
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('四条候选路径下，稳健分流相对两种基线的配对差值',fontsize=14)
fig.supxlabel('●  稳健单路径择优      □  等分多径 ECMP      ｜      负值有利于稳健分流，误差线为 64 个种子的点态 95% 区间',fontsize=9)
for ext in ['png','pdf']:
    fig.savefig(out/f'comparison.{ext}',dpi=300)

report = [
    '# 固定端点路由扩展实验',
    '每组使用相同的 64 个开发种子（1400–1463）。同一场景和种子内，各策略共享任务、端点、链路背景和观测，策略产生的在途流量独立演化。统计单位为种子，每个种子的流先汇总，种子等权。区间采用 10000 次种子配对自助抽样，为探索性点态 95% 区间。',
    '主比较在 K=4 下覆盖 11 种路由配置，包含读取当前背景真值的诊断方法。K=1、2、4、6 的敏感性分析固定使用 robust。4 个场景共享种子编号，各场景单独分析。数据表共 3584 行。',
    '合成拓扑为 4 域 × 4 节点，每步平均 18 条流。常规和压力场景可见率为 0.7，低可见压力场景为 0.2。压力设置提高链路背景异质性和持久性。Abilene 使用真实图结构、合成流量和背景，沿用已有数据量与到达率校准。所有场景沿用前轮的 maxutil 分配目标。源节点及计算节点由研究三模拟器生成后固定，尚未接入研究二放置日志。模型合并输入与输出数据量，以任务截止时间的固定份额作为网络预算。',
    '以下为稳健多径减对照方法的种子均值差。负值表示传输指标改善。实际时延列为每回合平均时延的差值，单位为秒。归一化 P95 为回合内各流传输时间与其网络预算之比的第 95 百分位。',
    '| 场景 | 对照 | 平均时延差（秒） | 归一化 P95 差［95% CI］ | 违约率差［95% CI，百分点］ |',
    '|---|---|---:|---:|---:|'
]
for sc,label in zip(scenes, labels):
    for ref, name in [('sp-robust','稳健单路径择优'),('ecmp','等分多径')]:
        comp=pairs.query("scenario==@sc and method=='robust' and reference==@ref and k==4").set_index('metric')
        def fmt(metric,scale):
            x=comp.loc[metric]
            return f"{scale*x['mean']:+.3f} [{scale*x.ci_low:+.3f}, {scale*x.ci_high:+.3f}]"
        report.append(f"| {label} | {name} | {comp.loc['delay_mean','mean']:+.1f} | {fmt('ratio_p95',1)} | {fmt('viol',100)} |")
(out/'REPORT.md').write_text('\n\n'.join(report[:5])+'\n\n'+'\n'.join(report[5:])+'\n')

methods = ['shortest','widest','sp-belief-mean','sp-robust','sp-oracle','ecmp',
           'prior-only','zero-fill','belief-mean','robust','oracle']
names = ['最短路径','最大带宽单路径','均值单路径','稳健单路径','当前真值单路径',
         '等分多径','仅先验多径','零填充多径','均值多径','稳健多径','当前真值多径']
fig,axes = plt.subplots(1,2,figsize=(9.2,5.2),layout='constrained')
for ax,metric,title in zip(axes,['ratio_p95','viol'],['归一化传输时延 P95','网络预算违约率（%）']):
    table=summary.query('k==4 and metric==@metric').pivot(index='method',columns='scenario',values='mean').loc[methods,scenes]
    arr=table.to_numpy()*(100 if metric=='viol' else 1)
    img=ax.imshow(arr,aspect='auto',vmin=0,cmap='Blues')
    ax.set(yticks=range(len(names)),yticklabels=names,xticks=range(4),xticklabels=['常规','压力','低可见','Abilene'],title=title)
    for (i,j),v in np.ndenumerate(arr):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if img.norm(v)>.6 else '#122a3a')
    fig.colorbar(img,ax=ax,shrink=.65)
fig.suptitle('固定端点下的 11 种路由配置（K = 4，每格为 64 个种子的均值）')
for ext in ['png','pdf']:
    fig.savefig(out/f'all_methods.{ext}',dpi=300)
