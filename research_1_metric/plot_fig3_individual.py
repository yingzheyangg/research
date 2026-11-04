"""Regenerate the three figure-3 panels as independent publication artifacts."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import plot_thesis_core_scipilot as base
from .plot_thesis_core_bars import mean_bar,METHODS,NAMES,COLORS

PARENT=Path(__file__).resolve().parent/'results/publication/thesis_core_bars_20261101'
OUT=PARENT/'fig3_individual'
CONFIGS=[
 ('fig3a_shared_state','共同状态单步回放','fig3a.csv','reference',['equal','eft'],'mean_ratio','平均响应时间比',
  ['等权策略轨迹','最小预计完成时间策略轨迹'],True),
 ('fig3b_closed_loop','同一到达流的闭环响应','fig3bc.csv','target',[.3,.6],'mean_ratio','平均响应时间比',
  ['先导目标 0.3','先导目标 0.6'],True),
 ('fig3c_node_busy','到达窗口内的实测负载','fig3bc.csv','target',[.3,.6],'node_busy_fraction','节点忙碌占比',
  ['先导目标 0.3','先导目标 0.6'],False),
]


def main(export):
    base.OUT=OUT;base.init();estimates=[];source_hashes={}
    expected=pd.read_csv(PARENT/'plot_data/fig3_estimates.csv')
    for panel,(stem,title,filename,key,groups,metric,ylabel,legends,log) in enumerate(CONFIGS):
        src=PARENT/'plot_data'/filename;frame=pd.read_csv(src)
        source_hashes[filename]=hashlib.sha256(src.read_bytes()).hexdigest()
        fig,ax=plt.subplots(figsize=(170/25.4,85/25.4),dpi=100)
        fig.subplots_adjust(left=.13,right=.98,bottom=.235,top=.77)
        width=.33
        for k,group in enumerate(groups):
            for i,method in enumerate(METHODS):
                sub=frame[(frame[key]==group)&(frame.method==method)].sort_values('trial')
                assert len(sub)==30 and sub.trial.nunique()==30
                summary=mean_bar(ax,i+(k-.5)*width,sub[metric],width*.95,COLORS[method],
                                  hatch='' if k==0 else '///',log=log,seed=1000+100*panel+i+10*k)
                match=expected[(expected.panel==panel)&(expected.method==method)&(expected.group.astype(str)==str(group))].iloc[0]
                for stat in ['mean','ci_lo','ci_hi']:assert np.isclose(summary[stat],match[stat])
                estimates.append(dict(panel=panel,method=method,group=group,metric=metric,**summary))
        if log:
            ax.set_yscale('log');ax.set_ylim(1,max(120,frame[metric].max()*1.25))
            ticks=[t for t in [1,3,10,30,100,300] if t<ax.get_ylim()[1]]
            ax.set_yticks(ticks);ax.set_yticklabels([str(t) for t in ticks])
        else:
            ax.set_ylim(0,1);ax.set_yticks([0,.2,.4,.6,.8,1])
            for t in (.3,.6):ax.axhline(t,color='#666666',ls='--',lw=.7,zorder=1)
        ax.set_xlim(-.6,len(METHODS)-.4);ax.set_xticks(np.arange(len(METHODS)),[NAMES[m] for m in METHODS])
        ax.set_xlabel('节点选择方案',labelpad=5);ax.set_ylabel(ylabel);ax.set_title(title,pad=10)
        ax.grid(axis='y',color='#dddddd',lw=.45,zorder=0);ax.set_axisbelow(True)
        handles=[Patch(facecolor='white',edgecolor='#333333',hatch='' if k==0 else '///',label=label) for k,label in enumerate(legends)]
        fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.985,.98),ncol=2,frameon=False,fontsize=7.5)
        base.add_panel_labels(fig,axes=[ax],labels=[f'({chr(97+panel)})'],style='ieee',fontsize=9,x_offset_pt=0,y_offset_pt=9,ha='left',va='bottom')
        base.save(fig,stem,export)
    pd.DataFrame(estimates).to_csv(OUT/'plot_data/estimates.csv',index=False)
    (OUT/'provenance.json').write_text(json.dumps(dict(source_directory=str(PARENT),source_sha256=source_hashes,
        parent_estimates_sha256=hashlib.sha256((PARENT/'plot_data/fig3_estimates.csv').read_bytes()).hexdigest(),
        operation='split into independent panels by replotting frozen plot data; same means, CIs and scatter seeds',
        size_mm=[170,85],dpi=600),indent=2,ensure_ascii=False))
    (OUT/'独立子图说明.md').write_text('''# 图3独立子图

三张图均由原图3的冻结绘图数据重新导出，数据、均值、95%bootstrap置信区间、试验点、七种方法、配色及纹理保持一致。每张图独立保留标题、图例、横纵坐标以及(a)/(b)/(c)编号，正文可分别插入，图号按论文重新编排。

- fig3a_shared_state：共同状态单步回放。
- fig3b_closed_loop：同一到达流的闭环响应。
- fig3c_node_busy：到达窗口内的实测负载。

每张建议插入尺寸17×8.5厘米，PNG为600dpi，另有矢量PDF及可编辑SVG。前两图为对数纵轴、柱底为1，第三图线性轴从0起。所有结果沿用原图3的评价定义、n=30独立trial和95%bootstrap区间；先导目标不是所有测试方法的实际忙碌比例。拆分不构成重跑实验。
''')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');main(p.parse_args().export)
