"""Three-panel dynamic result with queue/noise attribution and paired statistics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import stats as st
from .run_research_1_dynamic import OUTPUT,MODES
from .run_research_1_claim3_game import BASE
from .plot_research_1_claim3_game import LABELS,COLORS

MODE_LABEL={'queue':'排队','queue_noise':'排队+噪声','queue_compete':'排队+竞争','queue_compete_noise':'排队+竞争+噪声'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['PingFang SC','Arial Unicode MS','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':9,'savefig.dpi':350,'pdf.fonttype':42})


def ci(values):
    v=np.asarray(values,float);v=v[np.isfinite(v)]
    return st.bootstrap_ci(v,n_boot=4000,rng=20261012)


def render(root):
    summary=pd.read_csv(root/'summary.csv');agree=pd.read_csv(root/'agreement.csv');stats=pd.read_csv(root/'statistics.csv')
    protocol=json.loads((root/'protocol.json').read_text());methods=list(BASE);modes=list(MODES)
    q=summary[summary.load==.9];a=agree[agree.load==.9]
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    x=np.arange(len(modes));width=.15;ax=axes[0]
    for i,m in enumerate(methods):
        points=np.array([ci(q[(q.method==m)&(q['mode']==mode)].mean_ratio) for mode in modes]);c,lo,hi=points.T
        ax.bar(x+(i-2)*width,c-1,width,bottom=1,yerr=[c-lo,hi-c],color=COLORS[m],label=LABELS[m],capsize=2)
    ax.set_yscale('log');ax.set_xticks(x,[MODE_LABEL[m] for m in modes],rotation=23,ha='right')
    ax.set_ylabel('平均响应时间比（静态服务参照，对数轴）');ax.set_title('(a) 相同到达流下的响应损失',pad=36)
    ax.legend(frameon=False,ncol=3,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.01))
    # A compact stacked decomposition of mean response, including network competition.
    ax=axes[1];full=q[q['mode']=='queue_compete_noise'].groupby('method').mean(numeric_only=True).loc[methods]
    network=full.mean_response-full.mean_wait-full.mean_local-full.mean_contention_delay
    parts=[('排队等待',full.mean_wait,'#777777'),('独享网络耗时',network,'#56B4E9'),
           ('网络竞争增加',full.mean_contention_delay,'#D55E00'),('本地执行',full.mean_local,'#009E73')]
    bottom=np.zeros(len(methods));x=np.arange(len(methods))
    for label,values,color in parts:
        frac=100*values.to_numpy()/full.mean_response.to_numpy()
        ax.bar(x,frac,bottom=bottom,color=color,label=label,edgecolor='white',linewidth=.4);bottom+=frac
    ax.set_ylim(0,100);ax.set_xticks(x,[LABELS[m] for m in methods],rotation=25,ha='right')
    ax.set_ylabel('平均响应时间组成 / %');ax.set_title('(b) 排队+竞争+噪声的耗时分解',pad=36)
    ax.legend(frameon=False,ncol=2,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.01))
    ax=axes[2];x=np.arange(len(modes))
    for i,base in enumerate(['entropy','mean_combine']):
        points=np.array([ci(a[(a.baseline==base)&(a['mode']==mode)].same_node_different_time*100) for mode in modes]);c,lo,hi=points.T
        ax.bar(x+(i-.5)*.35,c,.35,yerr=[np.maximum(0,c-lo),np.maximum(0,hi-c)],capsize=3,color=COLORS[base],label=f'原始博弈 vs {LABELS[base]}')
    ax.set_ylim(0,105);ax.set_xticks(x,[MODE_LABEL[m] for m in modes],rotation=23,ha='right')
    ax.set_ylabel('同节点任务中完成时间不同的比例 / %');ax.set_title('(c) 节点相同是否意味着耗时相同',pad=36)
    ax.legend(frameon=False,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.01))
    for ax in axes:ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    (root/'figures').mkdir(exist_ok=True)
    for suffix in ('png','pdf'):fig.savefig(root/'figures'/f'dynamic_node_selection.{suffix}',bbox_inches='tight')
    plt.close(fig)

    lines=['# 排队竞争与随机执行扰动实验','',
           '本实验检验方法的分配历史是否造成不同队列和资源竞争，从而使同一任务即使选中同一节点也产生不同响应时间。不通过给不同方法独立采样噪声制造差异，不预设博弈赋权必然获益。', '',
           f"实验为{protocol['trials']}个独立trial、{protocol['nodes']}节点、{protocol['tasks']}任务/到达流，公开比例0.5。五种无监督赋权共享输入、候选约束、匹配规则和外生随机数，原始博弈公式不变。", '',
           '## 仿真协议','',
           '1. 训练快照估计并冻结权重；测试资源状态独立生成。600任务来自六类等量任务，随机打乱后形成同一到达流。到达间隔指数分布，均值=静态最优服务时间中位数/(负载指数×可见节点数)，扫描0.5和0.9。该负载指数只定义到达强度，不能称为实测利用率或队列稳定性保证。',
           '2. 每节点一个独占执行槽和FCFS等待队列。任务从网络阶段开始到本地执行结束占用执行槽；排队任务不预留容量。每个任务必须在静态容量及设备兼容性约束下可行，执行时独占意味着不会同时超额使用内存/磁盘。节点初始背景占用残余为共同的均匀随机时间。',
           '3. 每15个节点构成一个合成机架，共享带宽预算为该机架公开节点有效链路速率之和的25%。并发网络传输按照 min(1,预算/总请求速率)同比例降速；每次任务到达或阶段结束都重新计算速率和完成事件。竞争对象是不同节点上的网络传输，本地CPU/GPU执行不并发。',
           '4. 随机执行倍率为 exp(σZ−σ²/2)，σ=0或0.15，Z以task/node固定生成。相同任务选中相同节点时，不同方法共享完全相同倍率；倍率作用于网络工作量与本地服务时间，且不向选择器披露。四条件为排队、排队+噪声、排队+竞争、排队+竞争+噪声。',
           '5. 选择规则为 U/(1+预计积压服务时间/任务截止期)，其中U=β×TOPSIS+(1−β)×原有需求匹配。积压服务时间按排队任务名义时长与当前任务名义剩余时间估计，只使用当前队列、已过时间和决策时资源值，不使用未来随机倍率或真实未来完成时间。它是统一的排队感知启发式，不宣称为标准最优匹配算法。',
           '6. 可行任务全部排队并最终完成，不主动丢弃或终止超时任务；任务截止期违约按响应时间是否超过相对deadline计算。吞吐为完成数/从首次到达到最后完成的排空区间，不是长期稳态吞吐。', '',
           '## 指标定义','',
           '响应时间=完成时刻−到达时刻=等待时间+实际网络耗时+实际本地执行时间。竞争增加=实际网络耗时−同一随机倍率下的独享网络服务时间。', '',
           '响应时间比=实际响应时间/相同公开且硬可行候选集中的无排队、无竞争、无噪声最短服务时间。这个分母是固定静态参照，不是动态全局调度Oracle；不能把响应时间比−1称为动态最优调度regret。', '',
           '节点重合率在同一trial/负载/条件下逐任务比较最终节点。条件耗时差异率的分母为共同选择同一节点的可行任务，分子为其中完成时刻差异超过atol=1e−6秒、rtol=1e−8的任务。报告先trial内计算，再跨trial平均，分母不等时不等于所有任务直接混合比例。', '',
           '同一任务在同一节点上的随机倍率、名义耗时保持相同。因此，同节点响应时间差=等待时间差+网络竞争时间差，本地执行时间差为0。若所有任务分配轨迹完全相同，整个事件演化仍应一致，不会因为引入随机模型就自动产生方法差异。', '',
           '## 完整性能结果']
    for load in (.5,.9):
        lines+=['',f'### 到达负载指数 {load}', '', '| 条件 | 方法 | 平均响应比 | P90响应比 | CVaR90响应比 | 平均等待秒 | 平均竞争增加秒 | 截止期违约率 | 完成率 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for mode in modes:
            vals=summary[(summary.load==load)&(summary['mode']==mode)].groupby('method').mean(numeric_only=True)
            for m in methods:
                r=vals.loc[m];lines.append(f'| {MODE_LABEL[mode]} | {LABELS[m]} | {r.mean_ratio:.3f} | {r.p90_ratio:.3f} | {r.cvar90_ratio:.3f} | {r.mean_wait:.3f} | {r.mean_contention_delay:.3f} | {r.violation:.3%} | {r.completion_rate:.3%} |')
    lines+=['', '## 同节点任务的时间差异', '', '| 负载 | 条件 | 对照（原始博弈vs） | 节点重合率 | 同节点内耗时不同率 | 同节点平均绝对响应差秒 | 同节点任务总数 |', '|---|---|---|---:|---:|---:|---:|']
    for (load,mode,base),r in agree.groupby(['load','mode','baseline']):
        lines.append(f'| {load} | {MODE_LABEL[mode]} | {LABELS[base]} | {r.node_agreement.mean():.3%} | {r.same_node_different_time.mean():.3%} | {r.same_node_abs_response_gap.mean():.3f} | {int(r.n_same.sum())} |')
    lines+=['', '## 主比较的配对统计', '',
            '预设主评价为负载指数0.9、排队+竞争+噪声下的平均响应时间比。试验单位为trial，先计算trial指标，再配对bootstrap和双侧Wilcoxon，所有基线和指标在每个负载/条件下组成一个Holm校正家族。', '',
            '| 对照 | 原始博弈−对照 | 95%配对差值区间 | Holm p | 支持原始博弈更低 |','|---|---:|---|---:|---|']
    test=stats[(stats.load==.9)&(stats['mode']=='queue_compete_noise')&(stats.metric=='mean_ratio')]
    for _,r in test.iterrows():
        lines.append(f'| {LABELS[r.baseline]} | {r.mean_diff:.3f} | [{r.diff_lo:.3f}, {r.diff_hi:.3f}] | {r.p_holm:.4g} | {"是" if r.diff_hi<0 and r.p_holm<.05 else "否"} |')
    supported=test[(test.diff_hi<0)&(test.p_holm<.05)].baseline.to_list()
    mechanism=a[(a['mode']=='queue_compete_noise')&(a.baseline=='entropy')]
    lines+=['',f"在主条件下，原始博弈与熵权的trial平均节点重合率为{mechanism.node_agreement.mean():.3%}；同节点任务中完成时间不同的trial平均比例为{mechanism.same_node_different_time.mean():.3%}；同节点平均绝对响应时间差为{mechanism.same_node_abs_response_gap.mean():.3f}秒。相同节点的随机倍率相同，差异来自等待和网络竞争历史。"]
    lines+=['', '按预设判据支持原始博弈相对以下方法改善：'+('、'.join(LABELS[x] for x in supported) or '无')+'。未显著不表示等效。', '',
            '## 图注与结论边界', '',
            '图 节点排队、带宽竞争和随机扰动下的任务响应。(a)四条件各方法的平均响应时间比；(b)三机制叠加时平均响应耗时分解为等待、独享网络服务、网络竞争增加和本地执行，比例为均值之比；(c)原始博弈与熵权、算术平均选择相同节点的任务中，完成时刻不同的条件比例。图示负载指数0.9；误差线采用trial bootstrap 95%区间；所有负载、条件与基线完整保留在表中。', '',
            '实验支持何种动态机制应根据同节点配对表和耗时分解判断，不将耗时差异本身视为方法收益。不能仅凭某个任务最终选中相同节点断言耗时相同，也不能断言相同节点必定耗时不同。', '',
            '这是合成队列及机架带宽模型，未校准真实系统；不存在本地多任务并发、真实路由、网络包级拥塞或实际设备支持性验证。阶段仍按网络→本地顺序抽象，网络输入输出合并，不表示完整任务执行管线。', '',
            '文件：tasks.csv保存逐任务事件时间和耗时分解；same_node_pairs.csv保存同节点配对等待/网络/本地差；workloads.csv保存共同到达流；static_reference.csv保存无排队静态选择参照；statistics.csv保存校正后的配对检验；protocol.json在运行前保存设定及源码哈希。', '',
            '```bash','research_1_metric/.venv-plot/bin/python -m research_1_metric.run_research_1_dynamic --output 新目录',
            'MPLCONFIGDIR=/tmp/mpl-r1 research_1_metric/.venv-plot/bin/python -m research_1_metric.plot_research_1_dynamic --input 新目录','```']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print(root/'REPORT.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=OUTPUT);render(p.parse_args().input)
