"""Plot isolated replay, closed-loop effects and measured utilization separately."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import stats as st
from .run_research_1_dynamic_v2 import OUTPUT,METHODS,TARGETS
from .run_research_1_dynamic import MODES
from .plot_research_1_claim3_game import LABELS as PREV_LABELS,COLORS as PREV_COLORS

LABELS={**PREV_LABELS,'game_dq':'博弈(决策质量标定)','eft':'最小预计完成时间','least_backlog':'最小预计积压'}
COLORS={**PREV_COLORS,'game_dq':'#0072B2','eft':'#222222','least_backlog':'#56B4E9'}
MODE_LABEL={'queue':'排队','queue_noise':'排队+噪声','queue_compete':'排队+竞争','queue_compete_noise':'排队+竞争+噪声'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['PingFang SC','Arial Unicode MS','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':9,'savefig.dpi':350,'pdf.fonttype':42})


def ci(v):return st.bootstrap_ci(np.asarray(v,float),n_boot=4000,rng=20261012)


def bars(ax,data,groups,metric,labels,log=False):
    x=np.arange(len(METHODS));width=.35
    for k,key in enumerate(groups):
        vals=np.array([ci(data(key,m)[metric]) for m in METHODS]);c,lo,hi=vals.T
        ax.bar(x+(k-.5)*width,c-1 if log else c,width,bottom=1 if log else 0,yerr=[np.maximum(0,c-lo),np.maximum(0,hi-c)],
               color=[COLORS[m] for m in METHODS],hatch='' if k==0 else '///',
               edgecolor='black',linewidth=.4,capsize=2,label=labels[k])
    ax.set_xticks(x,[LABELS[m] for m in METHODS],rotation=30,ha='right')
    ax.legend(handles=[Patch(facecolor='white',edgecolor='black',hatch='' if i==0 else '///',label=label)
                       for i,label in enumerate(labels)],frameon=False,fontsize=7)
    if log:ax.set_yscale('log');ax.set_ylim(bottom=1)


def render(root):
    summary=pd.read_csv(root/'summary.csv');cal=pd.read_csv(root/'calibration.csv');r=pd.read_csv(root/'statistics.csv')
    replay=pd.read_csv(root/'replay.csv');protocol=json.loads((root/'protocol.json').read_text())
    fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    closed=summary[(summary.layer=='closed')&(summary['mode']=='queue_compete_noise')]
    rp=summary[summary.layer=='replay']
    bars(axs[0],lambda ref,m:rp[(rp.reference==ref)&(rp.method==m)],('equal','eft'),'mean_ratio',('等权轨迹的共同状态','预计完成时间轨迹的共同状态'),log=True)
    axs[0].set_ylabel('单步回放平均响应时间比（对数轴）');axs[0].set_title('(a) 同状态下隔离赋权与选择贡献')
    bars(axs[1],lambda target,m:closed[(closed.target==target)&(closed.method==m)],TARGETS,'mean_ratio',('先导目标忙碌率 0.3','先导目标忙碌率 0.6'),log=True)
    axs[1].set_ylabel('闭环平均响应时间比（对数轴）');axs[1].set_title('(b) 相同到达流下的策略表现')
    bars(axs[2],lambda target,m:closed[(closed.target==target)&(closed.method==m)],TARGETS,'node_busy_fraction',('先导目标 0.3','先导目标 0.6'))
    for t in TARGETS:axs[2].axhline(t,color='gray',ls='--',lw=.8)
    axs[2].set_ylim(0,1);axs[2].set_ylabel('到达窗口内实测节点忙碌比例');axs[2].set_title('(c) 检查负载标定能否迁移到测试')
    for ax in axs:ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    (root/'figures').mkdir(exist_ok=True)
    for ext in ('png','pdf'):fig.savefig(root/'figures'/f'dynamic_v2_comparison.{ext}',bbox_inches='tight')
    plt.close(fig)

    lines=['# 命题三同状态回放与先导标定动态实验', '',
           '本轮修改用来区分赋权的单步贡献和任务历史产生的闭环贡献，同时改善到达率与剩余时间估计。原始博弈公式、其他基础赋权、九指标及硬可行性规则未修改。所有不利结果保留。', '',
           f"配置：{protocol['trials']}个独立trial，每trial {protocol['nodes']}节点、{protocol['pilot_tasks']}个独立先导任务、{protocol['tasks']}个测试任务。每个先导目标/条件均比较八种选择方法；共同状态层每个参考轨迹抽取{protocol['probes']}个到达快照。种子基数为{protocol['seed_base']}。", '',
           '## 一 如何隔离赋权贡献', '',
           '共同状态回放从等权匹配策略和EFT策略各自的连续到达轨迹取样。在同一个到达时刻复制完全相同的节点队列、执行阶段、网络竞争、原有工作及当前任务。各方法分别选择节点后单独执行该分支，已有任务继续运行，但不再加入后续任务。只评价当前任务从原到达时刻至完成的响应时间。', '',
           '同快照、同任务、同节点的分支共享执行扰动，必须得到相同完成时间。分支执行不能改变参考轨迹。该层测量给定状态分布下的单步选择效用，不是完整调度或动态全局Oracle。参考来源分别报告，不把36个快照当作36个独立trial。', '',
           '闭环实验从共同初始状态和到达流出发，策略队列独立演化，比较完整策略的响应时间和尾部风险。两层证据不能混同：单步改善不保证闭环改善，闭环差异也不自动归因于赋权。', '',
           '## 二 独立先导标定到达率', '',
           '保留有限突发任务流定义，不声称稳态负载。对独立先导任务、资源快照和噪声，固定EFT参考策略，在排队+竞争+噪声下选取到达间隔，使到达窗口内平均节点忙碌比例接近0.3或0.6。固定搜索为两个端点加八步对数二分，保留每次候选运行；若不能达到目标，选择实际差值最小者并如实报告。', '',
           '先导使用同一硬件池，任务、动态快照及随机扰动与测试分离。选出的到达间隔对测试中全部方法和四条件完全相同，不按方法重新标定。0.3/0.6是先导参考目标，不是测试方法的利用率标签。背景初始占用使用共享指数残余分布，均值固定为先导静态最优时长中位数的一半。', '',
           '| 先导目标 | 实际先导忙碌比例均值 | 最大绝对偏差 | 选中间隔秒均值 |', '|---|---:|---:|---:|']
    selected=cal[cal.selected==1]
    for t in TARGETS:
        a=selected[selected.target==t];lines.append(f'| {t} | {a.observed_busy.mean():.4f} | {abs(a.observed_busy-t).max():.4f} | {a.gap.mean():.4f} |')
    lines+=['', '忙碌比例按全部公开节点的实际占用时间/（公开节点数×到达窗口）计算；网络利用率按共享机架预算积分；队列均长按时间积分。排空期另报horizon，不计入到达窗口利用率。traces.csv保存每次到达后的队列长度、忙节点数及网络利用率。', '',
           '## 三 可观测剩余服务估计和常用基线', '',
           '旧版max(名义时长−已过时间,0)会把超时但未完成的任务视为零剩余。本版按当前阶段和已完成服务计数，计算 E[S−x | S>x]。网络x为已消耗的独享服务等效量，当前网络分摊速率用于换算剩余墙钟时间；本地x为本地阶段已执行时间；初始指数背景采用无记忆残余均值。后续队列任务按名义工作量估计。', '',
           '估计器只能读取名义工作、已完成服务计数、阶段、队列和当前网络速率，不能读取事件执行器的真实剩余工作或未来噪声。噪声分布形式与σ是已知的仿真假设；网络与本地执行扰动独立，避免已结束网络阶段透露未来本地时长。实现包含“任意改变隐藏剩余量和噪声不改变选择器估计”的测试。', '',
           '五种赋权共用U/(1+预计积压/截止期)规则，U=β×TOPSIS+(1−β)×需求匹配。EFT选择预计积压+预计本任务服务时间最小节点；最小预计积压选择积压最小节点，并用预计本任务时间、节点编号依次打破并列。两者使用相同可观测估计，不能读取实际未来完成时间。EFT拥有与仿真名义公式一致的模型，是强知情基线，不是经过真实数据验证的预测器。', '',
           'TOPSIS权重和工程边界仍冻结，资源基础快照也固定；动态信息由阶段/服务计数/网络速率/队列观察提供。本轮没有引入任意变化的后台资源遥测。', '',
           '## 四 结果', '',
           '响应时间比使用无排队/无竞争/无噪声的公开硬可行静态最优服务时间作分母，不是动态Oracle regret。主评价预先设为目标0.6、三机制叠加、闭环平均响应时间比；同状态回放是独立贡献的辅助证据。']
    for layer in ('replay','closed'):
        subsets=summary[summary.layer==layer]
        for key,q in subsets.groupby(['target','mode','reference'],sort=False):
            lines+=['',f'### {layer} / 先导目标 {key[0]} / {key[1]} / {key[2]}','',
                    '| 方法 | 平均响应比 | P90响应比 | CVaR90响应比 | 平均等待秒 | 违约率 |','|---|---:|---:|---:|---:|---:|']
            vals=q.groupby('method').mean(numeric_only=True)
            for m in METHODS:
                a=vals.loc[m];lines.append(f'| {LABELS[m]} | {a.mean_ratio:.3f} | {a.p90_ratio:.3f} | {a.cvar90_ratio:.3f} | {a.mean_wait:.3f} | {a.violation:.3%} |')
    lines+=['', '## 五 实测运行负载', '',
           '| 先导目标 | 方法 | 节点忙碌比例 | 网络利用率 | 平均队列任务数 | 到达窗口秒 | 排空结束秒 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for (t,m),q in closed.groupby(['target','method']):
        a=q.mean(numeric_only=True);lines.append(f'| {t} | {LABELS[m]} | {a.node_busy_fraction:.3%} | {a.network_utilization:.3%} | {a.mean_queue_length:.3f} | {a.arrival_span:.3f} | {a.horizon:.3f} |')
    lines+=['', '## 六 配对统计与结论', '',
           '每个trial先聚合任务或检查点，再进行配对bootstrap、双侧Wilcoxon和Holm校正。校正家族为每个layer/target/mode/reference/focus下全部基线和指标；不能把未显著解读为非劣或等效。']
    for focus in ('game_raw','game_dq'):
        for layer,reference in [('closed','self'),('replay','equal'),('replay','eft')]:
            q=r[(r.focus==focus)&(r.layer==layer)&(r.target==.6)&(r['mode']=='queue_compete_noise')&(r.reference==reference)&(r.metric=='mean_ratio')]
            lines+=['',f'### {layer} / {reference} / 响应比：{LABELS[focus]}减去基线','', '| 基线 | 差值 | 95%区间 | Holm p | 支持降低响应比 |','|---|---:|---|---:|---|']
            for _,a in q.iterrows():
                lines.append(f'| {LABELS[a.baseline]} | {a.mean_diff:.3f} | [{a.diff_lo:.3f}, {a.diff_hi:.3f}] | {a.p_holm:.4g} | {"是" if a.diff_hi<0 and a.p_holm<.05 else "否"} |')
            won=q[(q.diff_hi<0)&(q.p_holm<.05)].baseline.to_list()
            lines+=['','预设标准支持相对以下基线降低响应比：'+('、'.join(LABELS[x] for x in won) or '无')+'。']
        q=r[(r.focus==focus)&(r.layer=='closed')&(r.target==.6)&(r['mode']=='queue_compete_noise')&(r.reference=='self')&(r.metric=='mean_wait')]
        lines+=['',f'### closed / self / 等待时间（辅助）：{LABELS[focus]}减去基线','', '| 基线 | 差值秒 | 95%区间 | Holm p | 支持降低等待 |','|---|---:|---|---:|---|']
        for _,a in q.iterrows():
            lines.append(f'| {LABELS[a.baseline]} | {a.mean_diff:.3f} | [{a.diff_lo:.3f}, {a.diff_hi:.3f}] | {a.p_holm:.4g} | {"是" if a.diff_hi<0 and a.p_holm<.05 else "否"} |')
        won=q[(q.diff_hi<0)&(q.p_holm<.05)].baseline.to_list()
        lines+=['','预设标准支持相对以下基线降低等待：'+('、'.join(LABELS[x] for x in won) or '无')+'。']
    if (root/'node_agreement.csv').exists():
        agreement=pd.read_csv(root/'node_agreement.csv')
        lines+=['', '### 节点重合与状态历史', '', '| 焦点 | 对照 | 主条件闭环节点重合率 | 同节点内完成时刻不同率 |','|---|---|---:|---:|']
        sub=agreement[(agreement.target==.6)&(agreement['mode']=='queue_compete_noise')]
        for (focus,base),g in sub.groupby(['focus','baseline']):
            lines.append(f'| {LABELS[focus]} | {LABELS[base]} | {g.node_agreement.mean():.3%} | {g.same_node_different_time.mean():.3%} |')
        lines+=['', '共同状态层同任务同节点的完成时刻一致性由validation.json检查；闭环同节点完成时间可能不同，来自各方法的历史队列和竞争状态。不同率是机制描述，不是方法收益指标。']
    lines+=['', '## 七 图注和适用边界', '',
           '图 同状态单步回放、闭环策略表现与负载标定检查。(a)两个参考轨迹共同状态下各方法当前任务的平均响应时间比；(b)三机制叠加时两个先导目标到达率下闭环响应时间比；(c)同条件下实际到达窗口节点忙碌比例，虚线是先导目标而非测试保证。图(a)(b)使用对数轴，柱底为1；误差线为trial bootstrap 95%区间，纹理区分参考轨迹或先导目标。', '',
           '结果仅适用于当前合成有限任务流。单步回放不包含未来到达；闭环包含相同完整到达流。执行仍采用单节点单槽及合成机架共享带宽；没有本地并发、包级路由、真实硬件校准和稳态保证。噪声模型和均值重叠参数仍是假设。若博弈无独立优势，应报告方法局限，不能继续根据测试结果挑选有利负载。', '',
           '复现：','', '```bash',
           'research_1_metric/.venv-plot/bin/python -m research_1_metric.run_research_1_dynamic_v2 --output 新目录',
           'MPLCONFIGDIR=/tmp/mpl-r1 research_1_metric/.venv-plot/bin/python -m research_1_metric.plot_research_1_dynamic_v2 --input 新目录','```']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');print(root/'REPORT.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=OUTPUT);render(p.parse_args().input)
