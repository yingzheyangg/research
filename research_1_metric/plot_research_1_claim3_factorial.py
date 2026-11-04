"""Compact three-panel figure and complete report, including unfavorable controls."""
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
from .run_research_1_claim3_game import METHODS
from .run_research_1_claim3_factorial import OUTPUT,REGIMES
from .plot_research_1_claim3_game import LABELS,COLORS

SHOWN=['entropy','critic','game_raw','mean_combine','equal','game_robust']
REGIME_LABELS=['低离散/低冗余','高离散/低冗余','低离散/高冗余','高离散/高冗余']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['PingFang SC','Arial Unicode MS','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':9,'figure.dpi':150,'savefig.dpi':350,'pdf.fonttype':42})


def ci(values):return st.bootstrap_ci(np.asarray(values),n_boot=4000,rng=20261012)


def main(root):
    s=pd.read_csv(root/'summary.csv');q=s[(s.suite=='all')&(s.rule=='score_only')]
    stats=pd.read_csv(root/'statistics.csv');geo=pd.read_csv(root/'mechanism.csv')
    diag=pd.read_csv(root/'diagnostics.csv');fit=pd.read_csv(root/'weights.csv')
    agree=pd.read_csv(root/'selection_agreement.csv');tail=pd.read_csv(root/'tail_audit.csv')
    stable=pd.read_csv(root/'stability.csv');protocol=json.loads((root/'protocol.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    ax=axes[0];x=np.arange(4);width=.13
    for i,m in enumerate(SHOWN):
        v=[ci(q[(q.method==m)&(q.regime==r)].mean_regret) for r in REGIMES]
        c,lo,hi=np.array(v).T
        ax.bar(x+(i-2.5)*width,c,width,bottom=1,color=COLORS[m],label=LABELS[m],
               yerr=[c-lo,hi-c],capsize=2,edgecolor='white',linewidth=.4)
    ax.set_yscale('log');ax.set_xticks(x,REGIME_LABELS,rotation=25,ha='right')
    ax.set_ylabel('1 + 平均 regret（对数轴，越低越好）');ax.set_title('(a) 2×2 资源结构下的任务损失')
    ax.legend(frameon=False,ncol=3,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.01))
    ax.set_title('(a) 2×2 资源结构下的任务损失',pad=38)
    ax=axes[1];x=np.arange(len(SHOWN));width=.25
    macro=q.groupby(['trial','method'])[['p50','p90','cvar90']].mean()
    for i,(metric,label,hatch) in enumerate([('p50','P50',''),('p90','P90','///'),('cvar90','CVaR90','...')]):
        v=[ci(macro.xs(m,level='method')[metric]) for m in SHOWN];c,lo,hi=np.array(v).T
        ax.bar(x+(i-1)*width,c,width,bottom=1,color=[COLORS[m] for m in SHOWN],hatch=hatch,
               yerr=[c-lo,hi-c],capsize=2,edgecolor='black',linewidth=.35)
    ax.legend(handles=[Patch(facecolor='white',edgecolor='black',hatch=h,label=l) for l,h in [('P50',''),('P90','///'),('CVaR90','...')]],frameon=False,ncol=3,fontsize=8)
    ax.set_yscale('log');ax.set_xticks(x,[LABELS[m] for m in SHOWN],rotation=25,ha='right')
    ax.set_ylabel('1 + 场景内风险统计量的宏均值（对数轴）');ax.set_title('(b) 典型任务与尾部损失')
    ax=axes[2];baselines=['entropy','critic','mean_combine','equal'];x=np.arange(4)
    for i,target in enumerate(['game_raw','game_robust']):
        sub=stats[(stats.rule=='score_only')&(stats.target==target)&(stats.metric=='mean_regret')].set_index('baseline').loc[baselines]
        c=sub.mean_diff.to_numpy();lo=sub.diff_lo.to_numpy();hi=sub.diff_hi.to_numpy()
        ax.bar(x+(i-.5)*.35,c,.35,yerr=[np.maximum(c-lo,0),np.maximum(hi-c,0)],capsize=3,
               label=LABELS[target],color=COLORS[target])
    ax.axhline(0,color='black',lw=.8);ax.set_yscale('symlog',linthresh=1)
    ax.set_xticks(x,[LABELS[m] for m in baselines],rotation=20,ha='right')
    ax.set_ylabel('组合 − 基线的平均 regret（对称对数轴）');ax.set_title('(c) 组合是否产生额外收益')
    ax.legend(frameon=False,fontsize=8);ax.text(.02,.93,'负值更好；区间为 trial 配对 bootstrap',transform=ax.transAxes,fontsize=7)
    for ax in axes:ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    (root/'figures').mkdir(exist_ok=True)
    for suffix in ['png','pdf']:fig.savefig(root/'figures'/f'claim3_factorial.{suffix}',bbox_inches='tight')
    plt.close(fig)
    lines=['# 命题三资源结构析因实验', '',
           '本轮围绕原始博弈是否具有独立增益设计；预先固定资源因素、任务配比、对照方法和统计口径，保留所有负结果。原始博弈公式、任务可行性门槛和完成时间模型均未修改。', '',
           f"实验使用 {protocol['trials']} 个独立 trial、每场景 {protocol['nodes']} 个节点、{protocol['validation_tasks']} 个验证任务和 {protocol['tasks']} 个测试任务。新种子基数为 {protocol['seed_base']}。", '',
           '## 控制变量与评价协议', '',
           '资源结构采用离散度参数0.6/1.4与潜变量冗余参数0/0.9的2×2设计，均使用uniform节点生成模式。四个单元共享节点类型、公开节点掩码、负载扰动随机数和完全相同的任务。参数高低仅表示生成器设置，不能预先等同于所有指标的实测相关性高低。', '',
           '每个任务集六类任务等量：CPU、GPU、NPU、通信、存储、混合。通信和存储模板原有固定字段按中位数不变、对数标准差0.4恢复随机变化。同一trial四个单元共用任务对象，资源结构与任务配比不再混淆。', '',
           '所有方法共用九指标、工程归一化边界、固定理想点、v=wz距离、公开且硬可行候选集。训练估计基础权重；独立验证快照和任务选择监督组合系数；选择完成后才生成测试快照与任务。验证有完整合成反事实结果，不等于真实稀疏日志。', '',
           '原始博弈、熵权、CRITIC、算术平均、等权无需任务反馈。稳健组合按验证集最坏单元CVaR90选α；均值风险组合优先平均损失；验证集选基线在五个无监督基线中选择同一稳健目标下的最优者。后两组具有同等反馈，用于判断收益是否仅来自监督。', '',
           '原始博弈的主评价为score-only场景宏平均regret，稳健组合的主评价为trial内最坏单元CVaR90。utility为相同匹配机制下的辅助评价。P50、P90、P99先在每个单元内计算，再取场景均值；CVaR90使用精确最坏10%质量并处理分位点并列。每个正式单元600任务，尾部质量60；P99仍只代表约6个极端任务，定位为辅助指标。', '',
           '先在trial内聚合，再以trial进行配对bootstrap和双侧Wilcoxon检验。每个rule下所有报告比较进行Holm校正。支持优势须同时满足配对区间上界<0和校正p<0.05；非显著不能推断等效。不会以增加任务数替代独立trial数量。', '',
           '## 实际资源结构诊断', '',
           '| 设置 | 归一化标准差均值 | 全指标平均绝对Spearman | 截断比例 | GPU–内存带宽相关 | 带宽–磁盘容量相关 | CPU–I/O相关 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    dd=diag.groupby('regime').mean(numeric_only=True)
    for r,label in zip(REGIMES,REGIME_LABELS):
        a=dd.loc[r];lines.append(f'| {label} | {a.mean_sd:.4f} | {a.mean_abs_spearman:.4f} | {a.clipping_fraction:.4f} | {a.rho_c_gpu_q_mem:.4f} | {a.rho_b_av_d_av:.4f} | {a.rho_c_cpu_q_io:.4f} |')
    lines+=['','若全局相关性变化小，说明节点原型及带宽/吞吐耦合仍占主要作用；不能将此实验宣称为完全独立的低相关与高相关矩阵。diagnostics.csv还保存各指标标准差。', '', '## 全部方法结果']
    for rule in ['score_only','utility']:
        sub=s[(s.suite=='all')&(s.rule==rule)];means=sub.groupby('method').mean(numeric_only=True)
        worst=sub.groupby(['trial','method']).cvar90.max().groupby('method').mean()
        lines+=['',f'### {rule}', '', '| 方法 | 平均 regret | P50宏均值 | P90宏均值 | P99宏均值 | CVaR90宏均值 | 最坏CVaR90 | 违约率 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for m in METHODS:
            a=means.loc[m];lines.append(f'| {LABELS[m]} | {a.mean_regret:.3f} | {a.p50:.3f} | {a.p90:.3f} | {a.p99:.3f} | {a.cvar90:.3f} | {worst[m]:.3f} | {a.violation:.4f} |')
    lines+=['', '## 预设主评价判定']
    for target,metric in [('game_raw','mean_regret'),('game_robust','worst_cvar90')]:
        sub=stats[(stats.rule=='score_only')&(stats.target==target)&(stats.metric==metric)]
        lines+=['',f'### {LABELS[target]} / {metric}', '', '| 对照 | 配对差值 | 95%配对区间 | Holm p | 支持降低损失 |','|---|---:|---|---:|---|']
        for _,a in sub.iterrows():
            supported=a.diff_hi<0 and a.p_holm<.05
            lines.append(f'| {LABELS[a.baseline]} | {a.mean_diff:.3f} | [{a.diff_lo:.3f}, {a.diff_hi:.3f}] | {a.p_holm:.4g} | {"是" if supported else "否"} |')
        won=sub[(sub.diff_hi<0)&(sub.p_holm<.05)].baseline.to_list()
        lines+=['','按预设判据支持相对以下方法的优势：'+('、'.join(LABELS[x] for x in won) or '无')+'。']
    lines+=['', '## 博弈系数与节点选择诊断', '',
            f"原始博弈αE均值为{geo.alpha_E.mean():.4f}；端点比例（αE≤0.01或≥0.99）为{((geo.alpha_E<=.01)|(geo.alpha_E>=.99)).mean():.1%}；投影前至少一个负系数的比例为{geo.projected_negative.mean():.1%}。", '',
            '令a=||wE||²、b=wE·wC、c=||wC||²。非奇异时原始解αC~=a(c-b)/(ac-b²)；若c-b≤0，非负投影可能清零CRITIC系数。mechanism.csv记录原始系数、投影后系数、条件数、余弦相似度及两基础权重距离。端点或内部系数均不单独构成优劣证据。', '',
            '| 规则 | 原始博弈与熵权节点选择重合率 | 原始博弈与算术平均重合率 |','|---|---:|---:|']
    for rule in ['score_only','utility']:
        aa=agree[(agree.rule==rule)&(agree.target=='game_raw')].groupby('baseline').agreement.mean()
        lines.append(f'| {rule} | {aa["entropy"]:.2%} | {aa["mean_combine"]:.2%} |')
    for m in ['game_robust','mean_risk']:
        a=fit[fit.method==m].groupby('trial').alpha_E.mean();lines+=['',f'{LABELS[m]}αE均值：{a.mean():.4f}；每trial共用一个α，不能把四场景重复系数当四次独立观测。']
    lines+=['', '## 极端任务审计', '',
            '保留每trial/场景/任务类型/方法/规则的最高5条regret记录，包含选中与最优节点的资源向量、设备类型、任务需求、计算/内存/网络/I/O时间及可行性检查。原始主结果不删除极端值。', '',
            '| 方法 | score-only 最大regret | 最差1%任务占总regret份额的场景均值 | 诊断用去除P99以上均值 |','|---|---:|---:|---:|']
    for m in METHODS:
        sub=q[q.method==m];lines.append(f'| {LABELS[m]} | {sub.regret_max.max():.3f} | {sub.top1pct_regret_share.mean():.2%} | {sub.diagnostic_trimmed_mean.mean():.3f} |')
    largest=tail.sort_values('regret',ascending=False).iloc[0]
    lines+=['',f"审计最大案例：{LABELS[largest.method]}，{largest.regime}/{largest.suite}/{largest.rule}，regret={largest.regret:.3f}，选中耗时={largest.selected_time:.3f}s，最优耗时={largest.best_time:.3f}s。选中节点主导项为{largest.selected_dominant_component}。", '',
            f"审计记录中选中节点可行率={tail.selected_feasible.mean():.2%}、兼容率={tail.selected_compatible.mean():.2%}。当前兼容性仍以对应能力>0及宽松速率下限判定；通过此检查只表示符合现有仿真约束，不能代替真实设备支持性验证。", '',
            '稳定性文件使用节点块bootstrap，对监督方法固定验证选择，是条件稳定性而非完整标定流程稳定性。', '',
            '## 正文图注', '',
            '图 命题三不同资源结构下赋权方法的性能与增量收益。(a)四个离散度/冗余度参数组合下的平均任务regret；(b)场景内P50、P90和CVaR90的宏均值；(c)原始博弈及稳健组合相对四个无监督基线的平均regret配对差值。各子图误差线以trial为单位计算95%bootstrap区间，(c)使用配对差值。图(a)(b)采用1+regret对数轴、柱底为1；图(c)采用对称对数轴，负值有利。颜色标识方法，纹理标识风险统计量。显著性以完整表中的Holm校正为准。', '',
            '为避免图件过密，主图绘制六种方法，同等监督对照“均值风险组合”和“验证集选基线”完整保留在表和统计检验中；不能忽略这两个对照宣称组合必要性。原始博弈的核心独立增益需要相对于熵权、CRITIC、算术平均和等权得到支持。稳健标定收益不能替代原始博弈的证据，也不是新的博弈论均衡。', '',
            '全部结果仅验证合成机制中的任务级节点选择，不代表真实集群动态调度性能。', '',
            '复现命令：', '', '```bash',
            'research_1_metric/.venv-plot/bin/python -m research_1_metric.run_research_1_claim3_factorial --output 新目录',
            'MPLCONFIGDIR=/tmp/mpl-r1 research_1_metric/.venv-plot/bin/python -m research_1_metric.plot_research_1_claim3_factorial --input 新目录','```']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(root/'REPORT.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=OUTPUT);main(p.parse_args().input)
