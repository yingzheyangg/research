"""One four-panel figure plus an auditable report for the frozen robust protocol."""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import stats as st
from .run_research_1_claim3_game import METHODS, OUTPUT

LABELS={'entropy':'熵权','critic':'CRITIC','game_raw':'原始博弈','mean_combine':'算术平均',
        'equal':'等权','game_robust':'稳健组合','mean_risk':'均值风险组合','val_single':'验证集选基线'}
COLORS={'entropy':'#009E73','critic':'#777777','game_raw':'#D55E00','mean_combine':'#7A5195',
        'equal':'#E69F00','game_robust':'#0072B2','mean_risk':'#56B4E9','val_single':'#CC79A7'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['PingFang SC','Arial Unicode MS','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'figure.dpi':150,'savefig.dpi':300,'pdf.fonttype':42})


def interval(v):
    return st.bootstrap_ci(np.asarray(v),n_boot=4000,rng=20261012)


def render(root):
    s=pd.read_csv(root/'summary.csv'); fit=pd.read_csv(root/'weights.csv')
    stats=pd.read_csv(root/'statistics.csv'); stable=pd.read_csv(root/'stability.csv')
    q=s[(s.split=='id')&(s.rule=='score_only')]
    macro=q.groupby(['trial','method']).mean(numeric_only=True)
    worst=q.groupby(['trial','method']).cvar90.max().unstack('method')
    fig,axs=plt.subplots(2,2,figsize=(11.8,8.3),layout='constrained')
    ax=axs[0,0]
    for i,m in enumerate(METHODS):
        c,lo,hi=interval(worst[m]); ax.errorbar(c+1,i,xerr=[[c-lo],[hi-c]],fmt='o',color=COLORS[m],capsize=3)
    ax.set_xscale('log'); ax.set_yticks(range(len(METHODS)),[LABELS[m] for m in METHODS]); ax.invert_yaxis()
    ax.set_xlabel('1 + 最坏场景 CVaR₀.₉₀（对数轴，越低越好）'); ax.set_title('(a) 主评价：最坏场景尾部风险')
    ax=axs[0,1]
    comp=stats[(stats.split=='id')&(stats.rule=='score_only')&(stats.target=='game_robust')&(stats.metric=='worst_cvar90')]
    baselines=[m for m in METHODS if m!='game_robust']
    for i,m in enumerate(baselines):
        r=comp[comp.baseline==m].iloc[0]
        ax.errorbar(r.mean_diff,i,xerr=[[max(0,r.mean_diff-r.diff_lo)],[max(0,r.diff_hi-r.mean_diff)]],fmt='o',color=COLORS[m],capsize=3)
    ax.axvline(0,color='gray',ls='--',lw=1); ax.set_yticks(range(len(baselines)),[LABELS[m] for m in baselines]); ax.invert_yaxis()
    ax.set_xlabel('稳健组合 − 对照的 CVaR 差值（负值更好）'); ax.set_title('(b) 配对差值与 95% bootstrap 区间')
    ax=axs[1,0]
    for m in ('game_raw','game_robust','mean_risk'):
        # Raw alpha varies by regime: use trial-wise mean, not 120 independent samples.
        v=fit[fit.method==m].groupby('trial').alpha_E.mean().sort_values().to_numpy()
        ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=LABELS[m],color=COLORS[m])
        ax.scatter(v,np.arange(1,len(v)+1)/len(v),s=12,color=COLORS[m])
    ax.set_xlim(-.03,1.03);ax.set_ylim(0,1.04);ax.set_xlabel('熵权组合系数 αE（每 trial 场景均值）');ax.set_ylabel('trial 累积比例')
    ax.set_title('(c) 组合系数分布');ax.legend(frameon=False)
    ax=axs[1,1]
    values=stable.groupby(['trial','method']).weight_l1.mean().unstack('method')
    for i,m in enumerate(METHODS):
        c,lo,hi=interval(values[m]);ax.errorbar(c,i,xerr=[[c-lo],[hi-c]],fmt='o',color=COLORS[m],capsize=3)
    ax.set_yticks(range(len(METHODS)),[LABELS[m] for m in METHODS]); ax.invert_yaxis()
    ax.set_xlabel('节点块 bootstrap 权重 L1 变化（越低越好）'); ax.set_title('(d) 固定已选 α 后的条件稳定性')
    for ax in axs.flat:
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    (root/'figures').mkdir(exist_ok=True)
    for suffix in ('png','pdf'):fig.savefig(root/'figures'/f'claim3_robust_comparison.{suffix}',bbox_inches='tight')
    plt.close(fig)

    protocol=json.loads((root/'protocol.json').read_text())
    lines=['# 命题三原始博弈与验证集稳健组合实验',
           '', '本实验检验组合是否具有独立增益，不预设组合必然胜出。新方法采用验证集最坏场景 CVaR 最小化；它是监督稳健组合标定，不是已建立博弈论均衡的新算法。原始博弈公式保持不变。',
           '', f"配置为 {protocol['trials']} 个独立 trial，每个场景 {protocol['nodes']} 个节点、每个验证或测试任务集 {protocol['tasks']} 个任务、4 个资源/任务配置。正式种子基数 {protocol['seed_base']}。",
           '', '## 实验设计', '',
           '所有方法使用完整九指标、同一硬件与公开节点池、训练数据、工程归一化边界和 TOPSIS 距离。训练快照估计基础权重；验证快照与训练快照分开采样；独立验证任务选择组合系数。测试快照及任务使用不同随机流，在系数确定后才生成。相同硬件并不意味着新硬件泛化。',
           '', '在 α∈{0,0.05,…,1} 上严格按“最大场景 CVaR90、场景宏平均 regret、违约率、接近0.5、较小α”的顺序选解，无事后容差调参。CVaR 为最坏10%任务的经验平均，边界样本采用分数质量，避免分位点并列导致尾部比例改变。',
           '', '稳健组合每个 trial 选择一个跨场景共用 α，各场景分别估计基础权重。均值风险组合使用相同反馈但优先最小化平均 regret。验证集选基线在五个无监督基线中按相同稳健目标选一个，并冻结其选择。三者拥有同样的合成全反事实验证结果，不能外推为稀疏真实日志性能。',
           '', '主评价为 score-only 节点选择的 trial 内最坏场景 CVaR90。平均 regret、P90/P99、违约率、NDCG 是辅助指标。utility 只验证固定匹配规则下的迁移；ETL 集为验证期间未单独使用的负载配比偏移，混合训练负载已含 ETL，不称为从未见过的任务类型。',
           '', '统计以 trial 为单位。P90/P99 先按每个 trial/场景的任务计算，再场景等权平均，不能称为全部任务的总体P90/P99。区间为配对 trial bootstrap，p 值为双侧 Wilcoxon，每个 split/rule 中所有报告的比较采用 Holm 校正。非显著不表示等效或非劣。',
           '', '节点块 bootstrap 同时重采样一个节点的全部训练快照；对验证标定方法固定已选 α/基线，因此仅衡量条件权重稳定性。等权权重不依赖训练数据，其零波动是结构性质，不代表任务性能最好。', '', '## 结果']
    for split in ('id','etl_shift'):
        for rule in ('score_only','utility'):
            sub=s[(s.split==split)&(s.rule==rule)]
            means=sub.groupby('method')[['mean_regret','p90','p99','violation','ndcg5','empty_rate']].mean()
            wc=sub.groupby(['trial','method']).cvar90.max().groupby('method').mean()
            lines+=['',f'### {split} / {rule}', '', '| 方法 | 平均 regret | 场景P90宏均值 | 场景P99宏均值 | 最坏场景CVaR90 | 违约率 | NDCG@5 |', '|---|---:|---:|---:|---:|---:|---:|']
            for m in METHODS:
                r=means.loc[m]
                lines.append(f'| {LABELS[m]} | {r.mean_regret:.3f} | {r.p90:.3f} | {r.p99:.3f} | {wc[m]:.3f} | {r.violation:.4f} | {r.ndcg5:.3f} |')
            lines+=['',f"空候选任务比例范围：{means.empty_rate.min():.4f}–{means.empty_rate.max():.4f}；任务原始表保留无候选记录，不默默丢弃。"]
    lines+=['','## 主评价的配对证据','', '| 对照 | 差值 | 95%配对区间 | Holm p | 是否支持稳健组合降低风险 |','|---|---:|---|---:|---|']
    for m in baselines:
        r=comp[comp.baseline==m].iloc[0]
        supported=r.diff_hi<0 and r.p_holm<.05
        lines.append(f'| {LABELS[m]} | {r.mean_diff:.3f} | [{r.diff_lo:.3f}, {r.diff_hi:.3f}] | {r.p_holm:.4g} | {"是" if supported else "否"} |')
    supported=comp[(comp.diff_hi<0)&(comp.p_holm<.05)].baseline.to_list()
    unsupported=[m for m in baselines if m not in supported]
    lines+=['', '主评价支持相对以下方法的风险降低：'+('、'.join(LABELS[m] for m in supported) or '无')+'。',
            '尚未支持相对以下方法的独立风险优势：'+('、'.join(LABELS[m] for m in unsupported) or '无')+'。',
            '这些判定使用预先固定的主评价与多重比较校正；不以辅助指标替换主评价，也不以未显著为等效证据。']
    lines+=['', '## 机制诊断', '', '| 方法 | αE均值 | 端点比例（≤0.01或≥0.99） | 内部比例（0.2–0.8） |', '|---|---:|---:|---:|']
    for m in ('game_raw','game_robust','mean_risk'):
        v=fit[fit.method==m].alpha_E
        lines.append(f'| {LABELS[m]} | {v.mean():.3f} | {((v<=.01)|(v>=.99)).mean():.1%} | {((v>=.2)&(v<=.8)).mean():.1%} |')
    lines+=['', '以上比例为描述性统计；原始博弈每个 trial 有四个场景系数，稳健/均值标定每 trial 只有一个共用系数。内部系数不是成功条件；端点获胜意味着验证任务倾向选择单一基础方法。',
            '', '## 图注与使用边界', '',
            '图 命题三原始博弈与验证集稳健组合比较。(a)各 trial 最坏场景 CVaR90 的均值及95% bootstrap区间，横轴为1+风险的对数轴；(b)稳健组合相对对照的配对风险差值及95%区间，负值有利，显著性以表中Holm校正为准；(c)每trial场景平均熵权系数的经验分布；(d)固定验证标定结果后的节点块bootstrap权重变化。',
            '', '主图只展示预先声明的score-only主评价；utility和负载配比偏移结果在表中完整报告，不能用主评价收益代替下游匹配收益。所有效标来自共享资源变量的合成时间模型，测试集独立不等于独立实测物理验证。',
            '', '当前方案若获得收益，只能说明验证集稳健目标对该组合族的价值；若要声称“博弈论核心创新”，仍需另行定义参与者、策略、收益、均衡或议价解，以及相对于普通风险标定的独立理论与实验贡献。',
            '', '复现：', '', '```bash',
            'research_1_metric/.venv-plot/bin/python -m research_1_metric.run_research_1_claim3_game --output 新目录',
            'MPLCONFIGDIR=/tmp/mpl-r1 research_1_metric/.venv-plot/bin/python -m research_1_metric.plot_research_1_claim3_game --input 新目录', '```']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=OUTPUT)
    render(p.parse_args().input)
