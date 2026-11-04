"""2x2 resource-factor experiment with identical six-suite tasks and raw-game audit.

No formula, feasibility rule, or outcome model is tuned to test results.
Prior runners/results remain unchanged. Task records are streamed per trial.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import core, scenario as sc, stats as st
from .run_research_1 import Trial, ENG_BOUNDS, perturb, reversal_rate
from .run_research_1_revised import workload_tasks, SUITES
from .run_research_1_claim3_game import METHODS, BASE, GRID, prepare, evaluate, risk, select, paired_tests

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'results/publication/claim3_factorial_v2'
REGIMES={
    'low_low':dict(heterogeneity=.6,redundancy=0.),
    'high_low':dict(heterogeneity=1.4,redundancy=0.),
    'low_high':dict(heterogeneity=.6,redundancy=.9),
    'high_high':dict(heterogeneity=1.4,redundancy=.9),
}


def balanced_tasks(n, seed):
    if n%len(SUITES): raise ValueError('tasks must be divisible by six')
    tasks=[]
    for k,suite in enumerate(SUITES):
        rng=np.random.default_rng(seed+k)
        part=workload_tasks(suite,n//len(SUITES),rng)
        if suite in ('network','storage'):
            # Legacy templates overwrite these fields with constants. Restore
            # workload variation without changing their medians or scoring rule.
            for t in part:
                for field in sc._NUMERIC_FIELDS:
                    v=getattr(t,field)
                    if v>0:setattr(t,field,float(v*np.exp(.4*rng.standard_normal())))
        for t in part:
            t.tid=len(tasks); tasks.append(t)
    return tasks


def geometry(we,wc):
    A=np.array([[we@we,we@wc],[wc@we,wc@wc]])
    cond=float(np.linalg.cond(A)); rhs=np.diag(A)
    raw=np.linalg.solve(A,rhs) if np.isfinite(cond) and cond<core.COND_MAX else np.linalg.pinv(A)@rhs
    alpha,_=core.game_combine([we,wc])
    return dict(norm_E=float(np.linalg.norm(we)),norm_C=float(np.linalg.norm(wc)),
                dot_EC=float(we@wc),c_minus_b=float(wc@wc-we@wc),
                cosine=float(we@wc/(np.linalg.norm(we)*np.linalg.norm(wc))),
                condition_number=cond,alpha_E_unprojected=float(raw[0]),alpha_C_unprojected=float(raw[1]),
                alpha_E=float(alpha[0]),alpha_C=float(alpha[1]),
                projected_negative=int(np.any(raw<0)),weight_gap=float(np.abs(we-wc).sum()))


def components(x,t):
    dev=sum(getattr(t,f'work_{name}')/(x[sc.IDX[f'c_{name}']]+1e-12) for name in ('cpu','gpu','npu'))
    mem=t.mem_traffic/(x[sc.IDX['q_mem']]+1e-12)
    comp=max(dev,mem)+.3*min(dev,mem)
    net=(t.bits_in+t.bits_out)/(min(x[sc.IDX['b_av']],x[sc.IDX['q_net']])+1e-12)
    io=t.io_mb/(x[sc.IDX['q_io']]+1e-12)
    return dict(device_time=dev,memory_time=mem,compute_time=comp,network_time=net,io_time=io,
                reconstructed_time=net+max(comp,io)+.2*min(comp,io),
                dominant_component=max({'device':dev,'memory':mem,'network':net,'io':io},key={'device':dev,'memory':mem,'network':net,'io':io}.get))


def summary_rows(df):
    records=[]
    for key,q in df.groupby(['trial','regime','method','rule'],sort=False):
        meta=dict(zip(['trial','regime','method','rule'],key))
        for suite in ('all',*SUITES):
            part=q if suite=='all' else q[q.suite==suite]
            vals=part.loc[part.valid==1]
            reg=vals.regret.to_numpy()
            upper=float(np.quantile(reg,.99)) if len(reg) else np.nan
            records.append(dict(**meta,split='id',suite=suite,**risk(part.to_dict('records')),
                                ndcg5=float(vals.ndcg5.mean()),top5=float(vals.top5.mean()),
                                candidate_mean=float(part.candidate_count.mean()),
                                selected_best_agreement=float(np.mean(np.isclose(reg,0))),
                                top1pct_regret_share=float(np.sort(reg)[-max(1,int(np.ceil(.01*len(reg)))):].sum()/reg.sum()) if reg.sum()>0 else 0.,
                                diagnostic_trimmed_mean=float(reg[reg<=upper].mean()) if len(reg) else np.nan,
                                regret_max=float(reg.max()) if len(reg) else np.nan))
    return records


def run(a):
    all_summary=[];fits=[];mechanism=[];curves=[];diag=[];stable=[];tails=[];agreements=[]
    written=False
    for trial in range(a.trials):
        seed=a.seed_base+100*trial
        validation_tasks=balanced_tasks(a.validation_tasks,seed+2000000)
        envs=[]
        for regime,cfg in REGIMES.items():
            # Same random numbers across factorial cells preserve node archetypes,
            # accelerator presence, visibility, load shocks and task identities.
            tr=Trial(seed,M=a.nodes,ratio=.5,mask_mode='attribute',n_tr=8,n_te=1,
                     j_eval=1,j_task=1,j_cal=1,sigma_profile='uniform',mix='mixed',**cfg)
            Z=core.normalize(tr.X_tr[tr.pub_tr],*ENG_BOUNDS)
            weights={};info={}
            for method,impl in BASE.items():weights[method],info[method]=core.compute_weights(Z,np.ones(core.K,bool),impl)
            val=prepare(perturb(tr.X_base,np.random.default_rng(seed+1000000)),tr.pub,validation_tasks)
            envs.append(dict(regime=regime,tr=tr,weights=weights,info=info,validation=val))
            raw=tr.X_tr[tr.pub_tr];corr=pd.DataFrame(Z).corr(method='spearman').to_numpy()
            entry=dict(trial=trial,regime=regime,**cfg,mean_sd=float(Z.std(axis=0).mean()),
                       mean_abs_spearman=float(np.abs(corr[np.triu_indices(core.K,1)]).mean()),
                       clipping_fraction=float(((raw<ENG_BOUNDS[0])|(raw>ENG_BOUNDS[1])).mean()))
            entry.update({f'sd_{n}':float(Z[:,k].std()) for k,n in enumerate(sc.INDICATORS)})
            for src,tgt in sc.REDUNDANCY_PAIRS:entry[f'rho_{src}_{tgt}']=float(corr[sc.IDX[src],sc.IDX[tgt]])
            diag.append(entry)
            mechanism.append(dict(trial=trial,regime=regime,**geometry(weights['entropy'],weights['critic'])))
        alpha,mean_alpha,single,curve,base_curve=select(envs)
        curves.extend(dict(trial=trial,kind='grid',**r) for r in curve)
        curves.extend(dict(trial=trial,kind='base',**r) for r in base_curve)
        # No test task or snapshot is consulted by select().
        test_tasks=balanced_tasks(a.tasks,seed+4000000)
        trial_rows=[]
        for e in envs:
            tr,w,info,regime=e['tr'],e['weights'],e['info'],e['regime']
            for method,v in [('game_robust',alpha),('mean_risk',mean_alpha)]:
                w[method]=v*w['entropy']+(1-v)*w['critic'];info[method]={'alpha_E':v,'alpha_C':1-v}
            w['val_single']=w[single].copy();info['val_single']=info[single].copy()
            X=perturb(tr.X_base,np.random.default_rng(seed+3000000));test=prepare(X,tr.pub,test_tasks)
            selections={}
            for method in METHODS:
                weight=w[method]; assert (weight>=0).all() and np.isclose(weight.sum(),1)
                fits.append(dict(trial=trial,regime=regime,method=method,alpha_E=info[method].get('alpha_E',np.nan),
                                 selected_base=single if method=='val_single' else '',
                                 **{f'w_{n}':float(v) for n,v in zip(sc.INDICATORS,weight)}))
                for rule in ('score_only','utility'):
                    rows=evaluate(weight,test,rule,ranking=True)
                    selections[(method,rule)]=np.array([r['selected_node'] for r in rows])
                    for r in rows:
                        r.update(trial=trial,regime=regime,method=method,rule=rule,split='id',suite=SUITES[r['task']//(a.tasks//6)])
                    trial_rows.extend(rows)
                    # Keep five most extreme tasks per suite, method, rule and cell;
                    # no outliers are removed from the primary endpoints.
                    for suite in SUITES:
                        extreme=sorted([r for r in rows if r['valid'] and r['suite']==suite],key=lambda r:r['regret'],reverse=True)[:5]
                        for r in extreme:
                            t=test_tasks[r['task']];ids,times,_,_,_=test['entries'][r['task']]
                            best=int(ids[np.argmin(times)]);chosen=r['selected_node']
                            audit=dict(**r,best_node=best,archetype_selected=tr.meta['archetype'][chosen],archetype_best=tr.meta['archetype'][best])
                            for tag,i in [('selected',chosen),('best',best)]:
                                audit.update({f'{tag}_{key}':value for key,value in components(X[i],t).items()})
                                audit.update({f'{tag}_{name}':float(X[i,k]) for k,name in enumerate(sc.INDICATORS)})
                            audit.update({f'task_{field}':float(getattr(t,field)) for field in sc._NUMERIC_FIELDS})
                            audit['selected_compatible']=bool(sc.compatible_mask(X[chosen:chosen+1],t)[0])
                            audit['selected_feasible']=bool(core.feasible_mask(X[chosen:chosen+1],t,np.ones(1,bool))[0])
                            tails.append(audit)
            for rule in ('score_only','utility'):
                for baseline in ('entropy','critic','mean_combine','equal'):
                    for target in ('game_raw','game_robust'):
                        left,right=selections[(target,rule)],selections[(baseline,rule)]
                        valid=(left>=0)&(right>=0)
                        agreements.append(dict(trial=trial,regime=regime,rule=rule,target=target,baseline=baseline,
                                               agreement=float(np.mean(left[valid]==right[valid])),n_tasks=int(valid.sum())))
            ids=np.flatnonzero(tr.pub);rng=np.random.default_rng(seed+6000000)
            full={m:core.topsis(test['Z'],w[m],np.ones(core.K,bool)) for m in METHODS}
            for rep in range(a.bootstrap_reps):
                sample=rng.choice(ids,len(ids),replace=True)
                zs=core.normalize(np.vstack([snap[sample] for snap in tr.snap_tr]),*ENG_BOUNDS)
                wb={m:core.compute_weights(zs,np.ones(core.K,bool),impl)[0] for m,impl in BASE.items()}
                wb['game_robust']=alpha*wb['entropy']+(1-alpha)*wb['critic']
                wb['mean_risk']=mean_alpha*wb['entropy']+(1-mean_alpha)*wb['critic'];wb['val_single']=wb[single]
                for method in METHODS:
                    scores=core.topsis(test['Z'],wb[method],np.ones(core.K,bool))
                    stable.append(dict(trial=trial,regime=regime,method=method,replicate=rep,
                                       weight_l1=float(np.abs(wb[method]-w[method]).sum()),rank_reversal=reversal_rate(scores[ids],full[method][ids])))
        df=pd.DataFrame(trial_rows)
        df.to_csv(a.output/'tasks.csv',index=False,mode='a' if written else 'w',header=not written);written=True
        all_summary.extend(summary_rows(df))
        print(f'factorial trial {trial+1}/{a.trials}',flush=True)
    summary=pd.DataFrame(all_summary)
    for name,rows in [('summary',summary),('weights',fits),('mechanism',mechanism),('validation',curves),
                      ('diagnostics',diag),('stability',stable),('tail_audit',tails),('selection_agreement',agreements)]:
        pd.DataFrame(rows).to_csv(a.output/f'{name}.csv',index=False)
    # Statistics on per-cell all-suite endpoints; trial remains independent unit.
    paired_tests(summary[summary.suite=='all']).to_csv(a.output/'statistics.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=30);p.add_argument('--nodes',type=int,default=300)
    p.add_argument('--tasks',type=int,default=600);p.add_argument('--validation-tasks',type=int,default=600)
    p.add_argument('--bootstrap-reps',type=int,default=20);p.add_argument('--seed-base',type=int,default=361000)
    p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
    if min(a.trials,a.nodes,a.tasks,a.validation_tasks,a.bootstrap_reps)<=0 or a.tasks%6 or a.validation_tasks%6:
        p.error('positive sizes required; task counts divisible by six')
    if (a.output/'protocol.json').exists():raise FileExistsError('use fresh output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(status='running',**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        DIMS=sc.DIMS,methods=METHODS,regimes=REGIMES,suites=SUITES,
        task_design='six suites equally represented, same task objects and shocks across factorial cells; network/storage positive fields lognormal sigma=.4',
        factors='heterogeneity .6/1.4 x latent-pair redundancy 0/.9; same archetypes/masks/RNG draws; report empirical correlations, not guaranteed global independence',
        raw_primary='score_only macro mean regret: original game vs entropy, critic, mean_combine, equal',
        robust_primary='score_only worst-cell CVaR90: robust vs all baseline and equal-feedback methods',
        statistics='paired trial bootstrap and Wilcoxon; Holm correction over all metrics/targets/baselines within each rule; no equivalence from nonsignificance',
        tails='600 tasks/cell, 60 tail observations for CVaR90; P99 exploratory; macro quantiles mean within-cell quantiles, not pooled quantiles',
        geometry='original raw coefficients, projection, condition number, cosine, selection agreement; interior alpha not a success criterion',
        audit='top five regrets/suite/method/rule/cell, physical times and capacity/compatibility; no removal from primary results',
        feedback='raw game unsupervised; robust and mean-risk and base-selector have identical full synthetic validation feedback',
        selector='v1 strict minimax CVaR90 selector unchanged; no test tuning',
        stability='node-block bootstrap conditional on fixed validation selections',
        limitation='same hardware pool and synthetic time model; no real hardware or novel workload external validation',
        source_sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['run_research_1_claim3_factorial.py','run_research_1_claim3_game.py','run_research_1_revised.py','run_research_1.py','core.py','scenario.py','stats.py']})
    path=a.output/'protocol.json';path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    run(a);protocol['status']='complete';path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2));print(a.output)

if __name__=='__main__':main()
