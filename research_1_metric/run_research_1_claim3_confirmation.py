"""Independent confirmation for the pre-registered local-advantage claims.

This runner uses new seeds and runs only the frozen static/dynamic endpoints in
experiment_protocols/claim3_independent_confirmation.md. It does not alter the
raw game formula, tasks, feasibility, or outcome model to obtain a favorable result.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from . import core, scenario as sc, stats as st
from .run_research_1 import Trial, ENG_BOUNDS, perturb
from .run_research_1_claim3_game import BASE, prepare, evaluate, cvar
from .run_research_1_claim3_factorial import balanced_tasks, REGIMES
from .run_research_1_dynamic_v2 import tasks_shuffled
from .dynamic_node_selection_v2 import Engine, environment
from .dynamic_node_selection import base_utilities
from .run_research_1_revised import SUITES

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'results/publication/claim3_confirmation_v1'
METHODS=tuple(BASE)
DYNAMIC_MODE='queue_compete_noise';LOAD_TARGET=.6


def summary_rows(rows, meta, extra=None):
    valid=[r for r in rows if r.get('valid',1)]
    if not valid: raise ValueError('empty valid stratum')
    reg=np.asarray([r['regret'] for r in valid],float)
    out=dict(meta,mean_regret=float(reg.mean()),p90=float(np.quantile(reg,.9)),p99=float(np.quantile(reg,.99)),
             cvar90=cvar(reg),violation=float(np.mean([r['violation'] for r in valid])),valid_tasks=len(valid))
    if extra:out.update(extra)
    return out


def paired(summary, key_cols, metrics, target='game_raw'):
    out=[]
    for key,q in summary.groupby(key_cols):
        key=dict(zip(key_cols,key))
        p=q.pivot(index='trial',columns='method',values=metrics)
        for metric in metrics:
            for base in METHODS:
                if base==target:continue
                if target not in p[metric] or base not in p[metric]:continue
                a,b=p[metric][target].to_numpy(),p[metric][base].to_numpy()
                r=st.paired_summary(a,b,rng=20261013,n_boot=4000,higher_is_better=False)
                out.append(dict(**key,metric=metric,baseline=base,method_target=target,n_trials=len(a),**r))
    d=pd.DataFrame(out);d['p_holm']=np.nan
    fam=[c for c in key_cols if c not in ('trial',)]
    for _,q in d.groupby(fam):d.loc[q.index,'p_holm']=[r['p_adj'] for r in st.holm(q.p.to_list())]
    return d


def main():
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=60);p.add_argument('--nodes',type=int,default=300)
    p.add_argument('--tasks',type=int,default=600);p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
    if a.tasks%6 or min(a.trials,a.nodes,a.tasks)<=0:p.error('positive sizes; tasks divisible by six')
    if (a.output/'protocol.json').exists():raise FileExistsError('fresh output required')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(status='running',**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  seed_base=701000,dims=sc.DIMS,methods=METHODS,
                  static_endpoint='all four factorial regimes, balanced six-suite tasks, score_only mean regret',
                  dynamic_endpoint='target .6 / queue_compete_noise / closed-loop mean_wait and mean_response_ratio',
                  confirmation='new independent trials; exploration results excluded from estimates',
                  source_sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['run_research_1_claim3_confirmation.py','run_research_1_claim3_game.py','run_research_1_claim3_factorial.py','run_research_1_dynamic_v2.py','dynamic_node_selection_v2.py','run_research_1_dynamic.py','run_research_1.py','scenario.py','core.py','stats.py']})
    path=a.output/'protocol.json';path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    static=[];dynamic=[]
    for trial in range(a.trials):
        seed=protocol['seed_base']+trial*100
        for k,(regime,cfg) in enumerate(REGIMES.items()):
            tr=Trial(seed+k,M=a.nodes,ratio=.5,n_tr=8,n_te=1,j_eval=1,j_task=1,j_cal=1,**cfg)
            Z=core.normalize(tr.X_tr[tr.pub_tr],*ENG_BOUNDS);weights={}
            for m,impl in BASE.items():weights[m]=core.compute_weights(Z,np.ones(core.K,bool),impl)[0]
            X=perturb(tr.X_base,np.random.default_rng(seed+1000000+k));tasks=balanced_tasks(a.tasks,seed+2000000+k);env=prepare(X,tr.pub,tasks)
            for m,w in weights.items():
                rows=evaluate(w,env,'score_only',ranking=True)
                for r in rows:r.update(trial=trial,regime=regime,method=m,split='static')
                static.append(summary_rows(rows,dict(trial=trial,regime=regime,method=m,split='static')))
        # Dynamic independent fleet/tasks; common environment per method.
        tr=Trial(seed+50,M=a.nodes,ratio=.5,n_tr=8,n_te=1,j_eval=1,j_task=1,j_cal=1,heterogeneity=1.,redundancy=.3,sigma_profile='uniform')
        Xpilot=perturb(tr.X_base,np.random.default_rng(seed+3000000));pilot=tasks_shuffled(a.tasks,seed+4000000)
        pilot_env=environment(Xpilot,tr.pub,pilot,seed+5000000,.5)
        test=tasks_shuffled(a.tasks,seed+6000000);Xtest=perturb(tr.X_base,np.random.default_rng(seed+7000000))
        gap=float(np.median(pilot_env['arrivals'][1:]-pilot_env['arrivals'][:-1])*.5/.6)
        env=environment(Xtest,tr.pub,test,seed+8000000,gap)
        Z=core.normalize(tr.X_tr[tr.pub_tr],*ENG_BOUNDS);weights={m:core.compute_weights(Z,np.ones(core.K,bool),impl)[0] for m,impl in BASE.items()}
        for m,w in weights.items():
            rows,metrics=Engine(env,True,.15).run(m,base_utilities(env,w))
            valid=[r for r in rows if r['valid']]
            reg=np.asarray([r['response_ratio'] for r in valid])
            dynamic.append(dict(trial=trial,method=m,split='dynamic',target=LOAD_TARGET,mode=DYNAMIC_MODE,
                                mean_wait=float(np.mean([r['wait'] for r in valid])),mean_response_ratio=float(reg.mean()),
                                p90_response_ratio=float(np.quantile(reg,.9)),cvar90_response_ratio=cvar(reg),
                                violation=float(np.mean([r['violation'] for r in valid])),**metrics))
        print(f'confirmation trial {trial+1}/{a.trials}',flush=True)
    sdf=pd.DataFrame(static);ddf=pd.DataFrame(dynamic)
    sdf.to_csv(a.output/'static_summary.csv',index=False);ddf.to_csv(a.output/'dynamic_summary.csv',index=False)
    paired(sdf,['split','regime'],['mean_regret','p90','p99','cvar90','violation']).to_csv(a.output/'static_statistics.csv',index=False)
    paired(ddf,['split','target','mode'],['mean_wait','mean_response_ratio','p90_response_ratio','cvar90_response_ratio','violation']).to_csv(a.output/'dynamic_statistics.csv',index=False)
    protocol['status']='complete';path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2));print(a.output)

if __name__=='__main__':main()
