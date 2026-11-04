"""Focused queue/competition/noise mechanism experiment; no method retuning."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from . import core,scenario as sc,stats as st
from .run_research_1 import Trial,ENG_BOUNDS,perturb
from .run_research_1_claim3_game import BASE,cvar
from .run_research_1_claim3_factorial import balanced_tasks
from .run_research_1_revised import SUITES
from .dynamic_node_selection import make_environment,base_utilities,simulate

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'results/publication/claim3_dynamic_v1'
MODES={'queue':(False,0.),'queue_noise':(False,.15),'queue_compete':(True,0.),'queue_compete_noise':(True,.15)}
LOADS=(.5,.9)
TIME_ATOL=1e-6
TIME_RTOL=1e-8


def summarize(rows,meta):
    valid=[r for r in rows if r['valid']]
    if not valid:raise ValueError('no feasible tasks')
    response=np.array([r['response'] for r in valid]);ratio=np.array([r['response_ratio'] for r in valid])
    horizon=max(r['finish'] for r in valid)-min(r['arrival'] for r in rows)
    return dict(**meta,mean_response=float(response.mean()),p90_response=float(np.quantile(response,.9)),
                mean_ratio=float(ratio.mean()),p90_ratio=float(np.quantile(ratio,.9)),cvar90_ratio=cvar(ratio),
                mean_wait=float(np.mean([r['wait'] for r in valid])),
                mean_contention_delay=float(np.mean([r['contention_delay'] for r in valid])),
                mean_local=float(np.mean([r['local_elapsed'] for r in valid])),
                violation=float(np.mean([r['violation'] for r in valid])),throughput=len(valid)/horizon,
                completion_rate=len(valid)/len(rows),tasks=len(rows),completed=len(valid),horizon=horizon)


def comparisons(frames,trial,load,mode):
    output=[];task_output=[]
    left=frames['game_raw'].set_index('task')
    for baseline in ('entropy','critic','mean_combine','equal'):
        right=frames[baseline].set_index('task')
        ok=(left.valid==1)&(right.valid==1)
        same=(left.node==right.node)&ok
        different=~np.isclose(left.finish,right.finish,rtol=TIME_RTOL,atol=TIME_ATOL)&ok
        idx=left.index[same]
        delta=(left.loc[idx,'response']-right.loc[idx,'response']).abs()
        output.append(dict(trial=trial,load=load,mode=mode,baseline=baseline,n_valid=int(ok.sum()),
                           n_same=int(same.sum()),n_same_different_time=int((same&different).sum()),
                           node_agreement=float(same.sum()/ok.sum()) if ok.any() else np.nan,
                           same_node_different_time=float((same&different).sum()/same.sum()) if same.any() else np.nan,
                           same_node_abs_response_gap=float(delta.mean()) if len(delta) else np.nan))
        for j in idx:
            a,b=left.loc[j],right.loc[j]
            # Same keyed task,node disturbance must be IDENTICAL across policies.
            assert a.noise_multiplier==b.noise_multiplier
            task_output.append(dict(trial=trial,load=load,mode=mode,baseline=baseline,task=j,node=int(a.node),
                                    same_noise=True,response_gap=a.response-b.response,wait_gap=a.wait-b.wait,
                                    network_gap=a.network_elapsed-b.network_elapsed,
                                    local_gap=a.local_elapsed-b.local_elapsed,
                                    finish_different=bool(different[j])))
    return output,task_output


def paired(summary):
    records=[]
    metrics=['mean_ratio','p90_ratio','cvar90_ratio','mean_wait','violation']
    for (load,mode),q in summary.groupby(['load','mode']):
        for baseline in ('entropy','critic','mean_combine','equal'):
            for metric in metrics:
                p=q.pivot(index='trial',columns='method',values=metric)
                a,b=p.game_raw.to_numpy(),p[baseline].to_numpy()
                b=np.where(np.isclose(a,b,rtol=1e-10,atol=1e-12),a,b)
                records.append(dict(load=load,mode=mode,baseline=baseline,metric=metric,n_trials=len(a),
                                    **st.paired_summary(a,b,rng=20261012,n_boot=4000,higher_is_better=False)))
    out=pd.DataFrame(records);out['p_holm']=np.nan
    for _,q in out.groupby(['load','mode']):out.loc[q.index,'p_holm']=[r['p_adj'] for r in st.holm(q.p.to_list())]
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=30);p.add_argument('--nodes',type=int,default=300)
    p.add_argument('--tasks',type=int,default=600);p.add_argument('--seed-base',type=int,default=481000)
    p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
    if min(a.trials,a.nodes,a.tasks)<=0 or a.tasks%6:p.error('positive sizes, tasks divisible by six')
    if (a.output/'protocol.json').exists():raise FileExistsError('use new output')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(status='running',**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  dims=sc.DIMS,methods=BASE,modes=MODES,loads=LOADS,
                  node_distribution='uniform heterogeneity=1 redundancy=.3; shared physical state and static public mask',
                  arrival='Poisson gaps median(best_static_service)/(load_index * visible_nodes); shuffled balanced six suites; load index is NOT measured utilization',
                  queue='FCFS per node, one exclusive slot throughout transfer+local; waiters reserve no memory; no dropping feasible jobs, drain all',
                  initial='shared local background residual U(0,median best static service), never per-method',
                  competition='rack of 15 nodes, aggregate capacity .25 sum visible node link rates; fluid proportional throttle min(1,B/sum requested rates), recomputed at every event',
                  noise='mean-one lognormal exp(.15 Z-.5*.15^2), task/node keyed common normals; multiplies network work and local duration; hidden from selector',
                  decision='common task utility beta*TOPSIS+(1-beta)*match divided by 1+estimated_nominal_queue_work/deadline; no future noisy durations',
                  independent_variable='weights only across methods; competitor/noise switches form 2x2 within queued model',
                  primary='mean response / static feasible best service at load=.9, queue_compete_noise; not dynamic oracle regret',
                  mechanism='same-node conditional different completion fraction; timing equality atol=1e-6 s rtol=1e-8',
                  statistics='paired independent trial CI/Wilcoxon/Holm per load/mode; tasks are not independent replications',
                  limits='network contention only, local exclusive slot; no GPU kernel concurrency, packet routing or calibrated production trace',
                  source_sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['run_research_1_dynamic.py','dynamic_node_selection.py','run_research_1_claim3_factorial.py','run_research_1_claim3_game.py','run_research_1_revised.py','run_research_1.py','core.py','scenario.py','stats.py']})
    path=a.output/'protocol.json';path.write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
    summary=[];agree=[];fits=[];static=[]
    for trial in range(a.trials):
        seed=a.seed_base+trial*100
        tr=Trial(seed,M=a.nodes,ratio=.5,mask_mode='attribute',n_tr=8,n_te=1,j_eval=1,j_task=1,j_cal=1,
                 heterogeneity=1.,redundancy=.3,sigma_profile='uniform')
        X=perturb(tr.X_base,np.random.default_rng(seed+1000000));Z=core.normalize(tr.X_tr[tr.pub_tr],*ENG_BOUNDS)
        tasks=balanced_tasks(a.tasks,seed+2000000)
        order=np.random.default_rng(seed+2100000).permutation(len(tasks));tasks=[tasks[i] for i in order]
        weights={}
        for method,impl in BASE.items():
            weights[method],info=core.compute_weights(Z,np.ones(core.K,bool),impl)
            fits.append(dict(trial=trial,method=method,alpha_E=info.get('alpha_E',np.nan),
                             **{f'w_{n}':float(v) for n,v in zip(sc.INDICATORS,weights[method])}))
        trial_rows=[];trial_pairs=[];workloads=[]
        for load in LOADS:
            env=make_environment(X,tr.pub,tasks,seed+3000000,load)
            utilities={m:base_utilities(env,w) for m,w in weights.items()}
            workloads.extend(dict(trial=trial,load=load,task=j,source_task=t.tid,suite=SUITES[t.tid//(a.tasks//6)],
                                  arrival=float(env['arrivals'][j]),deadline=t.deadline,best_static_service=float(env['best'][j])) for j,t in enumerate(tasks))
            for mode,(compete,sigma) in MODES.items():
                frames={}
                for method,w in weights.items():
                    rows=simulate(env,w,competition=compete,noise_sigma=sigma,utilities=utilities[method])
                    meta=dict(trial=trial,load=load,mode=mode,method=method)
                    summary.append(summarize(rows,meta))
                    for r in rows:r.update(**meta,suite=SUITES[tasks[r['task']].tid//(a.tasks//6)])
                    frames[method]=pd.DataFrame(rows);trial_rows.extend(rows)
                ar,pr=comparisons(frames,trial,load,mode);agree.extend(ar);trial_pairs.extend(pr)
            if load==LOADS[0]:
                for method in BASE:
                    chosen=np.argmax(np.where(env['feasible'],utilities[method],-np.inf),axis=0)
                    for j,i in enumerate(chosen):
                        static.append(dict(trial=trial,method=method,task=j,node=int(i),
                                           static_service=float(env['nominal'][i,j]),static_ratio=float(env['nominal'][i,j]/env['best'][j])))
        for name,rows in [('tasks',trial_rows),('same_node_pairs',trial_pairs),('workloads',workloads)]:
            pd.DataFrame(rows).to_csv(a.output/f'{name}.csv',mode='w' if trial==0 else 'a',header=trial==0,index=False)
        print(f'dynamic trial {trial+1}/{a.trials}',flush=True)
    df=pd.DataFrame(summary)
    for name,rows in [('summary',df),('agreement',agree),('weights',fits),('static_reference',static),('statistics',paired(df))]:
        pd.DataFrame(rows).to_csv(a.output/f'{name}.csv',index=False)
    protocol['status']='complete';path.write_text(json.dumps(protocol,indent=2,ensure_ascii=False));print(a.output)

if __name__=='__main__':main()
