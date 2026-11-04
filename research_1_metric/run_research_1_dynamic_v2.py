"""Pilot-calibrated finite bursts plus common-state single-step replay.

Raw-game core and all prior outputs preserved. No alpha/test tuning.
"""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from . import core,scenario as sc,stats as st
from .run_research_1 import Trial,ENG_BOUNDS,perturb
from .run_research_1_claim3_game import BASE
from .run_research_1_claim3_factorial import balanced_tasks
from .run_research_1_dynamic import MODES,summarize
from .dynamic_node_selection import base_utilities
from .dynamic_node_selection_v2 import Engine,environment,replay

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'results/publication/claim3_dynamic_v2'
METHODS=tuple(BASE)+('game_dq','eft','least_backlog')
TARGETS=(.3,.6)


def tasks_shuffled(n,seed):
    ts=balanced_tasks(n,seed)
    return [ts[i] for i in np.random.default_rng(seed+10000).permutation(n)]


def calibrate(X,public,tasks,seed,target):
    """Fixed EFT pilot policy and full mechanism; same physical fleet, disjoint tasks.

    Bisection seeks measured busy fraction in finite arrival window. No guarantee
    of monotonicity is assumed in reporting: save every candidate and choose the
    closest attained value. Full target failure is explicitly reported.
    """
    probe=environment(X,public,tasks,seed,1.)
    mean_best=float(np.nanmean(probe['best']));nominal_gap=mean_best/public.sum()
    low=max(nominal_gap*.001,1e-8);high=max(nominal_gap*100,low*100)
    records=[]
    # Endpoints plus eight fixed search steps, not tuned using test outcomes.
    for k in range(10):
        gap=low if k==0 else high if k==1 else np.sqrt(low*high)
        env=environment(X,public,tasks,seed,gap)
        _,metrics=Engine(env,True,.15).run('eft')
        observed=metrics['node_busy_fraction']
        records.append(dict(iteration=k,gap=gap,target=target,observed_busy=observed,**metrics))
        if k>=2:
            if observed>target:low=gap
            else:high=gap
    picked=min(records,key=lambda r:(abs(r['observed_busy']-target),r['gap']))
    return picked,records


def tests(summary):
    out=[]
    for key,q in summary.groupby(['layer','target','mode','reference']):
        for focus in ('game_raw','game_dq'):
            for base in METHODS:
                if base==focus:continue
                for metric in ('mean_ratio','p90_ratio','cvar90_ratio','mean_wait','violation'):
                    p=q.pivot(index='trial',columns='method',values=metric)
                    a,b=p[focus].to_numpy(),p[base].to_numpy()
                    b=np.where(np.isclose(a,b,rtol=1e-10,atol=1e-12),a,b)
                    out.append(dict(zip(['layer','target','mode','reference'],key),focus=focus,baseline=base,metric=metric,n_trials=len(a),
                                    **st.paired_summary(a,b,rng=20261012,n_boot=4000,higher_is_better=False)))
    d=pd.DataFrame(out);d['p_holm']=np.nan
    for _,q in d.groupby(['layer','target','mode','reference','focus']):
        d.loc[q.index,'p_holm']=[r['p_adj'] for r in st.holm(q.p.to_list())]
    return d


def main():
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=30);p.add_argument('--nodes',type=int,default=300)
    p.add_argument('--tasks',type=int,default=600);p.add_argument('--pilot-tasks',type=int,default=600)
    p.add_argument('--probes',type=int,default=18);p.add_argument('--seed-base',type=int,default=601000)
    p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args()
    if min(a.trials,a.nodes,a.tasks,a.pilot_tasks,a.probes)<=0 or a.tasks%6 or a.pilot_tasks%6:p.error('positive sizes; task counts divisible by six')
    if (a.output/'protocol.json').exists():raise FileExistsError('new output required')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(status='running',**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},methods=METHODS,
                  dims=sc.DIMS,modes=MODES,pilot_targets=TARGETS,
                  primary='closed-loop burst target .6, queue_compete_noise, mean static-reference response ratio; co-primary game_dq-minus-entropy and game_raw-minus-entropy',
                  isolation='18 equally spaced arrival checkpoints per equal-weight and EFT reference trace, full mechanism target .6; independent copies, no future arrivals, same exogenous task/node noise',
                  pilot='independent pilot tasks/snapshot/noise; fixed EFT policy; busy fraction over arrival window, endpoints + 8 log bisection; report achieved not label test utilization',
                  residual='conditional lognormal residual from observable stage consumed-service counter and known stage mean/sigma; initial background exponential memoryless residual; hidden remaining/noise never read by selectors',
                  baselines='EFT=estimated backlog+own service; least-backlog ties by estimated own time then node index; common full physical nominal estimator from existing model',
                  observation='frozen nine-resource snapshot/weights; observable execution phase, service counter and current network sharing rates; no changing background telemetry',
                  noise='independent network and local task/node-keyed normals shared by all methods; mean-one lognormal sigma=0/.15; statistical noise family known to estimator, realized samples hidden',
                  initial='common exponential residual occupancy with mean .5 median pilot best service; no arbitrary per-method queues',
                  regime='finite burst, no steady-state claim; arrivals and drain distinguished',
                  inference='paired trial CIs/Wilcoxon; Holm within layer/target/mode/reference over all metrics/baselines; checkpoints not independent replications',
                  limits='single local slot, rack bandwidth competition, synthetic duration formula; physical estimate shares nominal model so EFT is a strong informed baseline, not measured production predictor',
                  source_sha256={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['run_research_1_dynamic_v2.py','dynamic_node_selection_v2.py','dynamic_node_selection.py','run_research_1_dynamic.py','run_research_1_claim3_factorial.py','run_research_1_claim3_game.py','run_research_1_revised.py','run_research_1.py','scenario.py','core.py','stats.py']})
    pp=a.output/'protocol.json';pp.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    all_summary=[];calibrations=[];fits=[]
    for trial in range(a.trials):
        seed=a.seed_base+trial*100
        tr=Trial(seed,M=a.nodes,ratio=.5,n_tr=8,n_te=1,j_eval=1,j_task=1,j_cal=120)
        Xpilot=perturb(tr.X_base,np.random.default_rng(seed+1000000))
        pilot=tasks_shuffled(a.pilot_tasks,seed+2000000)
        calibrated={}
        for target in TARGETS:
            picked,records=calibrate(Xpilot,tr.pub,pilot,seed+3000000,target)
            for r in records:r.update(trial=trial,selected=int(r['iteration']==picked['iteration']))
            calibrations.extend(records);calibrated[target]=picked
        # Test RNG streams are disjoint from pilot. Only selected gaps transfer.
        Xtest=perturb(tr.X_base,np.random.default_rng(seed+4000000));tasks=tasks_shuffled(a.tasks,seed+5000000)
        Z=core.normalize(tr.X_tr[tr.pub_tr],*ENG_BOUNDS);weights={};active=np.ones(core.K,bool)
        for m,impl in BASE.items():
            weights[m],info=core.compute_weights(Z,active,impl)
            fits.append(dict(trial=trial,method=m,alpha_E=info.get('alpha_E',np.nan),**{f'w_{n}':float(v) for n,v in zip(sc.INDICATORS,weights[m])}))
        # game_dq：组合系数 alpha 改由训练期历史决策质量标定（修复 game_raw 的角点塌缩），口径同 core.Pipeline._weights。
        calib=tr.calib_records(which=0)
        we=core.entropy_weights(Z,active);wc=core.critic_weights(Z,active)
        grid,Jdq=core.alpha_quality_curve(we,wc,calib,*ENG_BOUNDS,active)
        adq=core.pick_alpha(grid,Jdq);wdq=adq*we+(1.-adq)*wc;wdq=wdq/wdq.sum()
        weights['game_dq']=wdq
        fits.append(dict(trial=trial,method='game_dq',alpha_E=float(adq),**{f'w_{n}':float(v) for n,v in zip(sc.INDICATORS,wdq)}))
        trial_rows=[];replays=[];traces=[];workloads=[]
        for target in TARGETS:
            env=environment(Xtest,tr.pub,tasks,seed+6000000,calibrated[target]['gap'],typical=float(np.nanmedian(environment(Xpilot,tr.pub,pilot,seed+3000000,1.)['best'])))
            U={m:base_utilities(env,w) for m,w in weights.items()}
            workloads.extend(dict(trial=trial,target=target,task=j,source_task=t.tid,arrival=float(env['arrivals'][j]),deadline=t.deadline,best_static_time=float(env['best'][j])) for j,t in enumerate(tasks))
            for mode,(competition,sigma) in MODES.items():
                for method in METHODS:
                    engine=Engine(env,competition,sigma)
                    reference=method
                    probe_ids=set(np.linspace(0,a.tasks-1,min(a.probes,a.tasks),dtype=int))
                    branch_rows=[]
                    def callback(state,j):
                        if j not in probe_ids:return
                        rows=replay(state,j,METHODS,U)
                        for r in rows:r.update(trial=trial,target=target,mode=mode,reference=reference,
                                               layer='replay',checkpoint_time=state.now)
                        branch_rows.extend(rows)
                    use_callback=target==.6 and mode=='queue_compete_noise' and method in ('equal','eft')
                    rows,metrics=engine.run(method,U.get(method),callback if use_callback else None)
                    meta=dict(trial=trial,target=target,mode=mode,method=method,layer='closed',reference='self')
                    all_summary.append({**summarize(rows,meta),**metrics})
                    trial_rows.extend(dict(**r,**meta) for r in rows)
                    traces.extend(dict(**r,**meta) for r in engine.trace)
                    if branch_rows:
                        replays.extend(branch_rows)
                        for m in METHODS:
                            rr=[r for r in branch_rows if r['method']==m]
                            rm=dict(trial=trial,target=target,mode=mode,method=m,layer='replay',reference=reference)
                            all_summary.append(summarize(rr,rm))
        for name,data in [('tasks',trial_rows),('replay',replays),('traces',traces),('workloads',workloads)]:
            pd.DataFrame(data).to_csv(a.output/f'{name}.csv',index=False,mode='w' if trial==0 else 'a',header=trial==0)
        print(f'dynamic v2 trial {trial+1}/{a.trials}',flush=True)
    for name,data in [('summary',all_summary),('calibration',calibrations),('weights',fits)]:pd.DataFrame(data).to_csv(a.output/f'{name}.csv',index=False)
    tests(pd.DataFrame(all_summary)).to_csv(a.output/'statistics.csv',index=False)
    protocol['status']='complete';pp.write_text(json.dumps(protocol,ensure_ascii=False,indent=2));print(a.output)

if __name__=='__main__':main()
