"""Validate finished v2 artifacts without rerunning policies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .run_research_1_dynamic_v2 import OUTPUT,METHODS,TARGETS
from .run_research_1_dynamic import MODES
from .run_research_1_claim3_game import cvar
from .run_research_1 import Trial,perturb
from .run_research_1_dynamic_v2 import tasks_shuffled
from .dynamic_node_selection_v2 import environment


def validate(root):
    p=json.loads((root/'protocol.json').read_text());assert p['status']=='complete'
    for name,h in p['source_sha256'].items():assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==h,name
    s=pd.read_csv(root/'summary.csv');cal=pd.read_csv(root/'calibration.csv');r=pd.read_csv(root/'statistics.csv')
    closed=s[s.layer=='closed'];expected=p['trials']*len(TARGETS)*len(MODES)*len(METHODS)
    assert len(closed)==expected
    assert closed.completion_rate.eq(1).all()
    assert closed.node_busy_fraction.between(0,1+1e-10).all()
    assert closed.network_utilization.between(0,1+1e-10).all()
    assert closed.busy_zero_estimate.eq(0).all()
    for key,g in cal.groupby(['trial','target']):
        chosen=g[g.selected==1];assert len(chosen)==1
        assert np.isclose(abs(chosen.observed_busy.iloc[0]-key[1]),abs(g.observed_busy-key[1]).min())
    assert r.n_trials.eq(p['trials']).all();assert (r.p_holm>=r.p-1e-12).all()
    counts=0;chunksize=len(TARGETS)*len(MODES)*len(METHODS)*p['tasks'];agreement=[]
    for d in pd.read_csv(root/'tasks.csv',chunksize=chunksize):
        counts+=len(d);assert d.valid.eq(1).all()
        trial=int(d.trial.iloc[0]);seed=p['seed_base']+trial*100
        tr=Trial(seed,M=p['nodes'],ratio=.5,n_tr=8,n_te=1,j_eval=1,j_task=1,j_cal=120)
        pilot=tasks_shuffled(p['pilot_tasks'],seed+2000000)
        Xpilot=perturb(tr.X_base,np.random.default_rng(seed+1000000))
        pilot_env=environment(Xpilot,tr.pub,pilot,seed+3000000,1.)
        mean_initial=.5*float(np.nanmedian(pilot_env['best']))
        initial=np.random.default_rng(seed+6200000).exponential(mean_initial,p['nodes'])*tr.pub
        assert np.isfinite(d[['response','wait','network_elapsed','local_elapsed','noise_net','noise_local']]).all().all()
        assert np.allclose(d.response,d['wait']+d.network_elapsed+d.local_elapsed,atol=1e-5)
        assert np.allclose(d.response,d.finish-d.arrival,atol=1e-5)
        assert np.allclose(d.local_elapsed,d.nominal_local*d.noise_local,atol=1e-5)
        assert np.allclose(d.network_elapsed,d.nominal_network*d.noise_net+d.contention_delay,atol=1e-5)
        assert (d['start']>=d.arrival-1e-7).all()
        keys=['trial','target','mode','task']
        assert d.groupby(keys).method.nunique().eq(len(METHODS)).all()
        assert d.groupby(keys).arrival.nunique().eq(1).all()
        assert d.groupby(keys+['node']).noise_local.nunique().eq(1).all()
        assert d.groupby(keys+['node']).noise_net.nunique().eq(1).all()
        assert np.allclose(d[d['mode'].isin(['queue','queue_noise'])].contention_delay,0,atol=1e-5)
        for _,g in d.groupby(['trial','target','mode','method','node']):
            g=g.sort_values('arrival');assert np.all(g['start'].to_numpy()[1:]>=g.finish.to_numpy()[:-1]-1e-7)
        for key,g in d.groupby(['trial','target','mode','method']):
            a=closed[(closed.trial==key[0])&(closed.target==key[1])&(closed['mode']==key[2])&(closed.method==key[3])].iloc[0]
            assert np.isclose(a.mean_ratio,g.response_ratio.mean())
            assert np.isclose(a.cvar90_ratio,cvar(g.response_ratio))
            T=float(g.arrival.max())
            busy=np.minimum(initial,T).sum()+np.maximum(0,np.minimum(g.finish,T)-np.minimum(g['start'],T)).sum()
            assert np.isclose(a.node_busy_fraction,busy/(T*tr.pub.sum())),key
            queue=np.maximum(0,np.minimum(g['start'],T)-g.arrival).sum()/T
            assert np.isclose(a.mean_queue_length,queue),key
        for (target,mode),g in d.groupby(['target','mode']):
            for focus in ('game_raw','game_dq'):
                left=g[g.method==focus].set_index('task')
                for baseline in METHODS:
                    if baseline==focus:continue
                    right=g[g.method==baseline].set_index('task');same=left.node.eq(right.node)
                    different=~np.isclose(left.finish,right.finish,atol=1e-6,rtol=1e-8)
                    agreement.append(dict(trial=trial,target=target,mode=mode,focus=focus,baseline=baseline,
                                          node_agreement=float(same.mean()),n_same=int(same.sum()),
                                          same_node_different_time=float(different[same].mean()) if same.any() else np.nan))
    assert counts==expected*p['tasks']
    rr=pd.read_csv(root/'replay.csv')
    assert len(rr)==p['trials']*2*min(p['probes'],p['tasks'])*len(METHODS)
    keys=['trial','target','mode','reference','task']
    assert rr.groupby(keys).checkpoint.nunique().eq(1).all()
    assert rr.groupby(keys).method.nunique().eq(len(METHODS)).all()
    assert rr.groupby(keys+['node']).finish.nunique().eq(1).all()
    assert rr.groupby(keys+['node']).noise_net.nunique().eq(1).all()
    assert rr.groupby(keys+['node']).noise_local.nunique().eq(1).all()
    assert np.allclose(rr.response,rr['wait']+rr.network_elapsed+rr.local_elapsed,atol=1e-5)
    w=pd.read_csv(root/'workloads.csv')
    for _,g in w.groupby(['trial','target']):assert g.arrival.is_monotonic_increasing
    result=dict(status='passed',closed_task_records=counts,replay_records=len(rr),
                checks=['source hashes','pilot closest achieved target','shared arrivals and keyed stage noise',
                        'FCFS nonoverlap','response/time decomposition','independent CVaR recomputation','busy/queue time integral reconstruction',
                        'observable residual positivity','same-state same-node outcome equality','trial statistics and Holm'])
    (root/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    pd.DataFrame(agreement).to_csv(root/'node_agreement.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=OUTPUT);validate(p.parse_args().input)
