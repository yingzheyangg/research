"""Event-driven FCFS nodes with rack bandwidth sharing and paired execution noise.

A node holds one exclusive slot from network input/output phase through local
compute/I/O phase. Queued jobs reserve no memory; each is statically feasible.
Network transfers on different nodes compete within a rack by proportional
throttling. Local compute/I/O retains scenario.py's partial overlap expression.
This serial network/local model matches the existing no-queue true_time model.
"""
from collections import deque
import numpy as np
from . import core, scenario as sc
from .run_research_1 import ENG_BOUNDS


def service_components(X, tasks):
    """Nominal stage times [node,task]; no stochastic draws or queue information."""
    device=np.zeros((len(X),len(tasks)))
    for name in ('cpu','gpu','npu'):
        device+=np.array([getattr(t,f'work_{name}') for t in tasks])[None,:]/(X[:,sc.IDX[f'c_{name}'],None]+1e-12)
    memory=np.array([t.mem_traffic for t in tasks])[None,:]/(X[:,sc.IDX['q_mem'],None]+1e-12)
    compute=np.maximum(device,memory)+.3*np.minimum(device,memory)
    io=np.array([t.io_mb for t in tasks])[None,:]/(X[:,sc.IDX['q_io'],None]+1e-12)
    local=np.maximum(compute,io)+.2*np.minimum(compute,io)
    network=np.array([t.bits_in+t.bits_out for t in tasks])[None,:]/(np.minimum(X[:,sc.IDX['b_av']],X[:,sc.IDX['q_net']])[:,None]+1e-12)
    return network,local


def make_environment(X, public, tasks, seed, load, rack_size=15):
    """Draw all exogenous variables once, keyed by task/node, outside policies."""
    X=np.asarray(X,float);public=np.asarray(public,bool)
    net,local=service_components(X,tasks);nominal=net+local
    feasible=np.column_stack([core.feasible_mask(X,t,public) for t in tasks])
    best=np.array([nominal[feasible[:,j],j].min() if feasible[:,j].any() else np.nan for j in range(len(tasks))])
    typical=float(np.nanmedian(best));gap=typical/(load*public.sum())
    arrivals=np.cumsum(np.random.default_rng(seed).exponential(gap,len(tasks)))
    arrivals-=arrivals[0]
    # Same normals for every method and load. Multipliers are mean-one lognormal.
    noise=np.random.default_rng(seed+100000).standard_normal((len(X),len(tasks)))
    initial=np.random.default_rng(seed+200000).uniform(0,typical,len(X))
    initial[~public]=0
    racks=np.arange(len(X))//rack_size
    bandwidth=np.minimum(X[:,sc.IDX['b_av']],X[:,sc.IDX['q_net']])
    capacity=np.bincount(racks,weights=bandwidth*public,minlength=racks.max()+1)*.25
    return dict(X=X,public=public,tasks=tasks,net=net,local=local,nominal=nominal,feasible=feasible,
                best=best,arrivals=arrivals,noise=noise,initial=initial,racks=racks,
                bandwidth=bandwidth,capacity=capacity,load=load,typical=typical)


def base_utilities(env, weights):
    Z=core.normalize(env['X'],*ENG_BOUNDS)
    scores=core.topsis(Z,weights,np.ones(core.K,bool),ideal='frozen',distance='linear')
    U=np.zeros((len(env['X']),len(env['tasks'])))
    for j,t in enumerate(env['tasks']):
        theta=core.demand_anchor(t,*ENG_BOUNDS,active=np.ones(core.K,bool))
        match=core.match_score(Z,theta,t,np.ones(core.K,bool),mode='asymmetric')
        U[:,j]=core.rank_utility(scores,match,t.beta)
    return U


def simulate(env, weights, competition=False, noise_sigma=0., forced_nodes=None, utilities=None):
    """Decision uses only current queue, elapsed time and nominal service estimates.

    Every method gets the same exogenous draws. Latent noise is never used by the
    selector. Actual transfer rates are recomputed at every arrival/stage event.
    forced_nodes is for counterfactual/mechanism tests, not a benchmark policy.
    """
    n,jobs=env['nominal'].shape
    U=base_utilities(env,weights) if utilities is None else utilities
    multiplier=np.exp(noise_sigma*env['noise']-.5*noise_sigma**2)
    # phase: 0 idle, 1 network, 2 local, 3 initial residual background occupancy.
    phase=np.where(env['initial']>0,3,0).astype(int)
    remaining=env['initial'].copy();active=np.full(n,-1,int)
    queues=[deque() for _ in range(n)]
    queued_work=np.zeros(n);started=np.zeros(n);nominal_active=env['initial'].copy()
    rows=[None]*jobs;now=0.;next_job=0;done=0;events=0
    eps=1e-9

    def start(i,j):
        active[i]=j;started[i]=now;nominal_active[i]=env['nominal'][i,j]
        phase[i]=1;remaining[i]=env['net'][i,j]*multiplier[i,j]
        r=rows[j];r['start']=now;r['wait']=now-r['arrival']
        r['noise_multiplier']=float(multiplier[i,j])
        r['nominal_network']=float(env['net'][i,j]);r['nominal_local']=float(env['local'][i,j])
        r['network_start']=now

    while next_job<jobs or np.any(phase) or any(queues):
        events+=1
        if events>20*(jobs+n):raise RuntimeError('unexpected event count; possible zero-time loop')
        rate=np.ones(n)
        transmitting=phase==1
        if competition and transmitting.any():
            total=np.bincount(env['racks'],weights=env['bandwidth']*transmitting,minlength=len(env['capacity']))
            scaling=np.ones_like(total);mask=total>0
            scaling[mask]=np.minimum(1,env['capacity'][mask]/total[mask])
            rate[transmitting]=scaling[env['racks'][transmitting]]
        finish_dt=np.where(phase>0,remaining/np.maximum(rate,1e-300),np.inf)
        dt_event=float(finish_dt.min())
        next_arrival=float(env['arrivals'][next_job]) if next_job<jobs else np.inf
        advance=min(dt_event,next_arrival-now)
        if not np.isfinite(advance):raise RuntimeError('pending work without future event')
        if advance < -eps:raise RuntimeError('time ran backwards')
        advance=max(0.,advance);remaining[phase>0]-=rate[phase>0]*advance;now+=advance
        # Finish old stages before admitting arrivals at the same timestamp.
        finishing=np.flatnonzero((phase>0)&(remaining<=eps))
        for i in finishing:
            j=active[i]
            if phase[i]==1:
                rows[j]['network_elapsed']=now-rows[j]['network_start']
                rows[j]['contention_delay']=max(0.,rows[j]['network_elapsed']-env['net'][i,j]*multiplier[i,j])
                phase[i]=2;remaining[i]=env['local'][i,j]*multiplier[i,j]
            else:
                if phase[i]==2:
                    r=rows[j];r['finish']=now;r['local_elapsed']=env['local'][i,j]*multiplier[i,j]
                    r['response']=now-r['arrival'];r['response_ratio']=r['response']/r['best_static_time']
                    r['violation']=int(r['response']>env['tasks'][j].deadline);done+=1
                active[i]=-1;phase[i]=0;remaining[i]=0;nominal_active[i]=0
                if queues[i]:
                    nxt=queues[i].popleft();queued_work[i]-=env['nominal'][i,nxt];start(i,nxt)
        while next_job<jobs and env['arrivals'][next_job]<=now+eps:
            j=next_job;next_job+=1;t=env['tasks'][j]
            candidate=env['feasible'][:,j]
            candidates=int(candidate.sum())
            if not candidates:
                rows[j]=dict(task=j,node=-1,arrival=float(env['arrivals'][j]),valid=0,candidate_count=0)
                continue
            backlog=queued_work+np.where(phase>0,np.maximum(0,nominal_active-(now-started)),0)
            utility=U[:,j]/(1+backlog/max(t.deadline,1e-12))
            i=int(np.argmax(np.where(candidate,utility,-np.inf))) if forced_nodes is None else int(forced_nodes[j])
            if not candidate[i]:raise ValueError('forced assignment violates feasibility')
            rows[j]=dict(task=j,node=i,arrival=float(env['arrivals'][j]),valid=1,candidate_count=candidates,
                         best_static_time=float(env['best'][j]),queue_length=len(queues[i])+int(phase[i]>0),
                         estimated_backlog=float(backlog[i]),decision_utility=float(utility[i]))
            if phase[i]==0:start(i,j)
            else:queues[i].append(j);queued_work[i]+=env['nominal'][i,j]
    if done!=sum(r['valid'] for r in rows):raise RuntimeError('unfinished admitted tasks')
    return rows
