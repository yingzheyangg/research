"""Observable-stage residual estimates, common-state branching and busy-time audit.

New engine; v1 simulations remain reproducible. Selectors only read nominal
work, consumed service, phase, queue identities and current network rates.
Hidden residuals/noise samples belong exclusively to the event executor.
"""
import copy
import math
from collections import deque
import numpy as np
from . import core
from .dynamic_node_selection import make_environment,base_utilities


def logsf(z):
    if z<8:
        return math.log(.5*math.erfc(z/math.sqrt(2)))
    inv=1/(z*z)
    return -.5*z*z-math.log(z)-.5*math.log(2*math.pi)+math.log(1-inv+3*inv**2-15*inv**3+105*inv**4)


def residual_mean(mean, consumed, sigma):
    """E[S-consumed | S>consumed] for mean-one lognormal service uncertainty.

    consumed is observed stage service, not latent remaining workload.
    """
    if mean<=0:return 0.
    if consumed<=0:return float(mean)
    if sigma==0:return max(0.,float(mean-consumed))
    z=(math.log(consumed/mean)+.5*sigma*sigma)/sigma
    log_ratio=math.log(mean/consumed)+logsf(z-sigma)-logsf(z)
    return max(1e-12,consumed*math.expm1(max(0.,log_ratio)))


def environment(X,public,tasks,seed,gap,typical=None):
    env=make_environment(X,public,tasks,seed,.5)
    gaps=np.random.default_rng(seed).exponential(1,len(tasks))
    arrivals=np.cumsum(gaps)*gap;arrivals-=arrivals[0]
    env['arrivals']=arrivals
    mean_initial=.5*(env['typical'] if typical is None else typical)
    env['initial_mean']=mean_initial
    env['initial']=np.random.default_rng(seed+200000).exponential(mean_initial,len(X))*public
    env['noise_local']=np.random.default_rng(seed+300000).standard_normal(env['nominal'].shape)
    # Independent local and network noise; observing a network stage does not
    # reveal the still-hidden local duration multiplier.
    return env


class Engine:
    def __init__(self,env,competition=True,sigma=.15):
        self.env=env;self.competition=competition;self.sigma=sigma
        n,j=env['nominal'].shape
        self.phase=np.where(env['initial']>0,3,0)
        self.remaining=env['initial'].copy()  # executor only
        self.consumed=np.zeros(n)            # public stage service counter
        self.active=np.full(n,-1,int);self.queues=[deque() for _ in range(n)]
        self.rows={};self.now=0.;self.next_job=0
        self.noise_net=np.exp(sigma*env['noise']-.5*sigma*sigma)
        self.noise_local=np.exp(sigma*env['noise_local']-.5*sigma*sigma)
        self.window=float(env['arrivals'][-1]);self.node_busy_area=np.zeros(n)
        self.queue_area=0.;self.network_area=0.;self.max_queue=0
        self.trace=[];self.decision_count=0;self.busy_zero_estimate=0

    def clone(self):
        other=copy.copy(self)
        for name in ('phase','remaining','consumed','active','node_busy_area'):
            setattr(other,name,getattr(self,name).copy())
        other.queues=[deque(q) for q in self.queues]
        other.rows={j:dict(r) for j,r in self.rows.items()};other.trace=list(self.trace)
        return other

    def rates(self):
        env=self.env;transmitting=self.phase==1
        total=np.bincount(env['racks'],weights=env['bandwidth']*transmitting,minlength=len(env['capacity']))
        scale=np.ones(len(total))
        if self.competition:
            np.divide(env['capacity'],total,out=scale,where=total>0);scale=np.minimum(scale,1)
        rate=np.where(transmitting,scale[env['racks']],1.)
        actual=float(np.sum(env['bandwidth'][transmitting]*rate[transmitting]))
        # Capacity-free mode uses sum of node links as the utilization denominator.
        capacity=float(env['capacity'].sum() if self.competition else env['bandwidth'][env['public']].sum())
        return rate,total,actual/max(capacity,1e-12)

    def estimates(self,j):
        """Causal queue/own-service prediction; never reads self.remaining/noise."""
        env=self.env;rate,total,_=self.rates();n=len(self.phase)
        candidate_scale=np.ones(n)
        if self.competition:
            demand=total[env['racks']]+np.where(self.phase==1,0,env['bandwidth'])
            candidate_scale=np.minimum(1,env['capacity'][env['racks']]/np.maximum(demand,1e-12))
        candidate_scale=np.maximum(candidate_scale,1e-12)
        own=env['net'][:,j]/candidate_scale+env['local'][:,j]
        backlog=np.zeros(n)
        for i in np.flatnonzero(env['public']):
            current=self.active[i];phase=self.phase[i]
            if phase==3:
                # Initial background occupancy is exponential: memoryless residual.
                backlog[i]=env['initial_mean']
            elif phase==1:
                backlog[i]=residual_mean(env['net'][i,current],self.consumed[i],self.sigma)/max(rate[i],1e-12)+env['local'][i,current]
            elif phase==2:
                backlog[i]=residual_mean(env['local'][i,current],self.consumed[i],self.sigma)
            if self.queues[i]:
                ids=np.array(self.queues[i],int)
                backlog[i]+=float((env['net'][i,ids]/candidate_scale[i]+env['local'][i,ids]).sum())
        return backlog,own

    def choose(self,j,policy,U=None):
        backlog,own=self.estimates(j);ids=np.flatnonzero(self.env['feasible'][:,j])
        if not len(ids):return -1,backlog,own
        if policy=='eft':
            i=ids[np.lexsort((ids,backlog[ids]+own[ids]))[0]]
        elif policy=='least_backlog':
            i=ids[np.lexsort((ids,own[ids],backlog[ids]))[0]]
        else:
            score=U[:,j]/(1+backlog/max(self.env['tasks'][j].deadline,1e-12))
            i=ids[np.argmax(score[ids])]
        return int(i),backlog,own

    def start(self,i,j):
        self.active[i]=j;self.phase[i]=1;self.consumed[i]=0
        self.remaining[i]=self.env['net'][i,j]*self.noise_net[i,j]
        r=self.rows[j];r.update(start=self.now,wait=self.now-r['arrival'],network_start=self.now)
        r['noise_net']=float(self.noise_net[i,j]);r['noise_local']=float(self.noise_local[i,j])

    def admit(self,j,i,backlog,own):
        env=self.env;self.decision_count+=1
        if i<0:
            self.rows[j]=dict(task=j,node=-1,valid=0,arrival=float(env['arrivals'][j]));return
        if not env['feasible'][i,j]:raise ValueError('infeasible assignment')
        self.busy_zero_estimate+=int(self.phase[i]>0 and backlog[i]<=1e-10)
        self.rows[j]=dict(task=j,node=i,valid=1,arrival=float(env['arrivals'][j]),
                          candidate_count=int(env['feasible'][:,j].sum()),estimated_backlog=float(backlog[i]),
                          estimated_own_service=float(own[i]),queue_length=len(self.queues[i])+int(self.phase[i]>0),
                          best_static_time=float(env['best'][j]),nominal_network=float(env['net'][i,j]),nominal_local=float(env['local'][i,j]))
        if self.phase[i]==0:self.start(i,j)
        else:self.queues[i].append(j)
        self.max_queue=max(self.max_queue,sum(len(q) for q in self.queues))

    def advance(self,limit=np.inf):
        rate,_,netutil=self.rates()
        dt=float(np.min(np.where(self.phase>0,self.remaining/np.maximum(rate,1e-300),np.inf)))
        dt=min(dt,limit-self.now)
        if not np.isfinite(dt):return False
        if dt < -1e-7:raise RuntimeError('time moved backwards')
        dt=max(0.,dt);window_dt=max(0,min(self.now+dt,self.window)-min(self.now,self.window))
        busy=(self.phase>0)&self.env['public']
        self.node_busy_area+=busy*window_dt
        self.queue_area+=sum(len(q) for q in self.queues)*window_dt
        self.network_area+=netutil*window_dt
        idx=self.phase>0;self.remaining[idx]-=rate[idx]*dt;self.consumed[idx]+=rate[idx]*dt
        self.now+=dt
        for i in np.flatnonzero((self.phase>0)&(self.remaining<=1e-8)):
            j=self.active[i]
            if self.phase[i]==1:
                r=self.rows[j];r['network_elapsed']=self.now-r['network_start']
                r['contention_delay']=max(0,r['network_elapsed']-self.env['net'][i,j]*self.noise_net[i,j])
                self.phase[i]=2;self.consumed[i]=0
                self.remaining[i]=self.env['local'][i,j]*self.noise_local[i,j]
            else:
                if self.phase[i]==2:
                    r=self.rows[j];r['finish']=self.now;r['response']=self.now-r['arrival']
                    r['local_elapsed']=self.env['local'][i,j]*self.noise_local[i,j]
                    r['response_ratio']=r['response']/r['best_static_time']
                    r['violation']=int(r['response']>self.env['tasks'][j].deadline)
                self.phase[i]=0;self.active[i]=-1;self.remaining[i]=0;self.consumed[i]=0
                if self.queues[i]:self.start(i,self.queues[i].popleft())
        return True

    def snapshot_id(self):
        import hashlib
        h=hashlib.sha256()
        for arr in (self.phase,self.active,self.remaining,self.consumed):h.update(arr.tobytes())
        h.update(repr((self.now,[list(q) for q in self.queues])).encode())
        return h.hexdigest()

    def drain_until(self,task=None):
        events=0
        while np.any(self.phase):
            if task is not None and 'finish' in self.rows[task]:break
            if not self.advance():raise RuntimeError('no future event')
            events+=1
            if events>4*(len(self.env['tasks'])+len(self.phase)):raise RuntimeError('event loop')

    def run(self,policy,U=None,callback=None):
        for j,arrival in enumerate(self.env['arrivals']):
            while self.now < arrival:
                self.advance(float(arrival))
            # Complete zero-duration stages before observations at this arrival.
            while np.any((self.phase>0)&(self.remaining<=1e-8)):self.advance(float(arrival))
            if callback is not None:callback(self,j)
            i,backlog,own=self.choose(j,policy,U);self.admit(j,i,backlog,own)
            rate,_,netutil=self.rates()
            self.trace.append(dict(task=j,time=self.now,busy_nodes=int(((self.phase>0)&self.env['public']).sum()),
                                   queued_tasks=sum(len(q) for q in self.queues),network_utilization=netutil))
        self.drain_until()
        rows=[self.rows[j] for j in range(len(self.env['tasks']))]
        return rows,self.metrics()

    def metrics(self):
        window=max(self.window,1e-12);nodes=int(self.env['public'].sum())
        return dict(arrival_span=self.window,horizon=self.now,node_busy_fraction=float(self.node_busy_area.sum()/(window*nodes)),
                    network_utilization=self.network_area/window,mean_queue_length=self.queue_area/window,
                    max_queue_length=self.max_queue,busy_zero_estimate=self.busy_zero_estimate,
                    p90_node_busy_fraction=float(np.quantile(self.node_busy_area[self.env['public']]/window,.9)))


def replay(state,j,policies,utilities):
    """One new decision from a shared checkpoint, with no later arrivals.

    Existing background jobs continue executing and changing rack contention.
    Each policy branch is an independent copy. Identical node choices reuse the
    same branch outcome, guaranteeing identical counterfactual timing.
    """
    checkpoint=state.snapshot_id();outcomes={};rows=[]
    for policy in policies:
        i,b,o=state.choose(j,policy,utilities.get(policy))
        if i not in outcomes:
            branch=state.clone();branch.admit(j,i,b,o)
            if i>=0:branch.drain_until(j)
            outcomes[i]=dict(branch.rows[j])
        row=dict(outcomes[i],method=policy,checkpoint=checkpoint)
        # Own estimates are common at the same state and node.
        rows.append(row)
    assert state.snapshot_id()==checkpoint
    return rows
