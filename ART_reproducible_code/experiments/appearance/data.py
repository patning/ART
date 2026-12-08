"""Private paired visual follow-up simulator; never imported by transport fitting.

The four arms form mechanism x temporal-appearance factorial contrasts. A seed
indexes one independent physical/random-data replication across all four arms;
the arms must not be counted as independent replicates when pooled together.
"""
from __future__ import annotations
import numpy as np

REGIMES=('rotating','combined','rotating_appearance','combined_appearance')

def physical_regime(regime):
    if regime not in REGIMES:raise ValueError(regime)
    return 'combined' if regime.startswith('combined') else 'rotating'

def appearance_mode(regime):
    if regime not in REGIMES:raise ValueError(regime)
    return 'independent_frames' if regime.endswith('_appearance') else 'persistent'

def rng(seed,namespace):return np.random.default_rng(np.random.SeedSequence([int(seed),int(namespace)]))

def rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.stack([c,-s,s,c],axis=-1).reshape(np.shape(angle)+(2,2))

def mv(matrix,vector):return np.einsum('...ij,...j->...i',matrix,vector)

def coefficients():
    beta,h=.3,.5
    cv=-np.expm1(-beta*h)/beta
    return cv,(h-cv)/beta

def geometry(q,regime):
    mechanism=physical_regime(regime)
    q=np.asarray(q)
    angle=.8*q+.3*np.sin(np.pi*q)
    gain=np.exp(.3*q) if mechanism=='combined' else np.ones_like(q)
    return angle,gain

def covariance(q,regime):
    _,cp=coefficients();angle,gain=geometry(np.asarray(q),regime)
    spectrum=np.diag([1.5,.5])
    Q=rotation(angle)
    return (.35*cp*gain)[...,None,None]**2*(Q@spectrum@np.swapaxes(Q,-1,-2))

def make(n,seed,namespace,regime,grid,levels=None):
    rr=rng(seed,namespace)
    p=rr.uniform(-.35,.35,(n,2));v=rr.uniform(-.3,.3,(n,2))
    ids=rr.integers(len(grid),size=n) if levels is None else np.asarray(levels).copy()
    q=grid[ids];u=rr.uniform(-.7,.7,(n,2))
    phase=rr.uniform(0,2*np.pi,n);radius=2*np.sqrt(rr.uniform(size=n))
    isotropic=radius[:,None]*np.c_[np.cos(phase),np.sin(phase)]
    xi=isotropic*np.sqrt([1.5,.5])
    cv,cp=coefficients();angle,gain=geometry(q,regime)
    mu=p+cv*v+cp*u;w=.35*cp*gain[:,None]*mv(rotation(angle),xi)
    event_ids=np.array([f'v7:{regime}:seed{seed}:ns{namespace}:event{i}' for i in range(n)])
    pair_event_ids=np.array([f'v7:paired:seed{seed}:ns{namespace}:event{i}' for i in range(n)])
    return dict(p=p,v=v,s=np.c_[p,v],u=u,q=q,ids=ids,mu=mu,xi=xi,angle=angle,
                gain=gain,w=w,y=mu+w,event_ids=event_ids,pair_event_ids=pair_event_ids)

def datasets(seed,regime,budgets):
    G=budgets['grid_size'];grid=np.linspace(-1.,1.,G);nc=budgets['covariance_per_configuration']
    specs=[('mean',budgets['mean_events'],1501,None),
           ('cov',G*nc,1502,np.repeat(np.arange(G),nc)),
           ('val',budgets['validation_events'],1503,None),
           ('test',budgets['test_events'],1504,None)]
    return grid,{label:make(n,seed,ns,regime,grid,levels) for label,n,ns,levels in specs}

def appearances(seed,splits,regime):
    """Keep future appearance paired, vary only its dependence across time.

    Appearance is independent of physical state, actions, and disturbance.
    The future draw is reused across factual/counterfactual endpoints of the
    same event, including in the independent-frame observation setting.
    """
    independent=appearance_mode(regime)=='independent_frames'
    answer={}
    for i,(label,d) in enumerate(splits.items()):
        n=len(d['y']);future=rng(seed,1510+i).integers(0,2**31,size=n)
        previous=rng(seed,1610+2*i).integers(0,2**31,size=n) if independent else future.copy()
        current=rng(seed,1611+2*i).integers(0,2**31,size=n) if independent else future.copy()
        answer[label]=dict(prev=previous,now=current,next=future)
    return answer

def public_commands(d):
    """Previous action is unobserved in this renderer: fixed zero placeholder, not a private inferred command."""
    out=np.zeros((len(d['u']),2,3),dtype=np.float32)
    out[:,-1]=np.c_[d['u'],d['q']]
    return out

def query_commands(seed,grid,d,alternatives):
    E=len(d['ids']);rr=rng(seed,1521)
    bi=np.array([rr.choice(np.delete(np.arange(len(grid)),a),alternatives,replace=False) for a in d['ids']])
    ub=rng(seed,1522).uniform(-.7,.7,(E,alternatives,2))
    result={}
    for condition in ['q_only','joint','u_only']:
        ids=bi.copy() if condition!='u_only' else np.broadcast_to(d['ids'][:,None],bi.shape).copy()
        u=np.broadcast_to(d['u'][:,None],ub.shape).copy() if condition=='q_only' else ub.copy()
        result[condition]=dict(ids=ids,u=u,q=grid[ids],actions=np.concatenate([u,grid[ids][...,None]],axis=-1).astype(np.float32))
    return result

def evaluate_queries(d,query,regime):
    cv,cp=coefficients();q=query['q'];angle,gain=geometry(q,regime)
    mu=(d['p']+cv*d['v'])[:,None]+cp*query['u']
    w=.35*cp*gain[...,None]*mv(rotation(angle),d['xi'][:,None])
    return dict(mu=mu,w=w,truth=mu+w,variance=2*(.35*cp*gain)**2)

def oracle_targets(d,grid,regime):
    """Privileged calibration endpoints for every q, with the factual force held fixed."""
    E=len(d['ids']);ids=np.broadcast_to(np.arange(len(grid)),(E,len(grid))).copy()
    u=np.broadcast_to(d['u'][:,None],(E,len(grid),2)).copy()
    query=dict(ids=ids,u=u,q=grid[ids],actions=np.concatenate([u,grid[ids][...,None]],axis=-1).astype(np.float32))
    return query,evaluate_queries(d,query,regime)

def planning(seed,d,query,truth,predictions,success_radius=.05):
    """Common joint candidate set. Goals are disturbance-independent, public to every planner."""
    cv,cp=coefficients();goal=d['p']+cv*d['v']+cp*rng(seed,1523).uniform(-.7,.7,(len(d['ids']),2))
    actual=np.sum((truth['truth']-goal[:,None])**2,axis=-1)
    realized=np.argmin(actual,axis=1);ix=np.arange(len(actual))
    optimum=actual[ix,realized]
    objectives={name:np.sum((pred-goal[:,None])**2,axis=-1) for name,pred in predictions.items()}
    # This oracle knows state/mechanism, not realized xi or the factual endpoint.
    objectives['oracle_uninformed']=np.sum((truth['mu']-goal[:,None])**2,axis=-1)+truth['variance']
    objectives['oracle_realized']=actual
    arrays={'goal':goal,'oracle_min_squared_distance':optimum}
    rows=[]
    for name,objective in objectives.items():
        chosen=np.argmin(objective,axis=1);loss=actual[ix,chosen]
        regret=loss-optimum;distance=np.sqrt(loss);success=distance<=success_radius
        arrays.update({name+'__choice':chosen,name+'__squared_distance':loss,
                       name+'__distance':distance,name+'__regret':regret,name+'__success':success})
        rows.append(dict(method=name,events=len(loss),success=float(success.mean()),
                         mean_squared_distance=float(loss.mean()),mean_distance=float(distance.mean()),
                         mean_regret=float(regret.mean()),tie_rule='first index in the frozen random candidate order'))
    return arrays,rows
