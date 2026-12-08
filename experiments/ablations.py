"""Checkpointed factual-only ART ablations."""
import argparse, hashlib, json, signal, sys
from pathlib import Path
import numpy as np
from art.transport import fit_transport, _selection
from experiments.mechanism.runtime import atomic_json, atomic_npz
from experiments.appearance.calibration import fixed_geometry_components
from art.spectral import _power

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ablations'
SEEDS={'rotating':range(61000,61010),'additive':range(62000,62010),
       'gain':range(63000,63005),'isotropic':range(64000,64005)}
JOBS=[(r,s) for r,ss in SEEDS.items() for s in ss]
STOP=False
def stop(*args):
    global STOP
    STOP=True
def boundary():
    if STOP: sys.exit(75)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with np.load(p) as z:return {k:z[k].copy() for k in z.files}
def verified(path,ledger):
    assert path.is_file() and sha(path)==ledger[str(path.relative_to(ROOT))],str(path)
def bind(folder,inputs):
    files=[Path(__file__),ROOT/'configs/ablation_protocol.txt',
           ROOT/'art/transport.py',ROOT/'art/baselines.py',
           ROOT/'art/matched.py',ROOT/'art/spectral.py',
           ROOT/'experiments/appearance/calibration.py',*inputs]
    identity={str(p.relative_to(ROOT)):sha(p) for p in files}
    p=folder/'identity.json'
    if p.exists():assert json.loads(p.read_text())==identity,'Changed checkpoint inputs'
    else:atomic_json(p,identity)

def dataset(regime,seed):
    name=f'{regime}_s{seed}';folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    prior=ROOT/'outputs/mechanism';cache=ROOT/'outputs/appearance/calibration'/name/'factual_residuals.npz'
    fitpath=prior/'public'/f'{name}_fit.npz'
    state=json.loads((prior/'manifests'/f'{name}_identity.json').read_text())
    # Validate archived factual arrays against their original committed manifests.
    assert sha(fitpath)==state['committed_files'][str(fitpath.relative_to(prior))]
    calstate=json.loads((cache.parent/'identity.json').read_text())
    assert sha(cache)==calstate['committed_files'][str(cache.relative_to(ROOT/'outputs/appearance'))]
    bind(folder,[cache,fitpath])
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text())
        for p,h in done['files'].items():assert sha(ROOT/p)==h
        return
    x=load(cache);grid,tr,va,B,N=[x[k] for k in ['grid','train','validation','B','N']]
    archive=load(fitpath);a=np.arange(len(grid))[:,None];b=np.arange(len(grid))[None,:]
    model=fit_transport(grid,tr,va,B,N,bootstrap=100,L=2.)
    nominal=model.maps(a,b)['adaptive_transport']
    np.testing.assert_allclose(nominal,archive['map_adaptive_transport'],rtol=2e-7,atol=2e-10)
    # Use archived full-budget arrays to reproduce the original predictions exactly.
    for key,c in model.candidates.items():
        for field in ['gain','Q','D','inverse','total_covariance']:
            c[field]=archive[f'adaptive_{key}_{field}'].copy()
    model.B=archive['adaptive_B'];model.N=archive['adaptive_N']
    maps=model.maps(a,b)
    variants={'ART':maps['adaptive_transport'],'CWM':archive['map_cwm'],
        'no_guard':maps['adaptive_no_guard'],'fixed_full':maps['adaptive_full_geometry'],
        'no_map_calibration':maps['adaptive_no_calibration']}
    diagnostics={}
    centered=va-tr.mean(1)[:,None]
    losses={k:.5*(np.linalg.slogdet(c['total_covariance'])[1][:,None]+
        np.einsum('gni,gij,gnj->gn',centered,c['inverse'],centered)) for k,c in model.candidates.items()}
    for label,field in [('no_gain','gain_degree'),('no_rotation','rotation_degree')]:
        subset={k:c for k,c in model.candidates.items() if c[field]==0}
        selected,_,_=_selection({k:losses[k] for k in subset},subset)
        assert subset[selected][field]==0
        variants[label]=model._guarded_maps(subset[selected],a,b)[0]
        diagnostics[label]={'selected':selected}
    variants['constant_geometry']=model._guarded_maps(model.candidates['identity'],a,b)[0]
    _,best,_=_selection(losses,model.candidates)
    variants['minimum_validation_score']=model._guarded_maps(model.candidates[best],a,b)[0]
    diagnostics['minimum_validation_score']={'selected':best}
    A,D,_=fixed_geometry_components(model)
    inv=_power(model.B+D+model.N,-1.,model.floor[:,None])
    variants['no_shared_numerator']=(A@D)@inv
    variants['no_readout_weighting']=(model.B+A@D)@_power(model.B+D,-1.,model.floor[:,None])
    np.testing.assert_allclose((model.B+A@D)@inv,variants['ART'],rtol=2e-7,atol=2e-10)
    frozen={}
    def save(label,K,meta):
        boundary();p=folder/(label+'.npz');j=p.with_suffix('.json')
        assert K.shape==(len(grid),len(grid),2,2) and np.isfinite(K).all()
        if p.exists() and j.exists():
            assert sha(p)==json.loads(j.read_text())['sha256']
            np.testing.assert_array_equal(load(p)['K'],K)
        else:
            atomic_npz(p,K=K);atomic_json(j,dict(sha256=sha(p),details=meta))
        frozen[str(p.relative_to(ROOT))]=sha(p)
        frozen[str(j.relative_to(ROOT))]=sha(j)
    for label,K in variants.items():save(label,K,diagnostics.get(label,{}))
    rng=np.random.default_rng(seed+880001)
    ti=np.stack([rng.permutation(tr.shape[1]) for _ in grid])
    vi=np.stack([rng.permutation(va.shape[1]) for _ in grid])
    for kind,budgets in [('train',[16,32,64]),('validation',[8,16,32])]:
        for n in budgets:
            boundary();label=f'{kind}_{n}';p=folder/(label+'.npz');j=p.with_suffix('.json')
            if p.exists() and j.exists():
                assert sha(p)==json.loads(j.read_text())['sha256']
                frozen[str(p.relative_to(ROOT))]=sha(p);frozen[str(j.relative_to(ROOT))]=sha(j);continue
            train=tr[np.arange(len(grid))[:,None],ti[:,:n]] if kind=='train' else tr
            val=va[np.arange(len(grid))[:,None],vi[:,:n]] if kind=='validation' else va
            m=fit_transport(grid,train,val,B,N,bootstrap=100,L=2.)
            save(label,m.maps(a,b)['adaptive_transport'],dict(selected=m.selected_name,
                gamma=float(m.baseline.model.gamma),train_n=train.shape[1],validation_n=val.shape[1]))
    atomic_json(folder/'maps_frozen.json',dict(files=frozen,counterfactual_targets_used=False))
    rows=[]
    # Private target access starts only after ALL variant maps are checkpointed.
    for condition in ['q_only','joint','u_only']:
        boundary();qp=prior/'public'/f'{name}_{condition}_queries.npz';tp=prior/'eval_private'/f'{name}_{condition}.npz'
        for p in [qp,tp]:assert sha(p)==state['committed_files'][str(p.relative_to(prior))]
        q=load(qp);truth=load(tp);np.testing.assert_array_equal(q['event_ids'],truth['event_ids'])
        for relative in list(frozen):
            if not relative.endswith('.npz'):continue
            p=ROOT/relative;K=load(p)['K'][q['ids_a'][:,None],q['ids_b']]
            pred=q['mean_b']+np.einsum('ekij,ej->eki',K,q['observed']-q['mean_a'])
            loss=np.sum((pred-truth['truth'])**2,axis=-1)
            assert np.isfinite(loss).all()
            if p.stem in ['ART','CWM']:
                old=truth['methodloss_'+('adaptive_transport' if p.stem=='ART' else 'cwm')]
                np.testing.assert_allclose(loss,old,rtol=3e-7,atol=2e-9)
            rows.append(dict(regime=regime,seed=seed,condition=condition,variant=p.stem,
                sse=float(loss.sum()),denominator=float(truth['variance'].sum())))
    atomic_json(folder/'results.json',rows)
    frozen[str((folder/'results.json').relative_to(ROOT))]=sha(folder/'results.json')
    atomic_json(folder/'complete.json',dict(status='complete',files=frozen))
    print('COMPLETE',name,len(rows),flush=True)

def summarize():
    rows=[]
    for r,s in JOBS:
        folder=OUT/f'{r}_s{s}';done=json.loads((folder/'complete.json').read_text())
        for p,h in done['files'].items():assert sha(ROOT/p)==h
        rows+=json.loads((folder/'results.json').read_text())
    results=[];rng=np.random.default_rng(880008)
    for r in SEEDS:
      for cond in ['q_only','joint','u_only']:
        block=[z for z in rows if z['regime']==r and z['condition']==cond]
        labels=sorted({z['variant'] for z in block})
        group={k:sorted([z for z in block if z['variant']==k],key=lambda z:z['seed']) for k in labels}
        assert all(len(z)==len(SEEDS[r]) for z in group.values())
        denom=np.array([z['denominator'] for z in group['ART']]);art=np.array([z['sse'] for z in group['ART']])
        idx=rng.integers(0,len(art),(5000,len(art)))
        for k,g in group.items():
            assert [z['seed'] for z in g]==[z['seed'] for z in group['ART']]
            np.testing.assert_array_equal([z['denominator'] for z in g],denom)
            v=np.array([z['sse'] for z in g]);delta=(v[idx]-art[idx]).sum(1)/denom[idx].sum(1)
            results.append(dict(regime=r,condition=cond,variant=k,n=len(g),nmse=float(v.sum()/denom.sum()),
                delta_vs_ART=float((v-art).sum()/denom.sum()),pointwise_95=np.quantile(delta,[.025,.975]).tolist()))
    atomic_json(OUT/'summary.json',dict(status='complete',classification='exploratory paired dataset bootstrap',results=results))
    import csv
    with (OUT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,default=0);p.add_argument('--smoke',action='store_true');p.add_argument('--summarize',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGUSR1,stop);signal.signal(signal.SIGTERM,stop)
    if args.summarize:summarize()
    else:
        for r,s in ([JOBS[0]] if args.smoke else JOBS[args.index::10]):boundary();dataset(r,s)
