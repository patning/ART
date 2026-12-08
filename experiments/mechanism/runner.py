"""Shared published-style world model; public fitting precedes private scoring.

Outputs and checkpoints are confined to this release's outputs directory.
The primary and secondary stages share immutable selected model checkpoints.
"""
from __future__ import annotations
import argparse, gc, json, os, platform, signal, time
from pathlib import Path
import numpy as np
from . import runtime as rt
from . import data
from art.models import TrainingConfig, train_history, train_readout, load_history, load_readout, ModelsCheckpointExit
from art.baselines import (PUBLIC_METHODS as BASELINE_METHODS, fit_transport as fit_baselines, auxiliary_proxy, decomposition_audit,
                        noncentral_oracle_matrices, oracle_calibration_diagnostics,
                        oracle_hybrid_matrices)
from art.transport import PUBLIC_METHODS as ADAPTIVE_METHODS, fit_transport as fit_adaptive

PUBLIC_METHODS=BASELINE_METHODS+ADAPTIVE_METHODS

class CombinedTransport:
    """Forward baseline diagnostics/oracles; extend the public maps without refitting."""
    def __init__(self,baseline,adaptive):
        self.baseline=baseline;self.adaptive=adaptive
        self.diagnostics=dict(baseline.diagnostics,adaptive=adaptive.diagnostics)
    def __getattr__(self,key):return getattr(self.baseline,key)
    def maps(self,ai,bi):
        answer=self.baseline.maps(ai,bi);new=self.adaptive.maps(ai,bi)
        if set(answer)&set(new):raise AssertionError('Adaptive names collide with baselines')
        answer.update(new)
        if set(answer)!=set(PUBLIC_METHODS):raise AssertionError('Undeclared transport map')
        return answer


def native(x):
    if isinstance(x, dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):return [native(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x

def save_json(path,value):rt.atomic_json(path,native(value))

def registry():
    methods=[dict(name=n,deployable=True,oracle=False,same_k=True) for n in PUBLIC_METHODS]
    methods += [dict(name=n,deployable=True,oracle=False,same_k=False) for n in ['cwm_feature_readout','copy']]
    return dict(schema_version=1,methods=methods,
                cwm='cwm',ucst='adaptive_transport',guard='uncertainty_guarded',
                interpretation='The same nonlinear factual predictor and physical readout are shared. Only same_k methods vary solely by the residual matrix; feature correction and copy are separately labeled.',
                feature_ucst='Deferred under instruction A4 Option 2; physical-readout comparison is primary.')

def feature_encoder(name,plan):
    from art import visual
    # Share interruption checks between feature extraction and the study runtime.
    visual.boundary = rt.boundary
    signal.signal(signal.SIGUSR1,rt.set_stop);signal.signal(signal.SIGTERM,rt.set_stop)
    base=rt.ART/'encoders'/name
    (base/'features').mkdir(parents=True,exist_ok=True);(base/'reports').mkdir(exist_ok=True)
    visual.ROOT=rt.ROOT;visual.ART=base
    enc=visual.Encoder()
    if enc.metadata['weights_sha256']!=plan['encoder_weight_sha256']:
        raise RuntimeError('Frozen encoder checkpoint identity mismatch')
    if enc.metadata['feature']!='CLS concatenated with fixed 4x4 adaptive-average-pooled spatial patch tokens':
        raise RuntimeError('Unexpected feature representation')
    return enc,base

def read_features(base,label):
    return {frame:np.load(base/'features'/f'{label}_{frame}.npy',mmap_mode='r') for frame in ['prev','now','next']}

def extract(enc,splits,appearances):
    for label,d in splits.items():
        for frame,position in [('prev',d['p']-.5*d['v']),('now',d['p']),('next',d['y'])]:
            print('FEATURES',label,frame,len(position),flush=True)
            enc.features(position,appearances[label],f'{label}_{frame}')
            rt.boundary()

def history(features):return np.stack([features['prev'],features['now']],axis=1)

def predict_features(model,features,commands,query=None):
    return model.predict(history(features),commands,query,batch_size=128)

def predict_physical(model,head,features,commands,bias,query=None):
    return np.asarray(head.predict(predict_features(model,features,commands,query)),dtype=np.float64)-bias

def readout_metrics(pred,truth):
    error=np.sum((pred-truth)**2,axis=-1);sst=float(np.sum((truth-truth.mean(0))**2))
    return dict(mse=float(error.mean()),r2=None if sst==0 else 1-float(error.sum())/sst,
                per_coordinate_r2=(1-np.sum((pred-truth)**2,0)/np.sum((truth-truth.mean(0))**2,0)).tolist())

def metric_rows(predictions,truth,variance):
    centered=truth-truth.mean(axis=(0,1));sst=float(np.sum(centered**2));rows=[]
    for method,pred in predictions.items():
        if pred.shape!=truth.shape or not np.isfinite(pred).all():raise ValueError('Invalid prediction '+method)
        loss=np.sum((pred-truth)**2,axis=-1)
        rows.append(dict(method=method,mse=float(loss.mean()),nmse=float(loss.sum()/variance.sum()),
                         mean_query_normalized_squared_error=float(np.mean(loss/variance)),
                         r2=None if sst==0 else 1-float(loss.sum())/sst,events=len(truth),alternatives=truth.shape[1]))
    return rows

def make_identity(name,seed,regime,plan,protocol,smoke,features):
    return dict(name=name,seed=seed,regime=regime,smoke=smoke,plan_sha256=rt.object_digest(plan),
                source_hashes=rt.source_hashes(),frozen_protocol_sha256=None if protocol is None else rt.object_digest(protocol),
                encoder=features,format=1)

def status(name,stage,**extra):
    save_json(rt.ART/'execution'/f'{name}.json',dict(name=name,stage=stage,time=rt.utc(),**extra))

def dataset_run(seed,regime,plan,protocol,smoke=False):
    name=f'{regime}_s{seed}';started=time.monotonic()
    budget=plan['smoke_budgets'] if smoke else plan['budgets']
    identity_path=rt.ART/'manifests'/f'{name}_identity.json'
    manifest_path=rt.ART/'manifests'/f'{name}.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text());state=json.loads(identity_path.read_text())
        if old['status']=='complete':
            if state['identity']['source_hashes']!=rt.source_hashes():raise RuntimeError('Completed run source identity changed')
            if state['identity']['plan_sha256']!=rt.object_digest(plan):raise RuntimeError('Completed run plan changed')
            if state['identity']['frozen_protocol_sha256']!=(None if protocol is None else rt.object_digest(protocol)):raise RuntimeError('Completed run frozen protocol changed')
            rt.verify_committed(state);print('ALREADY COMPLETE',name,flush=True);return
    grid,splits=data.datasets(seed,regime,budget);app=data.appearances(seed,splits)
    ids=[set(d['event_ids']) for d in splits.values()]
    if any(a & b for i,a in enumerate(ids) for b in ids[i+1:]):raise AssertionError('Split event leakage')
    enc,base=feature_encoder(name,plan)
    identity=make_identity(name,seed,regime,plan,protocol,smoke,enc.metadata)
    state=rt.bind_identity(identity_path,identity);rt.verify_committed(state)
    status(name,'extracting_factual_features')
    extract(enc,splits,app)
    features={label:read_features(base,label) for label in splits}
    if any(f['next'].shape[-1]!=6528 for f in features.values()):raise AssertionError('Feature dimension changed')
    # The encoder is frozen and no longer needed by primary fitting/scoring.
    del enc;gc.collect()
    import torch
    torch.cuda.empty_cache()
    command={label:data.public_commands(d) for label,d in splits.items()}
    nt=budget['probe_train_labels'];ns=budget['probe_selection_labels'];nn=budget['probe_noise_labels'];offset=ns+nn
    headpath=rt.ART/'models'/f'{name}_readout.pt';modelpath=rt.ART/'models'/f'{name}_predictor.pt'
    configs={k:dict(plan[k],seed=seed+(1701 if k=='predictor' else 1702)) for k in ['predictor','readout']}
    for k in configs:
        configs[k]['hidden']=tuple(configs[k]['hidden'])
        if smoke:configs[k].update(plan['smoke_training'])
    status(name,'training_readout')
    head=train_readout(features['mean']['next'][:nt],splits['mean']['y'][:nt],
                       features['val']['next'][:ns],splits['val']['y'][:ns],headpath,
                       identity=dict(identity,role='shared_factual_readout'),
                       config=TrainingConfig.readout(**configs['readout']),stop_requested=lambda step:rt.STOP)
    rt.boundary()
    # This is the only held-out physical-label calibration used by deployable rules.
    noise_pred=np.asarray(head.predict(features['val']['next'][ns:offset]),dtype=np.float64)
    noise_error=noise_pred-splits['val']['y'][ns:offset]
    bias=noise_error.mean(0);N=np.cov(noise_error,rowvar=False,ddof=1)
    status(name,'training_predictor')
    selection_end=offset+budget['predictor_validation_events']
    vf={k:v[offset:selection_end] for k,v in features['val'].items()}
    model=train_history(history(features['mean']),command['mean'],features['mean']['next'],
                        history(vf),command['val'][offset:selection_end],vf['next'],modelpath,
                        identity=dict(identity,role='shared_q_conditioned_factual_predictor'),
                        config=TrainingConfig.predictor(**configs['predictor']),stop_requested=lambda step:rt.STOP)
    rt.boundary()
    for p in [headpath,modelpath,Path(str(headpath)+'.json'),Path(str(modelpath)+'.json')]:rt.commit_file(state,identity_path,p)
    status(name,'factual_calibration')
    observed={label:np.asarray(head.predict(f['next']),dtype=np.float64)-bias for label,f in features.items()}
    means={label:predict_physical(model,head,f,command[label],bias) for label,f in features.items()}
    decodedp=np.asarray(head.predict(features['mean']['now']),dtype=np.float64)-bias
    decodedprev=np.asarray(head.predict(features['mean']['prev']),dtype=np.float64)-bias
    proxy=auxiliary_proxy(dict(p=decodedp,v=(decodedp-decodedprev)/.5,u=splits['mean']['u'],y=observed['mean']),N)
    nc=budget['covariance_per_configuration'];G=len(grid)
    residual=(observed['cov']-means['cov']).reshape(G,nc,2)
    # These events did not select the readout or predictor checkpoint.
    vr=observed['val'][selection_end:]-means['val'][selection_end:];v_ids=splits['val']['ids'][selection_end:]
    count=int(np.bincount(v_ids,minlength=G).min())
    if count<3:raise ValueError('Insufficient factual validation coverage; no resampling based on outcomes')
    grouped=np.stack([vr[v_ids==i][:count] for i in range(G)])
    baseline=fit_baselines(grid,residual,grouped,proxy['B'],N,
                      bootstrap=20 if smoke else plan['transport']['bootstrap'],L=plan['transport']['L'])
    adaptive=fit_adaptive(grid,residual,grouped,proxy['B'],N,baseline=baseline,
                         bootstrap=20 if smoke else plan['transport']['bootstrap'],L=plan['transport']['L'])
    fit=CombinedTransport(baseline,adaptive)
    allmaps=fit.maps(np.arange(G)[:,None],np.arange(G)[None,:])
    publicpath=rt.ART/'public'/f'{name}_fit.npz'
    publicarrays=dict(grid=grid,bias=bias,N=N,B=proxy['B'],J=proxy['J'],P=proxy['P'],
                      auxiliary_coef=proxy['auxiliary_coef'],Q=fit.Q,Dpooled=fit.Dpooled,Dunpooled=fit.Dunpooled,
                      Lambda=fit.Lambda,nominalB=fit.nominalB,nominalN=fit.nominalN,
                      **{'map_'+k:v for k,v in allmaps.items()},
                      **{'adaptive_'+k:v for k,v in adaptive.array_state().items()})
    if str(publicpath.relative_to(rt.ART)) in state['committed_files']:
        with np.load(publicpath) as prior:
            if set(prior.files)!=set(publicarrays) or any(not np.array_equal(prior[k],v) for k,v in publicarrays.items()):
                raise RuntimeError('Reconstructed public fit differs from frozen pre-evaluation fit')
    else:
        rt.atomic_npz(publicpath,**publicarrays);rt.commit_file(state,identity_path,publicpath)
    publicfreeze=rt.ART/'public'/f'{name}_frozen.json'
    frozen=dict(identity_sha256=rt.object_digest(identity),predictor_sha256=rt.digest(modelpath),
                readout_sha256=rt.digest(headpath),fit_sha256=rt.digest(publicpath),
                encoder_sha256=plan['encoder_weight_sha256'],fitting_complete=True,
                counterfactual_targets_seen_for_fitting=False,calibration=proxy['diagnostics'],
                predictor=model.stats,readout=head.stats,transport=fit.diagnostics,
                splits={k:dict(n=len(d['y']),events_sha256=rt.array_digest(d['event_ids'])) for k,d in splits.items()},
                labels=dict(training=nt,readout_selection=ns,noise_calibration=nn),
                factual_validation_after_probe_splits=len(splits['val']['y'])-offset,
                predictor_validation_events=budget['predictor_validation_events'],
                independent_transport_validation_events=len(vr),covariance_validation_per_action=count,
                validation_event_splits=dict(readout_selection=rt.array_digest(splits['val']['event_ids'][:ns]),
                     readout_noise=rt.array_digest(splits['val']['event_ids'][ns:offset]),
                     predictor_selection=rt.array_digest(splits['val']['event_ids'][offset:selection_end]),
                     transport_selection=rt.array_digest(splits['val']['event_ids'][selection_end:])),
                same_everything_except_K=list(PUBLIC_METHODS))
    if str(publicfreeze.relative_to(rt.ART)) in state['committed_files']:
        previous=json.loads(publicfreeze.read_text())
        for key in ['identity_sha256','predictor_sha256','readout_sha256','fit_sha256']:
            if previous[key]!=frozen[key]:raise RuntimeError('Frozen public model identity changed: '+key)
        frozen=previous
    else:
        save_json(publicfreeze,frozen);rt.commit_file(state,identity_path,publicfreeze)
    # Private simulator targets, oracle fitting and scoring begin ONLY below this barrier.
    status(name,'public_fit_frozen_private_evaluation')
    probe_report=dict(selection=readout_metrics(np.asarray(head.predict(features['val']['next'][:ns]))-bias,splits['val']['y'][:ns]),
                      calibration=readout_metrics(noise_pred-bias,splits['val']['y'][ns:offset]),
                      heldout_test=readout_metrics(observed['test'],splits['test']['y']),bias=bias,N=N)
    oraclepath=rt.ART/'eval_private'/f'{name}_oracle_maps.npz'
    oracle_report_path=rt.ART/'reports'/f'{name}_oracle.json'
    if all(str(p.relative_to(rt.ART)) in state['committed_files'] for p in [oraclepath,oracle_report_path]):
        with np.load(oraclepath) as f:oracles={key:f[key] for key in f.files}
    else:
        ocq,oct=data.oracle_targets(splits['cov'],grid,regime)
        ocmb=[]
        for j in range(G):
            rt.boundary()
            ocmb.append(predict_physical(model,head,features['cov'],command['cov'],bias,ocq['actions'][:,j:j+1])[:,0])
        ocmb=np.stack(ocmb,1);oca=splits['cov'];r=observed['cov']-means['cov']
        ea=oca['mu']-means['cov'];eb=oct['mu']-ocmb;nu=observed['cov']-oca['y']
        oracle,ometa=noncentral_oracle_matrices(r,oct['truth']-ocmb,oca['ids'],G,return_diagnostics=True)
        angle,gain=data.geometry(grid,regime);_,cp=data.coefficients()
        spectrum=np.eye(2) if regime=='isotropic' else np.diag([1.5,.5])
        trueLambda=(.35*cp*gain)[:,None,None]**2*spectrum
        oracles=oracle_hybrid_matrices(fit,data.rotation(angle),trueLambda,np.cov(ea,rowvar=False),np.cov(nu,rowvar=False))
        oracles['oracle_noncentral_moment']=oracle
        omom=oracle_calibration_diagnostics(r,ea,eb,oca['w'],oct['w'],nu,oca['ids'])
        save_json(oracle_report_path,dict(noncentral=ometa,moments=omom,calibration_events=len(r),
                  test_targets_used=False,privileged=True,analytic_true_B_N_K_available=False,
                  interpretation='Finite-sample calibration-event moments and structured substitutions, not analytic true neural uncertainty or true K*.'))
        rt.atomic_npz(oraclepath,**oracles)
        rt.commit_file(state,identity_path,oraclepath);rt.commit_file(state,identity_path,oracle_report_path)
    query=data.query_commands(seed,grid,splits['test'],budget['alternatives'])
    ma=means['test'];za=observed['test'];factual_feature=predict_features(model,features['test'],command['test'])
    allrows={};decomposition={};agreement={}
    for condition in plan['conditions']:
        status(name,'evaluating_'+condition)
        targetpath=rt.ART/'eval_private'/f'{name}_{condition}.npz'
        reportpath=rt.ART/'reports'/f'{name}_{condition}.json'
        predpath=rt.ART/'predictions'/f'{name}_{condition}.npz'
        physicalquery=rt.ART/'public'/f'{name}_{condition}_queries.npz'
        # A hard interruption may occur between individual file commits.
        # Skip a stage only when its entire output set is committed.
        if all(str(p.relative_to(rt.ART)) in state['committed_files'] for p in [predpath,targetpath,reportpath,physicalquery]):
            prior=json.loads(reportpath.read_text());allrows[condition]=prior['metrics'];decomposition[condition]=prior['decomposition'];agreement[condition]=prior['agreement'];continue
        q=query[condition];mb=[];feature_cwm=[]
        for j in range(budget['alternatives']):
            rt.boundary()
            mf=predict_features(model,features['test'],command['test'],q['actions'][:,j:j+1])[:,0]
            mb.append(np.asarray(head.predict(mf),dtype=np.float64)-bias)
            corrected=np.asarray(features['test']['next'],dtype=np.float64)+np.asarray(mf,dtype=np.float64)-np.asarray(factual_feature,dtype=np.float64)
            feature_cwm.append(np.asarray(head.predict(corrected),dtype=np.float64)-bias)
        mb=np.stack(mb,1);maps=fit.maps(splits['test']['ids'][:,None],q['ids'])
        predictions={n:mb+data.mv(K,(za-ma)[:,None]) for n,K in maps.items()}
        predictions['cwm_feature_readout']=np.stack(feature_cwm,1)
        predictions['copy']=np.broadcast_to(za[:,None],mb.shape).copy()
        # Formula checked independently; CWM/UCST do not own separate models or means.
        err=float(np.max(np.abs(predictions['cwm']-(za[:,None]+mb-ma[:,None]))))
        if err>2e-12:raise AssertionError('CWM post-readout formula mismatch')
        rt.atomic_npz(physicalquery,observed=za,mean_a=ma,mean_b=mb,action_a=command['test'][:,-1],
                      action_b=q['actions'],ids_a=splits['test']['ids'],ids_b=q['ids'],event_ids=splits['test']['event_ids'])
        rt.commit_file(state,identity_path,physicalquery)
        truth=data.evaluate_queries(splits['test'],q,regime)
        ea=splits['test']['mu']-ma;eb=truth['mu']-mb;nu=za-splits['test']['y']
        decomposition[condition]={n:decomposition_audit(maps[n],ea,eb,splits['test']['w'],truth['w'],nu,
                                       actual_error=predictions[n]-truth['truth']) for n in maps}
        if condition=='q_only':
            for n,K in oracles.items():predictions[n]=mb+data.mv(K[splits['test']['ids'][:,None],q['ids']],(za-ma)[:,None])
        allrows[condition]=metric_rows(predictions,truth['truth'],truth['variance'])
        agreement[condition]=dict(cwm_formula_max_abs_error=err,
                                 same_factual_predictor_sha256=frozen['predictor_sha256'],same_readout_sha256=frozen['readout_sha256'],
                                 same_observation_and_means_sha256=rt.array_digest(za,ma,mb),
                                 feature_vs_post_cwm_mse=float(np.mean(np.sum((predictions['cwm_feature_readout']-predictions['cwm'])**2,axis=-1))),
                                 unresolved_fraction=float(np.mean(fit.query_unresolved(splits['test']['ids'][:,None],q['ids']))),
                                 adaptive_fallback_fraction=float(np.mean(adaptive.query_unresolved(splits['test']['ids'][:,None],q['ids']))))
        rt.atomic_npz(predpath,**predictions)
        rt.atomic_npz(targetpath,truth=truth['truth'],variance=truth['variance'],event_ids=splits['test']['event_ids'],
                      **{'methodloss_'+n:np.sum((p-truth['truth'])**2,axis=-1) for n,p in predictions.items()})
        save_json(reportpath,dict(metrics=allrows[condition],decomposition=decomposition[condition],agreement=agreement[condition]))
        for p in [predpath,targetpath,reportpath]:rt.commit_file(state,identity_path,p)
    save_json(manifest_path,dict(status='complete',name=name,seed=seed,regime=regime,stage='primary',smoke=smoke,
                                identity_sha256=rt.object_digest(identity),protocol_sha256=state['identity']['frozen_protocol_sha256'],public_freeze_sha256=rt.digest(publicfreeze),
                                metrics=allrows,readout=probe_report,predictor=model.stats,readout_training=head.stats,
                                transport=fit.diagnostics,agreement=agreement,source_hashes=rt.source_hashes(),
                                completed_utc=rt.utc(),invocation_elapsed_seconds=time.monotonic()-started,
                                platform=platform.platform(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                                technical_validity=True,performance_gate_used=False))
    status(name,'complete')
    print('DATASET COMPLETE',name,flush=True)

def secondary_run(seed,regime,plan,protocol,smoke=False):
    name=f'{regime}_s{seed}';manifest=rt.ART/'manifests'/f'{name}.json'
    if not manifest.exists() or json.loads(manifest.read_text())['status']!='complete':raise RuntimeError('Primary dataset incomplete')
    identity_path=rt.ART/'manifests'/f'{name}_identity.json';state=json.loads(identity_path.read_text())
    if state['identity']['source_hashes']!=rt.source_hashes():raise RuntimeError('Source changed before secondary evaluation')
    if state['identity']['frozen_protocol_sha256']!=(None if protocol is None else rt.object_digest(protocol)):raise RuntimeError('Frozen protocol changed before secondary evaluation')
    rt.verify_committed(state)
    secondary=rt.ART/'manifests'/f'{name}_secondary.json'
    if secondary.exists() and json.loads(secondary.read_text())['status']=='complete':print('SECONDARY ALREADY COMPLETE',name);return
    budget=plan['smoke_budgets'] if smoke else plan['budgets'];grid,splits=data.datasets(seed,regime,budget)
    app=data.appearances(seed,splits);query=data.query_commands(seed,grid,splits['test'],budget['alternatives'])
    status(name,'secondary_planning')
    with np.load(rt.ART/'predictions'/f'{name}_joint.npz') as f:preds={n:f[n] for n in f.files}
    truth=data.evaluate_queries(splits['test'],query['joint'],regime)
    arrays,rows=data.planning(seed,splits['test'],query['joint'],truth,preds,plan['planning']['success_radius'])
    planningpath=rt.ART/'eval_private'/f'{name}_planning.npz';rt.atomic_npz(planningpath,**arrays)
    rt.commit_file(state,identity_path,planningpath)
    status(name,'secondary_feature_error')
    enc,base=feature_encoder(name,plan);features=read_features(base,'test')
    model=load_history(rt.ART/'models'/f'{name}_predictor.pt')
    commands=data.public_commands(splits['test']);mfa=predict_features(model,features,commands)
    truth=data.evaluate_queries(splits['test'],query['q_only'],regime)
    losses={n:[] for n in ['mean','cwm_feature','copy']};sum_z=np.zeros(features['next'].shape[-1]);sum_zz=0.;nquery=0
    for j in range(budget['alternatives']):
        rt.boundary()
        z=np.asarray(enc.features(truth['truth'][:,j],app['test'],f'evaluator_only_cf_q_{j}'),dtype=np.float64)
        mfb=np.asarray(predict_features(model,features,commands,query['q_only']['actions'][:,j:j+1])[:,0],dtype=np.float64)
        observed=np.asarray(features['next'],dtype=np.float64)
        predictions=dict(mean=mfb,cwm_feature=observed+mfb-np.asarray(mfa,dtype=np.float64),copy=observed)
        for n,p in predictions.items():losses[n].append(np.sum((p-z)**2,axis=-1))
        sum_z+=z.sum(0);sum_zz+=float(np.sum(z*z));nquery+=len(z)
    sst=max(0.,sum_zz-float(sum_z@sum_z)/nquery)
    lossarrays={n:np.stack(v,1) for n,v in losses.items()}
    featuremetrics={n:dict(mse=float(v.mean()),mse_per_coordinate=float(v.mean()/len(sum_z)),
                           normalized_mse=None if sst==0 else float(v.sum()/sst),
                           normalization='Pooled evaluator feature target sum of squared deviations about its own pooled mean',
                           queries=nquery,feature_dimension=len(sum_z)) for n,v in lossarrays.items()}
    featurepath=rt.ART/'eval_private'/f'{name}_feature_error.npz'
    rt.atomic_npz(featurepath,**lossarrays,truth_sum=sum_z,truth_sum_squared=np.array(sum_zz),queries=np.array(nquery))
    rt.commit_file(state,identity_path,featurepath)
    qreport=json.loads((rt.ART/'reports'/f'{name}_q_only.json').read_text())
    reportpath=rt.ART/'reports'/f'{name}_secondary.json'
    save_json(reportpath,dict(feature_metrics=featuremetrics,planning=rows,
                              physical_feature_cwm_vs_post_cwm_mse=qreport['agreement']['feature_vs_post_cwm_mse'],
                              feature_ucst_status=plan['feature_ucst'],performance_selection=False))
    rt.commit_file(state,identity_path,reportpath)
    save_json(secondary,dict(status='complete',name=name,seed=seed,regime=regime,stage='secondary',
                             completed_utc=rt.utc(),protocol_sha256=state['identity']['frozen_protocol_sha256'],identity_sha256=rt.object_digest(state['identity']),report_sha256=rt.digest(reportpath)))
    status(name,'secondary_complete');print('SECONDARY COMPLETE',name,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--regime',choices=data.REGIMES,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--stage',choices=['primary','secondary'],default='primary')
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--protocol',default=str(rt.PROTOCOL))
    args=parser.parse_args();plan=json.loads((rt.HERE/'protocol_plan.json').read_text());protocol=None
    if args.smoke:rt.ensure(rt.ROOT/'outputs/mechanism'/'smoke')
    else:
        protocol=json.loads(Path(args.protocol).read_text());rt.verify_protocol(protocol)
        if protocol['plan']!=plan:raise RuntimeError('Frozen plan mismatch')
        rt.ensure(protocol.get('artifact_root'));allowed={**plan['primary_seeds'],**plan['control_seeds']}
        if args.seed not in allowed[args.regime]:raise ValueError('Unregistered confirmation dataset')
    if args.smoke and args.seed not in plan['smoke_seeds'][args.regime]:raise ValueError('Unregistered smoke dataset')
    # Manifest is normally created by freeze; smoke uses a separate identical copy.
    mpath=rt.ART/'methods_manifest.json'
    if mpath.exists():
        if json.loads(mpath.read_text())!=registry():raise RuntimeError('Method registry changed')
    else:save_json(mpath,registry())
    if args.stage=='primary':dataset_run(args.seed,args.regime,plan,protocol,args.smoke)
    else:secondary_run(args.seed,args.regime,plan,protocol,args.smoke)

if __name__=='__main__':
    try:main()
    except (rt.CheckpointExit,ModelsCheckpointExit):raise SystemExit(75)
    except Exception as exc:
        # Preserved visual encoder has its own boundary exception class.
        if type(exc).__name__=='CheckpointExit':raise SystemExit(75)
        raise
