"""Paired temporal-appearance contrasts using the unchanged bootstrap engine.

Each seed is one independent replication with two separately trained fits.
Six setting-by-method columns share every seed and event bootstrap weight.
All alternatives of an event stay together. No model is fitted here.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

METHODS=('adaptive_transport','cwm','uncertainty_raw')
CONTRASTS=('adaptive_transport_harm','cwm_harm','uncertainty_raw_harm',
           'adaptive_minus_cwm_harm','adaptive_minus_uncertainty_raw_harm')
PAIRS=(('rotating','rotating_appearance'),('combined','combined_appearance'))


def read(path):return json.loads(Path(path).read_text())


def configurations(plan,artifacts,binding):
    settings=plan.get('appearance_statistics',{})
    smoke=plan['analysis_mode']=='smoke_validation_only'
    methods=tuple(settings.get('methods',METHODS))
    if methods!=METHODS:raise ValueError('Appearance contrast method order changed')
    if settings.get('contrasts',5)!=5:raise ValueError('Appearance family must contain five contrasts')
    if settings.get('condition','q_only')!='q_only':raise ValueError('Appearance inference is frozen to q_only')
    if plan['paired_visual_design']['pairs']!=[list(pair) for pair in PAIRS]:
        raise ValueError('Unexpected appearance pair registry')
    result=[]
    for persistent,independent in PAIRS:
        seeds=plan['primary_seeds'][persistent]
        if len(set(seeds))!=len(seeds):raise ValueError('Repeated appearance seed blocks')
        if seeds!=plan['primary_seeds'][independent]:raise ValueError('Appearance pairs have different seed blocks')
        result.append(dict(schema_version=1,pair=persistent,condition='q_only',
            persistent=persistent,independent=independent,seeds=seeds,methods=list(methods),
            contrast_names=list(CONTRASTS),analysis_mode=plan['analysis_mode'],
            canonical_protocol_sha256=binding['frozen_protocol_object_sha256'],
            frozen_analysis_identity=binding,
            replicates=128 if smoke else settings.get('replicates',100000),
            rng_seeds=[7,17] if smoke else settings.get('rng_seeds',[97104,197104]),
            chunk_size=64 if smoke else settings.get('chunk_size',2048),
            batch_size=16 if smoke else settings.get('batch_size',64),
            minimum_datasets=1 if smoke else 10,
            artifact_root=str(artifacts),
            family_size=5,tail_probability=.05/(2*5),
            definitions=dict(
                method_harm='H_m = sum_{seed,event,alternative}(loss_independent,m - loss_persistent,m) / sum_{seed,event,alternative} variance. Positive means larger physical squared error with independent temporal appearances.',
                adaptive_minus_cwm_harm='H_adaptive_transport - H_cwm; negative means adaptive transport deteriorates less than CWM.',
                adaptive_minus_uncertainty_raw_harm='H_adaptive_transport - H_uncertainty_raw; negative means adaptive transport deteriorates less than original fixed UCST.',
                normalization='NMSE difference, using one common pooled evaluator-variance denominator for both matched settings. This is not a percentage increase relative to the persistent setting loss.',
                resampling='Hierarchical seed-block then whole-event bootstrap; identical weights across both settings and all three methods; all alternatives stay in their event. Repeated seed selections receive independent event resamples, implemented by summed multinomial weights.',
                inference='Two-sided Bonferroni-adjusted paired percentile intervals for five contrasts within this physical pair and q_only condition. Independent RNG streams assess Monte Carlo variation and are not pooled. No simultaneous confidence claim across physical pairs or with the primary comparator families.',
                scope='Separately trained fits under each observation model. Ten independent paired seed blocks, not twenty independent fits, and not a test-only nuisance shift.')))
    return result


def output_path(artifacts,configuration):
    return Path(artifacts)/'appearance_statistics'/f"{configuration['pair']}_{configuration['condition']}"


def load_paired_datasets(configuration,stats):
    root=Path(configuration['artifact_root']);methods=configuration['methods']
    if len(configuration['seeds'])<configuration['minimum_datasets']:
        raise ValueError('Too few independent paired seed blocks')
    sources=[];by_setting={};pair_ids={}
    for setting in ['persistent','independent']:
        regime=configuration[setting];entries=[]
        for seed in configuration['seeds']:
            stem=f'{regime}_s{seed}';manifest=root/'manifests'/f'{stem}.json'
            before=stats.file_hash(manifest);record=read(manifest)
            if record.get('status')!='complete' or bool(record.get('smoke'))!=(configuration['analysis_mode']=='smoke_validation_only'):
                raise RuntimeError('Incomplete or wrong-mode appearance dataset: '+str(manifest))
            if configuration['analysis_mode']=='confirmation' and record.get('protocol_sha256')!=configuration['canonical_protocol_sha256']:
                raise RuntimeError('Appearance dataset protocol mismatch: '+str(manifest))
            if before!=stats.file_hash(manifest):raise RuntimeError('Dataset manifest changed while loading')
            sources.append(dict(seed=seed,path=str(manifest),sha256=before))
            entries.append(dict(seed=seed,path=str(root/'eval_private'/f'{stem}_{configuration["condition"]}.npz')))
        datasets,files=stats.load_datasets(entries,methods)
        by_setting[setting]=datasets;sources.extend(files)
        for entry,file in zip(entries,files):
            with np.load(entry['path'],allow_pickle=False) as stored:
                ids=np.asarray(stored['pair_event_ids'])
                if ids.ndim!=1 or len(set(ids.tolist()))!=len(ids):raise ValueError('Missing/duplicate paired event identity')
                truth=np.asarray(stored['truth']);variance=np.asarray(stored['variance'])
                if len(ids)!=len(truth):raise ValueError('Pair identities do not match event count')
                value=(ids.copy(),truth.copy(),variance.copy())
            if stats.file_hash(entry['path'])!=file['sha256']:raise RuntimeError('Paired input changed while loading')
            seed=entry['seed']
            if setting=='persistent':
                if any(set(ids.tolist()) & set(previous[0].tolist()) for previous in pair_ids.values()):
                    raise ValueError('Paired event IDs overlap distinct seed blocks')
                pair_ids[seed]=value
            else:
                for field,left,right in zip(['pair_event_ids','truth','variance'],pair_ids[seed],value):
                    if not np.array_equal(left,right):
                        raise ValueError(f'Appearance pair changed {field} for seed {seed}; paired inference refused')
    joined=[];m=len(methods)
    for left,right in zip(by_setting['persistent'],by_setting['independent']):
        if left['seed']!=right['seed'] or left['events']!=right['events'] or left['alternatives']!=right['alternatives']:
            raise ValueError('Mismatched paired bootstrap units')
        # Shared target origins match because truth arrays and seed ordering do.
        if not np.array_equal(left['event_totals'][:,m:],right['event_totals'][:,m:]):
            raise ValueError('Paired normalization/target sufficient statistics differ')
        totals=np.column_stack([left['event_totals'][:,:m],right['event_totals'][:,:m],left['event_totals'][:,m:]])
        joined.append(dict(seed=left['seed'],events=left['events'],alternatives=left['alternatives'],
                           queries=left['queries'],event_totals=totals,
                           query_losses=np.concatenate([left['query_losses'],right['query_losses']],axis=-1),
                           truth_origin=left['truth_origin']))
    columns=[setting+'__'+method for setting in ['persistent','independent'] for method in methods]
    if not np.isfinite(sum(d['event_totals'][:,len(columns)].sum() for d in joined)) or sum(d['event_totals'][:,len(columns)].sum() for d in joined)<=0:
        raise ValueError('Paired pooled variance must be positive')
    return joined,columns,sources


def contrasts(nmse):
    values=np.asarray(nmse);harm=values[...,3:]-values[...,:3]
    return np.concatenate([harm,(harm[...,0]-harm[...,1])[...,None],
                           (harm[...,0]-harm[...,2])[...,None]],axis=-1)


def summarize_points(datasets,columns,stats):
    pooled=stats.pooled_metrics(datasets,columns)
    def describe(metrics):
        return dict(contrasts={name:stats._number(value) for name,value in zip(CONTRASTS,contrasts(metrics['nmse']))},
                    setting_method_nmse={setting:{method:stats._number(metrics['nmse'][i*3+j])
                                                  for j,method in enumerate(METHODS)}
                                         for i,setting in enumerate(['persistent','independent'])},
                    common_pooled_variance=stats._number(metrics['variance_sum']),queries=int(metrics['queries']))
    result=describe(pooled)
    result['per_seed']=[dict(seed=d['seed'],events=d['events'],**describe(stats.pooled_metrics([d],columns))) for d in datasets]
    result['independent_seed_blocks']=len(datasets)
    return result


def run_pair(configuration,stats,*,max_new_chunks=None):
    output=output_path(configuration['artifact_root'],configuration);output.mkdir(parents=True,exist_ok=True)
    datasets,columns,sources=load_paired_datasets(configuration,stats)
    signature=dict(configuration=configuration,source_files=sources,numpy_version=np.__version__,
                   paired_appearance_sha256=stats.file_hash(__file__),statistics_sha256=stats.file_hash(stats.__file__))
    identity_path=output/'analysis_configuration.json'
    if identity_path.exists() and stats.identity(read(identity_path))!=stats.identity(signature):
        raise RuntimeError('Paired appearance inputs/protocol/code changed')
    stats.atomic_json(identity_path,signature)
    point=summarize_points(datasets,columns,stats);streams=[]
    stats.atomic_json(output/'point_estimates.json',point)
    for rng_seed in configuration['rng_seeds']:
        values,checkpoint=stats.checkpointed_bootstrap(datasets,columns,output,seed=rng_seed,
            replicates=configuration['replicates'],batch_size=configuration['batch_size'],chunk_size=configuration['chunk_size'],
            source_files=sources,analysis_identity=stats.identity(signature),max_new_chunks=max_new_chunks)
        samples=contrasts(values['nmse']);tail=configuration['tail_probability']
        summary=dict(rng_seed=rng_seed,replicates=len(samples),independent_seed_blocks=len(datasets),
            contrasts={name:dict(estimate=point['contrasts'][name],paired_CI95=stats._interval(samples[:,j]),
                                simultaneous_CI95=stats._interval(samples[:,j],(tail,1-tail)))
                       for j,name in enumerate(CONTRASTS)},
            checkpoint=dict(status=checkpoint['status'],completed_replicates=checkpoint['completed_replicates'],config_hash=checkpoint['config_hash']))
        stats.atomic_json(output/f'intervals_rng{rng_seed}.json',summary);streams.append(summary)
    stability={}
    for name in CONTRASTS:
        intervals=[s['contrasts'][name]['simultaneous_CI95']['interval'] for s in streams]
        finite=all(value is not None for value in intervals)
        array=np.asarray(intervals) if finite else None
        stability[name]=dict(simultaneous_intervals_by_rng={str(s['rng_seed']):ci for s,ci in zip(streams,intervals)},
            endpoint_range=np.ptp(array,axis=0).tolist() if finite else None,
            all_streams_positive_lower=bool(np.all(array[:,0]>0)) if finite else None,
            all_streams_negative_upper=bool(np.all(array[:,1]<0)) if finite else None)
    result=dict(status='complete',pair=configuration['pair'],condition=configuration['condition'],
                analysis_mode=configuration['analysis_mode'],configuration_sha256=stats.identity(signature),
                definitions=configuration['definitions'],family_size=5,tail_probability=configuration['tail_probability'],
                point_estimates=point,independent_rng_analyses=streams,monte_carlo_stability=stability,
                caveat='Bootstrap percentile/Bonferroni intervals are approximate, not finite-sample guarantees. No joint confidence across mechanism pairs. RNG streams share scientific data and are not additional replications.')
    stats.atomic_json(output/'results.json',result)
    return result


def completed_pair(configuration,stats):
    output=output_path(configuration['artifact_root'],configuration);result_path=output/'results.json'
    if not result_path.exists():return dict(status='pending',pair=configuration['pair'],results_path=str(result_path))
    result=read(result_path);signature=read(output/'analysis_configuration.json')
    if signature['configuration']!=configuration:raise RuntimeError('Completed appearance protocol changed')
    if signature['paired_appearance_sha256']!=stats.file_hash(__file__) or signature['statistics_sha256']!=stats.file_hash(stats.__file__):
        raise RuntimeError('Completed appearance analysis source changed')
    if result.get('status')!='complete' or result.get('configuration_sha256')!=stats.identity(signature):
        raise RuntimeError('Invalid completed appearance identity')
    for source in signature['source_files']:
        if stats.file_hash(source['path'])!=source['sha256']:raise RuntimeError('Completed appearance input changed: '+source['path'])
    if [s['rng_seed'] for s in result['independent_rng_analyses']]!=configuration['rng_seeds']:
        raise RuntimeError('Incomplete appearance RNG stream registry')
    columns=[setting+'__'+method for setting in ['persistent','independent'] for method in METHODS]
    for stream in result['independent_rng_analyses']:
        directory=output/f"bootstrap_rng{stream['rng_seed']}";checkpoint=read(directory/'checkpoint.json')
        config=read(directory/'configuration.json')
        if checkpoint['status']!='complete' or checkpoint['completed_replicates']!=configuration['replicates']:
            raise RuntimeError('Appearance results precede completed bootstrap')
        if checkpoint['config_hash']!=stats.identity(config) or config['analysis_identity']!=stats.identity(signature):
            raise RuntimeError('Appearance checkpoint identity mismatch')
        stats._verify_chunks(directory,checkpoint,columns)
    return result


def report(plan,artifacts,binding,stats):
    results={c['pair']:completed_pair(c,stats) for c in configurations(plan,artifacts,binding)}
    return dict(status='complete' if all(r['status']=='complete' for r in results.values()) else 'pending_or_partial',pairs=results)


def audit(stats,artifact_root):
    """Small CPU integration fixture; does not touch scientific inputs."""
    import tempfile
    artifact_root=Path(artifact_root).resolve()
    artifact_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='appearance_audit_',dir=artifact_root) as temporary:
        root=Path(temporary);(root/'eval_private').mkdir();(root/'manifests').mkdir()
        seeds=[79001,79002]
        for index,seed in enumerate(seeds):
            events,alternatives=7+index,3
            variance=.2+np.arange(events*alternatives).reshape(events,alternatives)/10.
            truth=np.arange(events*alternatives*2,dtype=float).reshape(events,alternatives,2)/17.
            ids=np.array([f'seed{seed}:event{i}' for i in range(events)])
            for setting,factors in [('fixture',[1.,2.,3.]),('fixture_appearance',[2.,4.,6.])]:
                stats.atomic_json(root/'manifests'/f'{setting}_s{seed}.json',dict(status='complete',smoke=True))
                arrays=dict(truth=truth,variance=variance,pair_event_ids=ids)
                arrays.update({'methodloss_'+method:variance*factor for method,factor in zip(METHODS,factors)})
                stats.atomic_npz(root/'eval_private'/f'{setting}_s{seed}_q_only.npz',**arrays)
        config=dict(schema_version=1,pair='fixture',condition='q_only',persistent='fixture',independent='fixture_appearance',
                    artifact_root=str(root),methods=list(METHODS),seeds=seeds,minimum_datasets=2,
                    analysis_mode='smoke_validation_only',canonical_protocol_sha256='synthetic-fixture',
                    definitions={},replicates=64,rng_seeds=[5,19],batch_size=8,chunk_size=16,
                    tail_probability=.005)
        datasets,columns,sources=load_paired_datasets(config,stats)
        expected=np.array([1.,2.,3.,-1.,-2.])
        np.testing.assert_allclose(contrasts(stats.pooled_metrics(datasets,columns)['nmse']),expected,rtol=0,atol=1e-12)
        draws=stats.bootstrap_batch(datasets,columns,32,np.random.default_rng(91))
        np.testing.assert_allclose(contrasts(draws['nmse']),np.broadcast_to(expected,(32,5)),rtol=0,atol=1e-12)
        try:run_pair(config,stats,max_new_chunks=1)
        except stats.BootstrapInterrupted:pass
        else:raise AssertionError('Appearance resume fixture did not interrupt after its committed chunk')
        result=run_pair(config,stats)
        if completed_pair(config,stats)!=result:raise AssertionError('Completed appearance result failed identity verification')
        direct,_=stats.checkpointed_bootstrap(datasets,columns,root/'uninterrupted',seed=5,replicates=64,
            batch_size=8,chunk_size=16,source_files=sources,analysis_identity='uninterrupted-reference')
        resumed=output_path(root,config)/'bootstrap_rng5';checkpoint=read(resumed/'checkpoint.json')
        parts={field:[] for field in stats.SAMPLE_FIELDS}
        for chunk in checkpoint['chunks']:
            with np.load(resumed/chunk['file'],allow_pickle=False) as stored:
                for field in parts:parts[field].append(stored[field].copy())
        for field,arrays in parts.items():np.testing.assert_array_equal(np.concatenate(arrays),direct[field])
        target=root/'eval_private'/f'fixture_appearance_s{seeds[0]}_q_only.npz'
        with np.load(target,allow_pickle=False) as stored:original={key:stored[key].copy() for key in stored.files}
        for field in ['pair_event_ids','truth','variance']:
            changed={key:value.copy() for key,value in original.items()}
            if field=='pair_event_ids':changed[field][0]='changed-event'
            else:changed[field].flat[0]+=.125
            stats.atomic_npz(target,**changed)
            try:load_paired_datasets(config,stats)
            except ValueError as error:
                if field not in str(error):raise
            else:raise AssertionError('Appearance pairing mismatch accepted: '+field)
            stats.atomic_npz(target,**original)
        # Byte-level input changes remain detectable even when both new
        # arrays would otherwise pass the scientific pairing checks.
        changed={key:value.copy() for key,value in original.items()}
        changed['methodloss_cwm'].flat[0]+=.125;stats.atomic_npz(target,**changed)
        try:completed_pair(config,stats)
        except RuntimeError as error:
            if 'input changed' not in str(error):raise
        else:raise AssertionError('Changed completed input accepted')
    return dict(passed=True,exact_contrast_signs_and_common_denominator=True,
                bootstrap_pairs_all_settings_methods_and_alternatives=True,
                checkpoint_resume_bitwise_equivalent=True,
                mismatched_pair_ids_truth_variance_rejected=True,changed_completed_input_rejected=True,
                paired_appearance_sha256=stats.file_hash(__file__),statistics_sha256=stats.file_hash(stats.__file__))
