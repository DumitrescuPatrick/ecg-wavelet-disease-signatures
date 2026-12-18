"""Cross-fitted House/Tree points and frozen all-role patient-copy bootstrap."""
from pathlib import Path
import csv,json,subprocess,time,datetime,hashlib
import numpy as np,pandas as pd,yaml
from .matching import graphs,cached_graphs,load_native,score
from ecg_research.development.core import CONDITIONS
from ecg_research.preprocessing.pipeline import sha256

def metric(count,sums):
    # sums shape ... model,design(easy,hard),status; common counts identical designs/models.
    if np.any(np.asarray(count)==0):return np.full((4,2),np.nan)
    mean=(sums/count).mean(axis=-1);return np.stack([mean[:,1],mean[:,0]-mean[:,1]],axis=-1)

def metadata(P,ids):
    local=yaml.safe_load((P/'configs/datasets.local.yaml').read_text());source=Path(local['ptbxl']['root'])/'ptbxl_database.csv';needed=set(map(int,ids));result={}
    with source.open(newline='') as f:
        for row in csv.DictReader(f):
            if int(row['strat_fold']) not in range(1,9):continue
            rid=int(row['ecg_id'])
            if rid not in needed:continue
            try:
                age=float(row['age']);sex=float(row['sex']);device=row['device'].strip()
                agebin='90plus' if 300<=age<=399 else str(int(age//5)) if 18<=age<=89 else None
                ok=agebin is not None and sex in [0.,1.] and bool(device) and device.lower()!='nan'
                result[rid]=(sex,device,agebin) if ok else None
            except (ValueError,TypeError):result[rid]=None
    return result

def data_setup(P,private,cfg):
    with np.load(private/'cohort_PRIVATE.npz',allow_pickle=False) as z:ids=z['ecg_id'];patient=z['patient'];fold=z['fold'];Y=z['labels']
    if not np.isin(fold,range(1,10)).all():raise ValueError('Forbidden fold in HouseTree inputs')
    secondary=json.loads((P/'reports/secondary_development_execution.json').read_text());sp=P/'reports/local/secondary_development_v1'/secondary['cache_key'][:20]
    with np.load(sp/'matrix_PRIVATE.npz',allow_pickle=False) as z:M=z['M']
    names=secondary['measurement_audit']['fields'];lookup={name:j for j,name in enumerate(names)}
    desc={name:M[:,j] for name,j in lookup.items()};leads=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
    volt=np.stack([abs(desc['R_Amp_'+l])+abs(desc['S_Amp_'+l]) for l in leads],axis=1);complete=np.isfinite(volt);cnt=complete.sum(axis=1);total=np.nansum(volt,axis=1);desc['log_voltage']=np.log1p(np.divide(total,cnt,out=np.full(len(ids),np.nan),where=cnt>=8))
    m=metadata(P,ids[fold<=8]);first={}
    for k in np.argsort(ids):
        if fold[k]<=8 and patient[k] not in first:first[patient[k]]=int(k)
    # Original patientIDs are numerical source IDs,ordered numerically for base/copy matching.
    ordered=np.array([first[p] for p in sorted(first,key=lambda v:int(float(v)))],int)
    groups=[m.get(int(ids[k])) for k in ordered]
    embedding=np.full((4,5,len(ids),6,16),np.nan,np.float32);missing=[];manifests=[];curves=[]
    for a,kind in enumerate(cfg['models']):
        for b,seed in enumerate(cfg['seeds']):
            for heldout in cfg['heldout_folds']:
                d=private/'fits'/f'{kind}_seed{seed}_fold{heldout}';sf=d/'summary.json'
                if not sf.exists() or json.loads(sf.read_text()).get('status')!='complete':missing.append({'model':kind,'seed':seed,'fold':heldout});continue
                ss=json.loads(sf.read_text())
                with np.load(d/'predictions_PRIVATE.npz',allow_pickle=False) as z:
                    ix=z['heldout_indices']
                    if not np.array_equal(ix,np.flatnonzero(fold==heldout)):raise ValueError('Heldout prediction index failure')
                    embedding[a,b,ix]=z['heldout_embeddings']
                manifests.append({'model':kind,'seed':seed,'heldout_fold':heldout,'weight_sha256':sha256(d/'best_PRIVATE.pt'),'prediction_sha256':sha256(d/'predictions_PRIVATE.npz'),'epoch':ss['epoch'],'best_epoch':ss['best_epoch'],'updates':ss['updates'],'examples':ss['examples'],'stop_reason':ss['stop_reason'],'best_selection_macro_AUROC':ss['best_selection_macro_AUROC'],'device':ss['device']})
                if (d/'curves.json').exists():curves.append({'model':kind,'seed':seed,'heldout_fold':heldout,'curve':json.loads((d/'curves.json').read_text())})
    return ids,patient,fold,Y,desc,ordered,groups,embedding,missing,manifests,curves

def run_house_tree(P,private,cfg,training_summary,write_public=True,bootstrap_folds=None):
    start=time.monotonic();ht=yaml.safe_load(subprocess.check_output(['git','show','protocol-v1:configs/house_tree.yaml'],cwd=P));fn,native_hash=load_native(private/'native')
    ids,patient,fold,Y,desc,ordered,basegroups,embedding,missing,manifests,curves=data_setup(P,private,cfg)
    if write_public:(P/'reports/neural_checkpoint_manifest.json').write_text(json.dumps({'amendment_commit':training_summary['amendment_commit'],'models':manifests,'incomplete':missing},indent=2)+'\n')
    if write_public:(P/'reports/neural_learning_curves.json').write_text(json.dumps(curves)+'\n')
    conditions=[];all_rows=[];bootstrap_private=private/'bootstrap';bootstrap_private.mkdir(exist_ok=True)
    for j,condition in enumerate(CONDITIONS):
        columns=ht['condition_variables'][condition];z=np.column_stack([desc[c] for c in columns]);meta_ok=np.array([g is not None for g in basegroups]);complete=np.isfinite(z[ordered]).all(axis=1);base=(Y[ordered,j]>=0)&meta_ok&complete
        original=ordered[base];group=[basegroups[k] for k in np.flatnonzero(base)];group_by_index={int(ix):g for ix,g in zip(original,group)}
        pergrade={str(far):{'count':np.zeros(2,int),'sums':np.zeros((4,2,2)),'folds':[],'bootstrap_counts':np.zeros((10000,2),np.int32),'bootstrap_sums':np.zeros((10000,4,2,2)),'joint_valid':np.ones(10000,bool),'distinct_patients':0} for far in cfg['house_tree']['far_grades']}
        reasons=[];scales_report=[]
        for heldout in cfg['heldout_folds']:
            if bootstrap_folds is not None and heldout not in bootstrap_folds:continue
            tr=original[(fold[original]<=8)&(fold[original]!=heldout)];ev=original[fold[original]==heldout]
            if set(patient[tr])&set(patient[ev]):raise ValueError('Matching scale patient leakage')
            scales={};scale_problem=None
            for k,name in enumerate(columns):
                values=z[tr,k];median=float(np.median(values)) if len(values) else np.nan;iqr=float(np.quantile(values,.75)-np.quantile(values,.25)) if len(values) else np.nan
                scale=45. if name=='QRS_AxisFront_Global' else iqr
                if not np.isfinite(scale) or scale<=0:scale_problem='Nonpositive/nonfinite training nuisance IQR'
                scales[name]=scale;scales_report.append({'fold':heldout,'variable':name,'training_patients':len(tr),'median':median,'IQR':iqr,'distance_scale':scale})
            raw=embedding[:,:,ev,j,:].reshape(20,len(ev),16).astype(np.float64);norm=np.linalg.norm(raw,axis=-1);valid=np.isfinite(raw).all(axis=(0,2))&(norm>0).all(axis=0)
            safe=np.divide(raw,norm[:,:,None],out=np.zeros_like(raw),where=(norm[:,:,None]>0)&np.isfinite(norm[:,:,None]));safe=np.ascontiguousarray(safe)
            labels=np.ascontiguousarray(Y[ev,j],np.int8);gg=[group_by_index[int(ix)] for ix in ev]
            fold_missing=[m for m in missing if m['fold']==heldout]
            if len(ev)==0 or scale_problem or fold_missing:
                reason='No matching-eligible patients' if len(ev)==0 else scale_problem or 'Missing one or more model/seed crossfit encoders'
                reasons.append({'fold':heldout,'reason':reason})
                for state in pergrade.values():
                    state['joint_valid'][:]=False;state['folds'].append({'heldout_fold':heldout,'eligible_patients':len(ev),'common_anchors_negative':0,'common_anchors_positive':0,'distinct_patients':0,'reason':reason,'valid_bootstrap_draws':0,'invalid_bootstrap_draws':10000})
                continue
            structures={far:cached_graphs(private/'matching_graphs',labels,gg,z[ev],columns,scales,float(far)) for far in cfg['house_tree']['far_grades']}
            point={};foldreceipt={}
            for far,(row,data) in structures.items():
                count,sums,used,_,bad=score(fn,labels,row,data,safe,valid);averaged=sums.reshape(4,5,2,2).mean(axis=1);state=pergrade[str(far)];state['count']+=count;state['sums']+=averaged;state['distinct_patients']+=int(used.sum());point[far]=(count,averaged)
                detail={'heldout_fold':heldout,'eligible_patients':len(ev),'eligible_positive_patients':int((labels==1).sum()),'eligible_negative_patients':int((labels==0).sum()),'common_anchors_negative':int(count[0]),'common_anchors_positive':int(count[1]),'distinct_patients':int(used.sum()),'embedding_invalid_patients':int((~valid).sum()),'common_anchors_dropped_for_invalid_embedding':bad,'seed_metrics':[]}
                for a in range(4):
                    for b in range(5):
                        if (count>0).all():
                            means=(sums[a*5+b]/count).mean(axis=1);detail['seed_metrics'].append({'model':cfg['models'][a],'seed':cfg['seeds'][b],'hard_accuracy':float(means[1]),'easy_hard_gap':float(means[0]-means[1])})
                state['folds'].append(detail);foldreceipt[far]=detail
            analysis_key=hashlib.sha256(safe.tobytes()+z[ev].tobytes()+labels.tobytes()+str(gg).encode()+json.dumps(scales,sort_keys=True).encode()+native_hash.encode()+b''.join(a.tobytes()+b.tobytes() for a,b in structures.values())+Path(__file__).read_bytes()).hexdigest()[:16]
            checkpoint=bootstrap_private/f'{condition}_fold{heldout}_{analysis_key}_PRIVATE.npz'
            arrays={far:np.zeros((10000,4,2,2)) for far in structures};counts={far:np.zeros((10000,2),np.int32) for far in structures};begin=0;rng=np.random.default_rng(np.random.SeedSequence([314159,heldout,j]));statefile=checkpoint.with_suffix('.json')
            if checkpoint.exists() and statefile.exists():
                receipt=json.loads(statefile.read_text())
                if receipt['native_hash']!=native_hash:raise ValueError('Bootstrap native version changed')
                begin=receipt['done'];rng.bit_generator.state=receipt['rng']
                with np.load(checkpoint,allow_pickle=False) as saved:
                    for a,far in enumerate(structures):arrays[far][:begin]=saved[f'sums{a}'][:begin];counts[far][:begin]=saved[f'count{a}'][:begin]
            for b in range(begin,10000):
                mult=np.bincount(rng.integers(0,len(ev),size=len(ev)),minlength=len(ev)).astype(np.int32)
                for far,(row,data) in structures.items():
                    count,sums,_,_,_=score(fn,labels,row,data,safe,valid,mult);counts[far][b]=count;arrays[far][b]=sums.reshape(4,5,2,2).mean(axis=1)
                if (b+1)%1000==0:
                    tmp=checkpoint.with_name(checkpoint.name+'.partial');payload={}
                    for a,far in enumerate(structures):payload[f'sums{a}']=arrays[far][:b+1];payload[f'count{a}']=counts[far][:b+1]
                    with tmp.open('wb') as f:np.savez_compressed(f,**payload)
                    tmp.replace(checkpoint);state_tmp=statefile.with_name(statefile.name+'.partial');state_tmp.write_text(json.dumps({'done':b+1,'rng':rng.bit_generator.state,'native_hash':native_hash}));state_tmp.replace(statefile);print(json.dumps({'stage':'HouseTree_bootstrap','condition':condition,'fold':heldout,'draws':b+1,'of':10000}),flush=True)
            for far,state in [(f,pergrade[str(f)]) for f in structures]:
                ok=(counts[far]>0).all(axis=1);state['bootstrap_counts']+=counts[far];state['bootstrap_sums']+=arrays[far];state['joint_valid']&=ok;foldreceipt[far].update(valid_bootstrap_draws=int(ok.sum()),invalid_bootstrap_draws=int((~ok).sum()),invalid_reason='At least one anchor status lacks common easy/hard support;no replacement draws')
        estimates={}
        for far,state in pergrade.items():
            pts=metric(state['count'],state['sums']);ok=state['joint_valid'];bc=state['bootstrap_counts'];bs=state['bootstrap_sums'];boot=np.full((10000,4,2),np.nan)
            eligible=ok&(bc>0).all(axis=1)
            if eligible.any():
                means=(bs[eligible]/bc[eligible,None,None,:]).mean(axis=-1);boot[eligible,:,0]=means[:,:,1];boot[eligible,:,1]=means[:,:,0]-means[:,:,1]
            valid_count=int(eligible.sum());interval=np.quantile(boot[eligible],[.025,.975],axis=0) if valid_count>=9500 else np.full((2,4,2),np.nan)
            delta=np.stack([pts[2]-pts[0],pts[3]-pts[1]]);bd=np.stack([boot[:,2]-boot[:,0],boot[:,3]-boot[:,1]],axis=1);di=np.quantile(bd[eligible],[.025,.975],axis=0) if valid_count>=9500 else np.full((2,2,2),np.nan)
            estimates[far]={'metrics_B_C_D_E_hard_gap':pts.tolist(),'metric_CI_lower':interval[0].tolist(),'metric_CI_upper':interval[1].tolist(),'contrast_D_minus_B_E_minus_C_hard_gap':delta.tolist(),'contrast_CI_lower':di[0].tolist(),'contrast_CI_upper':di[1].tolist(),'eligible_patients':sum(f['eligible_patients'] for f in state['folds']),'common_anchors_negative':int(state['count'][0]),'common_anchors_positive':int(state['count'][1]),'distinct_patients_in_common_triplets':state['distinct_patients'],'valid_joint_bootstrap_draws':valid_count,'invalid_joint_bootstrap_draws':10000-valid_count,'interval_reason':'' if valid_count>=9500 else 'Fewer9500valid joint draws;at least one heldoutfold lacks both-status common anchors in too many draws;coverage unverified regardless','folds':state['folds']}
        condition_result={'condition':condition,'primary_far':1.,'grades':estimates,'scales':scales_report,'nonestimable_fold_reasons':reasons};conditions.append(condition_result);primary=estimates['1.0'];row={'condition':condition,'eligible_matching_patients':primary['eligible_patients'],'common_anchors':primary['common_anchors_negative']+primary['common_anchors_positive'],'positive_common_anchors':primary['common_anchors_positive'],'negative_common_anchors':primary['common_anchors_negative'],'distinct_patients':primary['distinct_patients_in_common_triplets'],'valid_bootstrap_draws':primary['valid_joint_bootstrap_draws'],'interval_reason':primary['interval_reason']}
        for a,kind in enumerate(cfg['models']):
            for k,name in enumerate(['hard_accuracy','easy_hard_gap']):row[f'{kind}_{name}']=primary['metrics_B_C_D_E_hard_gap'][a][k];row[f'{kind}_{name}_CI_low']=primary['metric_CI_lower'][a][k];row[f'{kind}_{name}_CI_high']=primary['metric_CI_upper'][a][k]
        for a,name in enumerate(['D_minus_B','E_minus_C']):
            for k,measure in enumerate(['hard_accuracy','easy_hard_gap']):row[f'{name}_{measure}']=primary['contrast_D_minus_B_E_minus_C_hard_gap'][a][k];row[f'{name}_{measure}_CI_low']=primary['contrast_CI_lower'][a][k];row[f'{name}_{measure}_CI_high']=primary['contrast_CI_upper'][a][k]
        all_rows.append(row);(private/'house_tree_progress_aggregate.json').write_text(json.dumps(conditions,indent=2)+'\n')
    if not write_public:
        (private/'partial_house_tree_integration_PRIVATE.json').write_text(json.dumps({'folds':bootstrap_folds,'conditions':conditions,'partial_not_final':True},indent=2)+'\n')
        return 0
    out=P/'results/development/neural_house_tree_comparison.csv';pd.DataFrame(all_rows).to_csv(out,index=False)
    report={'amendment_commit':training_summary['amendment_commit'],'training':training_summary,'conditions':conditions,'incomplete_fits':missing,'native_source_hash':native_hash,'HouseTree_runtime_seconds':time.monotonic()-start,'coverage':'UNVERIFIED;pointwise exploratory intervals;implementation checks do not establish coverage','fold10_external_access':False,'hypothesis_tests':False}
    (P/'reports/neural_house_tree_execution.json').write_text(json.dumps(report,indent=2)+'\n')
    from .report import finalize
    finalize(P,private,cfg,report)
    return 0
