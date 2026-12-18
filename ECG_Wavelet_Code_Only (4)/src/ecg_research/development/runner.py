"""Finite first-development workflow; private rows/models, six aggregate results only."""
from pathlib import Path
import csv,hashlib,io,json,os,platform,subprocess,time,datetime
import numpy as np,pandas as pd,scipy,sklearn,pywt,neurokit2 as nk,wfdb,yaml,joblib
from .core import CONDITIONS,target_labels,feature_pair,patient_weights,fit_preprocessing,fit_candidate,select_candidate
from ecg_research.preprocessing.pipeline import frozen_spec,sha256,calibrated_order,branches,TechnicalExclusion,age_group

def metadata_allowed(path):
    rows=[]
    with Path(path).open(newline='') as f:
        for r in csv.DictReader(f):
            fold=int(r['strat_fold'])
            if fold not in range(1,10):continue # Never parse fold10 labels or use its patient paths.
            rows.append({'ecg_id':int(r['ecg_id']),'patient_id':r['patient_id'],'fold':fold,'age_group':age_group(r['age']),'filename_hr':r['filename_hr'],'scp_codes':r['scp_codes']})
    d=pd.DataFrame(rows)
    if d.ecg_id.duplicated().any() or (d.groupby('patient_id').fold.nunique()>1).any():raise ValueError('Patient partition/record identity failure')
    return d.sort_values('ecg_id')

def run(project):
    P=Path(project).resolve();authorization=yaml.safe_load((P/'configs/first_development_execution.yaml').read_text());spec=frozen_spec(P)
    if spec['commit']!=authorization['expected_protocol_commit'] or authorization['permitted_folds']!=list(range(1,10)) or authorization['fold10_access']:raise ValueError('Execution authorization mismatch')
    def tagged(name):return yaml.safe_load(subprocess.check_output(['git','show',f"{spec['commit']}:configs/{name}"],cwd=P))
    cfg={'features':tagged('features.yaml'),'labels':tagged('label_mapping_draft.yaml'),'models':tagged('models.yaml'),'decomp':spec['decomposition']}
    helper='src/ecg_research/utils/protocol_contract.py'
    if (P/helper).read_bytes()!=subprocess.check_output(['git','show',f"{spec['commit']}:{helper}"],cwd=P):raise ValueError('Frozen numerical helper modified')
    env={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'pywt':pywt.__version__,'neurokit':nk.__version__,'wfdb':wfdb.__version__}
    source=Path(yaml.safe_load((P/'configs/datasets.local.yaml').read_text())['ptbxl']['root'])
    hashes={}
    for line in (source/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split(maxsplit=1);hashes[n.lstrip('*').removeprefix('./')]=h
    metadata_sha=sha256(source/'ptbxl_database.csv')
    if hashes['ptbxl_database.csv']!=metadata_sha:raise ValueError('Source metadata changed')
    code_sha=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('core.py').read_bytes()).hexdigest()
    key=hashlib.sha256((spec['spec_sha256']+metadata_sha+code_sha+json.dumps(env,sort_keys=True)).encode()).hexdigest()
    private=P/'reports/local/first_development_v1'/key[:20];private.mkdir(parents=True,exist_ok=True)
    for name in ['features','fold9','trials']:(private/name).mkdir(exist_ok=True)
    lock=private/'RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink();return run(P)
        raise RuntimeError('Existing first-development writer active')
    begin=time.monotonic()
    try:
        d=metadata_allowed(source/'ptbxl_database.csv');d=d.loc[d.age_group.str.startswith('adult_')].copy()
        training_info=json.loads((P/'reports/phase_3_processing.json').read_text());training_cache=P/'reports/local/phase_03'/training_info['pipeline_fingerprint'][:20]
        verification=json.loads((P/'reports/phase_3_verification.json').read_text())
        if training_info['protocol_commit']!=spec['commit'] or verification['metadata_index_sha256']!=metadata_sha or not verification['all_processed_outputs_and_source_pairs_verified']:raise ValueError('Training cache provenance not verified for this source/protocol')
        cached={}
        for line in (training_cache/'records_PRIVATE.jsonl').read_text().splitlines():
            if line.strip():r=json.loads(line);cached[r['ecg_id']]=r
        flow={'adult_metadata_records':len(d),'adult_train_records':int((d.fold<=8).sum()),'adult_fold9_records':int((d.fold==9).sum()),'reused_train_preprocessed':0,'fold9_preprocessed_new':0,'fold9_preprocessed_reused':0,'shared_technical_exclusions':{},'all_missing_feature_records':0,'detector_warning_records':0,'feature_reused':0,'feature_new':0,'roundtrip_max_abs_error':0.,'partition_max_abs_error':0.}
        ids=[];patients=[];folds=[];labels=[];D=[];DI=[];feature_hashes=[]
        journal=private/'records_PRIVATE.jsonl'
        with journal.open('a') as log:
            for k,row in enumerate(d.itertuples(index=False),1):
                rid=int(row.ecg_id);y=target_labels(row.scp_codes,cfg['labels'])
                if np.all(y==-2):
                    flow['shared_technical_exclusions']['invalid_or_empty_annotation']=flow['shared_technical_exclusions'].get('invalid_or_empty_annotation',0)+1;continue
                try:
                    if row.fold<=8:
                        record=cached.get(rid)
                        if record is None:raise ValueError('Missing audited development record')
                        if record['status']=='excluded':raise TechnicalExclusion(record['reason'])
                        q=training_cache/record['output_file']
                        if sha256(q)!=record['output_sha256']:raise ValueError('Training preprocessing cache hash mismatch')
                        source_output_hash=record['output_sha256'];flow['reused_train_preprocessed']+=1
                    else:
                        q=private/'fold9'/f'{rid}_PRIVATE.npz';receipt=q.with_suffix('.json')
                        if q.exists() and receipt.exists():
                            rr=json.loads(receipt.read_text())
                            if sha256(q)!=rr['output_sha256']:raise ValueError('Fold9 cache integrity mismatch')
                            source_output_hash=rr['output_sha256'];flow['fold9_preprocessed_reused']+=1
                        else:
                            base=source/row.filename_hr
                            for suffix in ['.hea','.dat']:
                                if not (source/(row.filename_hr+suffix)).is_file():raise TechnicalExclusion('missing_waveform_pair')
                                if sha256(source/(row.filename_hr+suffix))!=hashes.get(row.filename_hr+suffix):raise ValueError('Fold9 source integrity mismatch')
                            r=wfdb.read_record(base,layout='uniform',kind='physical');m=r.metadata
                            if any(v.adc_gain is None or not np.isfinite(v.adc_gain) or v.adc_gain<=0 for v in m.signals):raise TechnicalExclusion('invalid_voltage_calibration')
                            raw=calibrated_order(r.signals.values,m.fs,[v.name for v in m.signals],[v.units for v in m.signals],spec['config'])
                            x,_=branches(raw,spec['config'],spec['fir'])
                            tmp=q.with_name(q.name+'.partial')
                            with tmp.open('wb') as f:np.savez_compressed(f,primary_mv=x,fs_hz=np.array(400),protocol_commit=np.array(spec['commit']))
                            tmp.rename(q);source_output_hash=sha256(q);receipt.write_text(json.dumps({'output_sha256':source_output_hash,'protocol_commit':spec['commit']})+'\n');flow['fold9_preprocessed_new']+=1
                    fq=private/'features'/f'{rid}_PRIVATE.npz'
                    if fq.exists():
                        with np.load(fq,allow_pickle=False) as z:
                            if str(z['source_output_sha256'])!=source_output_hash:raise ValueError('Feature cache source mismatch')
                            fd=z['D'];fi=z['DI'];checks=json.loads(str(z['checks']))
                        flow['feature_reused']+=1
                    else:
                        with np.load(q,allow_pickle=False) as z:x=z['primary_mv']
                        fd,fi,rpeaks,masks,checks=feature_pair(x,cfg['features'],cfg['decomp'])
                        tmp=fq.with_name(fq.name+'.partial')
                        with tmp.open('wb') as f:np.savez_compressed(f,D=fd,DI=fi,rpeaks=rpeaks,shared_masks=masks,source_output_sha256=np.array(source_output_hash),checks=np.array(json.dumps(checks)))
                        tmp.rename(fq);flow['feature_new']+=1
                    if fd.shape!=(240,) or fi.shape!=(240,) or not np.array_equal(np.isnan(fd),np.isnan(fi)):raise ValueError('Cached paired features invalid')
                    flow['all_missing_feature_records']+=int(checks['all_missing']);flow['detector_warning_records']+=int(checks['detector_warning_count']>0)
                    for stat in ['roundtrip_max_abs_error','partition_max_abs_error']:flow[stat]=max(flow[stat],checks[stat])
                    ids.append(rid);patients.append(row.patient_id);folds.append(row.fold);labels.append(y);D.append(fd);DI.append(fi);feature_hashes.append(sha256(fq))
                    log.write(json.dumps({'ecg_id':rid,'patient_id':row.patient_id,'fold':row.fold,'feature_file':fq.name,'feature_sha256':feature_hashes[-1],'labels':y.tolist(),'checks':checks})+'\n');log.flush()
                except TechnicalExclusion as exc:
                    reason=str(exc);flow['shared_technical_exclusions'][reason]=flow['shared_technical_exclusions'].get(reason,0)+1
                    log.write(json.dumps({'ecg_id':rid,'fold':row.fold,'status':'excluded','reason':reason})+'\n');log.flush()
                if k%500==0 or k==len(d):
                    progress={'stage':'features','seen':k,'input':len(d),'paired_features':len(ids),'elapsed_seconds':time.monotonic()-begin};(private/'progress.json').write_text(json.dumps(progress));print(json.dumps(progress),flush=True)
        X={'D':np.stack(D),'DI':np.stack(DI)};Y=np.stack(labels);fold=np.asarray(folds);patient=np.asarray(patients)
        if set(patient[fold<=8])&set(patient[fold==9]):raise ValueError('Train-selection patient leakage')
        feature_identity=hashlib.sha256((''.join(feature_hashes)+Y.tobytes().hex()).encode()).hexdigest()
        np.savez_compressed(private/'matrix_PRIVATE.npz',D=X['D'],DI=X['DI'],labels=Y,fold=fold,patient=patient,ecg_id=np.asarray(ids))
        results=[];selection=[];undefined={};completed=0;reused=0
        for j,condition in enumerate(CONDITIONS):
            eligible=Y[:,j]>=0;train=eligible&(fold<=8);validation=eligible&(fold==9);yt=Y[train,j];yv=Y[validation,j];pt=patient[train];pv=patient[validation]
            row={'condition':condition,'eligible fold-9 ECGs':int(validation.sum()),'eligible patients':len(np.unique(pv)),'positive patients':len(np.unique(pv[yv==1])),'AUROC(D)':np.nan,'AUROC(D+I)':np.nan,'paired ΔAUROC':np.nan}
            if len(np.unique(yt))<2 or len(np.unique(yv))<2:
                undefined[condition]='Training or fold9 endpoint lacks two classes';results.append(row);continue
            weights=patient_weights(pt)
            if not np.isclose(weights.sum(),len(weights)):raise ValueError('Patient weight normalization failed')
            per_patient={p:weights[pt==p].sum() for p in np.unique(pt)}
            if np.ptp(list(per_patient.values()))>1e-8:raise ValueError('Patient contributions unequal')
            for representation in ['D','DI']:
                a,b,imputer,scaler=fit_preprocessing(X[representation][train],X[representation][validation],weights)
                candidates=[]
                for C in cfg['models']['C_grid']:
                    file=private/'trials'/f'{condition}_{representation}_C{C:g}.joblib'
                    if file.exists():
                        saved=joblib.load(file)
                        if saved['feature_identity']!=feature_identity:raise ValueError('Trial cache feature mismatch')
                        detail=saved['result'];reused+=1
                    else:
                        t=time.monotonic();model,score,detail=fit_candidate(a,yt,b,yv,weights,C,cfg['models']);detail['runtime_seconds']=time.monotonic()-t
                        saved={'model':model,'imputer':imputer,'scaler':scaler,'fold9_predictions':score,'result':detail,'feature_identity':feature_identity,'condition':condition,'representation':representation}
                        temp=file.with_name(file.name+'.partial');joblib.dump(saved,temp);temp.rename(file);completed+=1
                    candidates.append(detail);print(json.dumps({'stage':'logistic','condition':condition,'representation':representation,'C':float(C),'converged':detail['converged'],'iterations':detail['iterations'],'completed_new':completed,'reused':reused}),flush=True)
                choice=select_candidate(candidates)
                if choice is None:undefined[f'{condition}_{representation}']='No converged candidate in frozen C grid';continue
                metric='AUROC(D)' if representation=='D' else 'AUROC(D+I)';row[metric]=choice['auc'];selection.append({'condition':condition,'representation':representation,'selected_C':choice['C'],'train_ECGs':int(train.sum()),'train_patients':len(np.unique(pt)),'fold9_ECGs':int(validation.sum()),'all_missing_train_records':int(np.isnan(X[representation][train]).all(axis=1).sum()),'all_missing_fold9_records':int(np.isnan(X[representation][validation]).all(axis=1).sum()),'trials':candidates})
            row['paired ΔAUROC']=row['AUROC(D+I)']-row['AUROC(D)'];results.append(row)
        public=P/'results/development/primary_comparison.csv';public.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(results).to_csv(public,index=False)
        summary={'protocol_tag':'protocol-v1','protocol_commit':spec['commit'],'implementation_code_sha256':code_sha,'cache_key':key,'source_metadata_sha256':metadata_sha,'flow':flow,'paired_feature_records':len(ids),'train_selection_patient_overlap':0,'feature_count':240,'conditions':CONDITIONS,'new_logistic_fits':completed,'reused_logistic_fits':reused,'selection':selection,'undefined':undefined,'all_Cs_completed_per_representation':7,'fold9_used_for_C_selection_and_reporting':True,'bootstrap_or_confirmatory_tests_run':False,'fold10_labels_parsed':False,'fold10_or_external_waveforms_opened':False,'neural_models_trained':False,'elapsed_seconds':time.monotonic()-begin,'software':env,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (private/'summary_aggregate.json').write_text(json.dumps(summary,indent=2)+'\n');(P/'reports/first_development_execution.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({'stage':'complete','conditions':6,'table':'results/development/primary_comparison.csv','new_fits':completed,'reused_fits':reused,'elapsed_seconds':summary['elapsed_seconds']}),flush=True)
        return 0
    finally:lock.unlink(missing_ok=True)
