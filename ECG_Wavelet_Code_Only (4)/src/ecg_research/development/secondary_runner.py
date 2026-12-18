"""Bounded, resumable secondary development comparison; no locked-data reader."""
from pathlib import Path
import csv,json,hashlib,subprocess,time,os,datetime
import numpy as np,pandas as pd,yaml,joblib
from sklearn.metrics import roc_auc_score
from .core import CONDITIONS,patient_weights,fit_preprocessing,fit_candidate,select_candidate
from .secondary_core import control_features
from ecg_research.preprocessing.pipeline import sha256

COMMIT='f69ce46886e5d653c870635f27add20bf2e1e41c'

def measurements(root,ids,cfg):
    q=root/'features/unig_features.csv';manifest={}
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split(maxsplit=1);manifest[n.lstrip('*').removeprefix('./')]=h
    digest=sha256(q)
    if digest!=manifest['features/unig_features.csv']:raise ValueError('Uni-G official checksum failure')
    names=list(cfg['global_measurements'])+[f'{w}_{lead}' for w in cfg['lead_measurements'] for lead in cfg['lead_order']]
    pos={int(r):k for k,r in enumerate(ids)};out=np.full((len(ids),30),np.nan);seen=set();present=0
    with q.open(newline='') as f:
        reader=csv.DictReader(f);header=reader.fieldnames
        if len(header)!=len(set(header)) or 'ecg_id' not in header:raise ValueError('Uni-G header invalid')
        for row in reader:
            rid=int(row['ecg_id'])
            if rid not in pos:continue # No locked measurement values parsed.
            if rid in seen:raise ValueError('Duplicate eligible Uni-G record')
            seen.add(rid);present+=1
            for j,name in enumerate(names):
                value=row.get(name,'')
                try:v=float(value)
                except (ValueError,TypeError):continue
                if np.isfinite(v):out[pos[rid],j]=v
    return out,{'source_sha256':digest,'fields':names,'records_present':present,'absent_rows':len(ids)-present,'missing_per_field':np.isnan(out).sum(axis=0).tolist(),'finite_values_not_envelope_filtered':True}

def extract_one(args):
    rid,ff,old,private,traincache,record,seeds,expectedD,expectedDI=args
    fq=old/'features'/f'{rid}_PRIVATE.npz';src=private/'features'/f'{rid}_PRIVATE.npz'
    with np.load(fq,allow_pickle=False) as z:peaks=z['rpeaks'];sourcehash=str(z['source_output_sha256'])
    reused=src.exists()
    if reused:
        with np.load(src,allow_pickle=False) as z:
            if str(z['source_sha256'])!=sourcehash:raise ValueError('Secondary cache provenance failure')
            f=z['features'];v=z['valid'];pa=z['powers'];er=float(z['rms_error']);es=float(z['spectral_error'])
    else:
        q=traincache/record['output_file'] if ff<=8 else old/'fold9'/f'{rid}_PRIVATE.npz'
        if sha256(q)!=sourcehash:raise ValueError('Preprocessed waveform integrity failure')
        with np.load(q,allow_pickle=False) as z:x=z['primary_mv']
        f,v,reference,audit=control_features(x,peaks,rid,seeds)
        if not np.allclose(reference[0],expectedD,rtol=1e-10,atol=1e-12,equal_nan=True) or not np.allclose(reference[1],expectedDI,rtol=1e-10,atol=1e-12,equal_nan=True):raise ValueError('Primary feature reconstruction mismatch')
        if not np.array_equal(np.isnan(f[v]),np.broadcast_to(np.isnan(expectedDI),f[v].shape)):raise ValueError('Control masks/missingness differ')
        pa=audit['powers'];er=audit['rms_max_abs_error'];es=audit['phase_spectrum_relative_error']
        if er>1e-10 or es>1e-10:raise ValueError('RMS/spectral contract failure')
        temp=src.with_name(src.name+'.partial')
        with temp.open('wb') as out:np.savez_compressed(out,features=f,valid=v,powers=pa,rms_error=er,spectral_error=es,source_sha256=np.array(sourcehash))
        temp.rename(src)
    return f,v,pa,er,es,reused

def run(project):
    P=Path(project).resolve();start=time.monotonic()
    if subprocess.check_output(['git','rev-parse','protocol-v1^{}'],cwd=P,text=True).strip()!=COMMIT:raise ValueError('Tag changed')
    def tagged(name):
        data=subprocess.check_output(['git','show',f'protocol-v1:{name}'],cwd=P)
        if (P/name).read_bytes()!=data:raise ValueError('Frozen scientific file changed: '+name)
        return yaml.safe_load(data) if name.endswith('.yaml') else data
    modelcfg=tagged('configs/models.yaml');surrogates=tagged('configs/surrogates.yaml');mcfg=tagged('configs/conventional_measurements_draft.yaml')
    for name in ['docs/protocol.md','configs/features.yaml','configs/preprocessing.yaml','configs/decomposition.yaml','configs/label_mapping_draft.yaml','configs/statistics.yaml','src/ecg_research/utils/protocol_contract.py']:tagged(name)
    first=json.loads((P/'reports/first_development_execution.json').read_text());verified=json.loads((P/'reports/first_development_verification.json').read_text())
    if first['protocol_commit']!=COMMIT or not verified['paired_patient_separation_passed']:raise ValueError('Primary provenance invalid')
    old=P/'reports/local/first_development_v1'/first['cache_key'][:20]
    codehash=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('secondary_core.py').read_bytes()).hexdigest()
    key=hashlib.sha256((first['cache_key']+codehash+json.dumps(surrogates,sort_keys=True)).encode()).hexdigest()
    private=P/'reports/local/secondary_development_v1'/key[:20];private.mkdir(parents=True,exist_ok=True)
    for part in ['features','trials']:(private/part).mkdir(exist_ok=True)
    lock=private/'RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink();return run(P)
        raise RuntimeError('Secondary runner already active')
    try:
        matrix=old/'matrix_PRIVATE.npz';matrixhash=sha256(matrix)
        with np.load(matrix,allow_pickle=False) as z:ids=z['ecg_id'];patient=z['patient'];fold=z['fold'];Y=z['labels'];D=z['D'];DI=z['DI']
        if not np.isin(fold,range(1,10)).all() or set(patient[fold<=8])&set(patient[fold==9]) or len(set(ids))!=len(ids):raise ValueError('Partition failure')
        local=yaml.safe_load((P/'configs/datasets.local.yaml').read_text());plus=Path(local['ptbxl_plus']['root']);M,maudit=measurements(plus,ids,mcfg)
        traininfo=json.loads((P/'reports/phase_3_processing.json').read_text());traincache=P/'reports/local/phase_03'/traininfo['pipeline_fingerprint'][:20]
        records={}
        for line in (traincache/'records_PRIVATE.jsonl').read_text().splitlines():
            if line.strip():r=json.loads(line);records[r['ecg_id']]=r
        K=1+2*surrogates['draws'];F=np.empty((len(ids),K,240));valid=np.empty((len(ids),K),bool)
        powers=np.zeros((K,7));maxrms=0.;maxspectral=0.;reusedfeatures=0;newfeatures=0
        from concurrent.futures import ProcessPoolExecutor
        # Four bounded CPU workers; no parallel model fitting or accelerator jobs.
        with ProcessPoolExecutor(max_workers=4) as pool:
            for begin in range(0,len(ids),32):
                tasks=[(int(ids[k]),int(fold[k]),old,private,traincache,records.get(int(ids[k])),surrogates['seeds'],D[k],DI[k]) for k in range(begin,min(begin+32,len(ids)))]
                for k,result in enumerate(pool.map(extract_one,tasks),begin):
                    f,v,pa,er,es,reused=result
                    F[k]=f;valid[k]=v;powers+=pa;maxrms=max(maxrms,er);maxspectral=max(maxspectral,es)
                    reusedfeatures+=int(reused);newfeatures+=int(not reused)
                if begin%256==0 or begin+32>=len(ids):print(json.dumps({'stage':'secondary_features','done':min(begin+32,len(ids)),'total':len(ids),'elapsed_seconds':time.monotonic()-start}),flush=True)
        np.savez_compressed(private/'matrix_PRIVATE.npz',F=F,valid=valid,M=M)
        identity=hashlib.sha256((matrixhash+maudit['source_sha256']+key).encode()).hexdigest();fitcounts={'new':0,'reused':0,'primary_DI_reused':0};selections=[];reasons={};replay_checks=[]
        def fit(name,X,eligible,j):
            condition=CONDITIONS[j];tr=eligible&(fold<=8);va=eligible&(fold==9)
            if len(np.unique(Y[tr,j]))<2 or len(np.unique(Y[va,j]))<2:return np.nan,'Training or selection lacks two classes'
            # Reuse the actual primary selected model when exactly the same records/features apply.
            if name=='DI' and np.array_equal(eligible,Y[:,j]>=0):
                oldsel=next(s for s in first['selection'] if s['condition']==condition and s['representation']=='DI');C=oldsel['selected_C'];bundle=joblib.load(old/'trials'/f'{condition}_DI_C{C:g}.joblib')
                score=bundle['model'].predict_proba(bundle['scaler'].transform(bundle['imputer'].transform(X[va])))[:,1]
                if not np.array_equal(score,bundle['fold9_predictions']):raise ValueError('Primary reused predictions do not replay')
                fitcounts['primary_DI_reused']+=1;selections.append({'condition':condition,'representation':name,'reuse_primary':True,'selected_C':C,'auc':float(roc_auc_score(Y[va,j],score))});return float(roc_auc_score(Y[va,j],score)),None
            maskhash=hashlib.sha256(eligible.tobytes()).hexdigest()[:12];stem=f'{condition}_{name}_{maskhash}'
            weights=patient_weights(patient[tr]);a,b,imputer,scaler=fit_preprocessing(X[tr],X[va],weights);trials=[]
            for C in modelcfg['C_grid']:
                q=private/'trials'/f'{stem}_C{C:g}.joblib'
                if q.exists():
                    saved=joblib.load(q)
                    if saved['identity']!=identity:raise ValueError('Trial identity changed')
                    fitcounts['reused']+=1
                else:
                    model,score,detail=fit_candidate(a,Y[tr,j],b,Y[va,j],weights,C,modelcfg)
                    saved={'model':model,'imputer':imputer,'scaler':scaler,'result':detail,'fold9_predictions':score,'identity':identity};tmp=q.with_name(q.name+'.partial');joblib.dump(saved,tmp);tmp.rename(q);fitcounts['new']+=1
                trials.append(saved['result'])
            chosen=select_candidate(trials)
            if chosen is None:return np.nan,'No converged candidate in frozen grid'
            q=private/'trials'/f"{stem}_C{chosen['C']:g}.joblib";saved=joblib.load(q)
            replay=saved['model'].predict_proba(saved['scaler'].transform(saved['imputer'].transform(X[va])))[:,1]
            if not np.array_equal(replay,saved['fold9_predictions']) or not np.isclose(roc_auc_score(Y[va,j],replay),chosen['auc'],atol=1e-14,rtol=0):raise ValueError('Selected prediction replay/AUROC failed')
            selections.append({'condition':condition,'representation':name,'reuse_primary':False,'selected_C':chosen['C'],'auc':chosen['auc'],'train_ECGs':int(tr.sum()),'fold9_ECGs':int(va.sum()),'trials':trials})
            replay_checks.append(True);print(json.dumps({'stage':'selected_representation','condition':condition,'representation':name,'new_fits':fitcounts['new'],'reused_fits':fitcounts['reused'],'elapsed_seconds':time.monotonic()-start}),flush=True)
            return chosen['auc'],None
        output=[];details=[]
        for j,condition in enumerate(CONDITIONS):
            row={'condition':condition};base=Y[:,j]>=0
            sets={'weak':base&valid[:,0],'conventional':base,'phase':base&valid[:,1:11].all(axis=1),'noise':base&valid[:,11:21].all(axis=1)}
            reference_cache={}
            for contrast,eligible in sets.items():
                va=eligible&(fold==9);tr=eligible&(fold<=8);maskkey=eligible.tobytes()
                counts={'condition':condition,'contrast':contrast,'eligible_fold9_ECGs':int(va.sum()),'eligible_patients':len(np.unique(patient[va])),'positive_patients':len(np.unique(patient[va&(Y[:,j]==1)])),'eligible_training_ECGs':int(tr.sum()),'eligible_training_patients':len(np.unique(patient[tr])),'positive_training_patients':len(np.unique(patient[tr&(Y[:,j]==1)])),'comparator_nonestimable_records':int((base&~eligible).sum())}
                if contrast=='conventional':
                    reference,reason1=fit('DMI',np.column_stack([DI,M]),eligible,j);comparison,reason2=fit('DM',np.column_stack([D,M]),eligible,j);draws=[comparison]
                else:
                    if maskkey not in reference_cache:reference_cache[maskkey]=fit('DI',DI,eligible,j)
                    reference,reason1=reference_cache[maskkey]
                    indices=[0] if contrast=='weak' else (list(range(1,11)) if contrast=='phase' else list(range(11,21)))
                    draws=[];errors=[]
                    for n in indices:
                        value,why=fit(f'control_{n:02d}',F[:,n],eligible,j);draws.append(value)
                        if why:errors.append(why)
                    comparison=float(np.mean(draws));reason2='; '.join(sorted(set(errors))) or None
                delta=reference-comparison;row[f'delta_{contrast}']=delta
                for keyname in ['eligible_fold9_ECGs','eligible_patients','positive_patients']:row[f'{contrast}_{keyname}']=counts[keyname]
                why='; '.join(v for v in [reason1,reason2] if v) or ''
                counts.update(reference_AUROC=reference,comparator_AUROC=comparison,draw_AUROCs=draws,paired_delta=delta,nonestimable_reason=why);details.append(counts)
                if why:reasons[f'{condition}_{contrast}']=why
            output.append(row)
        public=P/'results/development/secondary_comparison.csv';pd.DataFrame(output).to_csv(public,index=False)
        summary={'protocol_tag':'protocol-v1','protocol_commit':COMMIT,'cache_key':key,'code_sha256':codehash,'primary_matrix_sha256':matrixhash,'fits':fitcounts,'selections':selections,'comparisons':details,'undefined':reasons,'measurement_audit':maudit,'feature_records':len(ids),'feature_new':newfeatures,'feature_reused':reusedfeatures,'RMS_max_abs_error':maxrms,'phase_spectrum_relative_error':maxspectral,'power_columns':['target_full','target_valid','raw_full','raw_valid','matched_full','matched_valid','twice_D_total_component_cross_term_valid'],'power_sums_by_control':powers.tolist(),'all_selected_readouts_replayed':all(replay_checks),'fold10_external_access':False,'inferential_testing':False,'elapsed_seconds':time.monotonic()-start,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (private/'aggregate_summary.json').write_text(json.dumps(summary,indent=2)+'\n');(P/'reports/secondary_development_execution.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({'stage':'complete','new_fits':fitcounts['new'],'elapsed_seconds':summary['elapsed_seconds']}),flush=True)
    finally:lock.unlink(missing_ok=True)
