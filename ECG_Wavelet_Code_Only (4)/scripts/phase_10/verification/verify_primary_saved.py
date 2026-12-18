#!/usr/bin/env python3
"""Independent verification of the single locked primary run from saved artifacts.
No fitting,alternative analyses,new seeds or source-waveform rereads.
"""
from pathlib import Path
import hashlib,json,datetime
import numpy as np
from sklearn.metrics import roc_auc_score
import joblib,yaml
from ecg_research.confirmation.lock import sha,CONDITIONS,resolve
from ecg_research.confirmation.primary_lock import verify_primary
from ecg_research.confirmation.primary_intake import index_rows,atomic_json
from ecg_research.development.core import target_labels
P=Path(__file__).resolve().parents[3];MP=P/'reports/local/phase_09_primary_first_v1/model_lock.json'
EXPECTED='95bd5b25ccfda4a2d0b57bcf2f9e4b2ecc1bf9aaa98b79aaedaf386ad934e8da'

def auc_function(y,p):
    """Independent Mann–Whitney calculation using negative-score searches and half ties."""
    y=np.asarray(y);p=np.asarray(p);positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0)
    negative=negative[np.argsort(p[negative],kind='stable')]
    left=np.searchsorted(p[negative],p[positive],side='left');right=np.searchsorted(p[negative],p[positive],side='right')
    def calculate(weights):
        wp=weights[positive];wn=weights[negative];den=wp.sum()*wn.sum()
        if not den:return np.nan
        cum=np.r_[0,np.cumsum(wn)];wins=cum[left]+.5*(cum[right]-cum[left])
        return float(np.sum(wp*wins)/den)
    return calculate

def main():
    if sha(MP)!=EXPECTED:raise ValueError('Authorized manifest mismatch')
    m=json.loads(MP.read_text());verify_primary(P,m);identity=sha(MP);private=P/'reports/local/phase_10_primary_v1'/identity[:20]
    completed=json.loads((private/'complete_PRIVATE.json').read_text());aggregate=P/completed['aggregate_report'];report=json.loads(aggregate.read_text())
    if completed['prediction_sha256']!=sha(private/'predictions_PRIVATE.npz'):raise ValueError('Saved prediction integrity mismatch')
    if [r['condition'] for r in report['results']]!=CONDITIONS:raise ValueError('Dropped or reordered primary hypothesis')
    with np.load(private/'predictions_PRIVATE.npz',allow_pickle=False) as z:A=z['reference'];B=z['alternative'];Y=z['labels'];patient=z['patient'];ids=z['ecg_id']
    if len(set(ids))!=len(ids) or Y.shape!=A.shape or A.shape!=B.shape or len(ids)!=report['flow']['processed_records']:raise ValueError('Record/prediction alignment mismatch')
    with np.load(resolve(P,m['development_cache']),allow_pickle=False) as z:devp=z['patient'];devid=z['ecg_id']
    if set(patient)&set(devp) or set(ids)&set(devid):raise ValueError('Patient/ECG partition overlap')
    # Metadata-only accounting and label/ID alignment,not a new subgroup analysis.
    cfg=yaml.safe_load(resolve(P,m['local_dataset_locator']).read_text());source=Path(cfg['ptbxl']['root']);index=index_rows(source/'ptbxl_database.csv',m['source_index_sha256'],10);byid={r['ecg_id']:r for r in index};lc=yaml.safe_load((P/'configs/label_mapping_draft.yaml').read_text())
    for k,rid in enumerate(ids):
        r=byid[int(rid)]
        if r['patient']!=patient[k] or not r['age_group'].startswith('adult_') or not np.array_equal(target_labels(r['scp_codes'],lc),Y[k]):raise ValueError('Source ID/age/label alignment mismatch')
    age_counts={key:sum(r['age_group']==key for r in index) for key in ['adult_unmasked','adult_masked90plus','under18','unknown']}
    valid_annotations=sum(r['age_group'].startswith('adult_') and not (target_labels(r['scp_codes'],lc)==-2).all() for r in index)
    if len(index)!=report['flow']['indexed_fold10_records'] or age_counts['adult_unmasked']+age_counts['adult_masked90plus']!=report['flow']['adult_records'] or valid_annotations!=report['flow']['records_with_valid_annotation']:raise ValueError('Input flow mismatch')
    D=[];DI=[]
    for rid in ids:
        f=private/'features_PRIVATE'/f'{rid}_PRIVATE.npz';receipt=json.loads(f.with_suffix('.json').read_text())
        if sha(f)!=receipt['feature_sha256'] or receipt['identity']!=identity:raise ValueError('Feature cache integrity mismatch')
        with np.load(f,allow_pickle=False) as z:D.append(z['D']);DI.append(z['DI'])
    D=np.asarray(D);DI=np.asarray(DI)
    if not np.array_equal(np.isnan(D),np.isnan(DI)) or np.isnan(D).all(axis=1).sum()!=report['flow']['allmissing_feature_records']:raise ValueError('Paired feature/missingness accounting mismatch')
    probability_error=0.;auc_error=0.;ci_error=0.;p_error=0.;rows=[];private_boot={}
    for j,condition in enumerate(CONDITIONS):
        known=Y[:,j]>=0;y=Y[known,j];p=patient[known];r=report['results'][j];a=A[known,j];b=B[known,j]
        count=(int(known.sum()),len(np.unique(p)),len(np.unique(p[y==1])))
        if count!=(r['ECGs'],r['patients'],r['positive_patients']):raise ValueError('Endpoint denominator mismatch')
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite paired predictions')
        for rep,x,expected in [('D',D[known],a),('DI',DI[known],b)]:
            # Direct replay without calling the production scoring helper.
            bundle=joblib.load(resolve(P,m['artifacts'][f'primary/{condition}/{rep}']))
            new=bundle['model'].predict_proba(bundle['scaler'].transform(bundle['imputer'].transform(x)))[:,list(bundle['model'].classes_).index(1)]
            error=float(np.max(abs(new-expected))) if len(new) else 0.;probability_error=max(probability_error,error)
            if error>1e-14:raise ValueError('Selected-pipeline prediction replay mismatch')
        f0=auc_function(y,a);f1=auc_function(y,b);point0=f0(np.ones(len(y)));point1=f1(np.ones(len(y)));delta=point1-point0
        for point,stored,score in [(point0,r['reference_AUROC'],a),(point1,r['alternative_AUROC'],b)]:
            if np.isfinite(point):
                e=max(abs(point-stored),abs(point-roc_auc_score(y,score)));auc_error=max(auc_error,e)
                if e>1e-14:raise ValueError('Independent AUROC mismatch')
            elif stored is not None:raise ValueError('Undefined point handling mismatch')
        unique,inverse=np.unique(p,return_inverse=True);rng=np.random.default_rng(314159);values=[];invalid=0;drawhash=hashlib.sha256()
        for _ in range(10000):
            draw=rng.integers(0,len(unique),size=len(unique)) if len(unique) else np.array([],int)
            mult=np.bincount(draw,minlength=len(unique));drawhash.update(mult.astype('<i8').tobytes());w=mult[inverse]
            value=f1(w)-f0(w)
            if np.isfinite(value):values.append(value)
            else:invalid+=1
        values=np.asarray(values);private_boot[condition]=values;available=np.isfinite(delta) and len(values)>=9500
        ci=np.percentile(values,[2.5,97.5]) if available else None
        pv=(1+int(np.sum(values-delta>=delta)))/(len(values)+1) if available else 1.
        if (len(values),invalid)!=(r['valid_draws'],r['invalid_draws']):raise ValueError('Original patient-draw support mismatch')
        if np.isfinite(delta) and abs(delta-r['delta'])>1e-14:raise ValueError('Delta mismatch')
        if not np.isfinite(delta) and r['delta'] is not None:raise ValueError('Undefined delta mismatch')
        if ci is not None:
            e=float(np.max(abs(ci-r['CI95'])));ci_error=max(ci_error,e)
            if e>1e-14:raise ValueError('Confidence interval mismatch')
        elif r['CI95'] is not None:raise ValueError('Unavailable interval rule mismatch')
        p_error=max(p_error,abs(pv-r['P_one_sided']))
        if pv!=r['P_one_sided']:raise ValueError('Frozen null-centered test mismatch')
        rows.append({'condition':condition,'point_and_prediction_replay':'PASS','counts':'PASS','original10000draws_reproduced':True,'draw_stream_sha256':drawhash.hexdigest(),'valid_draws':len(values),'invalid_draws':invalid,'CI_and_rawP':'PASS','nonestimable_retained':True})
    # Independent literal Holm step-down implementation,including allP1members.
    raw=[r['P_one_sided'] for r in report['results']];order=sorted(range(6),key=lambda k:(raw[k],k));adjusted=[None]*6;running=0.
    for rank,k in enumerate(order):running=max(running,(6-rank)*raw[k]);adjusted[k]=min(1.,running)
    for r,q in zip(report['results'],adjusted):
        if abs(r['P_Holm']-q)>1e-15 or r['success']!=(r['delta'] is not None and r['delta']>0 and q<.05):raise ValueError('Six-member Holm or success-rule mismatch')
    original=json.loads((P/'reports/local/post_training_audit_v1/source_hashes_PRIVATE.json').read_text())
    if not all(sha(P/k)==v for k,v in original.items()):raise ValueError('Historical artifact changed')
    if sha(P/'reports/local/phase_09/model_lock.json')!=m['parent_manifest']['sha256']:raise ValueError('Original parent manifest changed')
    reg=json.loads((P/'reports/phase_9_primary_first_v1/staging_register.json').read_text());deferred=[x for x in reg['entries'] if not x['id'].startswith('PRIMARY_')]
    if len(deferred)!=144 or any(x['disposition']!='COMMITTED' for x in deferred):raise ValueError('Deferred register changed')
    with (private/'verification_bootstrap_PRIVATE.npz').open('wb') as f:np.savez_compressed(f,**private_boot)
    verification={'status':'PASS','manifest_sha256':identity,'locked_result_sha256':sha(aggregate),'saved_prediction_sha256':sha(private/'predictions_PRIVATE.npz'),'conditions':rows,'maximum_prediction_replay_error':probability_error,'maximum_AUROC_error':auc_error,'maximum_CI_error':ci_error,'maximum_rawP_error':p_error,'Holm_family_size':6,'Holm_reproduced':True,'nonestimable_rule_preserved':True,'source_patient_and_label_alignment':'PASS','age_eligibility_counts':age_counts,'processed_masked90plus_ECGs':sum(byid[int(v)]['age_group']=='adult_masked90plus' for v in ids),'patient_partition_overlap':0,'new_model_fits':0,'new_sensitivity_or_deferred_analysis':False,'external_data_access':False,'deferred_COMMITTED':144,'staging_register_unchanged':True,'historical_artifacts_unchanged':len(original),'verification_scope':'Numerical reproduction of the same frozen predictions and original10000draw streams;not a second analysis or new seed','verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    atomic_json(P/'reports/phase_10_primary_verification.json',verification)
    print(json.dumps({'status':'PASS','primary_conditions':6,'maximum_prediction_error':probability_error,'maximum_AUROC_error':auc_error,'maximum_CI_error':ci_error,'maximum_rawP_error':p_error,'historical_artifacts_unchanged':len(original),'deferred_COMMITTED':144}))
if __name__=='__main__':main()
