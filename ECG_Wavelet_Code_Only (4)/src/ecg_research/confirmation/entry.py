"""Locked confirmation interface. Phase9 permits synthetic inputs ONLY."""
from pathlib import Path
import json
import numpy as np
import yaml
from .lock import verify,load_logistic,CONDITIONS,sha
from .statistics import primary_family

class LockedEvaluationError(RuntimeError):pass

def score_bundle(P,manifest,key,features):
    b=load_logistic(P,manifest,key);x=np.asarray(features,float)
    if x.ndim!=2 or x.shape[1]!=b['model'].n_features_in_ or np.isinf(x).any():raise ValueError('Frozen feature layout/finite contract mismatch')
    return b['model'].predict_proba(b['scaler'].transform(b['imputer'].transform(x)))[:,list(b['model'].classes_).index(1)]

def synthetic_inputs(P,manifest):
    from ecg_research.preprocessing.pipeline import frozen_spec,calibrated_order,branches,age_group
    from ecg_research.development.core import feature_pair,target_labels,patient_weights
    spec=frozen_spec(P);fc=yaml.safe_load((P/'configs/features.yaml').read_text());dc=yaml.safe_load((P/'configs/decomposition.yaml').read_text());lc=yaml.safe_load((P/'configs/label_mapping_draft.yaml').read_text())
    N=32;t=np.arange(5000)/500;featuresD=[];featuresI=[];signals=[];peaks=[];labels=[];adult=[];patients=[]
    codes=['IMI','AFIB','CLBBB','CRBBB','LVH','1AVB'];ages=[45]*N;ages[0]=17;ages[1]=float('nan');ages[2]=300
    for i in range(N):
        # Explicit synthetic Gaussian pulses and sinusoidal baselines; no patient signal is read.
        sig=sum(np.exp(-.5*((t-r)/.015)**2) for r in np.arange(.7,9.5,.75+.01*(i%5)))+.03*np.sin(2*np.pi*1.3*t)
        raw=sig[:,None]*(np.arange(12)[None,:]*.05+.6+i*.003)+.02*np.sin(2*np.pi*50*t)[:,None]
        ordered=calibrated_order(raw,500,spec['config']['lead_order'],['mV']*12,spec['config']);x,_=branches(ordered,spec['config'],spec['fir']);d,di,r,m,c=feature_pair(x,fc,dc)
        text="{'NORM':100}" if i%7==0 else str({codes[i%6]:100})
        if i==7:text="{'LVH':50}"
        if i==8:text="{'AFIB':0}"
        if i==9:text='{}'
        labels.append(target_labels(text,lc));featuresD.append(d);featuresI.append(di);signals.append(x);peaks.append(r);adult.append(age_group(ages[i]).startswith('adult_'));patients.append(f'SYNTHETIC_{i//2:03d}')
    D=np.array(featuresD);DI=np.array(featuresI)
    D[-1]=np.nan;DI[-1]=np.nan # missing feature record retained, not a technical exclusion
    assert np.array_equal(np.isnan(D),np.isnan(DI))
    np.testing.assert_allclose(patient_weights(np.array(['SYNTHETIC_a','SYNTHETIC_a','SYNTHETIC_b'])),[.75,.75,1.5])
    return D,DI,np.array(labels),np.array(patients),np.array(adult),signals,peaks

def run(P,manifest_path,synthetic_only=False):
    P=Path(P).resolve()
    # Refuse clinical execution before reading any input/manifest artifact that could contain test data.
    if not synthetic_only:raise LockedEvaluationError('Phase10 not authorized;clinical/raw intake is not implemented. Fold10/external stay locked.')
    manifest=json.loads(Path(manifest_path).read_text());verification=verify(P,manifest,load_bundles=True)
    D,DI,Y,patients,adult,signals,peaks=synthetic_inputs(P,manifest)
    A=np.column_stack([score_bundle(P,manifest,x['reference'],D) for x in manifest['analysis_map']['primary']]);B=np.column_stack([score_bundle(P,manifest,x['alternative'],DI) for x in manifest['analysis_map']['primary']])
    rows=primary_family(Y,A,B,patients,CONDITIONS,np.ones(len(Y),bool),adult)
    assert len(rows)==6 and all(r['valid_draws']+r['invalid_draws']==10000 for r in rows)
    assert all(r['P_Holm']>=r['P_one_sided'] for r in rows)
    # Exercise every secondary selected readout on a synthetic row using the actual frozen control extractor.
    from ecg_research.development.secondary_core import control_features
    control,valid,reference,audit=control_features(signals[-2],peaks[-2],90000001,list(range(7001,7011)))
    np.testing.assert_allclose(reference[0],D[-2],atol=1e-12,rtol=1e-10,equal_nan=True);np.testing.assert_allclose(reference[1],DI[-2],atol=1e-12,rtol=1e-10,equal_nan=True)
    # Conventional toy columns follow the locked30field order; zeros mean synthetic values, not missing patient data.
    M=np.zeros(30);calls=0
    for c in CONDITIONS:
        k=manifest['analysis_map']['secondary_families'][c]
        for name in ['DM','DMI']:
            value=D[-2] if name=='DM' else DI[-2];assert score_bundle(P,manifest,k[name],np.r_[value,M][None]).shape==(1,);calls+=1
        for j,key in enumerate([k['weak_reference']]+k['phase']+k['noise']):
            assert valid[j] and score_bundle(P,manifest,key,control[j][None]).shape==(1,);calls+=1
    return {'synthetic_only':True,'clinical_records_read':0,'fold10_or_external_contents_read':False,'training_or_refitting':False,'manifest_sha256':sha(manifest_path),'manifest_resolution':verification,'primary_selected_readouts_exercised':12,'secondary_selected_readouts_exercised':calls,'synthetic_records':len(Y),'paired_feature_masks_verified':True,'training_patient_weight_formula_verified':True,'patient_cluster_draws_per_condition':10000,'primary_family_members':6,'Holm_family_preserved':True,'nonestimable_members_retained':True,'synthetic_condition_checks':[{'condition':r['condition'],'valid_draws':r['valid_draws'],'invalid_draws':r['invalid_draws'],'interval_available':r['interval_available'],'P1_on_nonestimable':r['interval_available'] or r['P_one_sided']==1.} for r in rows],'statistical_values':'No patient findings. Synthetic inference metrics deliberately not reported as study performance.'}
