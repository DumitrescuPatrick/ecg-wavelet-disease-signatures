"""Frozen primary feature/model primitives. No locked-data access."""
import ast,warnings
import numpy as np
import pywt,neurokit2 as nk
from scipy.signal import butter,sosfiltfilt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from ecg_research.utils.protocol_contract import interior_mask,rank_masks,features,beat_masks
CONDITIONS=['MI_pattern','AF','LBBB','RBBB','LVH','first_degree_AVB']

def target_labels(text,cfg):
    try:
        codes=ast.literal_eval(text)
        if not isinstance(codes,dict) or not codes:return np.full(6,-2,dtype=int)
        if any(not isinstance(k,str) or not np.isfinite(float(v)) or not 0<=float(v)<=100 for k,v in codes.items()):return np.full(6,-2,dtype=int)
    except (ValueError,SyntaxError,TypeError):return np.full(6,-2,dtype=int)
    out=[]
    for condition in CONDITIONS:
        present=[float(codes[k]) for k in cfg['target_codes'][condition] if k in codes]
        if condition=='AF':out.append(1 if present else 0)
        elif present:out.append(1 if max(present)==100 else -1)
        else:out.append(-1 if any(k in codes for k in cfg['not_equivalent_alternatives'].get(condition,[])) else 0)
    return np.array(out,dtype=int)

def shared_rpeaks(x,feature_cfg):
    if nk.__version__!='0.3.0':raise RuntimeError('Frozen detector version differs; review required')
    filtered=sosfiltfilt(butter(3,[5,25],btype='bandpass',fs=400,output='sos'),x[:,1],padtype='odd',padlen=1200)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        _,info=nk.ecg_peaks(filtered,sampling_rate=400,method='neurokit',correct_artifacts=False,**feature_cfg['r_reference']['detector_parameters'])
    r=np.asarray(info['ECG_R_Peaks'],dtype=int)
    return r,len(recorded)

def reconstructions(x,decomp_cfg):
    c=pywt.wavedec(x,'db4',mode='symmetric',level=6,axis=0)
    roundtrip=pywt.waverec(c,'db4',mode='symmetric',axis=0)[:len(x)]
    if not np.allclose(roundtrip,x,rtol=1e-10,atol=1e-12):raise RuntimeError('Full DWT roundtrip failed')
    dominant=[];intermediate=[];weak=[];interior=[]
    for name,level,v in zip(['A6','D6','D5','D4','D3','D2','D1'],[6,6,5,4,3,2,1],c):
        d=np.zeros_like(v);i=np.zeros_like(v);w=np.zeros_like(v);all_valid=np.zeros_like(v)
        if name in decomp_cfg['main_retained_bands']:
            valid=interior_mask(len(x),level,len(v),100)
            if valid.sum()<decomp_cfg['analysis_support']['minimum_interior_coefficients']:raise RuntimeError('Frozen interior support exclusion')
            for lead in range(12):
                mw,mi,md=rank_masks(v[:,lead],valid);d[md,lead]=v[md,lead];i[mi,lead]=v[mi,lead];w[mw,lead]=v[mw,lead];all_valid[valid,lead]=v[valid,lead]
        dominant.append(d);intermediate.append(i);weak.append(w);interior.append(all_valid)
    def reconstruct(a):return pywt.waverec(a,'db4',mode='symmetric',axis=0)[:len(x)]
    d=reconstruct(dominant);di=reconstruct([a+b for a,b in zip(dominant,intermediate)])
    # Partition closure is checked in coefficient space; D+I intentionally omits W/D1/boundaries.
    coefficient_error=max(float(np.max(np.abs(a+b+c-v))) for a,b,c,v in zip(dominant,intermediate,weak,interior))
    if coefficient_error>1e-12:raise RuntimeError('W/I/D partition closure failed')
    return d,di,{'roundtrip_max_abs_error':float(np.max(np.abs(roundtrip-x))),'partition_max_abs_error':coefficient_error}

def feature_pair(x,feature_cfg,decomp_cfg):
    r,nwarnings=shared_rpeaks(x,feature_cfg);geometry=beat_masks(r,len(x))
    d,di,checks=reconstructions(x,decomp_cfg)
    fd,nd,ed=features(d,r,shared_masks=geometry);fi,ni,ei=features(di,r,shared_masks=geometry)
    if fd.shape!=(240,) or fi.shape!=(240,) or nd!=ni or not np.array_equal(ed,ei) or not np.array_equal(np.isnan(fd),np.isnan(fi)):raise RuntimeError('Paired dimensions/eligibility/missingness disagree')
    checks.update(detected_peaks=len(r),shared_beats=len(ed),detector_warning_count=nwarnings,missing_features=int(np.isnan(fd).sum()),all_missing=bool(np.isnan(fd).all()))
    return fd,fi,r,geometry[1],checks

def patient_weights(patient_ids):
    p=np.asarray(patient_ids);_,inverse,count=np.unique(p,return_inverse=True,return_counts=True)
    return len(p)/(len(count)*count[inverse])

def fit_preprocessing(train,validation,weights):
    imputer=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=False)
    a=imputer.fit_transform(train);b=imputer.transform(validation)
    scaler=StandardScaler();a=scaler.fit_transform(a,sample_weight=weights);b=scaler.transform(b)
    return a,b,imputer,scaler

def select_candidate(candidates):
    good=[r for r in candidates if r['converged'] and np.isfinite(r['auc'])]
    if not good:return None
    maximum=max(r['auc'] for r in good)
    return min([r for r in good if maximum-r['auc']<=1e-6],key=lambda r:r['C'])

def fit_candidate(a,y,b,yv,weights,C,cfg):
    model=LogisticRegression(C=C,l1_ratio=0.,solver=cfg['solver'],fit_intercept=cfg['fit_intercept'],max_iter=cfg['max_iter'],tol=cfg['tol'],class_weight=None,warm_start=False)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always');model.fit(a,y,sample_weight=weights)
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in recorded)
    score=model.predict_proba(b)[:,list(model.classes_).index(1)]
    result={'C':float(C),'auc':float(roc_auc_score(yv,score)),'converged':converged,'iterations':int(np.max(model.n_iter_)),'warning_categories':[w.category.__name__ for w in recorded]}
    return model,score,result
