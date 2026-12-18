"""Frozen repeated-ECG, paired patient-cluster AUROC inference. No fitting."""
import numpy as np

class SortedAUC:
    def __init__(self,labels,scores):
        y=np.asarray(labels);p=np.asarray(scores,float)
        if y.ndim!=1 or p.shape!=y.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all():raise ValueError('Invalid labels/scores; do not delete branch-specific records')
        self.order=np.argsort(p,kind='stable');s=p[self.order];self.y=y[self.order];self.starts=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1] if len(s) else np.array([],int)
    def __call__(self,weights):
        w=np.asarray(weights,float)[self.order]
        if not len(w) or np.any(w<0) or not np.isfinite(w).all():return np.nan
        pos=w*self.y;neg=w*(1-self.y);den=pos.sum()*neg.sum()
        if den==0:return np.nan
        a=np.add.reduceat(pos,self.starts);b=np.add.reduceat(neg,self.starts)
        return float(np.dot(a,np.cumsum(b)-.5*b)/den)

def holm(pvalues):
    p=np.asarray(pvalues,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Holm requires full family with nonestimable P=1')
    order=np.argsort(p,kind='stable');out=np.empty_like(p);out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)));return out

def cluster_multiplicities(patients,seed=314159,replicates=10000):
    p=np.asarray(patients);unique,inverse=np.unique(p,return_inverse=True);rng=np.random.default_rng(seed)
    for _ in range(replicates):
        counts=np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique)) if len(unique) else np.array([],int)
        yield counts[inverse]

def paired_bootstrap(labels,reference,alternative,patients,replicates=10000,seed=314159,min_valid=9500,patient_balanced=False):
    y=np.asarray(labels);p=np.asarray(patients)
    if p.shape!=y.shape:raise ValueError('Patient alignment mismatch')
    def make(v):
        v=np.asarray(v,float)
        if v.ndim==1:v=v[None,:]
        if v.ndim!=2 or v.shape[1]!=len(y) or len(v)==0:raise ValueError('Paired prediction shape mismatch')
        return [SortedAUC(y,a) for a in v]
    a=make(reference);b=make(alternative)
    _,inverse,n=np.unique(p,return_inverse=True,return_counts=True);base=1/n[inverse] if patient_balanced else np.ones(len(p))
    def areas(f,w):return float(np.mean([s(w) for s in f]))
    A=areas(a,base);B=areas(b,base);delta=B-A;valid=[];invalid=0
    for mult in cluster_multiplicities(p,seed,replicates):
        value=areas(b,base*mult)-areas(a,base*mult)
        if np.isfinite(value):valid.append(value)
        else:invalid+=1
    estimable=np.isfinite(delta);available=estimable and len(valid)>=min_valid
    ci=np.quantile(valid,[.025,.975]).tolist() if available else None
    pv=float((1+np.count_nonzero(np.asarray(valid)-delta>=delta))/(len(valid)+1)) if available else 1.
    return dict(reference_AUROC=A if np.isfinite(A) else None,alternative_AUROC=B if np.isfinite(B) else None,delta=float(delta) if estimable else None,CI95=ci,P_one_sided=pv,valid_draws=len(valid),invalid_draws=invalid,interval_available=bool(available),reason='' if available else 'Endpoint nonestimable or fewer9500valid original draws;no replacement;P=1 retained',patient_balanced=patient_balanced)

def primary_family(labels,reference,alternative,patients,conditions,technical,adult):
    Y=np.asarray(labels);A=np.asarray(reference);B=np.asarray(alternative);p=np.asarray(patients);technical=np.asarray(technical,bool);adult=np.asarray(adult,bool)
    if Y.shape!=A.shape or A.shape!=B.shape or Y.ndim!=2 or Y.shape[1]!=6 or len(conditions)!=6 or len(p)!=len(Y):raise ValueError('Six-condition paired shapes required')
    if technical.shape!=(len(Y),) or adult.shape!=(len(Y),):raise ValueError('Shared eligibility shape mismatch')
    rows=[]
    for j,condition in enumerate(conditions):
        valid=technical&adult&(Y[:,j]>=0)
        # Nonfinite predictions in eligible records are an integrity failure, not branch-specific exclusions.
        row=paired_bootstrap(Y[valid,j],A[valid,j],B[valid,j],p[valid]);row.update(condition=condition,ECGs=int(valid.sum()),patients=len(np.unique(p[valid])),positive_patients=len(np.unique(p[valid&(Y[:,j]==1)])))
        rows.append(row)
    adj=holm([r['P_one_sided'] for r in rows])
    for r,q in zip(rows,adj):r.update(P_Holm=float(q),success=bool(r['delta'] is not None and r['delta']>0 and q<.05))
    return rows
