"""Synthetic-score simulation statistics. No real ECG/model inputs permitted here."""
import numpy as np
from scipy.special import ndtr,ndtri

def paired_normal_scores(z,e,n_positive,auc0,auc1,rho):
    if not 0<auc0<1 or not 0<auc1<1 or not -1<rho<1:raise ValueError('Invalid hypothetical scenario')
    a=z.copy();b=rho*z+np.sqrt(1-rho*rho)*e
    a[:,:n_positive]+=np.sqrt(2)*ndtri(auc0);b[:,:n_positive]+=np.sqrt(2)*ndtri(auc1)
    return a,b

def placements(scores,n_positive):
    """Continuous-score DeLong placements, aligned to original synthetic patients.

    Normal simulations have no ties almost surely. Refuse ties rather than silently
    apply this no-tie implementation to arbitrary future clinical scores.
    """
    scores=np.asarray(scores);n=scores.shape[1];n_negative=n-n_positive
    order=np.argsort(scores,axis=1,kind='stable');sorted_scores=np.take_along_axis(scores,order,axis=1)
    if np.any(np.diff(sorted_scores,axis=1)==0):raise ValueError('Ties require a midrank implementation')
    negative_cum=np.cumsum(order>=n_positive,axis=1)
    neg_original=np.empty_like(negative_cum);np.put_along_axis(neg_original,order,negative_cum,axis=1)
    ranks=np.empty_like(order);np.put_along_axis(ranks,order,np.broadcast_to(np.arange(n),order.shape),axis=1)
    vp=neg_original[:,:n_positive]/n_negative
    vn=1-(ranks[:,n_positive:]+1-neg_original[:,n_positive:])/n_positive
    return vp,vn

def paired_statistics(a,b,n_positive,base_placements=None):
    ap,an=placements(a,n_positive) if base_placements is None else base_placements
    bp,bn=placements(b,n_positive);delta=bp.mean(axis=1)-ap.mean(axis=1)
    variance=(bp-ap).var(axis=1,ddof=1)/ap.shape[1]+(bn-an).var(axis=1,ddof=1)/an.shape[1]
    se=np.sqrt(variance)
    if np.any(se<=0):raise ValueError('Degenerate simulated variance; report rather than silently omit')
    return ap.mean(axis=1),bp.mean(axis=1),delta,se,ndtr(-delta/se)

def holm(pvalues):
    """Rows are complete synthetic families; exact step-down adjusted P values."""
    p=np.asarray(pvalues);order=np.argsort(p,axis=1);s=np.take_along_axis(p,order,axis=1);m=p.shape[1]
    a=np.minimum(1,np.maximum.accumulate(s*np.arange(m,0,-1),axis=1));out=np.empty_like(a);np.put_along_axis(out,order,a,axis=1);return out

def wilson(successes,trials):
    z=1.959963984540054;p=successes/trials;den=1+z*z/trials
    center=(p+z*z/(2*trials))/den;half=z*np.sqrt(p*(1-p)/trials+z*z/(4*trials**2))/den
    return float(center-half),float(center+half)

def conditional_correlation(a,b):
    """Pooled Pearson within ONE class across independent synthetic datasets."""
    x=a.ravel();y=b.ravel();return float(np.corrcoef(x,y)[0,1])

def paired_patient_bootstrap(a,b,n_positive,replicates,rng):
    """One synthetic dataset; paired unstratified patient bootstrap, no sorting per draw."""
    n=len(a);weights=rng.multinomial(n,np.full(n,1/n),size=replicates)
    wp=weights[:,:n_positive];wn=weights[:,n_positive:];den=wp.sum(axis=1)*wn.sum(axis=1);valid=den>0
    def areas(s):
        neg=s[n_positive:];order=np.argsort(neg);at=np.searchsorted(neg[order],s[:n_positive],side='left')
        sums=np.column_stack([np.zeros(replicates),np.cumsum(wn[:,order],axis=1)])
        return (wp*sums[:,at]).sum(axis=1)[valid]/den[valid]
    delta=areas(b)-areas(a)
    observed=float(((b[:n_positive,None]>b[None,n_positive:]).mean())-((a[:n_positive,None]>a[None,n_positive:]).mean()))
    p=(1+np.count_nonzero(delta-observed>=observed))/(len(delta)+1)
    low,high=np.quantile(delta,[.025,.975]);return float(high-low),float(p),int((~valid).sum())
