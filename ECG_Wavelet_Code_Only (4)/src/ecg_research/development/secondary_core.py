"""Frozen secondary controls; deterministic outcome-independent realization streams."""
import numpy as np
import pywt
from ecg_research.utils.protocol_contract import interior_mask,rank_masks,beat_masks,features

BANDS=['A6','D6','D5','D4','D3','D2','D1']

def components(x):
    coeff=pywt.wavedec(x,'db4',mode='symmetric',level=6,axis=0)
    separated=[]
    for k,(level,v) in enumerate(zip([6,6,5,4,3,2,1],coeff)):
        if k==6:continue
        valid=interior_mask(len(x),level,len(v),100)
        selected=np.zeros(v.shape+(3,)) # D,I,W
        for lead in range(12):
            w,i,d=rank_masks(v[:,lead],valid)
            for j,m in enumerate([d,i,w]):selected[m,lead,j]=v[m,lead]
        solo=[np.zeros(c.shape+(3,)) for c in coeff];solo[k]=selected
        separated.append(pywt.waverec(solo,'db4',mode='symmetric',axis=0)[:len(x)])
    return separated

def match_rms(candidate,target,lo=576,hi=3424):
    """Match per-lead component RMS, no epsilon; explicit nonestimable zero rule."""
    a=np.sqrt(np.mean(candidate[lo:hi]**2,axis=0));b=np.sqrt(np.mean(target[lo:hi]**2,axis=0))
    bad=(b>0)&(a==0)
    if bad.any():return None
    factor=np.divide(b,a,out=np.zeros_like(a),where=a>0)
    return candidate*factor

def shared_phase(x,rng):
    z=np.fft.rfft(x,axis=0);phase=rng.uniform(0,2*np.pi,len(z));phase[0]=0
    if len(x)%2==0:phase[-1]=0
    return np.fft.irfft(z*np.exp(1j*phase[:,None]),n=len(x),axis=0)

def batch_features(signals,peaks,geometry):
    """Identical frozen 240 summaries, vectorized over realization axis."""
    # input time,lead,realization; shared geometry is computed only from original ECG.
    r,m=geometry;support=m.sum(axis=0)>=3;K=signals.shape[2]
    median=np.full((320,12,K),np.nan)
    if support.any():
        idx=r[:,None]+np.arange(-120,200)
        a=signals[np.clip(idx,0,len(signals)-1)]
        a=np.where(m[:,:,None,None],a,np.nan)
        median[support]=np.nanmedian(a[:,support],axis=0)
    out=[]
    for lead in range(12):
        for start,end in [(-120,-32),(-32,32),(32,80),(80,200)]:
            ok=support[start+120:end+120];z=median[start+120:end+120,lead]
            if ok.sum()*4<len(ok):out.extend([np.full(K,np.nan) for _ in range(5)]);continue
            a=z[ok];d=np.diff(z,axis=0)[ok[:-1]&ok[1:]]*400
            out.extend([a.mean(axis=0),np.sqrt(np.mean(a*a,axis=0)),np.ptp(a,axis=0),np.mean(np.abs(a),axis=0),np.sqrt(np.mean(d*d,axis=0)) if len(d) else np.full(K,np.nan)])
    return np.asarray(out).T

def control_features(x,peaks,rid,seeds):
    parts=components(x);D=sum(a[:,:,0] for a in parts);I=sum(a[:,:,1] for a in parts)
    K=1+2*len(seeds);signals=np.repeat(D[:,:,None],K,axis=2);valid=np.ones(K,bool)
    # Diagnostics: sums over band/lead of component mean-square powers and D cross terms.
    # axes comparator, measurement: target full/valid, raw full/valid, matched full/valid,
    # 2*mean(D_total*matched) valid. Report components, not equal total-reconstruction power.
    audit=np.zeros((K,7));max_rms_error=0.;max_spectrum_error=0.
    for band,a in enumerate(parts):
        d,i,w=a[:,:,0],a[:,:,1],a[:,:,2]
        target_full=np.mean(i*i,axis=0).sum();target_valid=np.mean(i[576:3424]**2,axis=0).sum()
        for k in range(K):
            if k==0:raw=w
            elif k<=len(seeds):
                rng=np.random.default_rng(np.random.SeedSequence([seeds[k-1],int(rid),0,band]));raw=shared_phase(i,rng)
                den=max(1.,float(np.max(np.abs(np.fft.rfft(i,axis=0)))))
                max_spectrum_error=max(max_spectrum_error,float(np.max(np.abs(np.abs(np.fft.rfft(raw,axis=0))-np.abs(np.fft.rfft(i,axis=0)))))/den)
            else:
                rng=np.random.default_rng(np.random.SeedSequence([seeds[k-len(seeds)-1],int(rid),1,band]));raw=rng.standard_normal(i.shape)
            matched=match_rms(raw,i)
            if matched is None:valid[k]=False;continue
            signals[:,:,k]+=matched
            rm=np.sqrt(np.mean(matched[576:3424]**2,axis=0));rt=np.sqrt(np.mean(i[576:3424]**2,axis=0));max_rms_error=max(max_rms_error,float(np.max(np.abs(rm-rt))))
            audit[k]+=[target_full,target_valid,np.mean(raw*raw,axis=0).sum(),np.mean(raw[576:3424]**2,axis=0).sum(),np.mean(matched*matched,axis=0).sum(),np.mean(matched[576:3424]**2,axis=0).sum(),2*np.mean(D[576:3424]*matched[576:3424],axis=0).sum()]
    geometry=beat_masks(peaks,len(x));f=batch_features(signals,peaks,geometry);f[~valid]=np.nan
    # Exact cached feature compatibility checked on each record, not a redetected R reference.
    reference=batch_features(np.stack([D,D+I],axis=2),peaks,geometry)
    return f,valid,reference,{'powers':audit,'rms_max_abs_error':max_rms_error,'phase_spectrum_relative_error':max_spectrum_error}
