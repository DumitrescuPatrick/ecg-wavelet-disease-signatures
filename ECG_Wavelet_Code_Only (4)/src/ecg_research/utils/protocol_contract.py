"""Synthetic-verifiable protocol contract, not the Phase 3 scientific pipeline."""
import numpy as np
import pywt
from scipy.signal import firwin,resample_poly,welch
FS=400
WINDOWS=[(-120,-32),(-32,32),(32,80),(80,200)]  # half-open sample offsets
STATS=['mean','rms','peak_to_peak','mean_absolute','first_difference_rms']
LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
def fir():return firwin(1001,190,window=('kaiser',8.6),fs=2000,scale=True)
def resample(x,processing="harmonic_50_100"):
 x=np.asarray(x,dtype=np.float64)
 if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError('Expected finite samples x12 mV')
 if processing=='harmonic_50_100': x=subtract_sinusoid(x,500,frequencies=(50,100))
 elif processing!='dc_only': raise ValueError('Unknown fixed preprocessing mode')
 y=resample_poly(x-x.mean(axis=0,keepdims=True),4,5,axis=0,window=fir(),padtype='line')
 return y
def interior_mask(n,level,count,input_margin=100):
 # Exact db4 analysis dependency hull under the PyWavelets phase convention.
 j=np.arange(count);lo=2**level*j-6*(2**level-1);hi=2**level*j+(2**level-1)
 return (lo>=input_margin)&(hi<n-input_margin)
def valid_interval(n):
 # Conservatively exceed db4 scale6 support span441 and resampler250ms halfwidth.
 margin=576
 if n<=2*margin:raise ValueError('No valid interval')
 return margin,n-margin
def masks_and_counts(n=4000):
 c=pywt.wavedec(np.zeros(n),'db4',mode='symmetric',level=6);out={}
 for name,level,v in zip(['A6','D6','D5','D4','D3','D2','D1'],[6,6,5,4,3,2,1],c):
  m=interior_mask(n,level,len(v));k=int(m.sum())
  out[name]={'total':len(v),'interior':k,'W':int(.5*k),'I':int(.9*k)-int(.5*k),'D':k-int(.9*k)}
 return out
def rank_masks(v,interior):
 index=np.flatnonzero(interior);order=index[np.argsort(np.abs(np.asarray(v)[index]),kind='stable')];n=len(order)
 if n<48:raise ValueError('Insufficient interior coefficient support')
 cuts=[0,int(.5*n),int(.9*n),n];out=[]
 for a,b in zip(cuts[:-1],cuts[1:]):
  mask=np.zeros(len(v),bool);mask[order[a:b]]=True;out.append(mask)
 return out
def beat_masks(peaks,n,valid=None):
 """Geometry-only original-ECG masks, computed once and reused in every branch.

 Boundaries are literal: samples equal to previousR+80 or nextR-32 remain
 allowed; samples strictly before/after are masked. No RR-based beat deletion.
 """
 valid=valid_interval(n) if valid is None else valid
 p=np.asarray(peaks)
 if p.size==0:p=np.array([],dtype=int)
 if p.ndim!=1 or not np.issubdtype(p.dtype,np.integer) or np.any((p<0)|(p>=n)) or (len(p)>1 and np.any(np.diff(p)<=0)):
  raise ValueError('Shared integer peaks must be unique, increasing and in range')
 offsets=np.arange(-120,200);selected=[];masks=[]
 for i,r in enumerate(p):
  if not valid[0]<=r<valid[1]:continue
  t=r+offsets;mask=(t>=valid[0])&(t<valid[1])
  if i:mask&=t>=p[i-1]+80
  if i+1<len(p):mask&=t<=p[i+1]-32
  selected.append(r);masks.append(mask)
 return np.asarray(selected,dtype=int),np.asarray(masks,dtype=bool).reshape(-1,320)

def features(x,peaks,valid=None,shared_masks=None):
 x=np.asarray(x,dtype=np.float64)
 if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():
  raise ValueError('Expected finite reconstructed samples x12; audit failures jointly, never redefine masks per branch')
 selected,mask=beat_masks(peaks,len(x),valid)
 if shared_masks is not None:
  r,m=shared_masks
  if not np.array_equal(r,selected) or not np.array_equal(m,mask):raise ValueError('Branch masks differ from original shared geometry')
  selected,mask=np.asarray(r),np.asarray(m)
 support=mask.sum(axis=0)>=3
 median=np.full((320,12),np.nan)
 if support.any():
  offsets=np.arange(-120,200);indices=selected[:,None]+offsets
  samples=x[np.clip(indices,0,len(x)-1)]
  samples=np.where(mask[:,:,None],samples,np.nan)
  median[support]=np.nanmedian(samples[:,support],axis=0)
 values=[];names=[]
 for lead,name in enumerate(LEADS):
  for a,b in WINDOWS:
   for stat in STATS:names.append(f'{name}__{a}_{b}__{stat}')
   ok=support[a+120:b+120];segment=median[a+120:b+120,lead]
   if int(ok.sum())*4<len(ok):values.extend([np.nan]*5);continue
   z=segment[ok];adjacent=ok[:-1]&ok[1:]
   # Never bridge a masked gap or a window boundary when differencing.
   diff=np.diff(segment)[adjacent]*FS
   values.extend([z.mean(),np.sqrt(np.mean(z*z)),np.ptp(z),np.mean(np.abs(z)),np.sqrt(np.mean(diff*diff)) if len(diff) else np.nan])
 return np.asarray(values),names,selected
def mains(x,fs):
 x=np.asarray(x,float);x=x-x.mean(axis=0,keepdims=True)
 f,p=welch(x,fs=fs,window='hann',nperseg=2*fs,noverlap=fs,nfft=2*fs,detrend=False,axis=0,scaling='density')
 def power(a,b):
  mask=(f>=a)&(f<=b);return np.trapezoid(p[mask],f[mask],axis=0)
 denom=power(.5,100)
 return {str(hz):{'power_mv2':power(hz-1,hz+1),'fraction':np.divide(power(hz-1,hz+1),denom,out=np.full_like(denom,np.nan),where=denom>0)} for hz in [50,60]}
def subtract_sinusoid(x,fs=500,frequencies=(50,100)):
 """Fixed native-frequency projection, no diagnostic target or adaptive search."""
 x=np.asarray(x,float);t=np.arange(len(x))/fs
 terms=[fn(2*np.pi*f*t) for f in frequencies for fn in (np.sin,np.cos)]
 design=np.column_stack([np.ones(len(x))]+terms)
 beta=np.linalg.lstsq(design,x,rcond=None)[0]
 return x-design[:,1:]@beta[1:]
