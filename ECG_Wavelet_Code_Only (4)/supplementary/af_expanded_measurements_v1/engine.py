"""Post-hoc supplement primitives. Import has no data I/O. No training at import."""
from pathlib import Path
import csv,json,hashlib,os,datetime,time
import numpy as np

P_FIELDS=['P_Dur_Global','P_Amp_II','P_Amp_V1','P_Area_V1']
RR_FIELDS=['median_RR_ms','robust_RR_CV','normalized_RMSSD']
MODELS=['D_main','DI_main','D_no_indicators','DI_no_indicators','indicators_only']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1048576),b''):h.update(c)
 return h.hexdigest()

def write_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
 with t.open('w') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 t.replace(p)

def save_npz(p,**data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
 with t.open('wb') as f:np.savez_compressed(f,**data)
 t.replace(p)

def numeric(x):
 try:v=float(x)
 except (ValueError,TypeError):return np.nan
 return v if np.isfinite(v) else np.nan

def rr_features(peaks):
 p=np.asarray(peaks)
 if p.ndim!=1 or (len(p) and (not np.issubdtype(p.dtype,np.integer) or np.any(np.diff(p)<=0) or np.any((p<0)|(p>=4000)))):
  return np.full(3,np.nan),0,'invalid_peak_array'
 p=p[(p>=576)&(p<3424)];n=len(p)
 if n<6:return np.full(3,np.nan),n,'insufficient_interior_peaks'
 r=np.diff(p)/400.;med=np.median(r)
 z=np.array([1000*med,(np.quantile(r,.75,method='linear')-np.quantile(r,.25,method='linear'))/med,np.sqrt(np.mean(np.diff(r)**2))/r.mean()])
 if not np.isfinite(z).all():return np.full(3,np.nan),n,'undefined_RR_formula'
 return z,n,'available'

def rate_band(v):
 if not np.isfinite(v):return 'missing'
 if v<=0:return 'nonpositive'
 for cut,name in [(60,'<60'),(100,'60-<100'),(150,'100-<150'),(200,'150-<200')]:
  if v<cut:return name
 return '>=200'

def indicators(M,R,A):
 if not np.all(np.isnan(R)==np.isnan(R[:,0,None])):raise ValueError('RR block must share availability')
 return np.column_stack([~np.isfinite(M),~np.isfinite(A),~np.isfinite(R[:,0])]).astype(float)

def model_inputs(name,D,DI,M,R,A,Z):
 common=np.column_stack([M,R,A])
 if name=='indicators_only':return Z
 x=np.column_stack([DI if name.startswith('DI_') else D,common])
 return np.column_stack([x,Z]) if name.endswith('_main') else x

def read_selected_columns(path,ids,fields):
 """Shared source stream: only development-selected rows receive numeric interpretation.
 Unselected IDs are skipped before measurement conversion; no target labels read.
 """
 lookup={int(v):i for i,v in enumerate(ids)};out=np.full((len(ids),len(fields)),np.nan);seen=set();reasons=np.zeros((len(ids),len(fields)),dtype=np.uint8)
 with Path(path).open(newline='') as f:
  rd=csv.DictReader(f);header=rd.fieldnames
  if len(header)!=len(set(header)) or not set(fields+['ecg_id']).issubset(header):raise ValueError('Missing/duplicate required source header')
  for row in rd:
   rid=int(row['ecg_id'])
   if rid not in lookup:continue
   if rid in seen:raise ValueError('Duplicate selected measurement ID')
   seen.add(rid);i=lookup[rid]
   for j,c in enumerate(fields):
    raw=row[c];v=numeric(raw);out[i,j]=v
    reasons[i,j]=0 if np.isfinite(v) else 1 if raw is None or str(raw).strip()=='' else 2
 for rid,i in lookup.items():
  if rid not in seen:reasons[i]=3
 return out,reasons

def extract_task(task):
 import yaml
 from ecg_research.development.core import shared_rpeaks
 root,q,old,output,featurecfg=task;root=Path(root);q=Path(q);old=Path(old);output=Path(output)
 h=sha(q);oh=sha(old)
 if output.exists():
  with np.load(output,allow_pickle=False) as z:
   if str(z['source_sha256'])!=h or str(z['original_feature_sha256'])!=oh:raise ValueError('Extraction cache identity changed')
   return {k:z[k] for k in z.files}
 with np.load(q,allow_pickle=False) as z:x=z['primary_mv']
 with np.load(old,allow_pickle=False) as z:expected=z['rpeaks'];assert str(z['source_output_sha256'])==h
 # Two real detector invocations on identical inputs, not reuse of a first-pass peak list.
 a,wa=shared_rpeaks(x,featurecfg);b,wb=shared_rpeaks(x,featurecfg)
 ra,n,reason=rr_features(a);rb,nb,reasonb=rr_features(b)
 if not np.array_equal(a,b) or not np.array_equal(a,expected) or not np.array_equal(ra,rb,equal_nan=True) or not np.array_equal(np.isnan(ra),np.isnan(rb)) or wa!=wb or n!=nb or reason!=reasonb:raise ValueError('Repeated detector/feature/mask/historical-peak mismatch')
 data=dict(rr=ra,interior_peaks=np.array(n),total_peaks=np.array(len(a)),warnings=np.array(wa),reason=np.array(reason),rpeaks=a,repeat_peaks=b,repeat_rr=rb,source_sha256=np.array(h),original_feature_sha256=np.array(oh))
 save_npz(output,**data);return data

def dictionary_verification(root,fields):
 q=Path(root)/'features/feature_description.csv'
 with q.open(encoding='utf-8-sig',newline='') as f:rows={r['id']:r for r in csv.DictReader(f)}
 keys=['P_Dur_Global','P_Amp_X','P_Amp_X','P_Area_X'];units=['ms','mV','mV','mV*ms'];result=[]
 for c,k,u in zip(fields,keys,units):
  r=rows[k]
  if r['unit']!=u or not r['unig_feature']:raise ValueError('P measurement definition/unit not verified')
  result.append(dict(field=c,dictionary_id=k,description=r['description'],unit=u,unig_mapping=r['unig_feature'],comment=r['comment'],zeros='Undocumented; retained finite, physiological meaning unknown',sentinels='No finite sentinel mapping documented; no recoding',source='PTB-XL+1.0.1 Uni-G already harmonized CSV',column_presence_verified=True))
 return result

def gate_measurements(fields,X,patients,training,minimum=100):
 out=[]
 for j,c in enumerate(fields):
  ok=training&np.isfinite(X[:,j]);p=len(np.unique(patients[ok]));unique=len(np.unique(X[ok,j]));out.append(dict(field=c,finite_training_patients=p,finite_training_ECGs=int(ok.sum()),distinct_finite_values=unique,pass_gate=p>=minimum and unique>=2))
 return out

def verify_bound_manifest(root,path):
 m=json.loads(Path(path).read_text())
 for e in m['bound_files']:
  if sha(Path(root)/e['path'])!=e['sha256']:raise ValueError('Frozen file changed; approval invalid')
 return m

def require_approval(root,manifest,receipt):
 m=verify_bound_manifest(root,manifest)
 if not Path(receipt).is_file():raise PermissionError('Stage3: explicit manifest-bound author approval absent')
 a=json.loads(Path(receipt).read_text())
 if a.get('manifest_sha256')!=sha(manifest) or a.get('authorize_supplementary_fold10') is not True or not a.get('author') or not a.get('statement') or not a.get('recorded_utc'):raise PermissionError('Invalid or mismatched author approval')
 return m

def assert_development(ids,patients,fold):
 if not np.isin(fold,np.arange(1,10)).all() or len(set(ids))!=len(ids) or set(patients[fold<=8])&set(patients[fold==9]):raise ValueError('Development-only partition contract failure')
