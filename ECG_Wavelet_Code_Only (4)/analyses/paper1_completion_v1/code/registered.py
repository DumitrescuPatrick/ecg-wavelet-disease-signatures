"""Versioned registered logistic sensitivity execution;originalartifacts read-only."""
from pathlib import Path
import sys,os,json,csv,hashlib,subprocess,time,datetime
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'))
import numpy as np,pywt,yaml,joblib
from functools import lru_cache
@lru_cache(None)
def worker_spec():return frozen_spec(ROOT)
@lru_cache(None)
def worker_features():return yaml.safe_load((ROOT/'configs/features.yaml').read_text())
from scipy.signal import butter,sosfiltfilt,resample_poly
from ecg_research.development.core import CONDITIONS,feature_pair,shared_rpeaks,reconstructions,target_labels,patient_weights,fit_preprocessing,fit_candidate,select_candidate
from ecg_research.utils.protocol_contract import interior_mask,rank_masks,features,beat_masks
from ecg_research.preprocessing.pipeline import frozen_spec,branches,calibrated_order,age_group
from ecg_research.confirmation.primary_intake import read_native,record_path,TechnicalExclusion
from ecg_research.confirmation.statistics import paired_bootstrap,cluster_multiplicities,SortedAUC
from engine import sha,write_json,save_npz
OUT=ROOT/'analyses/paper1_completion_v1';PRIVATE=ROOT/'reports/local/paper1_completion_v1'

def ledger_update(ids,status,evidence,reason=''):
 p=OUT/'execution_ledger.json';m=json.loads(p.read_text())if p.exists()else{'original_register_sha256':sha(ROOT/'reports/phase_9_primary_first_v1/staging_register.json'),'entries':{}}
 for i in ids:m['entries'][i]={'status':status,'evidence':evidence,'reason':reason,'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 write_json(p,m)

def noP(y,a,b,p,balanced=False):
 r=paired_bootstrap(y,a,b,p,patient_balanced=balanced);r.pop('P_one_sided',None);return r

def original():
 q=ROOT/'reports/local/phase_10_primary_v1/95bd5b25ccfda4a2d0b5/predictions_PRIVATE.npz'
 with np.load(q,allow_pickle=False)as z:return {k:z[k]for k in z.files}

def patient_balanced():
 q=OUT/'tables/patient_balanced.json'
 if q.exists():return json.loads(q.read_text())
 z=original();print('ORIGINAL_KEYS',list(z),flush=True);rows=[]
 for j,c in enumerate(CONDITIONS):
  e=z['labels'][:,j]>=0;r=noP(z['labels'][e,j],z['reference'][e,j],z['alternative'][e,j],z['patient'][e],True);r.update(condition=c,ECGs=int(e.sum()),patients=len(np.unique(z['patient'][e])),positive_patients=len(np.unique(z['patient'][e&(z['labels'][:,j]==1)])),direction='DI-D;equalpatientpointweights1/n_i',status='COMPLETED_VERIFIED');rows.append(r)
  print('PATIENT_BALANCED_COMPLETE',c,flush=True)
 write_json(q,rows);ledger_update(['SENS_patient_balanced_AUC_'+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(q.relative_to(ROOT)));return rows

def base_inputs():
 f=json.loads((ROOT/'reports/first_development_execution.json').read_text());old=ROOT/'reports/local/first_development_v1'/f['cache_key'][:20]
 with np.load(old/'matrix_PRIVATE.npz',allow_pickle=False)as z:d={k:z[k]for k in ['ecg_id','patient','fold','labels','D','DI']}
 primary=original();ids=primary['ecg_id'];D=[];DI=[];td=ROOT/'reports/local/phase_10_primary_v1/95bd5b25ccfda4a2d0b5/features_PRIVATE'
 for rid in ids:
  with np.load(td/f'{rid}_PRIVATE.npz',allow_pickle=False)as z:D.append(z['D']);DI.append(z['DI'])
 return old,{k:np.concatenate([v,np.full(len(ids),10)if k=='fold'else np.array(D)if k=='D'else np.array(DI)if k=='DI'else primary['labels']if k=='labels'else primary['patient']if k=='patient'else ids])for k,v in d.items()}

def records():
 cfg=yaml.safe_load((ROOT/'configs/datasets.local.yaml').read_text());root=Path(cfg['ptbxl']['root']);out={}
 with (root/'ptbxl_database.csv').open()as f:
  for r in csv.DictReader(f):out[int(r['ecg_id'])]=r
 return root,out

def processed_locations(old):
 info=json.loads((ROOT/'reports/phase_3_processing.json').read_text());tc=ROOT/'reports/local/phase_03'/info['pipeline_fingerprint'][:20];lookup={}
 with (tc/'records_PRIVATE.jsonl').open()as f:
  for line in f:
   if line.strip():r=json.loads(line);lookup[r['ecg_id']]=r
 return tc,lookup

def variant_reconstruction(x,variant):
 if variant in ['shift_minus1','shift_plus1']:
  s=-1 if variant=='shift_minus1'else 1;shifted=np.empty_like(x)
  if s==1:shifted[1:]=x[:-1];shifted[0]=x[0]
  else:shifted[:-1]=x[1:];shifted[-1]=x[-1]
  d,di,_=reconstructions(shifted,yaml.safe_load((ROOT/'configs/decomposition.yaml').read_text()))
  def back(v):return np.concatenate([v[1:],v[-1:]])if s==1 else np.concatenate([v[:1],v[:-1]])
  return back(d),back(di)
 c=pywt.wavedec(x,'db4',level=6,mode='symmetric',axis=0);D=[];I=[];W=[];full=[]
 for name,l,v in zip(['A6','D6','D5','D4','D3','D2','D1'],[6,6,5,4,3,2,1],c):
  d=np.zeros_like(v);i=d.copy();w=d.copy();f=d.copy()
  if name!='D1'and not(variant=='nominal_0_50'and name=='D2'):
   valid=interior_mask(len(x),l,len(v),100)
   for lead in range(12):
    mw,mi,md=rank_masks(v[:,lead],valid);d[md,lead]=v[md,lead];i[mi,lead]=v[mi,lead];w[mw,lead]=v[mw,lead];f[valid,lead]=v[valid,lead]
  D.append(d);I.append(i);W.append(w);full.append(f)
 rec=lambda a:pywt.waverec(a,'db4',mode='symmetric',axis=0)[:len(x)]
 if variant=='full_waveform':return rec(full),rec([d+i for d,i in zip(D,I)]) # frozen FULL-DI
 if variant=='unscaled_weak':return rec([d+i for d,i in zip(D,I)]),rec([d+w for d,w in zip(D,W)])
 return rec(D),rec([d+i for d,i in zip(D,I)])

def feature_task(t):
 variant,rid,fold,old,tc,lookupentry,root,metadata,dest=t;old=Path(old);tc=Path(tc);root=Path(root);dest=Path(dest)
 if dest.exists():
  with np.load(dest,allow_pickle=False)as z:return z['A'],z['B']
 fc=worker_features();spec=worker_spec()
 if fold<=8:q=tc/lookupentry['output_file']
 elif fold==9:q=old/'fold9'/f'{rid}_PRIVATE.npz'
 else:q=None
 if q is not None:
  with np.load(q,allow_pickle=False)as z:x=z['primary_mv']
 else:x,_=branches(read_native(record_path(root,metadata['filename_hr']),spec),spec['config'],spec['fir'])
 if fold<=9:
  with np.load(old/'features'/f'{rid}_PRIVATE.npz',allow_pickle=False)as z:peaks=z['rpeaks']
 else:peaks,_=shared_rpeaks(x,fc)
 if variant in ['dc_only','highpass0_5']:
  raw=read_native(record_path(root,metadata['filename_hr']),spec)
  if variant=='dc_only':_,x=branches(raw,spec['config'],spec['fir'])
  else:
   time=np.arange(5000)/500;design=np.column_stack([np.ones(5000)]+[fn(2*np.pi*f*time)for f in [50,100]for fn in [np.sin,np.cos]]);b=np.linalg.lstsq(design,raw,rcond=None)[0];clean=raw-design[:,1:]@b[1:];clean=sosfiltfilt(butter(2,.5,fs=500,btype='highpass',output='sos'),clean,axis=0,padtype='odd',padlen=1500);clean-=clean.mean(0);x=resample_poly(clean,4,5,axis=0,window=spec['fir'],padtype='line')
 a,b=variant_reconstruction(x,variant);geometry=beat_masks(peaks,len(x));a=features(a,peaks,shared_masks=geometry)[0];b=features(b,peaks,shared_masks=geometry)[0]
 if not np.array_equal(np.isnan(a),np.isnan(b)):raise ValueError('Paired masks differ')
 save_npz(dest,A=a,B=b);return a,b

def fit_pair(name,A,B,data,labelcfg=None):
 if shutil_free()<8*2**30:raise RuntimeError('8GiB reserve;resumable before fitting')
 private=PRIVATE/name;private.mkdir(parents=True,exist_ok=True);cfg=yaml.safe_load((ROOT/'configs/models.yaml').read_text());Y=data['labels'];fold=data['fold'];patient=data['patient'];rows=[];prediction={}
 for j,c in enumerate(CONDITIONS):
  if name=='confidence50' and c=='AF':
   originalrow=next(x for x in json.loads((ROOT/'reports/phase_10_primary_v1/95bd5b25ccfda4a2d0b5/primary_results.json').read_text())['results'] if x['condition']=='AF');r=dict(originalrow);r.pop('P_one_sided',None);r.pop('P_Holm',None);r.pop('success',None);r.update(status='COMPLETED_VERIFIED_REUSED_IDENTICAL',reuse_reason='AFIB occurrence definition unchanged;exact AF label and eligible-record identity verified',direction='DI-D');rows.append(r);continue
  eligible=Y[:,j]>=0;tr=eligible&(fold<=8);va=eligible&(fold==9);test=eligible&(fold==10);scores=[];selections=[]
  if len(np.unique(Y[tr,j]))<2 or len(np.unique(Y[va,j]))<2 or len(np.unique(Y[test,j]))<2:
   rows.append({'condition':c,'status':'NONESTIMABLE','reason':'Lacks two classes in fitting/selection/test','delta':None,'CI95':None});continue
  for branch,X in [('A',A),('B',B)]:
   w=patient_weights(patient[tr]);a,b,imputer,scaler=fit_preprocessing(X[tr],X[va],w);trials=[]
   for C in cfg['C_grid']:
    q=private/f'{c}_{branch}_C{C:g}_PRIVATE.joblib'
    if q.exists():s=joblib.load(q)
    else:
     model,p,result=fit_candidate(a,Y[tr,j],b,Y[va,j],w,C,cfg);s=dict(model=model,imputer=imputer,scaler=scaler,result=result);tmp=q.with_suffix('.partial');joblib.dump(s,tmp);tmp.replace(q)
    trials.append(s['result'])
   chosen=select_candidate(trials)
   if chosen is None:raise RuntimeError('No converged candidate;preserve and pause')
   s=joblib.load(private/f"{c}_{branch}_C{chosen['C']:g}_PRIVATE.joblib");scores.append(s['model'].predict_proba(s['scaler'].transform(s['imputer'].transform(X[test])))[:,1]);selections.append({'branch':branch,'selected_C':chosen['C'],'iterations':chosen['iterations'],'fold9_AUROC':chosen['auc'],'all_candidates_converged':all(t['converged']for t in trials)})
  # A-B direction for namedfull/unscaledweak, otherwise B-A (DI-D).
  reverse=name in ['full_waveform','unscaled_weak'];reference,alternative=(scores[1],scores[0])if reverse else(scores[0],scores[1]);r=noP(Y[test,j],reference,alternative,patient[test]);r.update(condition=c,ECGs=int(test.sum()),patients=len(np.unique(patient[test])),positive_patients=len(np.unique(patient[test&(Y[:,j]==1)])),positive_ECGs=int(np.sum(Y[test,j]==1)),direction='A-B'if reverse else'B-A',selections=selections,status='COMPLETED_VERIFIED');rows.append(r);prediction[c+'__reference']=reference;prediction[c+'__alternative']=alternative;prediction[c+'__mask']=test
  print(json.dumps({'group':name,'condition':c,'delta':r['delta']}),flush=True)
 save_npz(private/'predictions_PRIVATE.npz',**prediction);return rows

def gain_difference_dc(data,rows,private):
 orig=original();z=np.load(private/'predictions_PRIVATE.npz',allow_pickle=False);result=[]
 for j,c in enumerate(CONDITIONS):
  e=orig['labels'][:,j]>=0;y=orig['labels'][e,j];p=orig['patient'][e];a=z[c+'__reference'];b=z[c+'__alternative'];originala=orig['reference'][e,j];originalb=orig['alternative'][e,j];func=[SortedAUC(y,v)for v in [a,b,originala,originalb]];point=(func[1](np.ones(len(y)))-func[0](np.ones(len(y))))-(func[3](np.ones(len(y)))-func[2](np.ones(len(y))));draws=[]
  for w in cluster_multiplicities(p):
   d=(func[1](w)-func[0](w))-(func[3](w)-func[2](w))
   if np.isfinite(d):draws.append(d)
  result.append(dict(condition=c,common_ECGs=len(y),common_patients=len(np.unique(p)),delta_gain_DC_minus_primary=float(point),CI95=np.quantile(draws,[.025,.975]).tolist()if len(draws)>=9500 else None,valid_draws=len(draws)))
 write_json(OUT/'tables/dc_gain_difference.json',result)

def run_variant(name):
 pub=OUT/'tables'/f'{name}.json'
 if pub.exists():return json.loads(pub.read_text())
 old,data=base_inputs();tc,lookup=processed_locations(old);root,meta=records();private=PRIVATE/name;private.mkdir(exist_ok=True,parents=True);(private/'features').mkdir(exist_ok=True);A=np.empty((len(data['ecg_id']),240));B=A.copy();start=time.monotonic()
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=2)as pool:
  for begin in range(0,len(A),64):
   if shutil_free()<8*2**30:raise RuntimeError('8GiB disk reserve;resumable')
   tasks=[(name,int(data['ecg_id'][k]),int(data['fold'][k]),str(old),str(tc),lookup.get(int(data['ecg_id'][k])),str(root),meta[int(data['ecg_id'][k])],str(private/'features'/f'{data["ecg_id"][k]}_PRIVATE.npz'))for k in range(begin,min(begin+64,len(A)))]
   for k,(a,b)in enumerate(pool.map(feature_task,tasks),begin):A[k]=a;B[k]=b
   if begin%1024==0:print(json.dumps({'group':name,'features':min(begin+64,len(A)),'total':len(A),'seconds':time.monotonic()-start}),flush=True)
 save_npz(private/'matrix_PRIVATE.npz',A=A,B=B,**{k:v for k,v in data.items()if k not in ['D','DI']});rows=fit_pair(name,A,B,data);write_json(pub,rows)
 if name=='dc_only':gain_difference_dc(data,rows,private)
 prefix={'dc_only':'SENS_dc_only_','nominal_0_50':'SENS_nominal_0_50_','highpass0_5':'SENS_highpass0_5_','full_waveform':'FULL_WAVEFORM_','unscaled_weak':'UNSCALED_WEAK_','shift_minus1':'DECOMP_shift_minus1_','shift_plus1':'DECOMP_shift_plus1_'}[name]
 ledger_update([prefix+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(pub.relative_to(ROOT)));return rows

def shutil_free():return __import__('shutil').disk_usage(ROOT).free


def cohort_sensitivity(name):
 pub=OUT/'tables'/f'{name}.json'
 if pub.exists():return json.loads(pub.read_text())
 old,data=base_inputs();root,meta=records();lc=yaml.safe_load((ROOT/'configs/label_mapping_draft.yaml').read_text())
 if name=='confidence50':
  import ast
  originalAF=data['labels'][:,1].copy();Y=data['labels'].copy()
  for k,rid in enumerate(data['ecg_id']):
   codes=ast.literal_eval(meta[int(rid)]['scp_codes'])
   for j,c in enumerate(CONDITIONS):
    if c=='AF':continue
    found=[float(codes[x])for x in lc['target_codes'][c]if x in codes]
    if found:Y[k,j]=1 if max(found)>=50 else-1
  if not np.array_equal(Y[:,1],originalAF):raise ValueError('AF occurrence-label identity failed')
  data['labels']=Y
 else:
  present=set(map(int,data['ecg_id']));new=[];excluded={};spec=frozen_spec(ROOT);fc=yaml.safe_load((ROOT/'configs/features.yaml').read_text());hashes={}
  for line in (root/'SHA256SUMS.txt').read_text().splitlines():
   h,n=line.split(maxsplit=1);hashes[n.lstrip('*').removeprefix('./')]=h
  for rid,r in meta.items():
   if rid in present or int(r['strat_fold'])not in range(1,11):continue
   y=target_labels(r['scp_codes'],lc)
   if (y==-2).all():excluded['invalid_annotation']=excluded.get('invalid_annotation',0)+1;continue
   try:
    for ext in ['.hea','.dat']:
     q=root/(r['filename_hr']+ext)
     if sha(q)!=hashes[r['filename_hr']+ext]:raise ValueError('New allage source integrity failure')
    x,_=branches(read_native(record_path(root,r['filename_hr']),spec),spec['config'],spec['fir']);d,di,p,g,ch=feature_pair(x,fc,spec['decomposition']);new.append((rid,r['patient_id'],int(r['strat_fold']),y,d,di))
   except TechnicalExclusion as e:excluded[str(e)]=excluded.get(str(e),0)+1
  if new:
   for key,i in [('ecg_id',0),('patient',1),('fold',2),('labels',3),('D',4),('DI',5)]:data[key]=np.concatenate([data[key],np.asarray([r[i]for r in new])])
  write_json(OUT/'tables/allages_flow.json',{'new_records':len(new),'excluded':excluded,'technical_label_eligible_total':len(data['ecg_id'])})
 rows=fit_pair(name,data['D'],data['DI'],data);write_json(pub,rows);ledger_update([('SENS_diagnostic_confidence_ge50_'if name=='confidence50'else'SENS_age_unrestricted_')+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(pub.relative_to(ROOT)));return rows

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('groups',nargs='+');args=ap.parse_args();PRIVATE.mkdir(exist_ok=True,parents=True)
 for name in args.groups:
  if name=='patient_balanced':patient_balanced()
  elif name in ['allages','confidence50']:cohort_sensitivity(name)
  else:run_variant(name)
