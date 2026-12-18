"""Only the three frozen secondary logistic families;no fitting or method tuning."""
from pathlib import Path
import json,datetime,subprocess,os,traceback,time
import numpy as np
import yaml
from .lock import CONDITIONS,sha,resolve,artifact,verify,load_logistic
from .primary import writer_lock
from .primary_intake import atomic_json,index_rows,checksum_table,record_path,read_native
from .statistics import paired_bootstrap,holm
from ecg_research.preprocessing.pipeline import frozen_spec,branches
from ecg_research.development.core import feature_pair
from ecg_research.development.secondary_core import control_features
from ecg_research.development.secondary_runner import measurements

PARENT_SHA='54ff52770761a09c880c0c6852fc47fa9b0d5899d58fa79666f60fcac35eca4b'
PRIMARY_SHA='95bd5b25ccfda4a2d0b57bcf2f9e4b2ecc1bf9aaa98b79aaedaf386ad934e8da'
FAMILIES={'A_weak':6,'B_conventional':6,'C_controls':12}
REGISTER='reports/phase_9_primary_first_v1/staging_register.json'

def analysis_definitions():
 rows=[]
 for c in CONDITIONS:
  rows.append({'condition':c,'contrast':'weak','family':'A_weak','register_id':'WEAK_'+c})
 for c in CONDITIONS:rows.append({'condition':c,'contrast':'conventional','family':'B_conventional','register_id':'CONVENTIONAL_'+c})
 for c in CONDITIONS:
  for contrast,reg in [('phase','PHASE_CONTROL_'),('noise','NOISE_CONTROL_')]:rows.append({'condition':c,'contrast':contrast,'family':'C_controls','register_id':reg+c})
 return rows

def scope_lock(P):
 P=Path(P);parent=P/'reports/local/phase_09/model_lock.json';primary=P/'reports/local/phase_09_primary_first_v1/model_lock.json'
 if sha(parent)!=PARENT_SHA or sha(primary)!=PRIMARY_SHA:raise ValueError('Original locks changed')
 old=json.loads(parent.read_text());verify(P,old,load_bundles=False)
 pm=json.loads(primary.read_text());reg=json.loads((P/REGISTER).read_text());by={r['id']:r for r in reg['entries']}
 if sha(P/REGISTER)!=pm['staging_register_sha256']:raise ValueError('Frozen staging register changed')
 definitions=analysis_definitions()
 if any(by[d['register_id']]['disposition']!='COMMITTED' for d in definitions):raise ValueError('Secondary commitment missing')
 m={k:old[k] for k in ['scientific_files','inference_code','environment','statistical_contract','analysis_map','data_source_identity']}
 keys=set()
 for c,a in old['analysis_map']['secondary_families'].items():keys.update([a['weak_reference'],a['DI'],a['DM'],a['DMI']]+a['phase']+a['noise'])
 m['analysis_map']={'secondary_families':old['analysis_map']['secondary_families']}
 m['artifacts']={k:old['artifacts'][k] for k in sorted(keys)}
 for key in m['artifacts']:load_logistic(P,m,key)
 m.update(manifest_identifier='phase10-secondary-families-v1',parent_manifest_sha256=PARENT_SHA,primary_manifest_sha256=PRIMARY_SHA,staging_register_sha256=sha(P/REGISTER),definitions=definitions,family_sizes=FAMILIES,method_status='prespecified;executed_after_primary_unblinding',external_access=False,refitting=False,other_deferred_analysis_authorized=False,primary_manifest=pm)
 m['inference_code']=list(m['inference_code'])+[artifact(P,P/f,'secondary_orchestration') for f in ['src/ecg_research/confirmation/secondary.py','src/ecg_research/development/secondary_runner.py','scripts/phase_10_secondary/run.py']]
 private=P/'reports/local/phase_10_primary_v1'/PRIMARY_SHA[:20];done=json.loads((private/'complete_PRIVATE.json').read_text());pr=P/done['aggregate_report']
 if sha(private/'predictions_PRIVATE.npz')!=done['prediction_sha256']:raise ValueError('Completed primary prediction file changed')
 if pr.read_bytes()!=subprocess.check_output(['git','show','ec6b38a:'+str(pr.relative_to(P))],cwd=P):raise ValueError('Completed primary result changed')
 m['primary_prediction']=artifact(P,private/'predictions_PRIVATE.npz','original_primary_predictions');m['primary_result']=artifact(P,pr,'completed_primary_result');m['primary_features_directory']=str((private/'features_PRIVATE').relative_to(P));m['primary_result_completed_utc']=json.loads(pr.read_text())['completed_utc']
 return m

def secondary_features(task):
 P,root,filename,rid,sourcehash,oldpath,newdir,identity,expectedD,expectedDI=task;P=Path(P);root=Path(root);newdir=Path(newdir);q=newdir/f'{rid}_PRIVATE.npz';receipt=q.with_suffix('.json');oldpath=Path(oldpath)
 if q.exists() and receipt.exists():
  r=json.loads(receipt.read_text())
  if r['identity']!=identity or r['source_sha256']!=sourcehash or r['primary_feature_sha256']!=sha(oldpath) or r['feature_sha256']!=sha(q):raise ValueError('Secondary cache provenance mismatch')
  with np.load(q,allow_pickle=False) as z:return z['F'],z['valid'],z['powers'],float(z['rms_error']),float(z['spectral_error']),True,None
 try:
  for suffix,expected in zip(['.hea','.dat'],sourcehash):
   f=record_path(root,filename+suffix)
   if not f.is_file():return None,None,None,None,None,False,'Required original waveform file absent'
   if sha(f)!=expected:raise ValueError('Primary source waveform changed;no cohort repair')
  spec=frozen_spec(P);raw=read_native(record_path(root,filename),spec);x,_=branches(raw,spec['config'],spec['fir'])
  fc=yaml.safe_load((P/'configs/features.yaml').read_text());d,di,peaks,masks,checks=feature_pair(x,fc,spec['decomposition'])
  if not np.array_equal(d,expectedD,equal_nan=True) or not np.array_equal(di,expectedDI,equal_nan=True):raise ValueError('Recomputed primary features differ;stop instead of adapting R peaks')
  F,valid,reference,a=control_features(x,peaks,int(rid),list(range(7001,7011)))
  np.testing.assert_allclose(reference[0],expectedD,rtol=1e-10,atol=1e-12,equal_nan=True);np.testing.assert_allclose(reference[1],expectedDI,rtol=1e-10,atol=1e-12,equal_nan=True)
  if not np.array_equal(np.isnan(F[valid]),np.broadcast_to(np.isnan(expectedDI),F[valid].shape)):raise ValueError('Control/DI missingness differs')
  if a['rms_max_abs_error']>1e-10 or a['phase_spectrum_relative_error']>1e-10:raise ValueError('Frozen RMS/spectral control contract failure')
  tmp=q.with_name(q.name+'.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,F=F,valid=valid,powers=a['powers'],rms_error=a['rms_max_abs_error'],spectral_error=a['phase_spectrum_relative_error'],original_rpeaks=peaks,shared_masks=masks);f.flush();os.fsync(f.fileno())
  tmp.replace(q);atomic_json(receipt,{'identity':identity,'source_sha256':sourcehash,'primary_feature_sha256':sha(oldpath),'feature_sha256':sha(q)})
  return F,valid,a['powers'],a['rms_max_abs_error'],a['phase_spectrum_relative_error'],False,None
 except OSError:
  return None,None,None,None,None,False,'Required waveform input unreadable'

def score(P,m,key,X):
 b=load_logistic(P,m,key)
 if X.shape[1]!=b['model'].n_features_in_:raise ValueError('Frozen model/feature count mismatch')
 return b['model'].predict_proba(b['scaler'].transform(b['imputer'].transform(X)))[:,list(b['model'].classes_).index(1)]

def evaluate(P,m,private,data,M,measurement_blocker):
 Y,patient,D,DI,F,valid,missing=data['labels'],data['patient'],data['D'],data['DI'],data['F'],data['valid'],data['missing_input']
 results=[];predictions={};progress=private/'contrast_receipts_PRIVATE';progress.mkdir(exist_ok=True)
 for definition in m['definitions']:
  c,kind=definition['condition'],definition['contrast'];j=CONDITIONS.index(c);base=Y[:,j]>=0;mapping=m['analysis_map']['secondary_families'][c];reason=''
  indices=[0] if kind=='weak' else list(range(1,11)) if kind=='phase' else list(range(11,21)) if kind=='noise' else []
  if kind=='conventional' and measurement_blocker:reason=measurement_blocker
  if kind!='conventional' and np.any(base&missing):reason='Required waveform/control input absent for at least one label-eligible record;no substitute or reduced-input analysis'
  eligible=base if kind=='conventional' else base&valid[:,indices].all(axis=1)
  counts={'eligible_ECGs':int(eligible.sum()),'eligible_patients':len(np.unique(patient[eligible])),'positive_patients':len(np.unique(patient[eligible&(Y[:,j]==1)])),'base_label_eligible_ECGs':int(base.sum()),'RMS_nonestimable_records':int((base&~eligible&~missing).sum()) if kind!='conventional' else 0}
  receipt=progress/(definition['register_id']+'.json')
  if receipt.exists():
   saved=json.loads(receipt.read_text())
   if saved['identity']!=sha(private/'analysis_lock.json') or saved['counts']!=counts:raise ValueError('Completed contrast receipt changed')
   if sha(receipt.with_suffix('.npz'))!=saved['prediction_sha256']:raise ValueError('Saved contrast predictions changed')
   with np.load(receipt.with_suffix('.npz'),allow_pickle=False) as z:ref=z['reference'];alt=z['alternative']
   result=saved['result']
  elif reason:
   ref=np.empty((0,0));alt=np.empty(0);result={'reference_AUROC':None,'alternative_AUROC':None,'delta':None,'CI95':None,'P_one_sided':1.,'valid_draws':0,'invalid_draws':10000,'interval_available':False,'reason':'BLOCKED: '+reason,'patient_balanced':False}
  elif len(np.unique(Y[eligible,j]))<2:
   ref=np.empty((0,0));alt=np.empty(0);result={'reference_AUROC':None,'alternative_AUROC':None,'delta':None,'CI95':None,'P_one_sided':1.,'valid_draws':0,'invalid_draws':10000,'interval_available':False,'reason':'No paired eligible two-class endpoint;nonestimable;P=1 retained','patient_balanced':False}
  else:
   if kind=='conventional':ref=score(P,m,mapping['DM'],np.column_stack([D[eligible],M[eligible]]));alt=score(P,m,mapping['DMI'],np.column_stack([DI[eligible],M[eligible]]))
   else:
    alt=score(P,m,mapping['DI'],DI[eligible]);keys=[mapping['weak_reference']] if kind=='weak' else mapping[kind];ref=np.stack([score(P,m,key,F[eligible,k]) for key,k in zip(keys,indices)])
   result=paired_bootstrap(Y[eligible,j],ref,alt,patient[eligible])
  result={**definition,**counts,**result,'input_status':'BLOCKED' if reason else 'AVAILABLE','required_input_blocker':reason,'draw_AUROCs':[],'timing':'prespecified;completed_after_primary_unblinding'}
  if reason:
   for key in ['eligible_ECGs','eligible_patients','positive_patients']:result[key]=None
  if not receipt.exists():
   with receipt.with_suffix('.npz').open('wb') as f:np.savez_compressed(f,reference=ref,alternative=alt,eligible=eligible)
   atomic_json(receipt,{'identity':sha(private/'analysis_lock.json'),'counts':counts,'result':result,'prediction_sha256':sha(receipt.with_suffix('.npz'))})
  if ref.size and not reason:
   from sklearn.metrics import roc_auc_score
   arr=ref if ref.ndim==2 else ref[None,:];result['draw_AUROCs']=[float(roc_auc_score(Y[eligible,j],p)) for p in arr] if len(np.unique(Y[eligible,j]))==2 else []
  predictions[definition['register_id']]={'reference':ref,'alternative':alt,'eligible':eligible};results.append(result)
  print(json.dumps({'stage':'secondary_contrast_complete','completed':len(results),'total':24,'family':definition['family'],'condition':c,'contrast':kind,'input_status':result['input_status']}),flush=True)
 for family,n in FAMILIES.items():
  selected=[r for r in results if r['family']==family]
  if len(selected)!=n:raise ValueError('Frozen secondary family cardinality changed')
  for row,p in zip(selected,holm([r['P_one_sided'] for r in selected])):row['P_Holm_within_family']=float(p)
 return results,predictions

def run(P,statement):
 from concurrent.futures import ProcessPoolExecutor
 P=Path(P).resolve();start=time.monotonic();m=scope_lock(P);base=P/'reports/local/phase_10_secondary_v1';base.mkdir(parents=True,exist_ok=True)
 lockpath=base/'analysis_lock.json';approvalpath=base/'approval.json'
 if lockpath.exists():
  old=json.loads(lockpath.read_text())
  if old!=m:raise ValueError('Existing secondary analysis lock differs;do not overwrite')
 else:atomic_json(lockpath,m)
 identity=sha(lockpath);private=base/identity[:20];private.mkdir(exist_ok=True)
 with writer_lock(base/'RUNNING.lock'):
  complete=private/'complete_PRIVATE.json'
  if complete.exists():return json.loads(complete.read_text())
  approval={'scope':'secondary_Holm6_6_12_only','authorized':True,'statement':statement,'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'manifest_sha256':identity,'primary_completed_before_secondary':m['primary_result_completed_utc'],'external_access':False,'neural_refits':False,'other_deferred_analyses':False}
  if not approvalpath.exists():atomic_json(approvalpath,approval)
  pm=m['primary_manifest'];primary_private=P/'reports/local/phase_10_primary_v1'/PRIMARY_SHA[:20]
  with np.load(resolve(P,m['primary_prediction']),allow_pickle=False) as z:ids=z['ecg_id'];patient=z['patient'];Y=z['labels']
  D=[];DI=[]
  for rid in ids:
   q=primary_private/'features_PRIVATE'/f'{rid}_PRIVATE.npz';r=json.loads(q.with_suffix('.json').read_text())
   if sha(q)!=r['feature_sha256']:raise ValueError('Primary cached features changed')
   with np.load(q,allow_pickle=False) as z:D.append(z['D']);DI.append(z['DI'])
  D=np.array(D);DI=np.array(DI);local=yaml.safe_load(resolve(P,pm['local_dataset_locator']).read_text());root=Path(local['ptbxl']['root']);rows=index_rows(root/'ptbxl_database.csv',pm['source_index_sha256'],10);lookup={r['ecg_id']:r for r in rows}
  checksum_table(root/'SHA256SUMS.txt',pm['source_checksum_manifest_sha256'])
  M=None;measurement_blocker='';maudit={}
  try:
   plus=Path(local['ptbxl_plus']['root']);q=plus/'features/unig_features.csv'
   if not q.is_file():raise FileNotFoundError('Uni-Gtable')
   if sha(q)!=m['data_source_identity']['conventional_table_sha256_previously_verified']:raise ValueError('Locked Uni-Ginput checksum mismatch')
   M,maudit=measurements(plus,ids,yaml.safe_load((P/'configs/conventional_measurements_draft.yaml').read_text()))
  except (OSError,ValueError,KeyError):
   measurement_blocker='Locked Uni-Gmeasurement input missing,unreadable or inconsistent;all six familyBcomparisons blocked;no source substitution'
   (private/'measurement_blocker_PRIVATE.txt').write_text(traceback.format_exc())
  atomic_json(P/'reports/phase_10_secondary_v1/input_preflight.json',{'scope':'secondary6_6_12','post_primary_unblinding':True,'primary_commit_preserved':'ec6b38a99c44e5cba3d035a2e281185991ab0a80','selected_readouts':len(m['artifacts']),'UniG_input_status':'BLOCKED' if measurement_blocker else 'AVAILABLE','affected_contrasts':6 if measurement_blocker else 0,'blocker':measurement_blocker,'method_change':False})
  N=len(ids);F=np.full((N,21,240),np.nan);valid=np.zeros((N,21),bool);missing=np.zeros(N,bool);powers=np.zeros((21,7));maxrms=0.;maxspec=0.;new=0;reused=0;newdir=private/'features_PRIVATE';newdir.mkdir(exist_ok=True)
  with ProcessPoolExecutor(max_workers=3) as pool:
   for begin in range(0,N,24):
    tasks=[]
    for k in range(begin,min(begin+24,N)):
     oldpath=primary_private/'features_PRIVATE'/f'{ids[k]}_PRIVATE.npz';r=json.loads(oldpath.with_suffix('.json').read_text());tasks.append((P,root,lookup[int(ids[k])]['filename_hr'],int(ids[k]),r['source_sha256'],oldpath,newdir,identity,D[k],DI[k]))
    for k,(features,v,powr,er,es,wasreused,why) in enumerate(pool.map(secondary_features,tasks),begin):
     if why:missing[k]=True;continue
     F[k]=features;valid[k]=v;powers+=powr;maxrms=max(maxrms,er);maxspec=max(maxspec,es);new+=int(not wasreused);reused+=int(wasreused)
    atomic_json(private/'progress.json',{'stage':'controls','processed':min(begin+24,N),'total':N,'missing_inputs':int(missing.sum()),'elapsed_seconds':time.monotonic()-start})
    if begin%240==0:print(json.dumps({'stage':'controls','processed':min(begin+24,N),'total':N,'missing_input_records':int(missing.sum())}),flush=True)
  data=dict(D=D,DI=DI,F=F,valid=valid,missing_input=missing,labels=Y,patient=patient,ecg_id=ids)
  with (private/'matrix_PRIVATE.npz').open('wb') as f:np.savez_compressed(f,**data,**({'M':M} if M is not None else {}))
  results,pred=evaluate(P,m,private,data,M,measurement_blocker)
  allarrays={}
  for k,d in pred.items():
   for name,a in d.items():allarrays[k+'__'+name]=a
  with (private/'predictions_PRIVATE.npz').open('wb') as f:np.savez_compressed(f,**allarrays)
  out=P/'reports/phase_10_secondary_v1';report={'scope':'three_prespecified_secondary_logistic_families','timing':'prespecified;completed_after_primary_unblinding','manifest_sha256':identity,'primary_manifest_sha256':PRIMARY_SHA,'primary_completed_utc':m['primary_result_completed_utc'],'secondary_approval_utc':json.loads(approvalpath.read_text())['recorded_utc'],'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'runtime_seconds':time.monotonic()-start,'family_sizes':FAMILIES,'results':results,'input_base_ECGs':N,'missing_waveform_records':int(missing.sum()),'measurement_audit':maudit,'feature_new':new,'feature_reused':reused,'RMS_max_abs_error':maxrms,'phase_spectrum_relative_error':maxspec,'power_columns':['target_full','target_valid','raw_full','raw_valid','matched_full','matched_valid','twice_D_total_component_cross_term_valid'],'power_sums_by_control':powers.tolist(),'new_model_fits':0,'method_changes':False,'external_access':False,'other_committed_analyses_executed':False}
  atomic_json(out/'secondary_results.json',report);atomic_json(complete,{'status':'complete','manifest_sha256':identity,'results_sha256':sha(out/'secondary_results.json'),'prediction_sha256':sha(private/'predictions_PRIVATE.npz'),'private_directory':str(private.relative_to(P))})
  return {'status':'complete','contrasts':24,'results':'reports/phase_10_secondary_v1/secondary_results.json','runtime_seconds':report['runtime_seconds']}
