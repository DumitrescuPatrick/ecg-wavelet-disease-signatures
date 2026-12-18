"""Primary-first protected intake→frozen scoring→six-member paired inference. No fitting."""
from pathlib import Path
from contextlib import contextmanager
import csv,datetime,json,os,tempfile,warnings
import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from .entry import score_bundle
from .statistics import primary_family
from .lock import CONDITIONS,sha,resolve,load_logistic
from .primary_lock import verify_primary
from .primary_intake import prepare,atomic_json,IntakeIntegrityError

def authorization(manifest_path,approval):
 if approval is None or not Path(approval).is_file():raise PermissionError('Explicit subsequent primary Phase10 approval receipt required;no source opened')
 a=json.loads(Path(approval).read_text())
 if a.get('authorized') is not True or a.get('scope')!='primary_six_D_DI_only' or a.get('manifest_sha256')!=sha(manifest_path) or a.get('conditions')!=CONDITIONS or not a.get('author_instruction') or not a.get('recorded_utc'):raise PermissionError('Missing or mismatched primary-only author approval')
 return a

def score_primary(P,m,data):
 Y=data['labels'];N=len(Y);A=np.full((N,6),np.nan);B=A.copy()
 for j,a in enumerate(m['analysis_map']['primary']):
  valid=Y[:,j]>=0
  if not valid.any():continue
  A[valid,j]=score_bundle(P,m,a['reference'],data['D'][valid]);B[valid,j]=score_bundle(P,m,a['alternative'],data['DI'][valid])
 return A,B

def infer_primary(P,m,data):
 if data['D'].shape!=data['DI'].shape or data['D'].shape!=(len(data['patient']),240) or not np.array_equal(np.isnan(data['D']),np.isnan(data['DI'])):raise IntakeIntegrityError('Paired cohort/features differ')
 A,B=score_primary(P,m,data);rows=primary_family(data['labels'],A,B,data['patient'],CONDITIONS,np.ones(len(A),bool),np.ones(len(A),bool))
 return rows,A,B

def replay_fold9(P,m):
 path=resolve(P,m['development_cache'])
 with np.load(path,allow_pickle=False) as z:D=z['D'];DI=z['DI'];Y=z['labels'];fold=z['fold'];patient=z['patient'];ids=z['ecg_id']
 if not np.isin(fold,range(1,10)).all() or set(patient[fold<=8])&set(patient[fold==9]):raise IntakeIntegrityError('Development cache partition mismatch')
 ix=fold==9;data={'D':D[ix],'DI':DI[ix],'labels':Y[ix],'patient':patient[ix]};A,B=score_primary(P,m,data)
 first=json.loads((P/'reports/first_development_execution.json').read_text());table={r['condition']:r for r in __import__('pandas').read_csv(P/'results/development/primary_comparison.csv').to_dict('records')};out=[]
 for j,c in enumerate(CONDITIONS):
  valid=data['labels'][:,j]>=0;yv=data['labels'][valid,j];pv=data['patient'][valid];r=table[c]
  if int(valid.sum())!=r['eligible fold-9 ECGs'] or len(np.unique(pv))!=r['eligible patients'] or len(np.unique(pv[yv==1]))!=r['positive patients']:raise IntakeIntegrityError('Fold9 eligibility/count discrepancy')
  for rep,score,column in [('D',A[valid,j],'AUROC(D)'),('DI',B[valid,j],'AUROC(D+I)')]:
   key=f'primary/{c}/{rep}';bundle=load_logistic(P,m,key);expected=bundle['fold9_predictions'];error=float(np.max(abs(score-expected)));area=roc_auc_score(yv,score)
   if not np.array_equal(score,expected) or abs(area-r[column])>1e-14:raise IntakeIntegrityError('Fold9 saved predictions/AUROC fail established exact/1e-14 tolerance')
   out.append({'condition':c,'representation':rep,'selected_C':m['artifacts'][key]['selected_C'],'eligible_ECGs':int(valid.sum()),'patients':len(np.unique(pv)),'positive_patients':len(np.unique(pv[yv==1])),'exact_prediction_replay':True,'maximum_probability_error':error,'AUROC_error':float(abs(area-r[column]))})
 return {'mode':'replay-fold9','readouts':out,'cached_steps':'prior verified primary waveform preprocessing,D/DI features,originalRpeaks/sharedmasks,training imputer/scaler and models;no upstream recomputation','new_inference':'frozen12readouts through score_primary','new_fits':0,'new_bootstrap_draws':0,'fold10_external_contents_opened':False}

def synthetic_source(root,P):
 import wfdb
 from ecg_research.preprocessing.pipeline import frozen_spec
 root=Path(root);spec=frozen_spec(P);t=np.arange(5000)/500;meta=[]
 for i in range(32):
  name=f'SYNTHETIC_{i:03d}';s=sum(np.exp(-.5*((t-r)/.015)**2) for r in np.arange(.7,9.5,.75+.01*(i%5)))+.03*np.sin(2*np.pi*1.3*t)
  x=s[:,None]*(np.arange(12)[None,:]*.05+.6+i*.003)+.02*np.sin(2*np.pi*50*t)[:,None]
  if i==5:x[:,8]=0 # technical flat V3 failure,shared exclusion
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',DeprecationWarning)
   wfdb.wrsamp(name,fs=500,units=['mV']*12,sig_name=spec['config']['lead_order'],p_signal=x,fmt=['16']*12,adc_gain=[1000.]*12,baseline=[0]*12,write_dir=str(root))
  age=17 if i==0 else '' if i==1 else 300 if i==2 else 45
  codes=['IMI','AFIB','CLBBB','CRBBB','LVH','1AVB'];label="{'NORM':100}" if i%7==0 else str({codes[i%6]:100})
  if i==7:label="{'LVH':50}"
  if i==8:label="{'AFIB':0}"
  if i==9:label='{}'
  meta.append(dict(ecg_id=100000+i,patient_id=f'SYNTHETIC_PERSON_{i//2:03d}',strat_fold=10,age=age,filename_hr=name,scp_codes=label))
 meta.append(dict(ecg_id=900000,patient_id='SYNTHETIC_OTHER_FOLD',strat_fold=9,age='DO_NOT_INTERPRET',filename_hr='FORBIDDEN_OTHER_FOLD_PATH',scp_codes='DO_NOT_PARSE'))
 with (root/'ptbxl_database.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(meta[0]),lineterminator='\n');w.writeheader();w.writerows(meta)
 lines=[sha(p)+'  '+p.name for p in sorted(root.iterdir()) if p.is_file()];(root/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n')
 return sha(root/'ptbxl_database.csv'),sha(root/'SHA256SUMS.txt')

def synthetic_run(P,m):
 from unittest.mock import patch
 tmpbase=P/'reports/local/phase_09_primary_first_v1';tmpbase.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='synthetic_only_',dir=tmpbase) as tmp:
  root=Path(tmp)/'source';root.mkdir();cache=Path(tmp)/'cache';indexhash,checkhash=synthetic_source(root,P)
  data=prepare(P,root,indexhash,checkhash,cache,'SYNTHETIC_ONLY');rows,A,B=infer_primary(P,m,data)
  # Resume proof uses reader call count: only the previously excluded flat record is rechecked.
  from .primary_intake import read_native
  with patch('ecg_research.confirmation.primary_intake.read_native',wraps=read_native) as reader:
   reused=prepare(P,root,indexhash,checkhash,cache,'SYNTHETIC_ONLY')
   if reader.call_count!=1:raise AssertionError('Valid waveform cache was not reused')
  np.testing.assert_array_equal(data['D'],reused['D']);np.testing.assert_array_equal(data['DI'],reused['DI'])
  if reused['flow']['cached_records']!=len(data['D']) or reused['flow']['new_records']!=0:raise AssertionError('Cache accounting mismatch')
  assert data['flow']['exclusions']['flat_independent_lead']==1 and len(rows)==6
  return {'mode':'synthetic','raw_waveform_and_metadata_intake_exercised':True,'synthetic_input_ECGs':32,'flow':data['flow'],'frozen_500to400_and_240feature_contract':True,'same_Rpeaks_masks_and_paired_eligibility':True,'cache_resume_verified':True,'cached_valid_records':reused['flow']['cached_records'],'bootstrap_original_draws_per_condition':10000,'six_member_Holm':True,'clinical_records_read':0,'fold10_external_contents_opened':False,'new_fits':0,'condition_checks':[{'condition':r['condition'],'valid_draws':r['valid_draws'],'invalid_draws':r['invalid_draws'],'nonestimable_P1':r['interval_available'] or r['P_one_sided']==1} for r in rows]}

@contextmanager
def writer_lock(path):
 try:fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 except FileExistsError:raise RuntimeError('Primary writer lock exists;do not launch a duplicate or remove an uncertain owner')
 os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:yield
 finally:Path(path).unlink(missing_ok=True)

def clinical_run(P,m,manifest_path,approved):
 # Only called after explicit subsequent author approval;no current-task clinical invocation.
 if approved.get('staging_register_sha256')!=m['staging_register_sha256']:raise PermissionError('Approval does not bind the pre-unblinding register')
 local=resolve(P,m['local_dataset_locator']);cfg=yaml.safe_load(local.read_text())
 if cfg['ptbxl']['version']!='1.0.3':raise IntakeIntegrityError('Unexpected primary dataset release')
 root=Path(cfg['ptbxl']['root']);identity=sha(manifest_path);private=P/'reports/local/phase_10_primary_v1'/identity[:20];private.mkdir(parents=True,exist_ok=True)
 with writer_lock(private/'RUNNING.lock'):
  completed=private/'complete_PRIVATE.json'
  if completed.exists():
   previous=json.loads(completed.read_text())
   if previous['manifest_sha256']!=identity or sha(private/'predictions_PRIVATE.npz')!=previous['prediction_sha256']:raise IntakeIntegrityError('Completed evaluation receipt mismatch')
   return {'mode':'clinical','status':'reused_complete','aggregate_report':previous['aggregate_report']}
  atomic_json(private/'approval_PRIVATE.json',approved);atomic_json(private/'start_PRIVATE.json',{'manifest_sha256':identity,'first_source_access_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':CONDITIONS})
  with np.load(resolve(P,m['development_cache']),allow_pickle=False) as z:devpatients=z['patient'];devids=z['ecg_id']
  data=prepare(P,root,m['source_index_sha256'],m['source_checksum_manifest_sha256'],private/'features_PRIVATE',identity,devpatients,devids)
  rows,A,B=infer_primary(P,m,data);q=private/'predictions_PRIVATE.npz';temp=q.with_name(q.name+'.partial')
  with temp.open('wb') as f:np.savez_compressed(f,reference=A,alternative=B,labels=data['labels'],patient=data['patient'],ecg_id=data['ecg_id']);f.flush();os.fsync(f.fileno())
  temp.replace(q)
  aggregate={'mode':'clinical','scope':'primary_six_D_DI_only','manifest_sha256':identity,'staging_register_sha256':m['staging_register_sha256'],'flow':data['flow'],'results':rows,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'deferred_analyses':'All COMMITTED regardless of primary results;see unchanged staging register'}
  out=P/'reports/phase_10_primary_v1'/identity[:20];out.mkdir(parents=True,exist_ok=True);atomic_json(out/'primary_results.json',aggregate)
  # Completion receipt is last;original staging register is never changed after unblinding.
  atomic_json(completed,{'manifest_sha256':identity,'prediction_sha256':sha(q),'aggregate_report':str((out/'primary_results.json').relative_to(P))})
  return {'mode':'clinical','status':'complete','aggregate_report':str((out/'primary_results.json').relative_to(P))}

def execute(P,manifest_path,mode,approval=None):
 P=Path(P).resolve();manifest_path=Path(manifest_path);approved=authorization(manifest_path,approval) if mode=='clinical' else None
 if mode not in ['synthetic','replay-fold9','clinical']:raise ValueError('Unknown execution mode')
 m=json.loads(manifest_path.read_text());verify_primary(P,m)
 if mode=='clinical':return clinical_run(P,m,manifest_path,approved)
 if mode=='synthetic':result=synthetic_run(P,m)
 else:result=replay_fold9(P,m)
 result.update(manifest_sha256=sha(manifest_path),manifest_identifier=m['manifest_identifier'],staging_register_sha256=m['staging_register_sha256']);return result
