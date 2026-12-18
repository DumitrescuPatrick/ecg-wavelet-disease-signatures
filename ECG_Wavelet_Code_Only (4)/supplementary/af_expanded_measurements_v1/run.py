#!/usr/bin/env python3
"""Development-only stages1/2 then immutable stage3 review. Evaluation explicit gate."""
from pathlib import Path
import os,sys,json,csv,time,datetime,subprocess,argparse,platform,hashlib,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
import numpy as np,yaml,joblib,scipy,sklearn,neurokit2,pywt,wfdb
from sklearn.metrics import roc_auc_score,average_precision_score
from engine import *
from ecg_research.development.core import patient_weights,fit_preprocessing,fit_candidate,select_candidate

def table(path,rows,fields=None):
 if not rows:return
 fields=fields or list(rows[0]);path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fields,lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(rows)

def environment():
 return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,neurokit=neurokit2.__version__,pywt=pywt.__version__,wfdb=wfdb.__version__,joblib=joblib.__version__)

def tracked_inventory():
 names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
 return {p:sha(ROOT/p) for p in names if p and (ROOT/p).is_file()}

def check_originals(inv):
 bad=[p for p,h in inv.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
 if bad:raise ValueError('Original tracked artifact changed')
 if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=inv_head:raise ValueError('GitHEAD changed')
 return {'tracked_files_verified_unchanged':len(inv),'changed_files':0,'original_protocol_and_committed_register_unchanged':True}

inv_head=None

def development(args):
 global inv_head
 start=time.monotonic();cfg=json.loads(Path(args.config).read_text());out=HERE/'reports';out.mkdir(exist_ok=True);(HERE/'tables').mkdir(exist_ok=True)
 private=ROOT/'reports/local/af_expanded_measurements_v1';private.mkdir(exist_ok=True,parents=True)
 if subprocess.run(['git','check-ignore','-q',str(private.relative_to(ROOT))],cwd=ROOT).returncode:raise ValueError('Private directory not ignored')
 lock=private/'RUNNING.lock'
 try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.write(fd,str(os.getpid()).encode());os.close(fd)
 except FileExistsError:
  pid=int(lock.read_text())
  try:os.kill(pid,0)
  except ProcessLookupError:lock.unlink();return development(args)
  raise RuntimeError('Supplement development already running')
 try:
  if shutil.disk_usage(ROOT).free<10*2**30:raise ValueError('Insufficient disk reserve')
  inv_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
  if subprocess.check_output(['git','rev-parse','protocol-v1^{}'],cwd=ROOT,text=True).strip()!=cfg['protocol_commit']:raise ValueError('Protocol tag changed')
  for f in ['docs/protocol.md','configs/features.yaml','configs/models.yaml','configs/decomposition.yaml','configs/preprocessing.yaml','configs/statistics.yaml','configs/conventional_measurements_draft.yaml']:
   if (ROOT/f).read_bytes()!=subprocess.check_output(['git','show','protocol-v1:'+f],cwd=ROOT):raise ValueError('Original frozen file changed')
  codefiles=sorted([p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.md'] and 'reports' not in p.parts and 'tables' not in p.parts and p.name not in ['stage3_manifest.json','feature_schema.json']])
  identity=hashlib.sha256(b''.join(p.read_bytes() for p in codefiles)+json.dumps(environment(),sort_keys=True).encode()).hexdigest();work=private/identity[:20];work.mkdir(exist_ok=True);(work/'rr').mkdir(exist_ok=True);(work/'trials').mkdir(exist_ok=True)
  before=work/'original_hashes_PRIVATE.json'
  if before.exists():original=json.loads(before.read_text())
  else:original=tracked_inventory();write_json(before,original)
  check_originals(original)
  completed=work/'development_complete.json'
  if completed.exists():
   receipt=json.loads(completed.read_text());verify_bound_manifest(ROOT,HERE/'stage3_manifest.json');print(json.dumps({'status':'STAGE3_AWAITING_REVIEW','existing_completed_development_reused':True,**receipt}));return
  # Synthetic stage happens before any patient input access.
  testlog=work/'synthetic_tests.log'
  with testlog.open('w') as log:
   tested=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',str(HERE/'tests')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(ROOT/'src')})
  if tested.returncode:raise ValueError('Synthetic tests failed; private testlog')
  print(json.dumps({'stage':1,'synthetic_tests':'PASS'}),flush=True)
  first=json.loads((ROOT/'reports/first_development_execution.json').read_text());old=ROOT/'reports/local/first_development_v1'/first['cache_key'][:20];matrix=old/'matrix_PRIVATE.npz'
  with np.load(matrix,allow_pickle=False) as z:ids=z['ecg_id'];patients=z['patient'];fold=z['fold'];Y=z['labels'];D=z['D'];DI=z['DI']
  assert_development(ids,patients,fold)
  if len(ids)!=19480:raise ValueError('Existing development eligibility unexpectedly changed')
  local=yaml.safe_load((ROOT/'configs/datasets.local.yaml').read_text());plus=Path(local['ptbxl_plus']['root']);source=plus/'features/unig_features.csv';dictionary=plus/'features/feature_description.csv'
  hashes={}
  for line in (plus/'SHA256SUMS.txt').read_text().splitlines():
   h,n=line.split(maxsplit=1);hashes[n.lstrip('*').removeprefix('./')]=h
  for q in [source,dictionary]:
   if sha(q)!=hashes[str(q.relative_to(plus))]:raise ValueError('Measurement source/dictionary checksum failure')
  mcfg=yaml.safe_load((ROOT/'configs/conventional_measurements_draft.yaml').read_text());mfields=list(mcfg['global_measurements'])+[f'{w}_{l}' for w in mcfg['lead_measurements'] for l in mcfg['lead_order']]
  # Parse measurements only after membership in the explicitly folds1–9 ID set.
  allvalues,reasoncodes=read_selected_columns(source,ids,mfields+P_FIELDS);M=allvalues[:,:30];A=allvalues[:,30:]
  second=json.loads((ROOT/'reports/secondary_development_execution.json').read_text());prior=ROOT/'reports/local/secondary_development_v1'/second['cache_key'][:20]/'matrix_PRIVATE.npz'
  with np.load(prior,allow_pickle=False) as z:
   if not np.array_equal(M,z['M'],equal_nan=True):raise ValueError('Original30measurements differ from verified development cache')
  definitions=dictionary_verification(plus,P_FIELDS);train=fold<=8;selection=fold==9;newgate=gate_measurements(P_FIELDS,A,patients,train)
  table(HERE/'tables/P_trainability.csv',newgate);write_json(out/'P_dictionary_verification.json',definitions)
  if not all(g['pass_gate'] for g in newgate):raise ValueError('P trainability gate failed; no fitting or substitution')
  print(json.dumps({'stage':'P_pre_fit_gate','status':'PASS','four_required_headers_units_and_training_gate_verified':True}),flush=True)
  info=json.loads((ROOT/'reports/phase_3_processing.json').read_text());tc=ROOT/'reports/local/phase_03'/info['pipeline_fingerprint'][:20];records={}
  with (tc/'records_PRIVATE.jsonl').open() as f:
   for line in f:
    if line.strip():r=json.loads(line);records[r['ecg_id']]=r
  featurecfg=yaml.safe_load((ROOT/'configs/features.yaml').read_text());R=np.empty((len(ids),3));counts=np.empty(len(ids),int);total=np.empty(len(ids),int);warnings=np.empty(len(ids),int);why=[];inputs=[]
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
   for begin in range(0,len(ids),64):
    if time.monotonic()-start>cfg['wall_budget_seconds']:raise TimeoutError('Bounded deadline; saved extraction/trials remain resumable')
    tasks=[]
    for k in range(begin,min(begin+64,len(ids))):
     rid=int(ids[k]);fq=old/'features'/f'{rid}_PRIVATE.npz'
     if fold[k]<=8:
      record=records[rid];q=tc/record['output_file']
      if sha(q)!=record['output_sha256']:raise ValueError('Original processed source identity changed')
     else:
      q=old/'fold9'/f'{rid}_PRIVATE.npz';receipt=json.loads(q.with_suffix('.json').read_text())
      if sha(q)!=receipt['output_sha256']:raise ValueError('Original fold9processed source identity changed')
     tasks.append((str(ROOT),str(q),str(fq),str(work/'rr'/f'{rid}_PRIVATE.npz'),featurecfg));inputs.append({'processed_waveform':str(q.relative_to(ROOT)),'source_sha256':sha(q),'feature_file':str(fq.relative_to(ROOT)),'feature_sha256':sha(fq)})
    for k,result in enumerate(pool.map(extract_task,tasks),begin):R[k]=result['rr'];counts[k]=int(result['interior_peaks']);total[k]=int(result['total_peaks']);warnings[k]=int(result['warnings']);why.append(str(result['reason']))
    if begin%512==0:
     progress={'stage':'repeated_development_extraction','complete':min(begin+64,len(ids)),'total':len(ids),'seconds':time.monotonic()-start};write_json(work/'progress.json',progress);print(json.dumps(progress),flush=True)
  rr_gate=gate_measurements(RR_FIELDS,R,patients,train);table(HERE/'tables/RR_trainability.csv',rr_gate)
  if not all(g['pass_gate'] for g in rr_gate):raise ValueError('RR gate failed; no fitting or substitution')
  Z=indicators(M,R,A);zfields=['missing__'+c for c in mfields+P_FIELDS]+['missing__RR_block'];assert Z.shape==(len(ids),35)
  save_npz(work/'development_matrix_PRIVATE.npz',D=D,DI=DI,M=M,R=R,P=A,Z=Z,labels=Y[:,1],patient=patients,ecg_id=ids,fold=fold,interior_peaks=counts,total_peaks=total,detector_warnings=warnings,source_reason_codes=reasoncodes)
  write_json(work/'input_inventory_PRIVATE.json',{'original_development_matrix':{'path':str(matrix.relative_to(ROOT)),'sha256':sha(matrix)},'original_M_matrix':{'path':str(prior.relative_to(ROOT)),'sha256':sha(prior)},'measurement_source':{'path':str(source),'sha256':sha(source)},'dictionary':{'path':str(dictionary),'sha256':sha(dictionary)},'waveforms':inputs})
  # Descriptive stratification only, after label-blind features and gate definitions.
  availability=[];distributions=[];Xnew=np.column_stack([M,R,A]);fields=mfields+RR_FIELDS+P_FIELDS
  for part,mask in [('training',train),('selection',selection)]:
   for status,sub in [('all',mask),('AF_positive',mask&(Y[:,1]==1)),('AF_negative',mask&(Y[:,1]==0))]:
    for j,c in enumerate(fields):
     v=Xnew[sub,j];finite=np.isfinite(v);availability.append(dict(partition=part,label_group=status,field=c,ECGs=int(sub.sum()),finite=int(finite.sum()),missing=int((~finite).sum()),missing_fraction=float((~finite).mean())))
   for j,c in enumerate(fields):
    v=Xnew[mask,j];v=v[np.isfinite(v)];distributions.append(dict(partition=part,field=c,finite=len(v),zeros=int((v==0).sum()),negative=int((v<0).sum()),minimum=float(v.min()) if len(v) else None,q25=float(np.quantile(v,.25)) if len(v) else None,median=float(np.median(v)) if len(v) else None,q75=float(np.quantile(v,.75)) if len(v) else None,maximum=float(v.max()) if len(v) else None))
  table(HERE/'tables/measurement_availability.csv',availability);table(HERE/'tables/numeric_value_summary.csv',distributions)
  rates=[]
  for part,mask in [('training',train),('selection',selection)]:
   for band in ['<60','60-<100','100-<150','150-<200','>=200','missing','nonpositive']:
    sub=mask&np.array([rate_band(v)==band for v in M[:,0]]);n=int(sub.sum())
    rates.append(dict(partition=part,ventricular_rate_band_bpm=band,ECGs=n,median_interior_peaks=float(np.median(counts[sub])) if n else None,min_interior_peaks=int(counts[sub].min()) if n else None,max_interior_peaks=int(counts[sub].max()) if n else None,six_peak_available=int(np.sum(sub&(counts>=6))),insufficient_peaks=int(np.sum(sub&(counts<6))),insufficient_fraction=float(np.mean(counts[sub]<6)) if n else None,detector_warning_records=int(np.sum(sub&(warnings>0))),detector_warning_events=int(warnings[sub].sum())))
  table(HERE/'tables/detector_by_rate.csv',rates)
  peakdist=[]
  for part,mask in [('training',train),('selection',selection)]:
   for n in np.unique(counts[mask]):peakdist.append(dict(partition=part,interior_peaks=int(n),ECGs=int(np.sum(mask&(counts==n)))))
  table(HERE/'tables/interior_peak_distribution.csv',peakdist)
  failures=[]
  for part,mask in [('training',train),('selection',selection)]:
   for reason in sorted(set(why)):failures.append(dict(partition=part,reason=reason,ECGs=int(np.sum(mask&(np.array(why)==reason)))))
  table(HERE/'tables/extraction_status.csv',failures)
  ir=[];duplicates=[]
  for part,mask in [('training',train),('selection',selection)]:
   for j,c in enumerate(zfields):
    n=int(Z[mask,j].sum());fraction=n/int(mask.sum());ir.append(dict(partition=part,indicator=c,ones=n,zeros=int(mask.sum())-n,constant=n==0 or n==mask.sum(),near_constant=min(fraction,1-fraction)<.01))
   for i,c in enumerate(zfields):
    for j in range(i):
     if np.array_equal(Z[mask,i],Z[mask,j]):duplicates.append(dict(partition=part,indicator=c,identical_to=zfields[j],both_constant=bool(np.ptp(Z[mask,i])==0)))
  table(HERE/'tables/indicator_properties.csv',ir);table(HERE/'tables/duplicate_indicators.csv',duplicates)
  # Exactly five models; fixed original seven-C search, patient-weighted training only.
  modelcfg=yaml.safe_load((ROOT/'configs/models.yaml').read_text());w=patient_weights(patients[train]);perform=[];trialrows=[];selectedfiles={};preds={}
  for name in MODELS:
   X=model_inputs(name,D,DI,M,R,A,Z);assert X.shape[1]==cfg['models'][name]
   a,b,imputer,scaler=fit_preprocessing(X[train],X[selection],w);candidates=[]
   for C in modelcfg['C_grid']:
    file=work/'trials'/f'{name}_C{C:g}.joblib'
    if file.exists():
     saved=joblib.load(file)
     if saved['identity']!=identity:raise ValueError('Trial configuration changed')
    else:
     model,score,result=fit_candidate(a,Y[train,1],b,Y[selection,1],w,C,modelcfg);saved=dict(identity=identity,model=model,imputer=imputer,scaler=scaler,result=result,fold9_predictions=score);tmp=file.with_suffix('.partial');joblib.dump(saved,tmp);tmp.replace(file)
    candidates.append(saved['result']);trialrows.append({'model':name,**saved['result'],'warning_categories':'|'.join(saved['result']['warning_categories'])})
   chosen=select_candidate(candidates)
   if chosen is None:raise ValueError('No converged candidate; affected model nonestimable; no search expansion')
   file=work/'trials'/f"{name}_C{chosen['C']:g}.joblib";selectedfiles[name]=str(file.relative_to(ROOT));s=joblib.load(file);score=s['model'].predict_proba(s['scaler'].transform(s['imputer'].transform(X[selection])))[:,1]
   if not np.array_equal(score,s['fold9_predictions']):raise ValueError('Selected development prediction replay mismatch')
   preds[name]=score;perform.append(dict(model=name,features=X.shape[1],selected_C=chosen['C'],AUROC=float(roc_auc_score(Y[selection,1],score)),average_precision=float(average_precision_score(Y[selection,1],score)),iterations=chosen['iterations'],converged=True,selection_ECGs=int(selection.sum()),selection_patients=len(np.unique(patients[selection])),positive_ECGs=int(Y[selection,1].sum()),negative_ECGs=int((Y[selection,1]==0).sum())))
   print(json.dumps({'stage':'model_complete','model':name,'selected_C':chosen['C'],'fold9_AUROC':perform[-1]['AUROC']}),flush=True)
  save_npz(work/'selection_predictions_PRIVATE.npz',**preds,labels=Y[selection,1],patient=patients[selection],ecg_id=ids[selection]);table(HERE/'tables/fold9_development_performance.csv',perform);table(HERE/'tables/convergence.csv',trialrows)
  preservation=check_originals(original);write_json(out/'preservation.json',preservation)
  verification={'stage1_synthetic_tests':'PASS','synthetic_log':str(testlog.relative_to(ROOT)),'development_ECGs':len(ids),'training_ECGs':int(train.sum()),'selection_ECGs':int(selection.sum()),'patient_overlap':0,'peak_repetitions_per_record':2,'peak_positions_exact_agreement_records':len(ids),'historical_peak_exact_agreement_records':len(ids),'RR_features_and_masks_exact_agreement_records':len(ids),'original_M_exact_agreement':True,'selected_prediction_replay_exact':True,'fold10_access':False,'external_access':False,'five_models_only':True,'new_candidate_fits_maximum':35,'new_P_fields_finite_handling':'same as original;no sentinel guessing','originals':preservation}
  write_json(out/'development_verification.json',verification)
  names=[]
  import itertools
  from ecg_research.utils.protocol_contract import LEADS,WINDOWS,STATS
  names=[f'{l}__{lo}_{hi}__{s}'for l in LEADS for lo,hi in WINDOWS for s in STATS]
  schema={'D_main':names+fields+zfields,'DI_main':names+fields+zfields,'D_no_indicators':names+fields,'DI_no_indicators':names+fields,'indicators_only':zfields,'M_fields':mfields,'P_dictionary':definitions,'RR_formulas':cfg['rr'],'missing_policy':cfg['numeric_handling']};write_json(HERE/'feature_schema.json',schema)
  # Public/aggregate manifest references an ignored input inventory, never individual record paths.
  bound=set(original)|set(selectedfiles.values())|{str(p.relative_to(ROOT)) for p in codefiles}|{str((HERE/'feature_schema.json').relative_to(ROOT)),str((work/'input_inventory_PRIVATE.json').relative_to(ROOT)),str((work/'development_matrix_PRIVATE.npz').relative_to(ROOT)),str((work/'selection_predictions_PRIVATE.npz').relative_to(ROOT)),str((ROOT/'configs/datasets.local.yaml').relative_to(ROOT))}
  manifest={'identifier':'af-expanded-measurements-v1-stage3','status':'FROZEN_FOR_AUTHOR_REVIEW_NOT_APPROVED_FOR_FOLD10','chronology':cfg['chronology'],'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_protocol_commit':cfg['protocol_commit'],'original_HEAD':inv_head,'configuration_sha256':sha(args.config),'pipeline_identity':identity,'selected_models':selectedfiles,'feature_counts':cfg['models'],'source_sha256':{'UniG':sha(source),'dictionary':sha(dictionary),'PTB_index_previously_verified':first['source_metadata_sha256'],'PTB_checksum_manifest':sha(Path(local['ptbxl']['root'])/'SHA256SUMS.txt')},'software_versions':environment(),'planned_bootstrap':cfg['bootstrap'],'input_inventory':str((work/'input_inventory_PRIVATE.json').relative_to(ROOT)),'bound_files':[{'path':p,'sha256':sha(ROOT/p)}for p in sorted(bound)],'fold10_access_during_development':False,'approval_receipt_created':False,'original_register_and_results_preserved':True}
  write_json(HERE/'stage3_manifest.json',manifest);digest=sha(HERE/'stage3_manifest.json');delta=next(x['AUROC']for x in perform if x['model']=='DI_main')-next(x['AUROC']for x in perform if x['model']=='D_main')
  summary={'status':'STAGE3_AWAITING_AUTHOR_REVIEW','chronology':cfg['chronology'],'main_fold9_delta_AUROC':delta,'without_indicators_fold9_delta_AUROC':next(x['AUROC']for x in perform if x['model']=='DI_no_indicators')-next(x['AUROC']for x in perform if x['model']=='D_no_indicators'),'performance':perform,'manifest':str((HERE/'stage3_manifest.json').relative_to(ROOT)),'manifest_sha256':digest,'runtime_seconds':time.monotonic()-start,'no_fold9_inferential_CI_or_P':True,'no_fold10_access':True,'required_author_review':'measurement reliability and unknown source semantics;no direction-based readiness'}
  write_json(out/'development_results.json',summary);write_json(completed,summary);print(json.dumps(summary,indent=2),flush=True)
 finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(HERE/'analysis.json'));ap.add_argument('--stage',choices=['development','evaluate'],default='development');ap.add_argument('--manifest',default=str(HERE/'stage3_manifest.json'));ap.add_argument('--approval',default=str(ROOT/'reports/local/af_expanded_measurements_v1/approval.json'));ap.add_argument('--resume',action='store_true');args=ap.parse_args()
 try:
  if args.stage=='evaluate':
   require_approval(ROOT,args.manifest,args.approval)
   from evaluate import execute
   execute(ROOT,HERE,args.manifest,args.approval)
  else:development(args)
 except Exception:
  import traceback
  dest=ROOT/'reports/local/af_expanded_measurements_v1';dest.mkdir(parents=True,exist_ok=True);(dest/'error_PRIVATE.txt').write_text(traceback.format_exc());print(json.dumps({'status':'PAUSED','reason':'Detailed error saved privately;no automatic scientific substitution'}));sys.exit(2)
