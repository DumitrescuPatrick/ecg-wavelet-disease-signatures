"""Future protected evaluation. Not invoked by development; explicit approval required."""
from pathlib import Path
import json,datetime,os
import numpy as np,yaml,joblib
from sklearn.metrics import roc_auc_score,average_precision_score
from engine import *

def execute(root,here,manifest,approval):
 # This gate precedes every source locator, record, label or testprediction read.
 m=require_approval(root,manifest,approval);root=Path(root);here=Path(here)
 from ecg_research.confirmation.primary_intake import index_rows,checksum_table,record_path,read_native
 from ecg_research.preprocessing.pipeline import frozen_spec,branches
 from ecg_research.development.core import target_labels,feature_pair
 from ecg_research.confirmation.statistics import paired_bootstrap
 digest=sha(manifest);private=root/'reports/local/af_expanded_measurements_v1/evaluation'/digest[:20];private.mkdir(parents=True,exist_ok=True)
 receipt=private/'complete_PRIVATE.json'
 if receipt.exists():return json.loads(receipt.read_text())
 lock=private/'RUNNING.lock'
 fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  cfg=json.loads((here/'analysis.json').read_text());inventory=json.loads((root/m['input_inventory']).read_text());local=yaml.safe_load((root/'configs/datasets.local.yaml').read_text());source=Path(local['ptbxl']['root']);plus=Path(local['ptbxl_plus']['root']);table=plus/'features/unig_features.csv'
  if sha(table)!=m['source_sha256']['UniG']:raise ValueError('Measurement source changed')
  spec=frozen_spec(root);features=yaml.safe_load((root/'configs/features.yaml').read_text());labels=yaml.safe_load((root/'configs/label_mapping_draft.yaml').read_text());schema=json.loads((here/'feature_schema.json').read_text());h=sha(source/'SHA256SUMS.txt')
  if h!=m['source_sha256']['PTB_checksum_manifest']:raise ValueError('PTB checksum manifest changed')
  rows=index_rows(source/'ptbxl_database.csv',m['source_sha256']['PTB_index_previously_verified'],10);hashes=checksum_table(source/'SHA256SUMS.txt',h)
  datafile=next(e['path']for e in m['bound_files']if e['path'].endswith('development_matrix_PRIVATE.npz'))
  with np.load(root/datafile,allow_pickle=False)as z:development_ids=set(z['ecg_id']);development_patients=set(z['patient'])
  ds=[];dis=[];rs=[];ys=[];patients=[];ids=[];failures={}
  for row in rows:
   if row['ecg_id']in development_ids or row['patient']in development_patients:raise ValueError('Patient/record overlap')
   if not row['age_group'].startswith('adult_'):continue
   y=target_labels(row['scp_codes'],labels)[1]
   if y<0:continue
   for ext in ['.hea','.dat']:
    q=record_path(source,row['filename_hr']+ext)
    if sha(q)!=hashes[row['filename_hr']+ext]:raise ValueError('Source identity/integrity changed')
   from ecg_research.preprocessing.pipeline import TechnicalExclusion
   try:
    x,_=branches(read_native(record_path(source,row['filename_hr']),spec),spec['config'],spec['fir']);d,di,p,mask,checks=feature_pair(x,features,spec['decomposition']);rr,n,reason=rr_features(p)
   except TechnicalExclusion as e:failures[str(e)]=failures.get(str(e),0)+1;continue
   ds.append(d);dis.append(di);rs.append(rr);ys.append(y);patients.append(row['patient']);ids.append(row['ecg_id'])
  D=np.array(ds);DI=np.array(dis);R=np.array(rs);Y=np.array(ys);patient=np.array(patients);ids=np.array(ids)
  values,codes=read_selected_columns(table,ids,schema['M_fields']+P_FIELDS);M=values[:,:30];A=values[:,30:];Z=indicators(M,R,A);pred={};metrics=[]
  for name in MODELS:
   bundle=joblib.load(root/m['selected_models'][name]);X=model_inputs(name,D,DI,M,R,A,Z);pred[name]=bundle['model'].predict_proba(bundle['scaler'].transform(bundle['imputer'].transform(X)))[:,1]
   metrics.append(dict(model=name,AUROC=float(roc_auc_score(Y,pred[name])),average_precision=float(average_precision_score(Y,pred[name]))))
  main=paired_bootstrap(Y,pred['D_main'],pred['DI_main'],patient);sensitivity=paired_bootstrap(Y,pred['D_no_indicators'],pred['DI_no_indicators'],patient);sensitivity.pop('P_one_sided',None)
  result={'chronology':cfg['chronology'],'description':'Post hoc supplementary evaluation on a previously examined test set','manifest_sha256':digest,'ECGs':len(ids),'patients':len(set(patient)),'positive_ECGs':int(Y.sum()),'negative_ECGs':int((Y==0).sum()),'metrics':metrics,'main_exploratory_comparison':main,'descriptive_no_indicator_comparison':sensitivity,'technical_exclusions':failures,'original_Holm_families_modified':False,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
  save_npz(private/'predictions_PRIVATE.npz',**pred,labels=Y,patient=patient,ecg_id=ids);write_json(here/'reports/supplementary_evaluation.json',result);write_json(receipt,{'result_sha256':sha(here/'reports/supplementary_evaluation.json'),'manifest_sha256':digest});return result
 finally:lock.unlink(missing_ok=True)
