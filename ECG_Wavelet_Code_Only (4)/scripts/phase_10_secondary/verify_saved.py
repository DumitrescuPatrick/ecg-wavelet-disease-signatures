#!/usr/bin/env python3
"""Verify all24saved contrasts using original scores and identical frozen draw streams."""
from pathlib import Path
import csv,hashlib,json,subprocess,importlib.util
import numpy as np
from sklearn.metrics import roc_auc_score
from ecg_research.confirmation.lock import sha,verify,resolve,load_logistic
from ecg_research.confirmation.primary_intake import atomic_json
P=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('original_primary_verifier',P/'scripts/phase_10/verification/verify_primary_saved.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper);auc_function=helper.auc_function

def main():
 base=P/'reports/local/phase_10_secondary_v1';m=json.loads((base/'analysis_lock.json').read_text());verify(P,m,load_bundles=False);identity=sha(base/'analysis_lock.json');private=base/identity[:20];out=P/'reports/phase_10_secondary_v1';r=json.loads((out/'secondary_results.json').read_text());done=json.loads((private/'complete_PRIVATE.json').read_text())
 assert done['results_sha256']==sha(out/'secondary_results.json') and done['prediction_sha256']==sha(private/'predictions_PRIVATE.npz')
 assert r['family_sizes']=={'A_weak':6,'B_conventional':6,'C_controls':12} and len(r['results'])==24
 with np.load(private/'matrix_PRIVATE.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
 with np.load(resolve(P,m['primary_prediction']),allow_pickle=False) as z:
  assert np.array_equal(z['ecg_id'],data['ecg_id']) and np.array_equal(z['labels'],data['labels']) and np.array_equal(z['patient'],data['patient'])
 predictions=np.load(private/'predictions_PRIVATE.npz',allow_pickle=False);Y=data['labels'];patient=data['patient'];D=data['D'];DI=data['DI'];F=data['F'];valid=data['valid'];missing=data['missing_input'];M=data.get('M')
 columns=['MI_pattern','AF','LBBB','RBBB','LVH','first_degree_AVB'];prob_error=0.;auc_error=0.;ci_error=0.;raw_p_error=0.;verifyrows=[];boot={}
 power=np.zeros((21,7));peak_records=0
 for i,rid in enumerate(data['ecg_id']):
  if missing[i]:continue
  q=private/'features_PRIVATE'/f'{rid}_PRIVATE.npz';receipt=json.loads(q.with_suffix('.json').read_text());assert sha(q)==receipt['feature_sha256'] and receipt['identity']==identity
  with np.load(q,allow_pickle=False) as z:
   assert np.array_equal(F[i],z['F'],equal_nan=True) and np.array_equal(valid[i],z['valid']);power+=z['powers'];peak_records+=1
 assert np.array_equal(power,np.array(r['power_sums_by_control']))
 for row in r['results']:
  c,kind=row['condition'],row['contrast'];j=columns.index(c);key=row['register_id'];eligible=predictions[key+'__eligible'];a=predictions[key+'__reference'];b=predictions[key+'__alternative'];basevalid=Y[:,j]>=0
  indices=[0] if kind=='weak' else list(range(1,11)) if kind=='phase' else list(range(11,21)) if kind=='noise' else []
  expected=basevalid if kind=='conventional' else basevalid&valid[:,indices].all(axis=1)
  assert np.array_equal(eligible,expected)
  if row['input_status']=='BLOCKED':
   assert row['delta'] is None and row['CI95'] is None and row['P_one_sided']==1;verifyrows.append({'register_id':key,'status':'BLOCKED_AS_REPORTED','reason':row['required_input_blocker']});continue
  y=Y[eligible,j];p=patient[eligible]
  assert (len(y),len(np.unique(p)),len(np.unique(p[y==1])))==(row['eligible_ECGs'],row['eligible_patients'],row['positive_patients'])
  if len(np.unique(y))<2:
   assert row['delta'] is None and row['CI95'] is None and row['P_one_sided']==1;verifyrows.append({'register_id':key,'status':'PASS_NONESTIMABLE'});continue
  mapping=m['analysis_map']['secondary_families'][c]
  if kind=='conventional':items=[(mapping['DM'],np.column_stack([D[eligible],M[eligible]]),a),(mapping['DMI'],np.column_stack([DI[eligible],M[eligible]]),b)]
  else:
   items=[(mapping['DI'],DI[eligible],b)];keys=[mapping['weak_reference']] if kind=='weak' else mapping[kind];items += [(k,F[eligible,n],a[kidx]) for kidx,(k,n) in enumerate(zip(keys,indices))]
  for artifact,X,expectedscore in items:
   model=load_logistic(P,m,artifact);score=model['model'].predict_proba(model['scaler'].transform(model['imputer'].transform(X)))[:,1];e=float(np.max(abs(score-expectedscore)));prob_error=max(prob_error,e);assert e<=1e-14
  aa=a if a.ndim==2 else a[None,:];funcs=[auc_function(y,q) for q in aa];other=auc_function(y,b);ones=np.ones(len(y));point_ref=np.mean([f(ones) for f in funcs]);point_alt=other(ones);delta=point_alt-point_ref
  e=max(abs(point_ref-row['reference_AUROC']),abs(point_alt-row['alternative_AUROC']),abs(delta-row['delta']),abs(point_ref-np.mean([roc_auc_score(y,q) for q in aa])),abs(point_alt-roc_auc_score(y,b)));auc_error=max(auc_error,e);assert e<=1e-14
  unique,inverse=np.unique(p,return_inverse=True);rng=np.random.default_rng(314159);values=[];invalid=0;drawhash=hashlib.sha256()
  for _ in range(10000):
   mult=np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique));drawhash.update(mult.astype('<i8').tobytes());w=mult[inverse];d=other(w)-np.mean([f(w) for f in funcs])
   if np.isfinite(d):values.append(d)
   else:invalid+=1
  values=np.asarray(values);boot[key]=values;available=len(values)>=9500;interval=np.percentile(values,[2.5,97.5]) if available else None;pv=(1+np.count_nonzero(values-delta>=delta))/(len(values)+1) if available else 1.
  assert (len(values),invalid)==(row['valid_draws'],row['invalid_draws'])
  if interval is None:assert row['CI95'] is None
  else:
   e=float(np.max(abs(interval-row['CI95'])));ci_error=max(ci_error,e);assert e<=1e-14
  raw_p_error=max(raw_p_error,abs(pv-row['P_one_sided']));assert pv==row['P_one_sided']
  verifyrows.append({'register_id':key,'status':'PASS','paired_counts_verified':True,'selected_model_replay':True,'original10000patientdraws_verified':True,'draw_stream_sha256':drawhash.hexdigest(),'valid_draws':len(values),'invalid_draws':invalid,'surrogate_AUROC_aggregation':'mean per-draw AUROCs inside each replicate' if len(funcs)==10 else 'single comparator'})
 for fam,n in r['family_sizes'].items():
  rows=[x for x in r['results'] if x['family']==fam];assert len(rows)==n;order=sorted(range(n),key=lambda k:(rows[k]['P_one_sided'],k));running=0.
  for rank,k in enumerate(order):running=max(running,(n-rank)*rows[k]['P_one_sided']);assert abs(min(1.,running)-rows[k]['P_Holm_within_family'])<=1e-15
 for f in ['reports/phase_10_primary_report.md','reports/phase_10_primary_preflight.json','reports/phase_10_primary_verification.json','reports/phase_10_primary_v1/95bd5b25ccfda4a2d0b5/primary_results.json','reports/phase_10_primary_v1/95bd5b25ccfda4a2d0b5/primary_results.csv']:
  assert (P/f).read_bytes()==subprocess.check_output(['git','show','ec6b38a:'+f],cwd=P)
 original=json.loads((P/'reports/local/post_training_audit_v1/source_hashes_PRIVATE.json').read_text());assert all(sha(P/f)==digest for f,digest in original.items())
 reg=json.loads((P/'reports/phase_9_primary_first_v1/staging_register.json').read_text());assert sha(P/'reports/phase_9_primary_first_v1/staging_register.json')==m['staging_register_sha256'];assert sum(not x['id'].startswith('PRIMARY_') and x['disposition']=='COMMITTED' for x in reg['entries'])==144
 with (private/'verification_bootstrap_PRIVATE.npz').open('wb') as f:np.savez_compressed(f,**boot)
 verification={'status':'PASS','analyses':verifyrows,'all24_rows_retained':True,'family_sizes_verified':r['family_sizes'],'maximum_prediction_replay_error':prob_error,'maximum_AUROC_error':auc_error,'maximum_CI_error':ci_error,'maximum_rawP_error':raw_p_error,'within_family_Holm_verified':True,'primary_ec6b38a_unchanged':True,'historical_artifacts_unchanged':len(original),'staging_register_unchanged':True,'deferred_register_entries_COMMITTED':144,'newly_completed_authorized_entries':len(r['results']),'remaining_unexecuted_deferred_entries':120,'clinical_intake_base_matches_primary':True,'control_feature_cache_records_verified':peak_records,'power_audit_reproduced':True,'frozen_draws_only':'same seed314159andoriginal populations;no alternative analysis or seed','secondary_results_sha256':sha(out/'secondary_results.json'),'external_access':False,'neural_refits':False}
 atomic_json(out/'verification.json',verification);print(json.dumps({k:v for k,v in verification.items() if k!='analyses'},indent=2))
if __name__=='__main__':main()
