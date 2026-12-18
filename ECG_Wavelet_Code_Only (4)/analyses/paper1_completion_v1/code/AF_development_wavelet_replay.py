"""Exact development-only wavelet/feature and locked-model replay before AF access."""
from pathlib import Path
import sys,json,hashlib,time,os,shutil,platform,importlib.metadata
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'))
import numpy as np,yaml,joblib,pywt
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from engine import sha,write_json,save_npz,rr_features,indicators,model_inputs,MODELS,verify_bound_manifest
from ecg_research.development.core import feature_pair
O=ROOT/'analyses/paper1_completion_v1';P=ROOT/'reports/local/paper1_finalization_v2';REPORT=O/'reports/finalization_v2/AF_EXACT_DEVELOPMENT_REPLAY.json'
@lru_cache(None)
def cfg():return yaml.safe_load((ROOT/'configs/features.yaml').read_text()),yaml.safe_load((ROOT/'configs/decomposition.yaml').read_text())
def task(t):
 q,expected,target,identity=t;q=ROOT/q;target=Path(target)
 if target.exists():
  with np.load(target,allow_pickle=False)as z:
   if str(z['identity'])!=identity:raise ValueError('Replay checkpoint identity changed')
   return z['D'],z['DI'],z['R']
 if sha(q)!=expected:raise ValueError('Development waveform input integrity changed; path suppressed')
 with np.load(q,allow_pickle=False)as z:x=z['primary_mv']
 fc,dc=cfg();d,di,peaks,mask,checks=feature_pair(x,fc,dc);r,_,_=rr_features(peaks);save_npz(target,D=d,DI=di,R=r,identity=np.array(identity));return d,di,r

def run():
 mfile=ROOT/'reports/local/af_expanded_measurements_v1/proposed_gate_fix_manifest.json';assert sha(mfile)=='37523feb2f5f3d46a0e5b85147ccea4a278b933503442a376a932a932740995b';m=verify_bound_manifest(ROOT,mfile);invpath=ROOT/m['input_inventory'];inventory=json.loads(invpath.read_text());matrix=ROOT/next(e['path']for e in m['bound_files']if e['path'].endswith('development_matrix_PRIVATE.npz'));work=matrix.parent
 with np.load(matrix,allow_pickle=False)as z:data={k:z[k]for k in ['ecg_id','patient','fold','labels','D','DI','M','R','P','Z']}
 assert len(np.unique(data['ecg_id']))==len(data['ecg_id'])and np.isin(data['fold'],range(1,10)).all();assert not(set(data['patient'][data['fold']<=8])&set(data['patient'][data['fold']==9]))
 env=json.loads((P/'AF_runtime_identity_PRIVATE.json').read_text());identity=hashlib.sha256(json.dumps({'environment':{k:v for k,v in env.items()if k!='recorded_utc'},'source_code':sha(Path(__file__)),'core':sha(ROOT/'src/ecg_research/development/core.py'),'contract':sha(ROOT/'src/ecg_research/utils/protocol_contract.py'),'features':sha(ROOT/'configs/features.yaml'),'decomposition':sha(ROOT/'configs/decomposition.yaml'),'inventory':sha(invpath),'frozen_matrix':sha(matrix)},sort_keys=True).encode()).hexdigest();cache=P/'AF_wavelet_replay'/identity[:20];cache.mkdir(parents=True,exist_ok=True)
 mapping={int(Path(e['feature_file']).name.split('_PRIVATE')[0]):e for e in inventory['waveforms']};assert set(mapping)==set(map(int,data['ecg_id']))
 D=np.empty_like(data['D']);DI=np.empty_like(data['DI']);R=np.empty_like(data['R']);start=time.monotonic()
 with ProcessPoolExecutor(max_workers=2)as pool:
  for begin in range(0,len(D),64):
   if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('8GiB reserve;private exact-replay checkpoints retained')
   tasks=[]
   for rid in data['ecg_id'][begin:begin+64]:e=mapping[int(rid)];tasks.append((e['processed_waveform'],e['source_sha256'],str(cache/f'{int(rid)}_PRIVATE.npz'),identity))
   for k,(d,di,r)in enumerate(pool.map(task,tasks),begin):D[k]=d;DI[k]=di;R[k]=r
   if begin%1024==0:print(json.dumps({'stage':'AF_development_wavelet_recompute','complete':min(begin+64,len(D)),'total':len(D),'elapsed_seconds':time.monotonic()-start}),flush=True)
 Z=indicators(data['M'],R,data['P']);comparison=[]
 for name,fresh in [('D',D),('DI',DI),('R',R),('Z',Z)]:
  old=data[name];finite=np.isfinite(fresh)&np.isfinite(old);diff=np.abs(fresh[finite]-old[finite]);mask=(np.isfinite(fresh)!=np.isfinite(old));nan=(np.isnan(fresh)!=np.isnan(old));different=np.zeros_like(mask);different[finite]=fresh[finite]!=old[finite];records=(mask|nan|different).any(axis=1)
  comparison.append({'representation':name,'shape':list(fresh.shape),'shape_identical':fresh.shape==old.shape,'missingness_mismatch_elements':int(nan.sum()),'nonfinite_mask_mismatch_elements':int(mask.sum()),'finite_value_mismatch_elements':int(different.sum()),'records_with_any_mismatch':int(records.sum()),'maximum_absolute_difference':float(diff.max())if len(diff)else 0.,'exact':bool(np.array_equal(fresh,old,equal_nan=True))})
  if records.any():save_npz(cache/(name+'_mismatch_records_PRIVATE.npz'),ecg_id=data['ecg_id'][records])
 selection=data['fold']==9;prediction_checks=[];fresh_scores={};old_scores={}
 with np.load(work/'selection_predictions_PRIVATE.npz',allow_pickle=False)as z:
  order={int(r):k for k,r in enumerate(z['ecg_id'])};alignment=np.array([order[int(r)]for r in data['ecg_id'][selection]]);assert len(order)==int(selection.sum())
  for name in MODELS:
   bundle=joblib.load(ROOT/m['selected_models'][name]);X=model_inputs(name,D,DI,data['M'],R,data['P'],Z);assert X.shape[1]==m['feature_counts'][name];score=bundle['model'].predict_proba(bundle['scaler'].transform(bundle['imputer'].transform(X[selection])))[:,1];oldscore=z[name][alignment];fresh_scores[name]=score;old_scores[name]=oldscore;prediction_checks.append({'model':name,'selection_ECGs':len(score),'changed_predictions':int(np.sum(score!=oldscore)),'maximum_absolute_difference':float(np.max(np.abs(score-oldscore))),'exact':bool(np.array_equal(score,oldscore))})
 save_npz(cache/'recomputed_matrix_PRIVATE.npz',D=D,DI=DI,R=R,Z=Z,ecg_id=data['ecg_id'],fold=data['fold']);save_npz(cache/'replayed_fold9_predictions_PRIVATE.npz',**fresh_scores,ecg_id=data['ecg_id'][selection])
 status='PASS'if all(r['exact']for r in comparison+prediction_checks)else'BLOCKED_EXACT_REPLAY_DISCREPANCY';first=next((r['representation']for r in comparison if not r['exact']),next((r['model']for r in prediction_checks if not r['exact']),None))
 columns=[lead+'__'+window+'__'+summary for lead in yaml.safe_load((ROOT/'configs/conventional_measurements_draft.yaml').read_text())['lead_order']for window in cfg()[0]['region_names']for summary in cfg()[0]['summaries']];assert len(columns)==240
 write_json(REPORT,{'status':status,'exact_criterion':'np.array_equal(equal_nan=True)forfeatures;np.array_equalforpredictions;zero numerical tolerance;no posthoc tolerance introduced','development_ECGs':len(D),'allowed_waveform_folds':[1,2,3,4,5,6,7,8,9],'fold10_inputs_read':False,'external_inputs_read':False,'wavelet_feature_cache_bypassed':True,'checkpoint_identity':identity,'frozen_matrix_sha256':sha(matrix),'waveform_inventory_sha256':sha(invpath),'feature_columns_sha256':hashlib.sha256(json.dumps(columns).encode()).hexdigest(),'record_alignment':'unique ECG identifiers matched against bound inventory and selection-prediction IDs','column_alignment':'frozen lead/window/summary schema,240columns','feature_comparisons':comparison,'fold9_prediction_checks':prediction_checks,'first_divergence_stage':first,'private_replay_matrix_sha256':sha(cache/'recomputed_matrix_PRIVATE.npz'),'private_runtime_identity_sha256':sha(P/'AF_runtime_identity_PRIVATE.json'),'no_fitting':True,'elapsed_seconds':time.monotonic()-start})
 print('AF_EXACT_DEVELOPMENT_REPLAY',status,flush=True)
if __name__=='__main__':run()
