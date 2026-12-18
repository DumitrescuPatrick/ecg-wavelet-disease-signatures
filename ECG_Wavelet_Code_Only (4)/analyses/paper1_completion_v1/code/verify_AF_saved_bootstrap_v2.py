"""Verification-only replay from saved scores;no waveform/model re-evaluation."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'));from engine import write_json,save_npz
from sklearn.metrics import roc_auc_score
O=ROOT/'analyses/paper1_completion_v1';r=json.loads((O/'reports/finalization_v2/AF_EVALUATION_SUMMARY.json').read_text());p=ROOT/'reports/local/af_expanded_measurements_v1/evaluation'/r['manifest_sha256'][:20]
with np.load(p/'predictions_PRIVATE.npz',allow_pickle=False)as z:y=z['labels'];patient=z['patient'];pred=[z[k]for k in ['D_main','DI_main','D_no_indicators','DI_no_indicators']]
u,inv=np.unique(patient,return_inverse=True);rng=np.random.default_rng(314159);boot=np.full((10000,2),np.nan)
for b in range(10000):
 w=np.bincount(rng.integers(0,len(u),size=len(u)),minlength=len(u))[inv]
 if np.sum(w[y==1])==0 or np.sum(w[y==0])==0:continue
 a=[roc_auc_score(y,v,sample_weight=w)for v in pred];boot[b]=[a[1]-a[0],a[3]-a[2]]
checks=[]
for j,key in enumerate(['main','descriptive_no_indicators']):
 values=boot[np.isfinite(boot[:,j]),j];expected=r[key];ci=np.quantile(values,[.025,.975]);error=float(np.max(np.abs(ci-expected['CI95'])));assert len(values)==expected['valid_draws']and error<1e-12
 q={'comparison':key,'CI95_replayed':ci.tolist(),'maximum_endpoint_difference':error,'valid_draws':len(values),'status':'PASS'}
 if j==0:
  d=expected['delta'];pv=(1+np.sum(values-d>=d))/(len(values)+1);assert pv==expected['P_one_sided'];q['P_one_sided_replayed']=float(pv)
 checks.append(q)
save_npz(ROOT/'reports/local/paper1_finalization_v2/AF_verified_bootstrap_PRIVATE.npz',main=boot[:,0],no_indicators=boot[:,1]);write_json(O/'reports/finalization_v2/AF_SAVED_SCORE_STATISTICAL_VERIFICATION.json',{'checks':checks,'unit':'originalpatientclusters;allrecordsandpairedscorescarriedtogether','seed':314159,'requested_draws':10000,'verification_tolerance':1e-12,'tolerance_provenance':'Existingstatisticalarithmeticverificationcriterion;not the exactdevelopmentfeature/predictiongate','no_new_predictions_or_model_selection':True,'original_result_unchanged':True});print('AF saved-score CI/P arithmetic verified;no secondmodel evaluation')
