"""Replay selected-weight inference for integrity only; never fit/select a model."""
from pathlib import Path
import sys,json,numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'))
from ecg_research.neural.models import ECGNet
from ecg_research.neural.training import predict
from engine import sha,write_json
P=ROOT/'reports/local/paper1_completion_v1/final_neural';cfg=yaml.safe_load((ROOT/'configs/neural_development_v1.yaml').read_text());torch.set_num_threads(1);X=np.load(P/'test_inputs_PRIVATE.npy',mmap_mode='r');checks=[]
for kind in cfg['models']:
 for seed in cfg['seeds']:
  q=P/'fits'/f'{kind}_seed{seed}_fold0';summary=json.loads((q/'summary.json').read_text());receipt=json.loads((q/'retained_integrity.json').read_text())
  if sha(q/'best_PRIVATE.pt')!=receipt['best_sha256']or sha(q/'predictions_PRIVATE.npz')!=receipt['prediction_sha256']:raise ValueError('Selected encoder artifact identity failed')
  model=ECGNet(kind);s=torch.load(q/'best_PRIVATE.pt',map_location='cpu',weights_only=False);model.load_state_dict(s['model']);scores,emb=predict(model,X,np.arange(len(X)),'cpu')
  with np.load(q/'predictions_PRIVATE.npz',allow_pickle=False)as z:
   error=float(np.max(np.abs(scores-z['heldout_probabilities'])));embedding_error=float(np.max(np.abs(emb-z['heldout_embeddings'])))
  if error>1e-6 or embedding_error>1e-6:raise ValueError('Selected-weight replay discrepancy; no artifacts corrected')
  checks.append({'model':kind,'seed':seed,'official_evaluation_fold':10,'selected_epoch':summary['best_epoch'],'maximum_score_error':error,'maximum_embedding_error':embedding_error,'status':'PASS'});print('Encoder replay PASS',kind,seed,flush=True)
from sklearn.metrics import roc_auc_score
from ecg_research.development.core import CONDITIONS
with np.load(P/'final_predictions_embeddings_PRIVATE.npz',allow_pickle=False)as z:pred=z['predictions'];Y=z['labels'];patients=z['patient']
rows=json.loads((ROOT/'analyses/paper1_completion_v1/tables/final_neural.json').read_text());factorial=[]
for j,c in enumerate(CONDITIONS):
 e=Y[:,j]>=0;y=Y[e,j];a=np.array([[roc_auc_score(y,pred[k,b,e,j])for b in range(5)]for k in range(4)]).mean(1);d=[((a[1]-a[0])+(a[3]-a[2]))/2,((a[2]-a[0])+(a[3]-a[1]))/2,(a[3]-a[1])-(a[2]-a[0])]
 for k,name in enumerate(['filterbank_main','contrastive_main','interaction']):
  r=next(r for r in rows if r['condition']==c and r['contrast']==name)
  if abs(d[k]-r['delta'])>1e-12 or not np.allclose(a,r['mean_seed_AUROC_B_C_D_E'],atol=1e-12,rtol=0):raise ValueError('Factorial arithmetic mismatch; no correction')
  if r['ECGs']!=int(e.sum())or r['patients']!=len(np.unique(patients[e])):raise ValueError('Neural cohort denominator mismatch')
  factorial.append({'condition':c,'contrast':name,'status':'PASS','maximum_delta_difference':abs(d[k]-r['delta'])})
write_json(ROOT/'analyses/paper1_completion_v1/reports/FINAL_ENCODER_REPLAY.json',{'checks':checks,'factorial_checks':factorial,'no_model_selection_or_fitting':True,'tolerance':1e-6,'maximum_score_error':max(r['maximum_score_error']for r in checks),'maximum_embedding_error':max(r['maximum_embedding_error']for r in checks)})
