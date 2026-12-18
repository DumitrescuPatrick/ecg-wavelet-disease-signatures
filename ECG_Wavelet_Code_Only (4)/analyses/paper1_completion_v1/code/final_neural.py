"""Final20original-budget encoder refits; source training logic copied, data I/O adapted."""
from pathlib import Path
import sys,json,time,hashlib,datetime,shutil
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'));sys.path.insert(0,str(Path(__file__).parent))
import numpy as np,yaml,torch
from engine import sha,write_json,save_npz
from registered import OUT,PRIVATE,base_inputs,records,variant_reconstruction,ledger_update,noP
from ecg_research.preprocessing.pipeline import frozen_spec,branches
from ecg_research.confirmation.primary_intake import record_path,read_native
from ecg_research.confirmation.statistics import SortedAUC,cluster_multiplicities
from ecg_research.development.core import CONDITIONS

class Combined:
 def __init__(self,private):
  info=json.loads((Path(private)/'adapter_PRIVATE.json').read_text());self.dev=np.load(ROOT/info['development_input'],mmap_mode='r');self.test=np.load(Path(private)/'test_inputs_PRIVATE.npy',mmap_mode='r');self.n=len(self.dev);self.shape=(self.n+len(self.test),12,2848)
 def __getitem__(self,index):
  ix=np.asarray(index)
  if ix.ndim==0:return self.dev[int(ix)]if ix<self.n else self.test[int(ix)-self.n]
  result=np.empty(ix.shape+(12,2848),np.float32);mask=ix<self.n;result[mask]=self.dev[ix[mask]];result[~mask]=self.test[ix[~mask]-self.n];return result

def fit_function():
 # Only dataadapter and relativeimport replacements. Exact optimization/selection code retained.
 q=ROOT/'src/ecg_research/neural/training.py';s=q.read_text().replace('from .models import ECGNet,losses','from ecg_research.neural.models import ECGNet,losses').replace("X=np.load(private/'inputs_PRIVATE.npy',mmap_mode='r')","X=Combined(private)")
 scope={'Combined':Combined,'__name__':'final_refit_versioned_training'};exec(compile(s,str(q)+'[readonly-adapter]', 'exec'),scope);return scope['fit_one']

def prepare():
 cfg=yaml.safe_load((ROOT/'configs/neural_development_v1.yaml').read_text());original=json.loads((ROOT/'reports/neural_training_execution.json').read_text());npvt=ROOT/'reports/local/neural_development_v1'/original['cache_key'];old,data=base_inputs();private=PRIVATE/'final_neural';
 if sha(ROOT/'src/ecg_research/neural/models.py')!=cfg['architecture']['source_sha256']:raise ValueError('Original architecture source changed')
 private.mkdir(parents=True,exist_ok=True)
 receipt=json.loads((npvt/'input_receipt.json').read_text());source=npvt/'inputs_PRIVATE.npy'
 if sha(source)!=receipt['sha256']:raise ValueError('Original neural inputs changed')
 dev=np.load(source,mmap_mode='r');N=len(dev)
 if not np.isin(data['fold'][:N],range(1,10)).all()or not (data['fold'][N:]==10).all():raise ValueError('Combinedneural populationorder changed')
 official=data['fold'].copy();role=official.copy();role[official==10]=0
 if set(data['patient'][official<=8])&set(data['patient'][official==10]):raise ValueError('Neuralpatientoverlap')
 save_npz(private/'cohort_PRIVATE.npz',ecg_id=data['ecg_id'],patient=data['patient'],fold=role,official_fold=official,labels=data['labels'])
 target=private/'test_inputs_PRIVATE.npy'
 if not target.exists():
  if shutil.disk_usage(ROOT).free<9*2**30:raise RuntimeError('Insufficient8GiBreserveplus newneuralinputallocation')
  root,meta=records();spec=frozen_spec(ROOT);partial=private/'test_inputs_PRIVATE.partial.npy';out=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(official)-N,12,2848));hashes={}
  for line in (root/'SHA256SUMS.txt').read_text().splitlines():h,n=line.split(maxsplit=1);hashes[n.lstrip('*').removeprefix('./')]=h
  for k,rid in enumerate(data['ecg_id'][N:]):
   r=meta[int(rid)]
   for ext in ['.hea','.dat']:
    if sha(root/(r['filename_hr']+ext))!=hashes[r['filename_hr']+ext]:raise ValueError('Neuraltestsourceidentityfailure')
   x,_=branches(read_native(record_path(root,r['filename_hr']),spec),spec['config'],spec['fir']);full,di=variant_reconstruction(x,'full_waveform');out[k]=full[576:3424].T.astype(np.float32)
  out.flush();del out;partial.replace(target)
 write_json(private/'adapter_PRIVATE.json',{'development_input':str(source.relative_to(ROOT)),'source_sha256':receipt['sha256'],'test_sha256':sha(target),'role0_means_official_fold10':True})
 return private,data,cfg

def retain_selected_checkpoint(private,kind,seed):
 folder=private/'fits'/f'{kind}_seed{seed}_fold0';summary=json.loads((folder/'summary.json').read_text());best=folder/'best_PRIVATE.pt';prediction=folder/'predictions_PRIVATE.npz';selected=torch.load(best,map_location='cpu',weights_only=False)
 if summary['status']!='complete' or selected['epoch']!=summary['best_epoch']:raise ValueError('Selected checkpoint retention contract failed')
 candidate=folder/f"candidate_epoch{summary['best_epoch']:03d}_PRIVATE.pt"
 if candidate.exists():
  original=torch.load(candidate,map_location='cpu',weights_only=False)
  if any(not torch.equal(selected['model'][k],original['model'][k])for k in selected['model']):raise ValueError('Selected candidate/checkpoint mismatch')
 with np.load(prediction,allow_pickle=False)as z:
  if not np.isfinite(z['heldout_probabilities']).all():raise ValueError('Invalid prediction before checkpoint cleanup')
 write_json(folder/'retained_integrity.json',{'best_sha256':sha(best),'prediction_sha256':sha(prediction),'curves_sha256':sha(folder/'curves.json'),'selected_epoch':summary['best_epoch'],'superseded_temporary_checkpoints_removed':True})
 # These are newly generated temporary files only; original160 fits are untouched.
 for q in folder.glob('candidate_epoch*_PRIVATE.pt'):q.unlink()
 (folder/'last_PRIVATE.pt').unlink(missing_ok=True)

def run():
 private,data,cfg=prepare();identity=hashlib.sha256((sha(ROOT/'analyses/paper1_completion_v1/FINAL_REFIT_RULE.md')+sha(Path(__file__))+sha(private/'adapter_PRIVATE.json')+sha(ROOT/'src/ecg_research/neural/training.py')).encode()).hexdigest();fit=fit_function();deadline=time.time()+8*3600;jobs=[]
 for seed in cfg['seeds']:
  for kind in cfg['models']:
   if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('Diskreserve;safe resumable pause')
   r=fit((private,kind,seed,0,cfg,'967d8cb',deadline,identity));jobs.append(r);write_json(private/'queue_status.json',jobs);print(json.dumps({'stage':'final_neural_fit','completed':len(jobs),'total':20,**r}),flush=True)
   if r['status']not in ['complete','reused']:raise RuntimeError('Finalencoderincomplete;checkpointpreserved')
   retain_selected_checkpoint(private,kind,seed)
 evaluate(private,data,cfg)


def evaluate(private,data,cfg):
 q=OUT/'tables/final_neural.json'
 if q.exists():return
 Y=data['labels'][data['fold']==10];p=data['patient'][data['fold']==10];pred=np.empty((4,5,len(p),6));embedding=np.empty((4,5,len(p),6,16),np.float32);summaries=[]
 for a,kind in enumerate(cfg['models']):
  for b,seed in enumerate(cfg['seeds']):
   folder=private/'fits'/f'{kind}_seed{seed}_fold0'
   with np.load(folder/'predictions_PRIVATE.npz',allow_pickle=False)as z:
    if not np.array_equal(z['heldout_indices'],np.flatnonzero(data['fold']==10)):raise ValueError('Final neural test index alignment failure')
    pred[a,b]=z['heldout_probabilities'];embedding[a,b]=z['heldout_embeddings']
   summaries.append(json.loads((folder/'summary.json').read_text()))
 save_npz(private/'final_predictions_embeddings_PRIVATE.npz',predictions=pred,embeddings=embedding,labels=Y,patient=p,ecg_id=data['ecg_id'][data['fold']==10]);rows=[]
 for j,c in enumerate(CONDITIONS):
  e=Y[:,j]>=0;y=Y[e,j];patient=p[e];f=[[SortedAUC(y,pred[a,b,e,j])for b in range(5)]for a in range(4)];areas=np.array([[s(np.ones(len(y)))for s in ff]for ff in f]).mean(1)
  def contrast(a):return np.array([((a[1]-a[0])+(a[3]-a[2]))/2,((a[2]-a[0])+(a[3]-a[1]))/2,(a[3]-a[1])-(a[2]-a[0])])
  point=contrast(areas);draws=[]
  for w in cluster_multiplicities(patient):
   a=np.array([[s(w)for s in ff]for ff in f]).mean(1)
   if np.isfinite(a).all():draws.append(contrast(a))
  ci=np.quantile(draws,[.025,.975],axis=0)if len(draws)>=9500 else np.full((2,3),np.nan)
  for k,name in enumerate(['filterbank_main','contrastive_main','interaction']):rows.append(dict(condition=c,contrast=name,ECGs=len(y),patients=len(np.unique(patient)),positive_patients=len(np.unique(patient[y==1])),mean_seed_AUROC_B_C_D_E=areas.tolist(),delta=float(point[k]),CI95=ci[:,k].tolist()if len(draws)>=9500 else None,valid_draws=len(draws),hypothesis_tests=False,interval='pointwise;conditionalonselectedmodels;meanseedmetrics',status='COMPLETED_VERIFIED'))
 write_json(q,rows);write_json(OUT/'reports/final_encoder_training.json',summaries)
 for name in ['filterbank_main','contrastive_main','interaction']:ledger_update(['NEURAL_'+name+'_'+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(q.relative_to(ROOT)))
 print('FINAL_NEURAL_18_ENTRIES_COMPLETE',flush=True)

if __name__=='__main__':run()
