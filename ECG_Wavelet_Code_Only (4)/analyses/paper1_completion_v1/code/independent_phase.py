"""Ten independent-lead phase draws; fixed existing model-selection/RMS rules."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'));sys.path.insert(0,str(Path(__file__).parent))
from registered import *
from ecg_research.development.secondary_core import components,match_rms,batch_features

def task(t):
 rid,fold,old,tc,lookup,root,meta,dest=t;dest=Path(dest)
 if dest.exists():
  with np.load(dest,allow_pickle=False)as z:return z['F'],bool(z['valid'])
 old=Path(old);tc=Path(tc);root=Path(root);spec=worker_spec()
 if fold<=8:q=tc/lookup['output_file']
 elif fold==9:q=old/'fold9'/f'{rid}_PRIVATE.npz'
 else:q=None
 if q:
  with np.load(q,allow_pickle=False)as z:x=z['primary_mv']
 else:x,_=branches(read_native(record_path(root,meta['filename_hr']),spec),spec['config'],spec['fir'])
 if fold<=9:
  with np.load(old/'features'/f'{rid}_PRIVATE.npz',allow_pickle=False)as z:peaks=z['rpeaks']
 else:peaks,_=shared_rpeaks(x,worker_features())
 parts=components(x);D=sum(a[:,:,0]for a in parts);signals=np.repeat(D[:,:,None],10,axis=2);valid=True
 for band,a in enumerate(parts):
  target=a[:,:,1];spectrum=np.fft.rfft(target,axis=0)
  for k,seed in enumerate(range(7001,7011)):
   rng=np.random.default_rng(np.random.SeedSequence([seed,int(rid),2,band]));phase=rng.uniform(0,2*np.pi,spectrum.shape);phase[0]=0;phase[-1]=0;raw=np.fft.irfft(spectrum*np.exp(1j*phase),n=4000,axis=0);matched=match_rms(raw,target)
   if matched is None:valid=False
   else:signals[:,:,k]+=matched
 F=batch_features(signals,peaks,beat_masks(peaks,4000));save_npz(dest,F=F,valid=np.array(valid));return F,valid

def run():
 pub=OUT/'tables/independent_phase.json'
 if pub.exists():return
 old,data=base_inputs();tc,lookup=processed_locations(old);root,meta=records();private=PRIVATE/'independent_phase';private.mkdir(parents=True,exist_ok=True);(private/'features').mkdir(exist_ok=True);F=np.empty((len(data['ecg_id']),10,240));valid=np.ones(len(F),bool)
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=2)as pool:
  for begin in range(0,len(F),32):
   if shutil_free()<8*2**30:raise RuntimeError('8GiB reserve;resumable phase extraction')
   tasks=[(int(data['ecg_id'][k]),int(data['fold'][k]),str(old),str(tc),lookup.get(int(data['ecg_id'][k])),str(root),meta[int(data['ecg_id'][k])],str(private/'features'/f'{data["ecg_id"][k]}_PRIVATE.npz'))for k in range(begin,min(begin+32,len(F)))]
   for k,(f,v)in enumerate(pool.map(task,tasks),begin):F[k]=f;valid[k]=v
   if begin%1024==0:print(json.dumps({'group':'independent_phase','features':min(begin+32,len(F)),'total':len(F)}),flush=True)
 if not valid.all():raise RuntimeError('Commoncontrolcohort changed;pairedDI refit required before this analysis')
 # Eachdraw independently selected onfold9. DI stays original exact common-cohortselectedmodel.
 cfg=yaml.safe_load((ROOT/'configs/models.yaml').read_text());orig=original();rows=[];allpred={};nbase=len(data['ecg_id'])-len(orig['patient'])
 for j,c in enumerate(CONDITIONS):
  e=data['labels'][:,j]>=0;tr=e&(data['fold']<=8);va=e&(data['fold']==9);te=e&(data['fold']==10);scores=[];selection=[]
  for k in range(10):
   weights=patient_weights(data['patient'][tr]);a,b,imp,scaler=fit_preprocessing(F[tr,k],F[va,k],weights);trials=[]
   for C in cfg['C_grid']:
    q=private/f'{c}_draw{k}_C{C:g}_PRIVATE.joblib'
    if q.exists():saved=joblib.load(q)
    else:
     model,p,result=fit_candidate(a,data['labels'][tr,j],b,data['labels'][va,j],weights,C,cfg);saved=dict(model=model,imputer=imp,scaler=scaler,result=result);tmp=q.with_suffix('.partial');joblib.dump(saved,tmp);tmp.replace(q)
    trials.append(saved['result'])
   chosen=select_candidate(trials)
   if chosen is None:raise RuntimeError('No converged phasecandidate')
   s=joblib.load(private/f"{c}_draw{k}_C{chosen['C']:g}_PRIVATE.joblib");scores.append(s['model'].predict_proba(s['scaler'].transform(s['imputer'].transform(F[te,k])))[:,1]);selection.append(chosen)
  eligible=orig['labels'][:,j]>=0
  if int(te.sum())!=int(eligible.sum()):raise ValueError('Paired phasecohort mismatch')
  r=noP(orig['labels'][eligible,j],np.array(scores),orig['alternative'][eligible,j],orig['patient'][eligible]);r.update(condition=c,ECGs=int(te.sum()),patients=len(np.unique(data['patient'][te])),positive_patients=len(np.unique(data['patient'][te&(data['labels'][:,j]==1)])),direction='DI-mean10independentleadphaseAUROCs',selected_draws=selection,status='COMPLETED_VERIFIED');rows.append(r);allpred[c]=np.array(scores);print(json.dumps({'group':'independent_phase','condition':c,'delta':r['delta']}),flush=True)
 save_npz(private/'predictions_PRIVATE.npz',**allpred);write_json(pub,rows);ledger_update(['INDEPENDENT_PHASE_'+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(pub.relative_to(ROOT)))
if __name__=='__main__':run()
