"""Frozen all-role patient-copy matching on officialFold10 with final20encoders."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'));sys.path.insert(0,str(Path(__file__).parent))
import numpy as np,yaml
from registered import *
from engine import read_selected_columns
from ecg_research.neural.matching import cached_graphs,load_native,score
from ecg_research.neural.house_tree import metric

def run():
 private=PRIVATE/'final_neural';pub=OUT/'tables/final_house_tree.json'
 if pub.exists():return
 old,data=base_inputs();root,meta=records();cfg=yaml.safe_load((ROOT/'configs/neural_development_v1.yaml').read_text());ht=yaml.safe_load((ROOT/'configs/house_tree.yaml').read_text());local=yaml.safe_load((ROOT/'configs/datasets.local.yaml').read_text());mc=yaml.safe_load((ROOT/'configs/conventional_measurements_draft.yaml').read_text());fields=list(mc['global_measurements'])+[f'{w}_{l}'for w in mc['lead_measurements']for l in mc['lead_order']];M,reason=read_selected_columns(Path(local['ptbxl_plus']['root'])/'features/unig_features.csv',data['ecg_id'],fields);desc={c:M[:,k]for k,c in enumerate(fields)};vol=np.column_stack([abs(desc['R_Amp_'+l])+abs(desc['S_Amp_'+l])for l in mc['lead_order']]);n=np.isfinite(vol).sum(1);desc['log_voltage']=np.log1p(np.divide(np.nansum(vol,axis=1),n,out=np.full(len(n),np.nan),where=n>=8))
 first={}
 for k in np.argsort(data['ecg_id']):
  if data['fold'][k]<=8 or data['fold'][k]==10:
   p=data['patient'][k]
   if p not in first:first[p]=int(k)
 ordered=np.array([first[p]for p in sorted(first,key=lambda v:int(float(v)))],int);groups=[]
 for k in ordered:
  r=meta[int(data['ecg_id'][k])]
  try:
   age=float(r['age']);sex=float(r['sex']);device=r['device'].strip();agebin='90plus'if 300<=age<=399 else str(int(age//5))if 18<=age<=89 else None;g=(sex,device,agebin)if agebin is not None and sex in [0.,1.]and device and device.lower()!='nan'else None
  except (ValueError,TypeError):g=None
  groups.append(g)
 with np.load(private/'final_predictions_embeddings_PRIVATE.npz',allow_pickle=False)as zz:embedding=zz['embeddings'];testids=zz['ecg_id']
 testindex={int(r):i for i,r in enumerate(testids)};fn,codehash=load_native(private/'native');result=[];start=time.monotonic()
 for j,c in enumerate(CONDITIONS):
  columns=ht['condition_variables'][c];z=np.column_stack([desc[v]for v in columns]);ok=(data['labels'][ordered,j]>=0)&np.array([g is not None for g in groups])&np.isfinite(z[ordered]).all(1);original=ordered[ok];gg=[groups[k]for k in np.flatnonzero(ok)];gmap={k:g for k,g in zip(original,gg)};tr=original[data['fold'][original]<=8];ev=original[data['fold'][original]==10];scales={}
  for k,v in enumerate(columns):scales[v]=45. if v=='QRS_AxisFront_Global'else float(np.quantile(z[tr,k],.75)-np.quantile(z[tr,k],.25))
  if not len(ev)or any(not np.isfinite(v)or v<=0 for v in scales.values()):
   result.append({'condition':c,'status':'NONESTIMABLE','reason':'Matching support or training-only scale unavailable'});continue
  labels=np.asarray(data['labels'][ev,j],np.int8);positions=np.array([testindex[int(data['ecg_id'][k])]for k in ev]);raw=embedding[:,:,positions,j,:].reshape(20,len(ev),16).astype(float);norm=np.linalg.norm(raw,axis=-1);valid=np.isfinite(raw).all((0,2))&(norm>0).all(0);safe=np.divide(raw,norm[:,:,None],out=np.zeros_like(raw),where=(norm[:,:,None]>0)&np.isfinite(norm[:,:,None]));gradeout=[]
  for far in [.75,1.,1.5]:
   row,graph=cached_graphs(private/'final_matching_graphs',labels,[gmap[k]for k in ev],z[ev],columns,scales,far);count,sums,used,trace,bad=score(fn,labels,row,graph,safe,valid,trace=True);points=metric(count,sums.reshape(4,5,2,2).mean(1));bootfile=private/f'HouseTree_{c}_grade{far}_PRIVATE.npz'
   # Point traces directly verify distinct original IDs; no patient trace is public.
   for design in trace:
    for triplet in design:
     if (triplet>=0).all() and len(set(map(int,triplet)))!=3:raise ValueError('Triplet originalidentity violation')
   if bootfile.exists():
    with np.load(bootfile,allow_pickle=False)as zz:boot=zz['metrics'];validdraw=zz['valid']
   else:
    rng=np.random.default_rng(np.random.SeedSequence([314159,10,j]));boot=np.full((10000,4,2),np.nan);validdraw=np.zeros(10000,bool)
    for b in range(10000):
     mult=np.bincount(rng.integers(0,len(ev),size=len(ev)),minlength=len(ev)).astype(np.int32);bc,bs,bu,bt,bi=score(fn,labels,row,graph,safe,valid,mult);metricb=metric(bc,bs.reshape(4,5,2,2).mean(1))
     if np.isfinite(metricb).all():boot[b]=metricb;validdraw[b]=True
    save_npz(bootfile,metrics=boot,valid=validdraw,point_trace=trace)
   nvalid=int(validdraw.sum());available=nvalid>=9500 and np.isfinite(points).all();ci=np.quantile(boot[validdraw],[.025,.975],axis=0)if available else None;delta=np.stack([points[2]-points[0],points[3]-points[1]]);bd=np.stack([boot[:,2]-boot[:,0],boot[:,3]-boot[:,1]],axis=1);dci=np.quantile(bd[validdraw],[.025,.975],axis=0)if available else None
   gradeout.append(dict(grade=far,eligible_patients=len(ev),embedding_invalid_patients=int((~valid).sum()),common_anchors_dropped_for_invalid_embedding=int(bad),positive_patients=int(labels.sum()),common_negative_anchors=int(count[0]),common_positive_anchors=int(count[1]),distinct_patients_in_common_triplets=int(used.sum()),hard_accuracy_easy_hard_gap_B_C_D_E=points.tolist(),CI95=None if ci is None else ci.tolist(),D_minus_B_E_minus_C_hard_gap=delta.tolist(),contrast_CI95=None if dci is None else dci.tolist(),valid_draws=nvalid,invalid_draws=10000-nvalid,interval_reason=''if available else'Fewer9500validoriginalpatientcopydraws;no replacement;coverageunverified',coverage='UNVERIFIED',hypothesis_tests=False))
   print(json.dumps({'stage':'final_HouseTree','condition':c,'grade':far,'valid_draws':nvalid,'elapsed':time.monotonic()-start}),flush=True)
  result.append(dict(condition=c,status='COMPLETED_VERIFIED',grades=gradeout,scales_fitted_on_training_patients=scales,patient_resampling='originalpatientsacrossallroles,distinctIDswithintriplets,cap5percopy;fold10only',seed_aggregation='meanfive seed-specificmetrics;same20encodertriplets'))
 def clean(value):
  if isinstance(value,float) and not np.isfinite(value):return None
  if isinstance(value,list):return [clean(x)for x in value]
  if isinstance(value,dict):return {k:clean(v)for k,v in value.items()}
  return value
 write_json(pub,clean(result));ledger_update(['HOUSE_TREE_'+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(pub.relative_to(ROOT)),'Pointwiseestimate-only;coverageunverified;insufficientsupportintervalsretainedasNA')
if __name__=='__main__':run()
