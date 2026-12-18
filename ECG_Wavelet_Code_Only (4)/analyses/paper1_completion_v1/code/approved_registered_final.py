"""Author-approved final12SL and testedSWT sensitivities;one fit at a time."""
from pathlib import Path
import sys,json,csv,ast,time,shutil,fcntl
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(Path(__file__).parent));from registered import *
from engine import read_selected_columns
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
P=ROOT/'reports/local/paper1_finalization_v2';R=OUT/'reports/finalization_v2'

def run12():
 pub=OUT/'tables/12sl_source.json'
 if pub.exists():return
 spec=json.loads((R/'APPROVED_REMAINING_SPECIFICATION.json').read_text());cross=OUT/'tables/12SL_approved_30_field_crosswalk.csv';assert sha(cross)==spec['12SL']['crosswalk_sha256'];cw=list(csv.DictReader(cross.open()));fields=[r['12SL_CSV_header']for r in cw];assert len(fields)==len(set(fields))==30
 local=yaml.safe_load((ROOT/'configs/datasets.local.yaml').read_text());source=Path(local['ptbxl_plus']['root'])/'features/12sl_features.csv';assert sha(source)==spec['12SL']['source_sha256'];old,data=base_inputs();M,reasons=read_selected_columns(source,data['ecg_id'],fields);coverage=[]
 for j,c in enumerate(CONDITIONS):
  for part,mask in [('training',data['fold']<=8),('selection',data['fold']==9),('test',data['fold']==10)]:
   e=mask&(data['labels'][:,j]>=0)
   for k,field in enumerate(fields):coverage.append(dict(condition=c,partition=part,field=field,ECGs=int(e.sum()),finite=int(np.isfinite(M[e,k]).sum()),missing=int((~np.isfinite(M[e,k])).sum()),blank=int(np.sum(reasons[e,k]==1)),nonnumeric_or_nonfinite=int(np.sum(reasons[e,k]==2)),absent_record_row=int(np.sum(reasons[e,k]==3)),source_field_absent=False))
 with(OUT/'tables/12SL_measurement_coverage.csv').open('w',newline='')as f:w=csv.DictWriter(f,list(coverage[0]),lineterminator='\n');w.writeheader();w.writerows(coverage)
 A=np.column_stack([data['D'],M]);B=np.column_stack([data['DI'],M]);private=PRIVATE/'12sl_source';private.mkdir(exist_ok=True);save_npz(private/'matrix_PRIVATE.npz',A=A,B=B,**{k:v for k,v in data.items()if k not in ['D','DI']});rows=fit_pair('12sl_source',A,B,data)
 uni=list(csv.DictReader((ROOT/'reports/phase_10_secondary_v1/secondary_results.csv').open()));comparison=[]
 for row in rows:
  c=row['condition'];u=next(r for r in uni if r['condition']==c and r['contrast']=='conventional');assert row['ECGs']==int(u['eligible_ECGs'])and row['patients']==int(u['eligible_patients']);row.update(direction='phi(DI)+M12SL minus phi(D)+M12SL',UniG_cohort_same_records_and_labels=True,ECG_difference_from_UniG=0,patient_difference_from_UniG=0)
  comparison.append(dict(condition=c,ECGs=row['ECGs'],patients=row['patients'],original_UniG_delta=float(u['delta']),source12SL_delta=row['delta'],cohort_difference_ECGs=0,cohort_difference_patients=0,measurement_header_count=30,interpretation='Semantic quantity mapping;algorithm-specific numeric agreement not assumed'))
 write_json(pub,rows);write_json(R/'12SL_COHORT_COMPARISON.json',comparison);ledger_update(['SENS_12sl_source_'+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(pub.relative_to(ROOT)),'Author-approved30-field source sensitivity;documentedRAxis/QRS mapping;identical paired cohort;no newtests')
 print('12SL_SIX_ENTRIES_COMPLETE',flush=True)

@lru_cache(None)
def tested_swt():
 spec=json.loads((R/'APPROVED_REMAINING_SPECIFICATION.json').read_text());q=OUT/'code/verify_SWT_proposal.py';assert sha(q)==spec['SWT']['approved_tested_code_sha256'];tree=ast.parse(q.read_text());functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in ['masks','swt','inverse']];scope={'np':np,'pywt':pywt,'P':4032,'N':4000,'levels':[6,6,5,4,3,2,1]};exec(compile(ast.Module(body=functions,type_ignores=[]),str(q)+'[approvedfunctions]','exec'),scope);return scope

def swt_task(t):
 rid,fold,wave,sourcehash,record,root,dest,identity,peaksfile=t;dest=Path(dest)
 if dest.exists():
  with np.load(dest,allow_pickle=False)as z:
   if str(z['identity'])!=identity:raise ValueError('SWT checkpoint identity mismatch')
   return z['A'],z['B']
 spec=worker_spec()
 if wave:
  q=ROOT/wave
  if sha(q)!=sourcehash:raise ValueError('SWT waveform input identity changed')
  with np.load(q,allow_pickle=False)as z:x=z['primary_mv']
 else:
  root=Path(root);x,_=branches(read_native(record_path(root,record['filename_hr']),spec),spec['config'],spec['fir'])
 if peaksfile:
  with np.load(ROOT/peaksfile,allow_pickle=False)as z:peaks=z['rpeaks']
 else:peaks,_=shared_rpeaks(x,worker_features())
 f=tested_swt();c=f['swt'](np.pad(x,((0,32),(0,0)),mode='symmetric'));valid=f['masks']();d=[];i=[]
 for k,(a,m)in enumerate(zip(c,valid)):
  dc=np.zeros_like(a);ic=np.zeros_like(a)
  if k<6:
   if m.sum()<48:raise ValueError('Frozen minimum SWT support fails;paired failure')
   for lead in range(12):w,mi,md=rank_masks(a[:,lead],m);dc[md,lead]=a[md,lead];ic[mi,lead]=a[mi,lead]
  d.append(dc);i.append(ic)
 D=f['inverse'](d)[:4000];DI=f['inverse']([a+b for a,b in zip(d,i)])[:4000];geometry=beat_masks(peaks,4000);A=features(D,peaks,shared_masks=geometry)[0];B=features(DI,peaks,shared_masks=geometry)[0];assert np.array_equal(np.isnan(A),np.isnan(B));save_npz(dest,A=A,B=B,identity=np.array(identity));return A,B

def runswt():
 pub=OUT/'tables/swt_normTrue.json'
 if pub.exists():return
 spec=json.loads((R/'APPROVED_REMAINING_SPECIFICATION.json').read_text());tested_swt();old,data=base_inputs();tc,look=processed_locations(old);root,meta=records();private=P/'SWT_features';private.mkdir(exist_ok=True);identity=__import__('hashlib').sha256((sha(Path(__file__))+json.dumps(spec['SWT'],sort_keys=True)+sha(ROOT/'configs/features.yaml')).encode()).hexdigest();A=np.empty_like(data['D']);B=np.empty_like(data['DI']);start=time.monotonic();hashes={}
 for line in(root/'SHA256SUMS.txt').read_text().splitlines():h,n=line.split(maxsplit=1);hashes[n.lstrip('*').removeprefix('./')]=h
 with ProcessPoolExecutor(max_workers=2)as pool:
  for begin in range(0,len(A),64):
   if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('8GiBreserve;SWT feature checkpoints retained')
   if time.monotonic()-start>8*3600:raise RuntimeError('SWT deadline;resumable checkpoint pause')
   tasks=[]
   for k in range(begin,min(begin+64,len(A))):
    rid=int(data['ecg_id'][k]);fold=int(data['fold'][k]);wave='';sourcehash='';peak=''
    if fold<=8:q=tc/look[rid]['output_file'];sourcehash=look[rid]['output_sha256'];wave=str(q.relative_to(ROOT));peak=str((old/'features'/f'{rid}_PRIVATE.npz').relative_to(ROOT))
    elif fold==9:q=old/'fold9'/f'{rid}_PRIVATE.npz';sourcehash=json.loads(q.with_suffix('.json').read_text())['output_sha256'];wave=str(q.relative_to(ROOT));peak=str((old/'features'/f'{rid}_PRIVATE.npz').relative_to(ROOT))
    else:
     for ext in ['.hea','.dat']:
      if sha(root/(meta[rid]['filename_hr']+ext))!=hashes[meta[rid]['filename_hr']+ext]:raise ValueError('SWT testsource integrity failure')
    tasks.append((rid,fold,wave,sourcehash,meta[rid],str(root),str(private/f'{rid}_PRIVATE.npz'),identity,peak))
   for k,(a,b)in enumerate(pool.map(swt_task,tasks),begin):A[k]=a;B[k]=b
   if begin%1024==0:print(json.dumps({'stage':'SWT_features','complete':min(begin+64,len(A)),'total':len(A),'seconds':time.monotonic()-start}),flush=True)
 q=PRIVATE/'swt_normTrue';q.mkdir(exist_ok=True);save_npz(q/'matrix_PRIVATE.npz',A=A,B=B,**{k:v for k,v in data.items()if k not in ['D','DI']});rows=fit_pair('swt_normTrue',A,B,data)
 for r in rows:r.update(direction='phi(DI_SWT) minus phi(D_SWT)',approved_tested_code_sha256=spec['SWT']['approved_tested_code_sha256'])
 write_json(pub,rows);ledger_update(['DECOMP_SWT_normTrue_'+c for c in CONDITIONS],'COMPLETED_VERIFIED',str(pub.relative_to(ROOT)),'Exactauthor-approved4032right-symmetricpaddingandcompletehullmask;originalcrop/geometry;pointwiseCI,no newtests');print('SWT_SIX_ENTRIES_COMPLETE',flush=True)
if __name__=='__main__':
 P.mkdir(exist_ok=True)
 with(P/'registered_execution.lock').open('w')as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise SystemExit('Existing finalregistered execution active;no duplicate launched')
  run12();runswt()
