"""PTB-XL-only primary intake. Caller must authorize clinical execution before I/O."""
from pathlib import Path
import csv,json,os
import numpy as np
import wfdb
from .lock import sha
from ecg_research.preprocessing.pipeline import frozen_spec,calibrated_order,branches,age_group,TechnicalExclusion
from ecg_research.development.core import target_labels,feature_pair

class IntakeIntegrityError(RuntimeError):pass

def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.partial')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 tmp.replace(path)

def index_rows(index,expected_sha,target_fold):
 if target_fold!=10:raise IntakeIntegrityError('Clinical primary source is official fold10 only')
 if sha(index)!=expected_sha:raise IntakeIntegrityError('Source index hash changed')
 rows=[];seen=set();patient_folds={}
 with Path(index).open(newline='') as f:
  rd=csv.DictReader(f);required={'ecg_id','patient_id','strat_fold','age','scp_codes','filename_hr'}
  if not required.issubset(rd.fieldnames or []) or len(rd.fieldnames)!=len(set(rd.fieldnames)):raise IntakeIntegrityError('Invalid or duplicate index columns')
  for r in rd:
   fold=int(r['strat_fold']);rid=int(r['ecg_id']);pid=r['patient_id']
   if rid in seen or not pid or pid.lower() in ['nan','none']:raise IntakeIntegrityError('Duplicate ECG or invalid patient identity')
   seen.add(rid)
   if pid in patient_folds and patient_folds[pid]!=fold:raise IntakeIntegrityError('Patient spans official partitions')
   patient_folds[pid]=fold
   if fold!=target_fold:continue # do not interpret other-fold outcomes,age or waveform paths
   rows.append({'ecg_id':rid,'patient':pid,'fold':fold,'age_group':age_group(r['age']),'scp_codes':r['scp_codes'],'filename_hr':r['filename_hr']})
 return sorted(rows,key=lambda r:r['ecg_id'])

def checksum_table(path,expected_sha):
 if sha(path)!=expected_sha:raise IntakeIntegrityError('Previously audited local source checksum manifest changed')
 result={}
 for line in Path(path).read_text().splitlines():
  digest,name=line.split(maxsplit=1);name=name.lstrip('*').removeprefix('./')
  if name in result:raise IntakeIntegrityError('Duplicate checksum path')
  result[name]=digest
 return result

def record_path(root,name):
 root=Path(root).resolve();r=Path(name)
 if r.is_absolute() or '..' in r.parts:raise IntakeIntegrityError('Unsafe waveform locator')
 q=(root/r).resolve()
 if not q.is_relative_to(root):raise IntakeIntegrityError('Waveform outside pinned dataset root')
 return q

def read_native(base,spec):
 try:rec=wfdb.read_record(base,layout='uniform',kind='physical')
 except (OSError,ValueError) as e:raise TechnicalExclusion('unreadable_original_waveform') from e
 m=rec.metadata
 if any(s.adc_gain is None or not np.isfinite(s.adc_gain) or s.adc_gain<=0 for s in m.signals):raise TechnicalExclusion('invalid_voltage_calibration')
 return calibrated_order(rec.signals.values,m.fs,[s.name for s in m.signals],[s.units for s in m.signals],spec['config'])

def prepare(P,root,index_sha,checksum_sha,cache,identity,development_patients=(),development_ids=()):
 """One shared raw→feature pipeline; labels never alter signal processing or per-branch masks."""
 import yaml
 P=Path(P);root=Path(root);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
 spec=frozen_spec(P);fc=yaml.safe_load((P/'configs/features.yaml').read_text());lc=yaml.safe_load((P/'configs/label_mapping_draft.yaml').read_text())
 rows=index_rows(root/'ptbxl_database.csv',index_sha,10);hashes=checksum_table(root/'SHA256SUMS.txt',checksum_sha)
 dp=set(map(str,development_patients));de=set(map(int,development_ids))
 if any(r['patient'] in dp or r['ecg_id'] in de for r in rows):raise IntakeIntegrityError('Development/confirmation identity overlap')
 flow={'indexed_fold10_records':len(rows),'adult_records':0,'records_with_valid_annotation':0,'processed_records':0,'cached_records':0,'new_records':0,'allmissing_feature_records':0,'exclusions':{}}
 def excluded(reason):flow['exclusions'][reason]=flow['exclusions'].get(reason,0)+1
 D=[];DI=[];Y=[];patients=[];ids=[]
 for r in rows:
  if not r['age_group'].startswith('adult_'):excluded('under18_or_unknown_age');continue
  flow['adult_records']+=1;y=target_labels(r['scp_codes'],lc)
  if (y==-2).all():excluded('invalid_or_empty_annotation');continue
  flow['records_with_valid_annotation']+=1;base=record_path(root,r['filename_hr']);source=[]
  try:
   for suffix in ['.hea','.dat']:
    q=record_path(root,r['filename_hr']+suffix)
    if not q.is_file():raise TechnicalExclusion('missing_original_waveform_pair')
    expected=hashes.get(r['filename_hr']+suffix)
    if expected is None or sha(q)!=expected:raise IntakeIntegrityError('Waveform identity/integrity failure;do not exclude to continue')
    source.append(expected)
   q=cache/f"{r['ecg_id']}_PRIVATE.npz";receipt=q.with_suffix('.json')
   if q.exists() and receipt.exists():
    rr=json.loads(receipt.read_text())
    if rr['identity']!=identity or rr['source_sha256']!=source or sha(q)!=rr['feature_sha256']:raise IntakeIntegrityError('Cache provenance/bytes mismatch')
    with np.load(q,allow_pickle=False) as z:d=z['D'];di=z['DI']
    flow['cached_records']+=1
   else:
    raw=read_native(base,spec);x,_=branches(raw,spec['config'],spec['fir']);d,di,peaks,masks,checks=feature_pair(x,fc,spec['decomposition'])
    temp=q.with_name(q.name+'.partial')
    with temp.open('wb') as f:np.savez_compressed(f,D=d,DI=di);f.flush();os.fsync(f.fileno())
    temp.replace(q);atomic_json(receipt,dict(identity=identity,source_sha256=source,feature_sha256=sha(q)));flow['new_records']+=1
   if d.shape!=(240,) or di.shape!=d.shape or np.isinf(d).any() or np.isinf(di).any() or not np.array_equal(np.isnan(d),np.isnan(di)):raise IntakeIntegrityError('Paired feature contract failure')
   D.append(d);DI.append(di);Y.append(y);patients.append(r['patient']);ids.append(r['ecg_id']);flow['processed_records']+=1;flow['allmissing_feature_records']+=int(np.isnan(d).all())
  except TechnicalExclusion as e:excluded(str(e))
 assert flow['processed_records']+sum(flow['exclusions'].values())==flow['indexed_fold10_records']
 return {'D':np.array(D).reshape(-1,240),'DI':np.array(DI).reshape(-1,240),'labels':np.array(Y,dtype=int).reshape(-1,6),'patient':np.array(patients,str),'ecg_id':np.array(ids,int),'fold':np.full(len(ids),10),'flow':flow}
