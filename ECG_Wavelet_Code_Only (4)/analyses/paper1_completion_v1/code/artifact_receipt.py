"""Bind completed selected artifacts privately; publish only non-identifying provenance."""
from pathlib import Path
import sys,json,hashlib,datetime
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'analyses/paper1_completion_v1';P=ROOT/'reports/local/paper1_completion_v1';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();files={};public=[]
def add(p,logical):
 if not p.is_file():raise FileNotFoundError('Required selected artifact missing; private path suppressed')
 files[str(p.relative_to(ROOT))]=sha(p);public.append({'logical_artifact':logical,'sha256':files[str(p.relative_to(ROOT))]})
for q in (O/'tables').glob('*.json'):
 try:rows=json.loads(q.read_text())
 except Exception:continue
 if not isinstance(rows,list):continue
 for r in rows:
  for s in r.get('selections',[]):add(P/q.stem/f"{r['condition']}_{s['branch']}_C{s['selected_C']:g}_PRIVATE.joblib",q.stem+'/'+r['condition']+'/'+s['branch'])
  for k,s in enumerate(r.get('selected_draws',[])):add(P/'independent_phase'/f"{r['condition']}_draw{k}_C{s['C']:g}_PRIVATE.joblib",'independent_phase/'+r['condition']+'/draw'+str(k))
for folder in (P/'final_neural/fits').glob('*'):
 if not(folder/'summary.json').exists():continue
 r=json.loads((folder/'summary.json').read_text())
 if r['status']=='complete':
  for name in ['best_PRIVATE.pt','predictions_PRIVATE.npz','curves.json']:add(folder/name,'final_neural/'+r['model']+'/seed'+str(r['seed'])+'/'+name.replace('_PRIVATE',''))
for p in (P/'final_neural').glob('HouseTree_*_PRIVATE.npz'):add(p,'HouseTree bootstrap/'+p.stem.replace('_PRIVATE',''))
for p in P.glob('*/verified_cohort_PRIVATE.npz'):files[str(p.relative_to(ROOT))]=sha(p)
for p in (O/'code').glob('*.py'):files[str(p.relative_to(ROOT))]=sha(p)
for p in (ROOT/'configs').glob('*.yaml'):
 if p.name not in ['datasets.local.yaml','author_attestations.yaml']:files[str(p.relative_to(ROOT))]=sha(p)
receipt={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':files,'scope':'Selected artifacts for completed entries; source original manifests remain separate; all patient-level references private'}
private=P/'completed_artifacts_manifest_PRIVATE.json';private.write_text(json.dumps(receipt,indent=2)+'\n')
(O/'reports/SELECTED_ARTIFACT_IDENTITIES.json').write_text(json.dumps({'private_manifest_sha256':sha(private),'selected_artifacts':public,'source_and_configuration_hashes':{k:v for k,v in files.items()if k.startswith(('configs/','analyses/'))}},indent=2)+'\n')
print('Selected artifact bindings:',len(public),'private manifest SHA:',sha(private))
