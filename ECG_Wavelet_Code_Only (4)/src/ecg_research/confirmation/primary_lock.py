"""Versioned primary-first child lock. Original316entry lock is never modified."""
from pathlib import Path
import copy,json,subprocess
import yaml
from .lock import PROTOCOL,CONDITIONS,sha,artifact,verify,load_logistic,resolve
PARENT_SHA='54ff52770761a09c880c0c6852fc47fa9b0d5899d58fa79666f60fcac35eca4b'
REGISTER='reports/phase_9_primary_first_v1/staging_register.json'
CODE=['src/ecg_research/confirmation/__init__.py','src/ecg_research/confirmation/lock.py','src/ecg_research/confirmation/statistics.py','src/ecg_research/confirmation/entry.py','src/ecg_research/confirmation/primary_lock.py','src/ecg_research/confirmation/primary_intake.py','src/ecg_research/confirmation/primary.py','scripts/phase_10/run_primary.py','src/ecg_research/preprocessing/pipeline.py','src/ecg_research/development/core.py','src/ecg_research/utils/protocol_contract.py']
def verify_primary(P,m):
 if m['manifest_identifier']!='phase9-primary-first-v1' or m['primary_conditions']!=CONDITIONS:raise ValueError('Primary scope/family changed')
 if sha(P/m['parent_manifest']['path'])!=PARENT_SHA:raise ValueError('Original model lock changed')
 if sha(P/REGISTER)!=m['staging_register_sha256']:raise ValueError('Pre-unblinding register changed')
 if len(m['analysis_map']['primary'])!=6 or len(m['artifacts'])!=12:raise ValueError('Primary family/model count changed')
 s=m['statistical_contract']
 if s['primary_conditions']!=CONDITIONS or s['bootstrap']['replicates']!=10000 or s['bootstrap']['seed']!=314159 or 'Holm six' not in s['multiplicity']['primary']:raise ValueError('Frozen inference contract mismatch')
 for c,a in zip(CONDITIONS,m['analysis_map']['primary']):
  if a!={'condition':c,'reference':f'primary/{c}/D','alternative':f'primary/{c}/DI'}:raise ValueError('Staging changed primary comparison')
 return verify(P,m,load_bundles=True)

def build_primary(P,output):
 P=Path(P).resolve();output=Path(output)
 if output.exists():raise FileExistsError('Preserve lock;changes require a new version')
 parent=P/'reports/local/phase_09/model_lock.json'
 if sha(parent)!=PARENT_SHA:raise ValueError('Original lock bytes mismatch')
 old=json.loads(parent.read_text());verify(P,old,load_bundles=False)
 r=json.loads((P/REGISTER).read_text());prim=[x for x in r['entries'] if x['id'].startswith('PRIMARY_')]
 if [x['condition'] for x in prim]!=CONDITIONS or any(x['disposition']!='COMMITTED' for x in r['entries']) or r['primary_family_changed']:raise ValueError('Unresolved staging decision')
 m=copy.deepcopy(old);m['schema']='ecg_disease_signatures.primary_first_lock.v1';m['manifest_identifier']='phase9-primary-first-v1';m['status']='PRIMARY_ONLY_READY_FOR_REVIEW;FOLD10_LOCKED_PENDING_EXPLICIT_APPROVAL'
 m['parent_manifest']={'path':str(parent.relative_to(P)),'sha256':PARENT_SHA,'lock_commit':'6ce9f850d2e674775a996e8cda9014be7f1a252f'}
 m['staging_register_sha256']=sha(P/REGISTER);m['primary_conditions']=CONDITIONS;m['analysis_map']={'primary':old['analysis_map']['primary']};m['artifacts']={k:v for k,v in old['artifacts'].items() if k.startswith('primary/')};m['inference_code']=[artifact(P,P/f,'primary_inference_source') for f in CODE]
 m['deferred_analysis_requirements']=m.pop('material_blockers');m['primary_material_blockers']=[];m['analysis_readiness']={'primary_D_DI':'protectedPTBindex/WFDBintake,feature/scoring andfrozenclusterinference implemented;synthetic/pre-existingfold9 verification required before READY','all_other_prespecified_analyses':'COMMITTED in immutable staging register;deferred independent of primary findings;timing disclosed;final neural refits not authorized now'}
 m['scientific_files'].append(artifact(P,P/REGISTER,'immutable_pre_unblinding_staging_register'))
 first=json.loads((P/'reports/first_development_execution.json').read_text());cache=P/'reports/local/first_development_v1'/first['cache_key'][:20]/'matrix_PRIVATE.npz';m['development_cache']=artifact(P,cache,'permitted_development_feature_cache')
 integrity=json.loads((P/'reports/ptbxl_integrity_summary.json').read_text());m['source_index_sha256']=first['source_metadata_sha256'];m['source_checksum_manifest_sha256']=integrity['local_manifest_sha256']
 local=P/'configs/datasets.local.yaml';cfg=yaml.safe_load(local.read_text())
 if cfg['ptbxl']['version']!='1.0.3':raise ValueError('Source release mismatch')
 root=Path(cfg['ptbxl']['root'])
 if not root.is_dir() or not (root/'ptbxl_database.csv').is_file() or not (root/'SHA256SUMS.txt').is_file():raise ValueError('Missing primary source directory/index/checksum file')
 m['local_dataset_locator']=artifact(P,local,'private_local_configuration');m['source_availability_check']='directory/index/checksum file presence only;no source content opened during Phase9';m['source_checksum_authentication']='prior local full-file integrity audit;fresh remote authentication remained unverified;limitation retained'
 m['clinical_intake_dependency']='PTBXLpublicresearchindex+WFDBonly;no conventional M,echo,EHR,external clinical reference or unfinished protected clinical merge required'
 m['clinical_approval_required']={'scope':'primary_six_D_DI_only','receipt_fields':['authorized','manifest_sha256','staging_register_sha256','conditions','author_instruction','recorded_utc'],'authorization_present_now':False}
 from .primary_intake import atomic_json
 atomic_json(output,m);verify_primary(P,m);return m
