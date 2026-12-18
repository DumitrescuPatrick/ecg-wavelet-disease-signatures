"""One private artifact lock; every runtime artifact is resolved and hashed here."""
from pathlib import Path
import hashlib,json,subprocess,importlib.metadata
import numpy as np
import joblib,yaml

CONDITIONS=['MI_pattern','AF','LBBB','RBBB','LVH','first_degree_AVB']
PROTOCOL='f69ce46886e5d653c870635f27add20bf2e1e41c'
AMENDMENT='bcc4e9de178d41326c2fe61acb7aad9c23dded91'
RESULTS='6c6c65c5de1c3606e54a1945dcbcacc55c2f91a5'
FROZEN=['docs/protocol.md','configs/preprocessing.yaml','configs/cohort.yaml','configs/decomposition.yaml','configs/features.yaml','configs/models.yaml','configs/statistics.yaml','configs/house_tree.yaml','configs/label_mapping_draft.yaml','configs/conventional_measurements_draft.yaml','configs/surrogates.yaml','configs/resampling_fir.csv','configs/phase_control.json','configs/author_attestations.yaml']
CODE=['src/ecg_research/confirmation/__init__.py','src/ecg_research/confirmation/statistics.py','src/ecg_research/confirmation/lock.py','src/ecg_research/confirmation/entry.py','src/ecg_research/cli.py','src/ecg_research/development/core.py','src/ecg_research/development/secondary_core.py','src/ecg_research/preprocessing/pipeline.py','src/ecg_research/utils/protocol_contract.py','src/ecg_research/neural/models.py','src/ecg_research/neural/training.py','src/ecg_research/neural/matching.py','src/ecg_research/neural/matching.cpp','src/ecg_research/neural/house_tree.py']
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def git(P,*a):return subprocess.check_output(['git',*a],cwd=P,text=False)
def artifact(P,path,kind):
 path=Path(path);return {'path':path.relative_to(P).as_posix(),'sha256':sha(path),'bytes':path.stat().st_size,'kind':kind}
def resolve(P,entry):
 P=Path(P).resolve();relative=Path(entry['path'])
 if relative.is_absolute() or '..' in relative.parts:raise ValueError('Nonlocal or traversal artifact path refused')
 q=(P/relative).resolve()
 if not q.is_relative_to(P) or not q.is_file() or sha(q)!=entry['sha256']:raise ValueError('Locked artifact missing, outside root or checksum mismatch')
 return q

def load_logistic(P,manifest,artifact_id):
 entry=manifest['artifacts'][artifact_id]
 if entry['kind']!='selected_logistic_bundle':raise ValueError('Not a fitted logistic bundle')
 b=joblib.load(resolve(P,entry))
 if list(b['model'].classes_)!=[0,1] or b['model'].n_features_in_!=entry['feature_count'] or (b['result']['C']!=entry['selected_C'] or b['model'].C!=entry['selected_C']) or not b['result']['converged']:raise ValueError('Selected model metadata mismatch')
 return b

def load_neural_provenance(P,manifest,artifact_id):
 # These weights are ONLY seven-fold crossfit provenance, not a final8fold encoder.
 import torch
 entry=manifest['artifacts'][artifact_id]
 if entry['kind']!='neural_crossfit_provenance':raise ValueError('Neural role mismatch')
 return torch.load(resolve(P,entry),map_location='cpu',weights_only=False)

def verify(P,manifest,load_bundles=True):
 if git(P,'rev-parse','protocol-v1^{commit}').decode().strip()!=PROTOCOL:raise ValueError('Protocol tag mismatch')
 for cfg in manifest['scientific_files']:resolve(P,cfg)
 for code in manifest['inference_code']:resolve(P,code)
 for name,version in manifest['environment'].items():
  actual=__import__('platform').python_version() if name=='python' else importlib.metadata.version(name)
  if actual!=version:raise ValueError('Locked inference environment version mismatch')
 checked=0;loaded=0;neural=0
 for key,entry in manifest['artifacts'].items():
  resolve(P,entry);checked+=1
  if load_bundles and entry['kind']=='selected_logistic_bundle':load_logistic(P,manifest,key);loaded+=1
  if load_bundles and entry['kind']=='neural_crossfit_provenance':
   b=load_neural_provenance(P,manifest,key)
   if b['epoch']!=entry['selected_epoch']:raise ValueError('Neural epoch metadata mismatch')
   neural+=1
 return {'hashed_artifacts':checked,'loaded_logistic_entries':loaded,'loaded_neural_provenance':neural,'scientific_and_code_hashes_verified':True}

def build(P,output):
 P=Path(P).resolve();output=Path(output)
 if output.exists():raise FileExistsError('Preserve existing Phase9 lock; do not overwrite')
 if git(P,'rev-parse','protocol-v1^{commit}').decode().strip()!=PROTOCOL:raise ValueError('Protocol mismatch')
 for f in FROZEN:
  if (P/f).read_bytes()!=git(P,'show','protocol-v1:'+f):raise ValueError('Frozen specification changed')
 for f in ['reports/first_development_execution.json','reports/secondary_development_execution.json','reports/neural_training_execution.json','reports/neural_checkpoint_manifest.json','results/development/primary_comparison.csv','results/development/secondary_comparison.csv','results/development/neural_house_tree_comparison.csv']:
  if (P/f).read_bytes()!=git(P,'show',RESULTS+':'+f):raise ValueError('Not the requested results-commit artifacts')
 if (P/'configs/neural_development_v1.yaml').read_bytes()!=git(P,'show',AMENDMENT+':configs/neural_development_v1.yaml'):raise ValueError('Original amendment changed')
 first=json.loads((P/'reports/first_development_execution.json').read_text());secondary=json.loads((P/'reports/secondary_development_execution.json').read_text());nm=json.loads((P/'reports/neural_checkpoint_manifest.json').read_text());nt=json.loads((P/'reports/neural_training_execution.json').read_text());ht=json.loads((P/'reports/neural_house_tree_execution.json').read_text())
 lp=P/'reports/local/first_development_v1'/first['cache_key'][:20];sp=P/'reports/local/secondary_development_v1'/secondary['cache_key'][:20];npv=P/'reports/local/neural_development_v1'/nt['cache_key']
 manifest={'schema':'ecg_disease_signatures.phase9.v1','status':'BLOCKED_FOR_COMPLETE_PHASE10;inventory_and_primary_synthetic_contract_only','results_commit':RESULTS,'protocol_tag':'protocol-v1','protocol_commit':PROTOCOL,'original_neural_amendment_commit':AMENDMENT,'fold10_access_authorized':False,'external_access_authorized':False,'scientific_files':[],'inference_code':[],'artifacts':{},'analysis_map':{},'environment':{},'final_fitting_and_aggregation':{},'material_blockers':[]}
 for f in FROZEN+['configs/neural_development_v1.yaml','docs/neural_development_amendment_v1.md','requirements.lock']:
  e=artifact(P,P/f,'frozen_specification_or_environment');e['content']=yaml.safe_load((P/f).read_text()) if f.endswith('.yaml') else None;manifest['scientific_files'].append(e)
 for f in CODE:manifest['inference_code'].append(artifact(P,P/f,'inference_source'))
 for package in ['numpy','scipy','scikit-learn','pandas','torch','wfdb','PyWavelets','neurokit2','PyYAML','joblib']:
  manifest['environment'][package]=importlib.metadata.version(package)
 manifest['environment']['python']=__import__('platform').python_version()
 def add(key,q,selection,origin):
  if 'trials' in selection:
   good=[r for r in selection['trials'] if r['converged']];maximum=max(r['auc'] for r in good);chosen=min(r['C'] for r in good if maximum-r['auc']<=1e-6)
   if chosen!=selection['selected_C']:raise ValueError('Selected C does not match frozen rule')
  b=joblib.load(q);e=artifact(P,q,'selected_logistic_bundle');e.update(condition=selection['condition'],representation=selection['representation'],selected_C=selection['selected_C'],feature_count=int(b['model'].n_features_in_),origin=origin,positive_class=1,imputer='saved_training_fitted_median;allmissingcolumn0',scaler='saved_patient_weighted_training_scaler',refit='none')
  manifest['artifacts'][key]=e;load_logistic(P,manifest,key)
 for s in first['selection']:
  key=f"primary/{s['condition']}/{s['representation']}";add(key,lp/'trials'/f"{s['condition']}_{s['representation']}_C{s['selected_C']:g}.joblib",s,'primary_fold9_selected_folds1to8_fit')
 for s in secondary['selections']:
  key=f"secondary/{s['condition']}/{s['representation']}"
  if s['reuse_primary']:q=Path(P/manifest['artifacts'][f"primary/{s['condition']}/DI"]['path'])
  else:
   choices=list((sp/'trials').glob(f"{s['condition']}_{s['representation']}_*_C{s['selected_C']:g}.joblib"))
   if len(choices)!=1:raise ValueError('Ambiguous secondary selected artifact')
   q=choices[0]
  add(key,q,s,'secondary_same_cohort_selected_folds1to8_fit')
 for n in nm['models']:
  key=f"neural_provenance/{n['model']}/{n['seed']}/{n['heldout_fold']}";q=npv/'fits'/f"{n['model']}_seed{n['seed']}_fold{n['heldout_fold']}"/'best_PRIVATE.pt';e=artifact(P,q,'neural_crossfit_provenance')
  if e['sha256']!=n['weight_sha256']:raise ValueError('Original selected neural hash mismatch')
  e.update(model=n['model'],seed=n['seed'],heldout_development_fold=n['heldout_fold'],trained_folds=[h for h in range(1,9) if h!=n['heldout_fold']],selected_epoch=n['best_epoch'],permitted_final_fold10_inference=False)
  manifest['artifacts'][key]=e
 manifest['data_source_identity']={'dataset':'PTB-XL','release':'1.0.3','metadata_sha256_previously_verified':first['source_metadata_sha256'],'original_data_reopened_now':False,'conventional_measurements':'PTB-XL+1.0.1 Uni-G','conventional_table_sha256_previously_verified':secondary['measurement_audit']['source_sha256'],'index_waveform_checksums':'prior source-integrity verification preserved;no fold10source opened'}
 manifest['selected_logistic_training_counts']=[{k:s[k] for k in ['condition','representation','selected_C','train_ECGs','train_patients','fold9_ECGs']} for s in first['selection']]
 manifest['analysis_map']['primary']=[{'condition':c,'reference':f'primary/{c}/D','alternative':f'primary/{c}/DI'} for c in CONDITIONS]
 manifest['analysis_map']['secondary_families']={}
 for c in CONDITIONS:
  manifest['analysis_map']['secondary_families'][c]={'weak_reference':f'secondary/{c}/control_00','DI':f'primary/{c}/DI','DM':f'secondary/{c}/DM','DMI':f'secondary/{c}/DMI','phase':[f'secondary/{c}/control_{k:02d}' for k in range(1,11)],'noise':[f'secondary/{c}/control_{k:02d}' for k in range(11,21)],'aggregation':'mean10separately_selected_AUROCs;paired same patient draws;not AUC(meanprobability)'}
 manifest['final_fitting_and_aggregation']={'logistic':'No final refit:retain selected fitted folds1to8 pipeline;fold9 never refitted;no fold10 tuning','neural':'UNRESOLVED:only seven-fold crossfit weights exist;protocol requires same final folds1to8 encoder in each triplet;no new refit/ensemble rule invented','seed_rule':'equal mean of five seed-specific metrics,not selected best seed or AUROC of mean probabilities;do not average independently trained embeddings','seeds':[104729,130363,155921,181081,205019],'bootstrap_seed':314159,'surrogate_seeds':list(range(7001,7011)),'house_tree_seed':'SeedSequence([314159,official_fold,condition_index]);final-fold encoder/matching scale provenance unresolved'}
 manifest['carry_forward']={'training_fit_count':160,'budget_ceiling_fits':159,'early_stop_at_ceiling_fits':1,'maximum_updates_original_fit':2048,'convergence_established':False,'HouseTree_coverage':'UNVERIFIED;pointwise exploratory;conditional on selected models;no tests','HouseTree_conditions':[{'condition':c['condition'],'eligible_patients':c['grades']['1.0']['eligible_patients'],'common_anchors':c['grades']['1.0']['common_anchors_positive']+c['grades']['1.0']['common_anchors_negative'],'distinct_patients':c['grades']['1.0']['distinct_patients_in_common_triplets'],'valid_joint_draws':c['grades']['1.0']['valid_joint_bootstrap_draws'],'interval_unavailable':c['grades']['1.0']['valid_joint_bootstrap_draws']<9500} for c in ht['conditions']]}
 manifest['material_blockers']=[{'id':'FINAL_NEURAL_ENCODERS_MISSING','detail':'No final all-fold1to8 encoders;only160sevenfold crossfits. Refit epoch rule/encoder aggregation not approved. No substitutes locked.'},{'id':'SENSITIVITY_ARTIFACTS_MISSING','detail':'Age-unrestricted,0to50,DC-only,highpass,12SL and confidence>=50 alternative fitted readouts have not been produced;must not claim full prespecified fold10 coverage. Patient-balanced AUC can reuse primary scores.'},{'id':'RAW_FOLD10_INTAKE_NOT_IMPLEMENTED','detail':'Entry point is synthetic-only end-to-end verification;protected raw/metadata intake for all analyses remains unimplemented and has not been exercised.'}]
 manifest['analysis_readiness']={'primary_D_DI':'Selected artifacts resolved;synthetic end-to-end feature/inference/statistics contract;clinical intake pending','secondary_Holm6_6_12':'144selected readouts resolved;synthetic feature/model shape checks;clinical intake and full family orchestration pending','patient_balanced_AUC':'same primary readouts;frozen1/n_record evaluation weighting implemented in inference statistics','other_sensitivities':'blocked alternate-cohort/feature/readout pipelines not completed;no alternative selection invented','full_waveform':'blocked full-waveform logistic readout absent','neural_factorial_HouseTree':'blocked final folds1to8 encoder and final selection/refit definition absent;crossfit artifacts provenance-only'}
 manifest['claim_limitations']=['Team fold10 exposure remains unreported;personal aggregate-only declaration preserved','Ethics advice is author-reported,not formal institutional determination','Original selected macro curves largely ceiling-limited;not convergence proof','Clinical validity and source hardware bandwidth remain unverified']
 manifest['statistical_contract']=yaml.safe_load((P/'configs/statistics.yaml').read_text());manifest['resolver']='ecg_research.confirmation.lock.resolve/load_logistic/load_neural_provenance;same functions used by synthetic entry point'
 output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_name(output.name+'.partial');tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');tmp.replace(output)
 return manifest
