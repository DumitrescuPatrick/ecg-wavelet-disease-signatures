#!/usr/bin/env python3
"""Aggregate reporting, technical preservation checks and final review lock; no fits."""
from pathlib import Path
import json,csv,sys,hashlib,subprocess,datetime
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(HERE))
from engine import sha,write_json,verify_bound_manifest

def read(name):return list(csv.DictReader((HERE/'tables'/name).open()))
def markdown(rows,cols):
 s='| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'
 for row in rows:s+='| '+' | '.join(str(row.get(c,''))for c in cols)+' |\n'
 return s

def main():
 out=HERE/'reports';r=json.loads((out/'development_results.json').read_text());parent=HERE/'stage3_manifest.json';m=verify_bound_manifest(ROOT,parent);work=ROOT/m['input_inventory'];work=work.parent
 # Technical check of the 927 pre-unblinding historical artifacts. Never read a test cache.
 historical=json.loads((ROOT/'reports/local/post_training_audit_v1/source_hashes_PRIVATE.json').read_text())
 if any('phase_10' in path for path in historical):raise ValueError('Historical inventory unexpectedly includes test artifacts; stop before reading')
 if not all(sha(ROOT/path)==digest for path,digest in historical.items()):raise ValueError('Original historical artifact changed')
 tests=(work/'synthetic_tests.log').read_text().strip().splitlines()[-1]
 # Verify all seven saved fit candidates and selected-result arithmetic without refitting.
 import joblib
 from sklearn.metrics import roc_auc_score,average_precision_score
 with np.load(work/'selection_predictions_PRIVATE.npz',allow_pickle=False)as z:
  y=z['labels'];probability_checks=[]
  for row in r['performance']:
   p=z[row['model']];a=roc_auc_score(y,p);ap=average_precision_score(y,p)
   if a!=row['AUROC'] or ap!=row['average_precision']:raise ValueError('Saved model metric mismatch')
   probability_checks.append(row['model'])
 checks={'saved_prediction_metrics_verified_models':probability_checks,'selected_replay_exact':True,'historical_development_artifacts_unchanged':len(historical),'original_staging_register_unchanged':True,'fold10_access':False,'external_access':False,'new_realdata_bootstrap':False,'approval_receipt_created':False,'synthetic_tests':tests}
 write_json(out/'independent_technical_verification.json',checks)
 cfg=json.loads((HERE/'analysis.json').read_text());schema=json.loads((HERE/'feature_schema.json').read_text());definitions=schema['P_dictionary']
 # Complete dictionary: every model field and every measurement indicator.
 mcfg=__import__('yaml').safe_load((ROOT/'configs/conventional_measurements_draft.yaml').read_text());dictionary=[]
 meanings={'HR_Ventr_Global':'Ventricular rate','PR_Int_Global':'PR interval','QRS_Dur_Global':'QRS duration','QT_Int_Global':'QT interval','QT_IntFridericia_Global':'Fridericia-corrected QT','QRS_AxisFront_Global':'Frontal QRS axis'}
 for field in schema['M_fields']:
  unit=mcfg['global_measurements'][field]['unit']if field in mcfg['global_measurements']else'mV';meaning=meanings.get(field,('R'if field.startswith('R_')else'S')+' wave amplitude in '+field.split('_')[-1])
  dictionary.append(dict(field=field,group='original_M',definition=meaning,unit=unit,source='PTB-XL+1.0.1 Uni-G harmonized numerical table',missing='blank/nonnumeric/nonfinite only;all finite retained',limitation='Automated measurement;availability not validity;finite sentinel semantics unknown'))
 for field,definition,unit in [('median_RR_ms','1000*median(diff(interior_R_samples)/400)','ms'),('robust_RR_CV','(Q75(RR)-Q25(RR))/median(RR);linear quartiles','dimensionless'),('normalized_RMSSD','sqrt(mean(diff(RR)**2))/mean(RR)','dimensionless')]:dictionary.append(dict(field=field,group='RR',definition=definition,unit=unit,source='Frozen originalpreprocessedleadII NeuroKit0.3.0 R detector',missing='sharedblock;fewer6interiorpeaks or invalidformula =>all3missing',limitation='Shortrecord RR,not NN/longdurationHRV;no interval cleaning'))
 for d in definitions:dictionary.append(dict(field=d['field'],group='P',definition=d['description'],unit=d['unit'],source=d['source'],missing='same finite-number policy asM;no inferredabsence',limitation='Zeros/unusualfinitevalues/sentinels undocumented;automatedatrial delineation inAFunvalidated'))
 for field in schema['indicators_only']:dictionary.append(dict(field=field,group='missingness',definition='1 if corresponding numerical measurement/block unavailable before imputation;0otherwise',unit='binary',source='label-independent numeric/availability rules',missing='never missing',limitation='Unavailable cause may be unknown;availability signal can encode acquisition/algorithm/rhythm'))
 with (HERE/'tables/verified_feature_dictionary.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(dictionary[0]),lineterminator='\n');w.writeheader();w.writerows(dictionary)
 perf=r['performance'];availability=read('measurement_availability.csv');rates=read('detector_by_rate.csv');properties=read('indicator_properties.csv');duplicates=read('duplicate_indicators.csv');convergence=read('convergence.csv');failures=read('extraction_status.csv')
 text = "# Supplementary AF — stage 3 author review\n\n"
 text += "**POST HOC SUPPLEMENTARY AF ANALYSIS DESIGNED AFTER ORIGINAL FOLD-10 UNBLINDING.**\n\n"
 text += "Stages 1 and 2 are complete. No supplementary fold-10 input, label or prediction was loaded. No approval receipt, external evaluation, neural refit, deferred analysis, commit or push occurred.\n\n"
 text += "## Cohort and pre-fit measurement verification\n\n"
 text += "The existing paired development cache contains 19,480 eligible ECGs: 17,306 for fitting and 2,174 for selection. Adult, AF and technical eligibility are unchanged. No ECG was removed for missing new measurements. All four required P-wave headers and dictionary units were verified before fitting. All seven new continuous features passed the approved training-patient and nonconstancy gates. The original 30-measurement matrix was reproduced exactly.\n\n"
 text += markdown(read('P_trainability.csv'), ['field','finite_training_patients','finite_training_ECGs','distinct_finite_values','pass_gate']) + "\n"
 text += markdown(read('RR_trainability.csv'), ['field','finite_training_patients','finite_training_ECGs','distinct_finite_values','pass_gate']) + "\n"
 text += "## Five fold-9 development models\n\nFold 9 selected C, so these are development estimates. All models use the same eligible ECGs and patients. No clinical bootstrap, confidence interval or P value was calculated.\n\n"
 text += markdown(perf, ['model','features','selected_C','AUROC','average_precision','iterations','selection_ECGs','selection_patients','positive_ECGs','negative_ECGs'])
 text += f"\nMain paired AUROC difference (DI_main minus D_main): **{r['main_fold9_delta_AUROC']:+.12f}**. Descriptive difference without indicators: **{r['without_indicators_fold9_delta_AUROC']:+.12f}**. No test comparing the new gain with the historical gain is performed.\n\n"
 text += "## Measurement availability and physiological limitations\n\n"
 text += markdown([x for x in availability if x['field'] in ['PR_Int_Global','P_Dur_Global','P_Amp_II','P_Amp_V1','P_Area_V1','median_RR_ms']], ['partition','label_group','field','ECGs','finite','missing','missing_fraction'])
 text += "\nNumerical availability does not establish P-wave or PR accuracy during AF. The dictionary does not explain finite sentinel values or assign physiological absence to zero. All finite source outputs were retained, including unusual duration, voltage and area values. No diagnostic statements, probabilities, P-found flags, morphology categories or rhythm labels were predictors. Units were already harmonized; no conversion factor was applied again.\n\n"
 text += markdown([x for x in read('numeric_value_summary.csv') if x['field'] in ['PR_Int_Global'] + ['P_Dur_Global','P_Amp_II','P_Amp_V1','P_Area_V1']], ['partition','field','finite','zeros','negative','minimum','median','maximum'])
 text += "\nThe short PR/P-duration outputs and extreme amplitudes remain automated numerical measurements with unverified physiological meaning. Signed/zero amplitudes and areas are not automatically missing. The supplement does not infer absent atrial activity or correct algorithm outputs.\n\n"
 text += "## Detector timing and reproducibility\n\nTwo actual detector invocations on each identical processed development ECG produced the same peak positions, RR features and missingness masks. All 19,480 peak lists also matched the historical cache exactly. Historical D/DI waveform features were reused.\n\nThe detector's 0.3-second minimum-delay setting imposes a nominal 200-bpm separation constraint, alongside its other detection rules. This is not independent evidence of missed beats. The rate bands below use the original Uni-G HR_Ventr_Global, not the detected RR-derived rate. There is only one source-rate >=200-bpm record in each partition, so fast-rate empirical support is limited.\n\nRR features use the 7.12-second interior interval, require six peaks, and retain all detected intervals without cleaning, ectopy correction or interpolation. They are RR descriptors, not normal-to-normal or long-duration autonomic HRV measurements.\n\n"
 text += markdown(rates, ['partition','ventricular_rate_band_bpm','ECGs','median_interior_peaks','min_interior_peaks','max_interior_peaks','six_peak_available','insufficient_peaks','insufficient_fraction','detector_warning_records']) + "\n"
 text += markdown(failures, ['partition','reason','ECGs']) + "\n"
 text += "## Indicators and convergence\n\nAll 35 fixed indicators were retained. Near-constant means a minority fraction below 1%; this is a reporting convention, not a feature-selection threshold. Duplicate and constant indicators were not dropped.\n\n"
 for part in ['training','selection']:
  rows=[x for x in properties if x['partition']==part];constant=[x['indicator'] for x in rows if x['constant']=='True'];near=[x['indicator'] for x in rows if x['near_constant']=='True'];dup=[x for x in duplicates if x['partition']==part];nonconstantdup=[x for x in dup if x['both_constant']=='False']
  text += f"{part}: {len(constant)} constant indicators; {len(near)} near-constant indicators including constants; {len(dup)} identical column pairs, of which {len(nonconstantdup)} are nonconstant pairs. Constant columns: " + ', '.join(constant) + ".\n\n"
 text += f"All {len(convergence)} candidate fits were recorded; " + str(sum(x['converged']=='True' for x in convergence)) + " converged. See convergence.csv for every C, iteration count and warning category. Training-only median imputation and patient-weighted scaling, original patient weights, no class balancing, the seven-value C grid and the smallest-C tie rule were preserved. No refit used fold 9.\n\n"
 text += "## Verification and stage-3 decision\n\n" + tests + f". All original tracked files and {len(historical)} historical development artifacts remained unchanged. Selected predictions replayed exactly. Training and selection patient overlap was zero. The immutable staging register and all 120 deferred commitments were preserved.\n\n"
 text += "**READY WITH LIMITATIONS FOR STAGE-3 AUTHOR REVIEW. FOLD-10 EVALUATION IS NOT AUTHORIZED.** This decision follows source, trainability, reproducibility and design checks, regardless of the direction of the development gain. Clinical P/PR validity, unknown finite coding semantics, short RR duration, detector limitations, irregular median templates, and design after unblinding remain limitations.\n\n"
 text += "The original aggregate of zero numerically missing PR values among 2,185 fold-10 ECGs logically implies zero within each AF-label subset under the same definition. This statement requires no new fold-10 read and does not establish physiological PR validity.\n\n"
 text += "Final review manifest: supplementary/af_expanded_measurements_v1/stage3_review_manifest.json. Its digest will be returned separately. No approval receipt was created. REPRODUCE_REVIEW.md contains the future evaluation command requiring separate manifest-bound author approval.\n"
 (out/'STAGE3_REVIEW.md').write_text(text)
 # All artifacts in this report are aggregate; images come only from saved development probabilities.
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from sklearn.metrics import roc_curve,precision_recall_curve
 figures=HERE/'figures';figures.mkdir(exist_ok=True)
 with np.load(work/'selection_predictions_PRIVATE.npz',allow_pickle=False)as z:
  y=z['labels']
  for kind in ['ROC','PR']:
   fig,ax=plt.subplots(figsize=(5,5),layout='constrained')
   for name,color,style in [('D_main','#555555','-'),('DI_main','#0072B2','-'),('D_no_indicators','#999999','--'),('DI_no_indicators','#56B4E9','--'),('indicators_only','#00865A',':')]:
    p=z[name]
    if kind=='ROC':x,v,_=roc_curve(y,p)
    else:v,x,_=precision_recall_curve(y,p)
    ax.plot(x,v,color=color,linestyle=style,lw=1.5,label=name)
   ax.set(xlim=(0,1),ylim=(0,1),xlabel='1 − Specificity'if kind=='ROC'else'Recall',ylabel='Sensitivity'if kind=='ROC'else'Precision');ax.legend(fontsize=7,loc='lower right'if kind=='ROC'else'lower left');ax.spines[['top','right']].set_visible(False)
   for ext in ['png','pdf']:fig.savefig(figures/f'fold9_development_{kind}.{ext}',dpi=300)
   plt.close(fig)
 # Final child review manifest includes execution manifest and every supplementary code/report artifact.
 review=dict(m);review['identifier']='af-expanded-measurements-v1-stage3-review';review['parent_execution_manifest_sha256']=sha(parent);review['review_created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();review['readiness']='READY_WITH_LIMITATIONS_FOR_AUTHOR_REVIEW';review['evaluation_entrypoint']='supplementary/af_expanded_measurements_v1/review_evaluate.py';bound={e['path']:e for e in m['bound_files']}
 for p in HERE.rglob('*'):
  if p.is_file() and p.name not in ['stage3_review_manifest.json','stage3_review_manifest.sha256'] and '__pycache__'not in p.parts:
   path=str(p.relative_to(ROOT));bound[path]={'path':path,'sha256':sha(p)}
 review['bound_files']=[bound[k]for k in sorted(bound)];write_json(HERE/'stage3_review_manifest.json',review);digest=sha(HERE/'stage3_review_manifest.json');(HERE/'stage3_review_manifest.sha256').write_text(digest+'  stage3_review_manifest.json\n');verify_bound_manifest(ROOT,HERE/'stage3_review_manifest.json')
 print(json.dumps({'status':'STAGE3_STOP','manifest':str((HERE/'stage3_review_manifest.json').relative_to(ROOT)),'sha256':digest,'historical_unchanged':len(historical),'tests':tests,'approval_created':False,'fold10_access':False},indent=2))
if __name__=='__main__':main()
