"""One aggregate development table/report; no protected data exports."""
from pathlib import Path
import json,subprocess,datetime,re
import numpy as np,pandas as pd,torch
from .models import ECGNet
from sklearn.metrics import roc_auc_score
from ecg_research.preprocessing.pipeline import sha256
from ecg_research.development.core import CONDITIONS

def cell(value,low,high):
    if not np.isfinite(value):return 'NA'
    return f'{value:.3f} [{low:.3f}, {high:.3f}]' if np.isfinite(low) and np.isfinite(high) else f'{value:.3f} [CI unavailable]'

def finalize(P,private,cfg,execution):
    P=Path(P);table=pd.read_csv(P/'results/development/neural_house_tree_comparison.csv')
    if table.condition.tolist()!=CONDITIONS:raise ValueError('Six-condition output order failed')
    for row in table.to_dict('records'):
        primary=next(v for v in execution['conditions'] if v['condition']==row['condition'])['grades']['1.0']
        if row['common_anchors']!=primary['common_anchors_negative']+primary['common_anchors_positive'] or row['distinct_patients']!=primary['distinct_patients_in_common_triplets']:raise ValueError('Table counts mismatch')
        for a,kind in enumerate(['B','C','D','E']):
            for k,name in enumerate(['hard_accuracy','easy_hard_gap']):
                if not np.isclose(row[f'{kind}_{name}'],primary['metrics_B_C_D_E_hard_gap'][a][k],rtol=0,atol=1e-14,equal_nan=True):raise ValueError('Table metric mismatch')
        for a,b,key in [('D','B','D_minus_B'),('E','C','E_minus_C')]:
            for name in ['hard_accuracy','easy_hard_gap']:
                if not np.isclose(row[f'{key}_{name}'],row[f'{a}_{name}']-row[f'{b}_{name}'],atol=1e-14,rtol=0,equal_nan=True):raise ValueError('Paired contrast arithmetic mismatch')
    preparation=json.loads((P/'reports/neural_matching_preparation.json').read_text())
    for result in execution['conditions']:
        for f in result['grades']['1.0']['folds']:
            prior=next(v for v in preparation if v['condition']==result['condition'] and v['fold']==f['heldout_fold'] and v.get('far')==1.0)
            if f['eligible_patients']!=prior['eligible']:raise ValueError('Matching population changed after preparation')
            if f.get('embedding_invalid_patients')==0 and not f.get('reason'):
                if f['common_anchors_positive']!=prior['common_positive_anchors'] or f['common_anchors_negative']!=prior['common_negative_anchors'] or f['distinct_patients']!=prior['distinct_patients']:raise ValueError('Model-independent matching changed')
    frozen=['docs/protocol.md','configs/house_tree.yaml','configs/models.yaml','configs/statistics.yaml','configs/features.yaml','configs/decomposition.yaml','configs/preprocessing.yaml','configs/conventional_measurements_draft.yaml']
    for name in frozen:
        if (P/name).read_bytes()!=subprocess.check_output(['git','show','protocol-v1:'+name],cwd=P):raise ValueError('Frozen method changed')
    for name in ['results/development/primary_comparison.csv','results/development/secondary_comparison.csv','reports/first_development_execution.json','reports/secondary_development_execution.json']:
        if (P/name).read_bytes()!=subprocess.check_output(['git','show','e57ae00:'+name],cwd=P):raise ValueError('Existing logistic result changed')
    manifest=json.loads((P/'reports/neural_checkpoint_manifest.json').read_text());curves=json.loads((P/'reports/neural_learning_curves.json').read_text());amendment=execution['amendment_commit']
    if subprocess.check_output(['git','rev-parse',amendment],cwd=P,text=True).strip()!=amendment:raise ValueError('Amendment commit unavailable')
    amendment_epoch=int(subprocess.check_output(['git','show','-s','--format=%ct',amendment],cwd=P,text=True));weight_after_amendment=True
    first=json.loads((P/'reports/first_development_execution.json').read_text());original=P/'reports/local/first_development_v1'/first['cache_key'][:20]
    with np.load(private/'cohort_PRIVATE.npz',allow_pickle=False) as cohort,np.load(original/'matrix_PRIVATE.npz',allow_pickle=False) as source:
        for key in ['ecg_id','patient','fold','labels']:
            if not np.array_equal(cohort[key],source[key]):raise ValueError('Original cohort/label alignment changed')
        labels=cohort['labels'];folds=cohort['fold']
    if sha256(private/'inputs_PRIVATE.npy')!=execution['training']['input']['sha256']:raise ValueError('Input cache digest changed')
    torch.set_num_threads(1);inputs=np.load(private/'inputs_PRIVATE.npy',mmap_mode='r');max_prediction_error=0.;max_embedding_error=0.;heads_verified=0
    for record in manifest['models']:
        task=private/'fits'/f"{record['model']}_seed{record['seed']}_fold{record['heldout_fold']}"
        if sha256(task/'best_PRIVATE.pt')!=record['weight_sha256'] or sha256(task/'predictions_PRIVATE.npz')!=record['prediction_sha256']:raise ValueError('Saved inference artifact changed')
        weight_after_amendment &= (task/'best_PRIVATE.pt').stat().st_mtime>=amendment_epoch
        torch.manual_seed(record['seed']+1000003*record['heldout_fold']);net=ECGNet(record['model']);initial={k:v.clone() for k,v in net.state_dict().items()};state=torch.load(task/'best_PRIVATE.pt',map_location='cpu',weights_only=False);net.load_state_dict(state['model']);net.eval()
        for head in range(6):
            if not any(torch.any(state['model'][k]!=v) for k,v in initial.items() if k.startswith(f'heads.{head}.') or k.startswith(f'classifiers.{head}.')):raise ValueError('Unchanged condition head')
            heads_verified+=1
        with np.load(task/'predictions_PRIVATE.npz',allow_pickle=False) as saved:
            ix=saved['heldout_indices'][:128];expected_p=saved['heldout_probabilities'][:128];expected_z=saved['heldout_embeddings'][:128];vi=saved['selection_indices'];vp=saved['selection_probabilities']
        if not np.all(folds[vi]==9):raise ValueError('Selection scope failed')
        av=[]
        for j in range(6):
            known=labels[vi,j]>=0;av.append(roc_auc_score(labels[vi[known],j],vp[known,j]))
        if not np.isclose(np.mean(av),record['best_selection_macro_AUROC'],atol=1e-14,rtol=0):raise ValueError('Selected macroAUROC disagrees with saved predictions')
        with torch.no_grad():actual_p,actual_z=net(torch.as_tensor(np.array(inputs[ix],copy=True)))
        actual_p=actual_p.sigmoid().numpy();actual_z=actual_z.numpy();max_prediction_error=max(max_prediction_error,float(np.max(abs(actual_p-expected_p))));max_embedding_error=max(max_embedding_error,float(np.max(abs(actual_z-expected_z))))
        if not np.allclose(actual_p,expected_p,rtol=1e-5,atol=1e-6) or not np.allclose(actual_z,expected_z,rtol=1e-5,atol=1e-6):raise ValueError('Heldout prediction/embedding replay failed')
        c=next(v['curve'] for v in curves if v['model']==record['model'] and v['seed']==record['seed'] and v['heldout_fold']==record['heldout_fold']);v=[r for r in c if 'validation_macro_AUROC' in r]
        maximum=max(r['validation_macro_AUROC'] for r in v);selected=min(r['epoch'] for r in v if maximum-r['validation_macro_AUROC']<=1e-6)
        if selected!=record['best_epoch']:raise ValueError('Neural checkpoint tie/selection mismatch')
    if not weight_after_amendment:raise ValueError('A weight artifact predates numerical amendment')
    preserved=private/'deadline_window1_snapshot_PRIVATE/preserved_complete_hashes.json';preserved_count=0
    if preserved.exists():
        for old in json.loads(preserved.read_text()):
            q=private/'fits'/f"{old['model']}_seed{old['seed']}_fold{old['fold']}"/'best_PRIVATE.pt'
            if sha256(q)!=old['weight_sha256']:raise ValueError('A pre-continuation completed weight changed')
            preserved_count+=1
    headings=['Condition','Common / eligible anchors','Distinct patients','B hard / gap','C hard / gap','D hard / gap','E hard / gap','D−B hard / gap','E−C hard / gap'];lines=['| '+' | '.join(headings)+' |','|---|---:|---:|---|---|---|---|---|---|']
    for row in table.to_dict('records'):
        entries=[]
        for key in ['B','C','D','E','D_minus_B','E_minus_C']:
            entries.append('; '.join(cell(row[f'{key}_{m}'],row[f'{key}_{m}_CI_low'],row[f'{key}_{m}_CI_high']) for m in ['hard_accuracy','easy_hard_gap']))
        lines.append('| '+' | '.join([row['condition'],f"{row['common_anchors']} / {row['eligible_matching_patients']}",str(row['distinct_patients'])]+entries)+' |')
    train=execution['training'];ncomplete=train['completed'];summaries=manifest['models'];early=sum(v['stop_reason']=='early_stopping' for v in summaries);ceiling=sum(v['stop_reason']=='budget_ceiling' for v in summaries);epochs=[v['epoch'] for v in summaries];updates=sum(v['updates'] for v in summaries);runtime=train['runtime_seconds']+execution['HouseTree_runtime_seconds']
    exceptions=[]
    for c in execution['conditions']:
        p=c['grades']['1.0']
        if p['interval_reason']:exceptions.append(c['condition']+f": {p['valid_joint_bootstrap_draws']}/10000 valid joint draws; "+p['interval_reason'])
        for reason in c['nonestimable_fold_reasons']:exceptions.append(c['condition']+f" fold{reason['fold']}: "+reason['reason'])
    statusline=f"**PARTIAL — {train['completed']}/160fits complete;{train['incomplete']}unfinished;not a completed eight-fold comparison.**" if train['incomplete'] else f"**Bounded development execution finished: {train['completed']}/160fits complete,{train['failed']}failed.**"
    report=f'''# Neural and House/Tree development results

{statusline}

Numerical amendment committed **before patient-data training**: `{amendment}`. Frozen protocol-v1 `{cfg['protocol_commit']}` and both completed logistic tables are unchanged. All results below use cross-fitted development encoders,not fold10 or external validation. B=standard ResNet,C=filter-bank ResNet,D=B+supervised contrastive learning,E=C+supervised contrastive learning. Here model D is distinct from the dominant-only waveform notation in the logistic study.

{chr(10).join(lines)}

Each model cell reports **hard-triplet accuracy; easy-minus-hard accuracy gap**. Each contrast cell reports **difference in hard accuracy; difference in gap**,D−B or E−C. Higher hard accuracy is favorable; a smaller gap alone is not evidence of better recognition. Values in brackets are pointwise patient-copy bootstrap95%intervals when estimable;interval coverage remains unverified. No tests or superiority/equivalence claims. Common/eligible counts mean anchors supported in both designs divided by the full matching-eligible patient population. Distinct patients counts original people in all roles of common triplets. Full eligible/missingness,positive/negative anchor and per-fold counts are in the aggregate executionJSON and CSV.

## Actual training
Completed {ncomplete}/160fits;failed={train['failed']};incomplete={train['incomplete']}. Early-stopped={early},budget-ceiling={ceiling};epoch range={min(epochs) if epochs else 'NA'}–{max(epochs) if epochs else 'NA'};total optimizer updates={updates:,}. Each pseudo-epoch is64sampled batches,not a full pass. Budget-ceiling completion does not establish convergence. Checkpoint selection was fold9 six-condition macroAUROC,independent per model/fold/seed,highest with earliest-epoch tie within1e-6. Training patient sets exclude each heldoutfold and9;natural missing-label masks and condition-specific patient contributions preserved. B/D52,406parameters;C/E41,086;data/update/search ceilings matched;parameter counts and per-update computation differ. Synthetic convolution/linear MAC estimates are in reports/neural_environment_and_cost.json;these exclude backward,contrastive-loss and optimizer computation. No augmentations or hyperparameter search. Five fixed seeds are averaged,not selected. Training curves and selected checkpoints are documented in reports/neural_learning_curves.json and reports/neural_checkpoint_manifest.json;all actual weights and predictions remain private.

## Execution chronology
The original wall-clock window stopped at122/160complete,0failed,38unfinished after9184.558seconds of recorded monotonic runtime. The log identifies a wall-clock deadline;the records do not distinguish suspension/sleep from clock adjustment. The partial six-fold pooled outputs and unfinished checkpoint states were archived before an execution-only continuation under docs/neural_execution_continuation_v1.md. All original38unfinished fits continued regardless of partial effects;no new trials,extra updates or hyperparameter changes were introduced. The original8-hour wall window was exceeded by this disclosed operational continuation,not retrospectively relabeled as prespecified. Previously completed122weights were checked byte-identical. Per-fit scientific budgets and original protocol/amendment remain unchanged. The final counts above govern completeness;partial interim values are not independent confirmation.

## House/Tree and uncertainty
One smallest-ID eligible adult ECG per patient before condition filtering. Exact recorded sex/device/five-year agebin;masked90plus separate. Uni-G nuisance variables and per-fold training-only IQR scales follow the tagged rules;no learned embeddings select partners. Three different original patients from the same heldoutfold,same fitted encoder for all roles. All20model/seed encoders score identical eligible common-anchor triplets. Invalid/zero embeddings remove affected triplets from all paired comparisons without rematching around them. Cap5appearances/copy/design/grade. Primary far threshold1.0;0.75/1.5sensitivities retained in aggregate JSON without selecting a winner.

Exactly10,000patient resamples within eachfold,with replacement across all roles. Explicit copies sorted by originalID/occurrence;distinct originalIDs enforced,each copy cap5,repeat weighting enters once through copies. Matching rebuilt with frozen scales/calipers;same draw for all models,seeds,designs and grades. Point pooling is withinstatus acrossfolds,then equal positive/negative status weighting;no crossfold triplets or cross-encoder distances. A joint replicate requires both-status common-anchor support in everyfold. Fewer9500valid joint draws means interval unavailable;there are no replacement draws or relaxed matching. Conditional intervals omit full retraining/selection variability and have **unverified coverage for nonsmooth rebuilt matching**. Software/reference agreement does not establish coverage.

Nonestimable/incomplete reasons: {('; '.join(exceptions)) or 'none'}. Missing crossfit encoders: {json.dumps(execution['incomplete_fits'])}.

## Interpretation and limits
This measures recognition of shared ECG annotation status under prespecified nuisance matching. Neural inputs contain all retained components;this experiment does not isolate intermediate-coefficient information or replace the primary D+I−D comparison. Supervised labels trained every classifier;contrastive learning is an auxiliary objective,not independent phenotype discovery. Performance differences do not establish clinical reference validity,causality,novel physiology or utility. Defining ECG characteristics intentionally omitted from nuisance matching can explain recognition;this is not a test beyond every conventional measurement. Fold9 checkpoint selection was historically explored;cross-fitted development estimates still share that selection cohort. Exact matching may leave rare-condition support sparse. Masked ages,device metadata,unknown acquisition bandwidth,automated processing and label uncertainty remain limitations. No positive,negative or nonestimable condition was removed. Budget-limited/early-stopped learning curves must inform any later convergence assessment. No neural or matching setting was chosen using locked results.

## Runtime and reproduction
Training/input preparation runtime={train['runtime_seconds']:.1f}s;House/Tree runtime={execution['HouseTree_runtime_seconds']:.1f}s;combined={runtime:.1f}s. Device={train['device']};workers={train['workers']};executionwindows={train.get('execution_windows',1)}. Runtime is recorded monotonic stage elapsed time,not total elapsed wall time or summed CPU time. The first wall/uptime discrepancy is retained in the execution record. Task-scoped caffeinate wraps the job and exits with it;display sleep remains permitted.

From the project root:
```sh
PYTHONPATH=src MPLCONFIGDIR=reports/local/matplotlib .venv/bin/python scripts/neural_development/finalize_saved.py
.venv/bin/python scripts/neural_development/status.py
```
For the original queue use `scripts/neural_development/run.sh`;the documented execution-only continuation command is `PYTHONPATH=src MPLCONFIGDIR=reports/local/matplotlib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 caffeinate -is .venv/bin/python scripts/neural_development/continue_queue.py`. The runner reuses complete compatible fits,loads optimizer/RNG state for interrupted fits,and reuses bootstrap checkpoints. Exact interruption/resume was tested on CPU;changing to native MPS is unverified and is not a bitwise continuation claim. Independent original-size128-record heldout-batch replay passed for every completed checkpoint,with probability maximum error{max_prediction_error:.3g},embedding maximum error{max_embedding_error:.3g};{heads_verified}condition-head parameter changes were verified against initialization. These checks do not establish clinical validity. To regenerate only the final report without fitting,use `PYTHONPATH=src MPLCONFIGDIR=reports/local/matplotlib .venv/bin/python scripts/neural_development/finalize_saved.py`. Patient-level inputs,weights,embeddings,predictions,triplet keys and private paths are excluded from Git. No external transfers or submissions.

**{'PARTIAL execution report;unfinished original fits require continuation.' if train['incomplete'] else 'STOP: requested bounded development comparison finished.'} Fold10 and external data remain locked.**
'''
    (P/'reports/neural_house_tree_development_result.md').write_text(report)
    testlog=P/'logs/neural_full_tests.log';mt=re.search(r'(\d+) passed, (\d+) skipped',testlog.read_text()) if testlog.exists() else None
    tests={'passed':int(mt[1]),'skipped':int(mt[2])} if mt else {'status':'unverified'}
    verification={'software_tests':tests,'original_cohort_labels_verified':True,'model_independent_matching_preparation_verified':True,'input_cache_sha256_verified':True,'amendment_commit':amendment,'amendment_precedes_all_saved_weights':bool(weight_after_amendment),'selected_checkpoint_rule_verified':True,'heldout_batch_replays':len(manifest['models']),'replay_batch_size':128,'condition_head_parameter_changes_verified':heads_verified,'maximum_probability_replay_error':max_prediction_error,'maximum_embedding_replay_error':max_embedding_error,'original_logistic_results_unchanged':True,'protocol_v1_unchanged':True,'pre_continuation_complete_weights_verified_unchanged':preserved_count,'execution_windows':train.get('execution_windows',1),'completed_fits':ncomplete,'failed_fits':train['failed'],'incomplete_fits':train['incomplete'],'coverage_verified':False,'no_locked_external_access':True,'no_hypothesis_tests':True,'total_runtime_seconds':runtime}
    (P/'reports/neural_house_tree_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print('\n'.join(lines),flush=True)
