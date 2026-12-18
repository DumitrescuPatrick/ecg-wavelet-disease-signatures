"""Read-only source,private checkpointed outputs,aggregate-only Phase3 reporting."""
from pathlib import Path
import collections,csv,datetime,hashlib,json,os,platform,shutil,subprocess,time
import numpy as np,pandas as pd,scipy,wfdb,yaml
from .pipeline import frozen_spec,calibrated_order,branches,sha256,age_group,TechnicalExclusion

def development_rows(metadata):
    """Select permitted folds before using identifiers,ages or waveform paths."""
    columns=['ecg_id','patient_id','strat_fold','age','filename_hr']
    m=pd.read_csv(metadata,usecols=columns)
    d=m.loc[m.strat_fold.between(1,8),columns].copy();del m
    if d.ecg_id.isna().any() or d.patient_id.isna().any() or d.ecg_id.duplicated().any():raise ValueError('Invalid development identity')
    if (d.groupby('patient_id').strat_fold.nunique()>1).any():raise ValueError('Development patient-fold inconsistency')
    return d.sort_values('ecg_id')

def run(project,resume=False,verify_only=False):
    project=Path(project).resolve();spec=frozen_spec(project);cfg=spec['config']
    module=Path(__file__);pipeline=module.with_name('pipeline.py')
    code_sha=hashlib.sha256(module.read_bytes()+pipeline.read_bytes()).hexdigest()
    environment={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'wfdb':wfdb.__version__,'pandas':pd.__version__}
    fingerprint=hashlib.sha256((spec['spec_sha256']+code_sha+json.dumps(environment,sort_keys=True)).encode()).hexdigest()
    local=yaml.safe_load((project/'configs/datasets.local.yaml').read_text());root=Path(local['ptbxl']['root']).resolve()
    if local['ptbxl']['version']!='1.0.3':raise ValueError('Source release mismatch')
    d=development_rows(root/'ptbxl_database.csv')
    manifest={}
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        if line.strip():h,n=line.split(maxsplit=1);manifest[n.lstrip('*').removeprefix('./')]=h
    out=project/'reports/local/phase_03'/fingerprint[:20];out.mkdir(parents=True,exist_ok=True)
    # Exclusive task lock; never start a duplicate writer.
    lock=out/'RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink();return run(project,resume,verify_only)
        raise RuntimeError('Existing preprocessing writer active; no duplicate process launched')
    journal=out/'records_PRIVATE.jsonl';saved={}
    if journal.exists():
        if not resume and not verify_only:lock.unlink();raise ValueError('Existing run; use --resume')
        for line in journal.read_text().splitlines():
            if line.strip():r=json.loads(line);saved[r['ecg_id']]=r
    previous_summary=json.loads((out/'summary_aggregate.json').read_text()) if (out/'summary_aggregate.json').is_file() else {}
    started=time.monotonic();records=[];resumed=0;new=0;progress=out/'progress.json'
    try:
        with journal.open('a') as log:
            for k,row in enumerate(d.itertuples(index=False),1):
                rid=int(row.ecg_id);old=saved.get(rid);name=str(row.filename_hr)
                base=(root/name).resolve()
                if not base.is_relative_to(root):raise ValueError('Source path escapes registered root')
                hashes={}
                try:
                    for suffix in ['.hea','.dat']:
                        rel=name+suffix;q=root/rel
                        if not q.is_file():raise TechnicalExclusion('missing_waveform_pair')
                        h=sha256(q)
                        if manifest.get(rel)!=h:raise TechnicalExclusion('source_checksum_mismatch')
                        hashes[suffix]=h
                    if old and old['status']=='processed':
                        q=out/old['output_file']
                        if not q.is_file() or sha256(q)!=old['output_sha256'] or hashes!=old['source_hashes']:raise ValueError('Saved output/source integrity mismatch; original preserved')
                        with np.load(q,allow_pickle=False) as z:
                            if z['primary_mv'].shape!=(4000,12) or z['dc_only_mv'].shape!=(4000,12) or int(z['fs_hz'])!=400:raise ValueError('Saved output layout mismatch')
                        records.append(old);resumed+=1
                    elif verify_only:
                        records.append({'ecg_id':rid,'patient_id':str(row.patient_id),'fold':int(row.strat_fold),'age_group':age_group(row.age),'status':'not_processed','reason':'no_verified_cache','flags':[]})
                    else:
                        if shutil.disk_usage(out).free<3*1024**3:raise OSError('Free space below fixed3GB safety reserve')
                        record=wfdb.read_record(base,layout='uniform',kind='physical');info=record.metadata
                        if any(s.adc_gain is None or not np.isfinite(s.adc_gain) or s.adc_gain<=0 for s in info.signals):raise TechnicalExclusion('invalid_voltage_calibration')
                        x=calibrated_order(record.signals.values,info.fs,[s.name for s in info.signals],[s.units for s in info.signals],cfg)
                        primary,dc=branches(x,cfg,spec['fir'])
                        flags=[]
                        if np.any(np.ptp(x[:,[2,3,4,5]],axis=0)==0):flags.append('flat_dependent_lead')
                        if np.max(np.abs(x))>20:flags.append('native_abs_voltage_above20mV')
                        if np.sqrt(np.mean((x[:,2]-(x[:,1]-x[:,0]))**2))>.05:flags.append('limb_equation_RMS_above0_05mV')
                        q=out/f'{rid}_PRIVATE.npz';temporary=q.with_name(q.name+'.partial')
                        if q.exists():
                            # Recover a verified output written before an interrupted journal append.
                            with np.load(q,allow_pickle=False) as z:
                                if str(z['pipeline_fingerprint'])!=fingerprint or str(z['source_hea_sha256'])!=hashes['.hea'] or str(z['source_dat_sha256'])!=hashes['.dat'] or not np.array_equal(z['primary_mv'],primary) or not np.array_equal(z['dc_only_mv'],dc):raise ValueError('Orphan output identity/integrity mismatch; preserved')
                        else:
                            with temporary.open('wb') as f:np.savez_compressed(f,primary_mv=primary,dc_only_mv=dc,fs_hz=np.array(400),valid_start=np.array(576),valid_stop=np.array(3424),fir_sha256=np.array(spec['fir_sha256']),pipeline_fingerprint=np.array(fingerprint),source_hea_sha256=np.array(hashes['.hea']),source_dat_sha256=np.array(hashes['.dat']))
                            temporary.rename(q)
                        result={'ecg_id':rid,'patient_id':str(row.patient_id),'fold':int(row.strat_fold),'age_group':age_group(row.age),'status':'processed','reason':'','flags':flags,'source_hashes':hashes,'output_file':q.name,'output_sha256':sha256(q),'pipeline_fingerprint':fingerprint}
                        # Readback validates both arrays,not only a filename.
                        with np.load(q,allow_pickle=False) as z:
                            if not np.array_equal(z['primary_mv'],primary) or not np.array_equal(z['dc_only_mv'],dc):raise ValueError('Lossless output roundtrip failed')
                        records.append(result);log.write(json.dumps(result)+'\n');log.flush();new+=1
                except TechnicalExclusion as exc:
                    result={'ecg_id':rid,'patient_id':str(row.patient_id),'fold':int(row.strat_fold),'age_group':age_group(row.age),'status':'excluded','reason':str(exc),'flags':[]}
                    records.append(result)
                    if not verify_only:log.write(json.dumps(result)+'\n');log.flush()
                except Exception as exc:
                    # Integrity/infrastructure failures are blockers,not silently excluded patients.
                    (out/'failure_PRIVATE.json').write_text(json.dumps({'ecg_id':rid,'type':type(exc).__name__,'message':str(exc)},indent=2))
                    raise
                if k%500==0 or k==len(d):
                    state={'seen':k,'input':len(d),'processed':sum(r['status']=='processed' for r in records),'excluded':sum(r['status']=='excluded' for r in records),'elapsed_seconds':time.monotonic()-started}
                    progress.write_text(json.dumps(state));print(json.dumps(state),flush=True)
        statuses=collections.Counter(r['status'] for r in records);reasons=collections.Counter(r['reason'] for r in records if r['status']!='processed');flags=collections.Counter(flag for r in records for flag in r['flags'])
        passed=[r for r in records if r['status']=='processed'];adult=[r for r in passed if r['age_group'].startswith('adult_')]
        sizes=sum((out/r['output_file']).stat().st_size for r in passed)
        counts_by_fold=[]
        for fold in range(1,9):
            rr=[r for r in records if r['fold']==fold];pp=[r for r in rr if r['status']=='processed']
            counts_by_fold.append({'fold':fold,'input':len(rr),'processed':len(pp),'excluded':sum(r['status']=='excluded' for r in rr),'flagged_processed':sum(bool(r['flags']) for r in pp),'unique_processed_patients':len({r['patient_id'] for r in pp})})
        summary={'protocol_tag':spec['tag'],'protocol_commit':spec['commit'],'pipeline_version':'phase3-preprocessing-v1','pipeline_code_sha256':code_sha,'pipeline_fingerprint':fingerprint,'spec_sha256':spec['spec_sha256'],'fir_sha256':spec['fir_sha256'],'allowed_folds':list(range(1,9)),'input_records':len(d),'input_patients':int(d.patient_id.nunique()),'statuses':dict(statuses),'failed_records':0,'exclusion_reasons':dict(reasons),'flagged_processed_records':sum(bool(r['flags']) for r in passed),'flags':dict(flags),'processed_patients':len({r['patient_id'] for r in passed}),'adult_preprocessing_ready_records':len(adult),'adult_preprocessing_ready_patients':len({r['patient_id'] for r in adult}),'age_group_processed_counts':dict(collections.Counter(r['age_group'] for r in passed)),'adult_counts_are_not_label_eligible_endpoint_counts':True,'output_sampling_hz':400,'output_samples':4000,'output_leads':12,'output_unit':'mV','output_dtype':'float64','branches':['primary_50_100_projection_DC_resample','DC_only_resample'],'newly_processed':new,'resumed_verified':resumed,'verify_only':verify_only,'stored_bytes':sizes,'elapsed_seconds':time.monotonic()-started,'free_bytes':shutil.disk_usage(out).free,'record_outputs_private':True,'source_pair_manifest_checks':True,'lossless_readback_all_new_outputs':True,'diagnostic_labels_read':False,'fold9_10_waveforms_read':False,'external_waveforms_read':False,'wavelet_experiments':False,'classifier_fits':0,'software':environment,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        summary['initial_processing_elapsed_seconds']=previous_summary.get('initial_processing_elapsed_seconds',summary['elapsed_seconds'])
        if len(records)!=len(d) or sum(statuses.values())!=len(d):raise ValueError('Cohort accounting failed')
        (out/'summary_aggregate.json').write_text(json.dumps(summary,indent=2)+'\n')
        (project/'reports/phase_3_processing.json').write_text(json.dumps(summary,indent=2)+'\n')
        with (project/'tables/phase_03_preprocessing_flow.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(counts_by_fold[0]),lineterminator='\n');w.writeheader();w.writerows(counts_by_fold)
        print(json.dumps({'status':'complete','input':len(d),'processed':statuses['processed'],'excluded':statuses['excluded'],'failed':0,'elapsed_seconds':summary['elapsed_seconds']}),flush=True)
        return 0
    finally:
        lock.unlink(missing_ok=True)
