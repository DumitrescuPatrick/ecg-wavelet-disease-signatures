"""Read-only complete-run verifier,including frozen exclusions; never computes branches."""
from pathlib import Path
import collections,csv,datetime,hashlib,json,os,platform,time
import numpy as np,pandas as pd,scipy,wfdb,yaml
from .pipeline import frozen_spec,sha256,calibrated_order,TechnicalExclusion
from . import runner

def verify(project):
    project=Path(project).resolve();spec=frozen_spec(project)
    environment={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'wfdb':wfdb.__version__,'pandas':pd.__version__}
    code_sha=hashlib.sha256(Path(runner.__file__).read_bytes()+Path(runner.__file__).with_name('pipeline.py').read_bytes()).hexdigest()
    fingerprint=hashlib.sha256((spec['spec_sha256']+code_sha+json.dumps(environment,sort_keys=True)).encode()).hexdigest()
    out=project/'reports/local/phase_03'/fingerprint[:20]
    if not (out/'records_PRIVATE.jsonl').exists():raise ValueError('No matching completed cache to verify; no new processing attempted')
    root=Path(yaml.safe_load((project/'configs/datasets.local.yaml').read_text())['ptbxl']['root']).resolve()
    d=runner.development_rows(root/'ptbxl_database.csv');records={}
    for line in (out/'records_PRIVATE.jsonl').read_text().splitlines():
        if line.strip():r=json.loads(line);records[r['ecg_id']]=r
    if set(records)!=set(d.ecg_id) or any(r['status'] not in ['processed','excluded'] for r in records.values()):raise ValueError('Run incomplete; verification does not process missing records')
    hashes={}
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split(maxsplit=1);hashes[n.lstrip('*').removeprefix('./')]=h
    lock=out/'RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:raise RuntimeError('Existing writer/verifier lock; no duplicate launched')
    start=time.monotonic();processed=0;excluded=0
    try:
        for k,row in enumerate(d.itertuples(index=False),1):
            r=records[int(row.ecg_id)];name=str(row.filename_hr)
            if r['fold']!=int(row.strat_fold) or r['patient_id']!=str(row.patient_id):raise ValueError('Metadata-to-private-journal identity mismatch')
            try:
                actual={}
                for suffix in ['.hea','.dat']:
                    q=root/(name+suffix)
                    if not q.is_file():raise TechnicalExclusion('missing_waveform_pair')
                    h=sha256(q)
                    if hashes.get(name+suffix)!=h:raise TechnicalExclusion('source_checksum_mismatch')
                    actual[suffix]=h
                if r['status']=='processed':
                    q=out/r['output_file']
                    if actual!=r['source_hashes'] or not q.is_file() or sha256(q)!=r['output_sha256']:raise ValueError('Source/output integrity mismatch')
                    with np.load(q,allow_pickle=False) as z:
                        if z['primary_mv'].shape!=(4000,12) or z['dc_only_mv'].shape!=(4000,12) or int(z['fs_hz'])!=400 or str(z['pipeline_fingerprint'])!=fingerprint:raise ValueError('Cached layout or pipeline mismatch')
                    processed+=1
                else:
                    # Recheck source technical exclusion without harmonic subtraction/resampling.
                    data=wfdb.read_record(root/name,layout='uniform',kind='physical');info=data.metadata
                    if any(s.adc_gain is None or not np.isfinite(s.adc_gain) or s.adc_gain<=0 for s in info.signals):raise TechnicalExclusion('invalid_voltage_calibration')
                    calibrated_order(data.signals.values,info.fs,[s.name for s in info.signals],[s.units for s in info.signals],spec['config'])
                    raise ValueError('Saved exclusion no longer holds; investigate without processing')
            except TechnicalExclusion as exc:
                if r['status']!='excluded' or str(exc)!=r['reason']:raise ValueError('Exclusion/source status changed') from exc
                excluded+=1
            if k%500==0 or k==len(d):print(json.dumps({'verified_input':k,'processed_cache_verified':processed,'exclusions_rechecked':excluded,'elapsed_seconds':time.monotonic()-start}),flush=True)
        if processed+excluded!=len(d):raise ValueError('Verification accounting mismatch')
        s=json.loads((out/'summary_aggregate.json').read_text());s.update(statuses={'processed':processed,'excluded':excluded},failed_records=0,newly_processed=0,resumed_verified=processed,verify_only=True,elapsed_seconds=time.monotonic()-start,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),verification_version='phase3-readonly-verify-v1',verification_code_sha256=sha256(Path(__file__)),verification_exclusions_rechecked=excluded,free_bytes=__import__('shutil').disk_usage(out).free)
        s['exclusion_reasons']=dict(collections.Counter(r['reason'] for r in records.values() if r['status']=='excluded'))
        (out/'summary_aggregate.json').write_text(json.dumps(s,indent=2)+'\n');(project/'reports/phase_3_processing.json').write_text(json.dumps(s,indent=2)+'\n')
        flow=[]
        for fold in range(1,9):
            rr=[r for r in records.values() if r['fold']==fold];pp=[r for r in rr if r['status']=='processed']
            flow.append({'fold':fold,'input':len(rr),'processed':len(pp),'excluded':sum(r['status']=='excluded' for r in rr),'flagged_processed':sum(bool(r['flags']) for r in pp),'unique_processed_patients':len({r['patient_id'] for r in pp})})
        with (project/'tables/phase_03_preprocessing_flow.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flow[0]),lineterminator='\n');w.writeheader();w.writerows(flow)
        print(json.dumps({'verification':'complete','processed_verified':processed,'exclusions_verified':excluded,'new_processing':0,'elapsed_seconds':s['elapsed_seconds']}),flush=True)
        return 0
    finally:lock.unlink(missing_ok=True)
