"""Prepare private compatible inputs,execute finite cross-fitting queue,then House/Tree."""
from pathlib import Path
import os,json,subprocess,hashlib,time,datetime
import numpy as np,pywt,yaml,torch
from concurrent.futures import ProcessPoolExecutor
from ecg_research.preprocessing.pipeline import sha256
from ecg_research.utils.protocol_contract import interior_mask
from .training import fit_one
AMENDMENT='bcc4e9de178d41326c2fe61acb7aad9c23dded91'

def prepare(P,cfg):
    first=json.loads((P/'reports/first_development_execution.json').read_text());old=P/'reports/local/first_development_v1'/first['cache_key'][:20]
    configdata=subprocess.check_output(['git','show',f'{AMENDMENT}:configs/neural_development_v1.yaml'],cwd=P)
    if (P/'configs/neural_development_v1.yaml').read_bytes()!=configdata:raise ValueError('Committed neural matrix modified')
    if sha256(Path(__file__).with_name('models.py'))!=cfg['architecture']['source_sha256']:raise ValueError('Model source differs from committed amendment')
    key=hashlib.sha256(configdata+first['cache_key'].encode()).hexdigest();private=P/'reports/local/neural_development_v1'/key[:20];private.mkdir(parents=True,exist_ok=True);(private/'fits').mkdir(exist_ok=True)
    secondary=json.loads((P/'reports/secondary_development_execution.json').read_text())
    if sha256(old/'matrix_PRIVATE.npz')!=secondary['primary_matrix_sha256']:raise ValueError('Original cohort matrix integrity failed')
    with np.load(old/'matrix_PRIVATE.npz',allow_pickle=False) as z:ids=z['ecg_id'];patient=z['patient'];fold=z['fold'];Y=z['labels']
    if not np.isin(fold,range(1,10)).all() or len(set(ids))!=len(ids) or any(len(set(fold[patient==p]))!=1 for p in np.unique(patient)):raise ValueError('Patient/fold identity failure')
    receipt=private/'input_receipt.json';target=private/'inputs_PRIVATE.npy'
    if target.exists() and receipt.exists():
        info=json.loads(receipt.read_text())
        if sha256(target)!=info['sha256']:raise ValueError('Neural input integrity failure')
        return private,info
    np.savez_compressed(private/'cohort_PRIVATE.npz',ecg_id=ids,patient=patient,fold=fold,labels=Y)
    traininfo=json.loads((P/'reports/phase_3_processing.json').read_text());tc=P/'reports/local/phase_03'/traininfo['pipeline_fingerprint'][:20];records={}
    for line in (tc/'records_PRIVATE.jsonl').read_text().splitlines():
        if line.strip():r=json.loads(line);records[r['ecg_id']]=r
    partial=private/'inputs_PRIVATE.partial.npy';progress=private/'input_progress.json';start=0;maxerror=0.
    if partial.exists() and progress.exists():
        state=json.loads(progress.read_text());start=state['done'];maxerror=state['max_float32_error'];out=np.load(partial,mmap_mode='r+')
    else:out=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(ids),12,2848))
    for k in range(start,len(ids)):
        rid=int(ids[k]);q=tc/records[rid]['output_file'] if fold[k]<=8 else old/'fold9'/f'{rid}_PRIVATE.npz'
        with np.load(old/'features'/f'{rid}_PRIVATE.npz',allow_pickle=False) as z:h=str(z['source_output_sha256'])
        if sha256(q)!=h:raise ValueError('Verified preprocessing input changed')
        with np.load(q,allow_pickle=False) as z:x=z['primary_mv']
        co=pywt.wavedec(x,'db4',mode='symmetric',level=6,axis=0)
        for j,level in enumerate([6,6,5,4,3,2,1]):
            if j==6:co[j][:]=0
            else:co[j][~interior_mask(len(x),level,len(co[j]),100)]=0
        signal=pywt.waverec(co,'db4',mode='symmetric',axis=0)[576:3424].T;out[k]=signal;maxerror=max(maxerror,float(np.max(np.abs(signal-out[k].astype(float)))))
        if (k+1)%128==0 or k+1==len(ids):
            out.flush();progress.write_text(json.dumps({'done':k+1,'max_float32_error':maxerror}));print(json.dumps({'stage':'neural_inputs','done':k+1,'total':len(ids)}),flush=True)
    out.flush();del out;partial.replace(target)
    info={'sha256':sha256(target),'shape':[len(ids),12,2848],'amendment_commit':AMENDMENT,'max_float32_error_mV':maxerror,'no_fold10_external':True};receipt.write_text(json.dumps(info,indent=2)+'\n');return private,info

def run_unlocked(project):
    P=Path(project).resolve();cfg=yaml.safe_load((P/'configs/neural_development_v1.yaml').read_text());start=time.monotonic()
    if subprocess.check_output(['git','rev-parse','protocol-v1^{}'],cwd=P,text=True).strip()!=cfg['protocol_commit']:raise ValueError('Frozen tag changed')
    private,info=prepare(P,cfg);codehash=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('training.py').read_bytes()).hexdigest();identity=hashlib.sha256((info['sha256']+codehash+cfg['architecture']['source_sha256']+AMENDMENT+torch.__version__).encode()).hexdigest()
    lock=private/'QUEUE_RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink();return run_unlocked(P)
        raise RuntimeError('Existing neural queue is active')
    try:
        deadline=time.time()+cfg['training']['wall_budget_seconds'];jobs=[]
        for fold in cfg['heldout_folds']:
            for seed in cfg['seeds']:
                for kind in cfg['models']:jobs.append((private,kind,seed,fold,cfg,AMENDMENT,deadline,identity))
        workers=1 if torch.backends.mps.is_available() else cfg['training']['cpu_workers'];done=[]
        # Pool tasks reuse no model state; each fit initializes/resumes its own fixed seed.
        with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:
            for result in pool.map(fit_one,jobs):
                done.append(result);(private/'queue_status.json').write_text(json.dumps({'results':done,'total':len(jobs),'amendment_commit':AMENDMENT,'identity':identity},indent=2));print(json.dumps({'stage':'fit_done','completed_queue_items':len(done),'total':len(jobs),**result}),flush=True)
        summary={'amendment_commit':AMENDMENT,'identity':identity,'cache_key':private.name,'queue_items':len(jobs),'completed':sum(r['status'] in ['complete','reused'] for r in done),'failed':sum(r['status']=='failed' for r in done),'incomplete':sum(r['status'] not in ['complete','reused','failed'] for r in done),'device':'mps' if torch.backends.mps.is_available() else 'cpu','workers':workers,'runtime_seconds':time.monotonic()-start,'input':info,'no_locked_external_access':True,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (private/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n');(P/'reports/neural_training_execution.json').write_text(json.dumps(summary,indent=2)+'\n')
        from .house_tree import run_house_tree
        return run_house_tree(P,private,cfg,summary)
    finally:lock.unlink(missing_ok=True)

def run(project):
    P=Path(project).resolve();lock=P/'reports/local/NEURAL_DEVELOPMENT_RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink();return run(P)
        raise RuntimeError('Existing neural development queue is active')
    try:return run_unlocked(P)
    finally:lock.unlink(missing_ok=True)
