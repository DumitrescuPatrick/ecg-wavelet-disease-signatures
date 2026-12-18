"""One reproducible cross-fitted multi-label fit; private checkpoint state only."""
from pathlib import Path
import os,json,time,math,random,traceback
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from .models import ECGNet,losses

def atomic_torch(obj,path):
    temp=path.with_name(path.name+'.partial');torch.save(obj,temp);temp.replace(path)

def predict(model,X,indices,device,batch=128):
    model.eval();scores=[];emb=[]
    with torch.no_grad():
        for begin in range(0,len(indices),batch):
            x=torch.as_tensor(np.array(X[indices[begin:begin+batch]],copy=True),device=device)
            logits,z=model(x);scores.append(logits.sigmoid().cpu().numpy());emb.append(z.cpu().numpy())
    return np.concatenate(scores),np.concatenate(emb)

def fit_one(args):
    private,kind,seed,heldout,cfg,amendment,deadline,identity=args;private=Path(private);t=time.monotonic()
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads()!=1:raise
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    task=private/'fits'/f'{kind}_seed{seed}_fold{heldout}';task.mkdir(parents=True,exist_ok=True)
    summaryfile=task/'summary.json'
    if summaryfile.exists():
        s=json.loads(summaryfile.read_text())
        if s['identity']!=identity:raise ValueError('Completed fit identity mismatch')
        if s['status']=='complete':return {'kind':kind,'seed':seed,'fold':heldout,'status':'reused'}
    lock=task/'RUNNING.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    except FileExistsError:
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink();return fit_one(args)
        return {'kind':kind,'seed':seed,'fold':heldout,'status':'active_elsewhere'}
    try:
        with np.load(private/'cohort_PRIVATE.npz',allow_pickle=False) as z:Y=z['labels'];fold=z['fold'];patient=z['patient']
        X=np.load(private/'inputs_PRIVATE.npy',mmap_mode='r');train=np.flatnonzero((fold<=8)&(fold!=heldout));val=np.flatnonzero(fold==9);test=np.flatnonzero(fold==heldout)
        if set(patient[train])&(set(patient[val])|set(patient[test])):raise ValueError('Training patient leakage')
        pats=np.unique(patient[train]);records=[train[patient[train]==p] for p in pats]
        observation=np.zeros((len(Y),6),np.float32)
        for ix in records:
            count=(Y[ix]>=0).sum(axis=0);observation[ix]=np.divide(len(ix),count,out=np.zeros(6),where=count>0)
        torch.manual_seed(seed+1000003*heldout);random.seed(seed+heldout)
        rng=np.random.default_rng(np.random.SeedSequence([seed,heldout,1701]));model=ECGNet(kind).to(device)
        tc=cfg['training'];optimizer=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
        maxsteps=tc['maximum_updates_per_fit'];scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=maxsteps,eta_min=tc['minimum_learning_rate'])
        last=task/'last_PRIVATE.pt';best=task/'best_PRIVATE.pt';epoch=0;step=0;updates=0;bestscore=-np.inf;bestepoch=None;meaningful=-np.inf;bad=0;curves=[];num=np.zeros(6);den=np.zeros(6);consum=0.;gradmax=0.;reason='budget_ceiling';start_epoch=0
        if last.exists():
            saved=torch.load(last,map_location=device,weights_only=False)
            if saved['identity']!=identity:raise ValueError('Resume identity mismatch')
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu());random.setstate(saved['python_rng'])
            epoch=saved['epoch'];step=saved['step'];updates=saved['updates'];bestscore=saved['bestscore'];bestepoch=saved['bestepoch'];meaningful=saved['meaningful'];bad=saved['bad'];curves=saved['curves'];num=np.asarray(saved['num']);den=np.asarray(saved['den']);consum=saved['consum'];gradmax=saved['gradmax']
        def checkpoint():
            atomic_torch({'identity':identity,'amendment_commit':amendment,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'epoch':epoch,'step':step,'updates':updates,'bestscore':bestscore,'bestepoch':bestepoch,'meaningful':meaningful,'bad':bad,'curves':curves,'num':num,'den':den,'consum':consum,'gradmax':gradmax},last)
        # Last checkpoint can be at an already stopped epoch after a prediction interruption.
        while epoch<tc['max_epochs'] and bad<4:
            model.train()
            while step<tc['updates_per_epoch']:
                if time.time()>=deadline:
                    checkpoint();return {'kind':kind,'seed':seed,'fold':heldout,'status':'deadline_saved','updates':updates}
                chosen=rng.choice(len(pats),size=tc['batch_size'],replace=False)
                ix=np.array([records[k][rng.integers(len(records[k]))] for k in chosen])
                if len(np.unique(patient[ix]))!=len(ix):raise ValueError('Repeated patient within contrastive batch')
                x=torch.as_tensor(np.array(X[ix],copy=True),device=device);y=torch.as_tensor(Y[ix],dtype=torch.float32,device=device);w=torch.as_tensor(observation[ix],device=device)
                optimizer.zero_grad(set_to_none=True);logits,z=model(x);loss,nn,dd,con=losses(logits,z,y,w,kind in ['D','E'])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),tc['gradient_clip_norm'])
                if not torch.isfinite(gn):raise FloatingPointError('Nonfinite training gradient')
                optimizer.step();scheduler.step();updates+=1;step+=1;num+=nn.detach().cpu().numpy();den+=dd.detach().cpu().numpy();consum+=float(con.detach().cpu());gradmax=max(gradmax,float(gn))
                if step%tc['checkpoint_every_updates']==0:checkpoint()
            row={'epoch':epoch+1,'updates':updates,'examples':updates*tc['batch_size'],'train_BCE_per_condition':np.divide(num,den,out=np.full(6,np.nan),where=den>0).tolist(),'observed_weight_denominators':den.tolist(),'train_contrastive_mean':consum/tc['updates_per_epoch'],'gradient_norm_max':gradmax,'learning_rate':optimizer.param_groups[0]['lr']}
            if (epoch+1)%tc['validation_every_epochs']==0:
                score,_=predict(model,X,val,device);aucs=[];vl=[]
                for j in range(6):
                    ok=Y[val,j]>=0
                    if len(np.unique(Y[val[ok],j]))<2:raise ValueError('Fold9 condition lacks two classes')
                    aucs.append(float(roc_auc_score(Y[val[ok],j],score[ok,j])))
                    pp=np.clip(score[ok,j],1e-7,1-1e-7);yy=Y[val[ok],j];vl.append(float(np.mean(-yy*np.log(pp)-(1-yy)*np.log(1-pp))))
                metric=float(np.mean(aucs));atomic_torch({'identity':identity,'amendment_commit':amendment,'model':model.state_dict(),'epoch':epoch+1,'macro_AUROC':metric},task/f'candidate_epoch{epoch+1:03d}_PRIVATE.pt');row.update(validation_AUROCs=aucs,validation_macro_AUROC=metric,validation_BCE_per_condition=vl)
                if metric>bestscore+1e-6:
                    bestscore=metric;bestepoch=epoch+1;atomic_torch({'identity':identity,'amendment_commit':amendment,'model':model.state_dict(),'epoch':bestepoch,'macro_AUROC':metric},best)
                if metric>=meaningful+.001:meaningful=metric;bad=0
                else:bad+=1
            curves.append(row);epoch+=1;step=0;num=np.zeros(6);den=np.zeros(6);consum=0.;gradmax=0.;checkpoint();(task/'curves.json').write_text(json.dumps(curves)+'\n')
            print(json.dumps({'stage':'epoch','model':kind,'seed':seed,'fold':heldout,'epoch':epoch,'updates':updates,'elapsed_seconds':time.monotonic()-t}),flush=True)
        if bad>=4:reason='early_stopping'
        candidates=[r for r in curves if 'validation_macro_AUROC' in r]
        if not candidates:raise ValueError('No selected checkpoint')
        maximum=max(r['validation_macro_AUROC'] for r in candidates);choice=min([r for r in candidates if maximum-r['validation_macro_AUROC']<=1e-6],key=lambda r:r['epoch']);bestepoch=choice['epoch'];bestscore=choice['validation_macro_AUROC']
        saved=torch.load(task/f'candidate_epoch{bestepoch:03d}_PRIVATE.pt',map_location=device,weights_only=False);atomic_torch(saved,best);model.load_state_dict(saved['model']);score,embedding=predict(model,X,test,device);vs,_=predict(model,X,val,device)
        tmp=task/'predictions_PRIVATE.npz.partial'
        with tmp.open('wb') as f:np.savez_compressed(f,heldout_indices=test,heldout_probabilities=score,heldout_embeddings=embedding,selection_indices=val,selection_probabilities=vs)
        tmp.replace(task/'predictions_PRIVATE.npz')
        summary={'status':'complete','identity':identity,'amendment_commit':amendment,'model':kind,'seed':seed,'heldout_fold':heldout,'training_ECGs':len(train),'training_patients':len(pats),'selection_ECGs':len(val),'heldout_ECGs':len(test),'epoch':epoch,'updates':updates,'examples':updates*tc['batch_size'],'best_epoch':bestepoch,'best_selection_macro_AUROC':bestscore,'stop_reason':reason,'device':device,'parameters':sum(p.numel() for p in model.parameters()),'runtime_seconds_this_invocation':time.monotonic()-t,'validation_checks':len([c for c in curves if 'validation_macro_AUROC' in c])}
        summaryfile.write_text(json.dumps(summary,indent=2)+'\n');return {'kind':kind,'seed':seed,'fold':heldout,'status':'complete','epochs':epoch,'stop_reason':reason}
    except Exception as e:
        (task/'error_PRIVATE.txt').write_text(traceback.format_exc());summary={'status':'failed','identity':identity,'model':kind,'seed':seed,'heldout_fold':heldout,'reason':type(e).__name__+': '+str(e)};summaryfile.write_text(json.dumps(summary)+'\n');return {'kind':kind,'seed':seed,'fold':heldout,'status':'failed','reason_type':type(e).__name__}
    finally:lock.unlink(missing_ok=True)
