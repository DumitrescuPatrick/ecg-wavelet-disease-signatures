"""Frozen nuisance matching and explicit-copy resampling; native deterministic loop."""
from pathlib import Path
import ctypes,hashlib,subprocess
import numpy as np

def graphs(label,groups,x,columns,scales,far):
    n=len(label);neighbors=[[[] for _ in range(n)] for _ in range(4)]
    unique={}
    for i,key in enumerate(groups):unique.setdefault(tuple(key),[]).append(i)
    for ix in unique.values():
        ix=np.asarray(ix);z=x[ix];dif=z[:,None,:]-z[None,:,:]
        for j,name in enumerate(columns):
            if name=='QRS_AxisFront_Global':dif[:,:,j]=((dif[:,:,j]+180)%360-180)/45
            else:dif[:,:,j]/=scales[name]
        dist=np.sqrt(np.mean(dif*dif,axis=2))
        for k,i in enumerate(ix):
            same=label[ix]==label[i];same[k]=False;other=label[ix]!=label[i]
            for h,mask in enumerate([same&(dist[k]<=.5),same&(dist[k]>=far),other&(dist[k]<=.5),other&(dist[k]>=far)]):neighbors[h][i]=ix[mask].tolist()
    row=np.zeros((4,n+1),dtype=np.int64);data=[]
    for g in range(4):
        for i in range(n):row[g,i]=len(data);data.extend(neighbors[g][i])
        row[g,n]=len(data)
    return row,np.asarray(data,np.int32)

def load_native(cache):
    source=Path(__file__).with_name('matching.cpp');digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16];cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);libpath=cache/f'matcher_{digest}.dylib'
    if not libpath.exists():
        temp=libpath.with_suffix('.partial.dylib');subprocess.run(['/usr/bin/c++','-O3','-std=c++17','-dynamiclib',str(source),'-o',str(temp)],check=True,capture_output=True);temp.replace(libpath)
    lib=ctypes.CDLL(str(libpath));fn=lib.match_score
    fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p];fn.restype=ctypes.c_int
    return fn,digest

def score(fn,label,row,graph,embedding,valid,mult=None,trace=False):
    n=len(label);mult=np.ones(n,np.int32) if mult is None else np.ascontiguousarray(mult,dtype=np.int32);label=np.ascontiguousarray(label,dtype=np.int8);row=np.ascontiguousarray(row,dtype=np.int64);graph=np.ascontiguousarray(graph,dtype=np.int32);embedding=np.ascontiguousarray(embedding,dtype=np.float64);valid=np.ascontiguousarray(valid,dtype=np.uint8)
    M,_,dim=embedding.shape;count=np.zeros(2,np.int32);sums=np.zeros((M,2,2));used=np.zeros(n,np.uint8);invalid=np.zeros(1,np.int32);tr=np.full((2,int(mult.sum()),3),-1,np.int32) if trace else None
    ptr=lambda a:a.ctypes.data if a is not None else None
    result=fn(n,ptr(mult),ptr(label),ptr(row),ptr(graph),ptr(embedding),ptr(valid),M,dim,ptr(count),ptr(sums),ptr(used),ptr(tr),ptr(invalid))
    if result<0:raise ValueError('Native matching contract failed: '+str(result))
    return count,sums,used,tr,int(invalid[0])

def reference_trace(label,row,graph,mult):
    """Independent slow reference used only in synthetic role/multiplicity tests."""
    original=np.repeat(np.arange(len(label)),mult);copy=[np.flatnonzero(original==i) for i in range(len(label))];by=[np.flatnonzero(label[original]==s) for s in [1,0]];order=[]
    for j in range(max(map(len,by))):
        for b in by:
            if j<len(b):order.append(b[j])
    traces=np.full((2,len(original),3),-1,np.int32)
    for d,(pgraph,ngraph) in enumerate([(0,3),(1,2)]):
        used=np.zeros(len(original),int)
        for a in order:
            if used[a]>=5:continue
            partners=[]
            for g in [pgraph,ngraph]:
                candidates=[c for i in graph[row[g,original[a]]:row[g,original[a]+1]] for c in copy[i] if used[c]<5]
                partners.append(candidates[0] if candidates else None)
            if None in partners:continue
            b,c=partners;used[[a,b,c]]+=1;traces[d,a]=[a,b,c]
    return traces

def cached_graphs(cache,label,groups,x,columns,scales,far):
    """Model-independent graph cache, keyed by exact eligible inputs and source code."""
    import json
    identity=hashlib.sha256(np.asarray(label).tobytes()+np.asarray(x).tobytes()+str(groups).encode()+json.dumps([columns,scales,far],sort_keys=True).encode()+Path(__file__).read_bytes()).hexdigest()
    q=Path(cache)/f'graph_{identity}_PRIVATE.npz';q.parent.mkdir(parents=True,exist_ok=True)
    if q.exists():
        with np.load(q,allow_pickle=False) as z:return z['row'],z['graph']
    row,data=graphs(label,groups,x,columns,scales,far);tmp=q.with_name(q.name+'.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,row=row,graph=data)
    tmp.replace(q);return row,data
