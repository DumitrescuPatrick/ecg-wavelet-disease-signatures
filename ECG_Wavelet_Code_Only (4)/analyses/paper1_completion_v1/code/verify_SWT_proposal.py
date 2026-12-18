"""Technical SWT proposal verification: synthetic and eight development ECGs only.
No labels, classifiers, predictions, diagnostic metrics or held-out inputs are loaded.
"""
from pathlib import Path
import sys,json,numpy as np,pywt,yaml
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'));from engine import write_json
bands=['A6','D6','D5','D4','D3','D2','D1'];levels=[6,6,5,4,3,2,1];N=4000;P=4032

def masks():
 out=[]
 for level in levels:
  lo=-3*(2**level-1);hi=4*(2**level-1);j=np.arange(P);out.append((j+lo>=100)&(j+hi<3900))
 return out

def swt(x):return pywt.swt(x,'db4',level=6,norm=True,trim_approx=True,axis=0)
def inverse(c):return pywt.iswt(c,'db4',norm=True,axis=0)
def verify(x):
 padded=np.pad(x,((0,32),(0,0)),mode='symmetric');c=swt(padded);rec=inverse(c)[:N];m=masks();masked=[np.where(v[:,None],a,0)for a,v in zip(c,m)];interior_rec=inverse(masked)[:N];error=float(np.max(np.abs(rec-x)));interior_error=float(np.max(np.abs(interior_rec[576:3424]-x[576:3424])));energy=abs(sum(float(np.sum(a*a))for a in c)-float(np.sum(padded*padded)))/max(1,float(np.sum(padded*padded)))
 changed=padded.copy();changed[N:]=np.arange(32)[:,None]+9.;cc=swt(changed);padding_error=max(float(np.max(np.abs(a[v]-b[v])))for a,b,v in zip(c,cc,m));parts=[]
 for k,(a,v)in enumerate(zip(c,m)):
  z=np.zeros(a.shape+(3,))
  if k<6:
   ix=np.flatnonzero(v)
   for lead in range(a.shape[1]):
    order=ix[np.argsort(np.abs(a[ix,lead]),kind='stable')];w=int(.5*len(order));i=int(.9*len(order));z[order[:w],lead,0]=a[order[:w],lead];z[order[w:i],lead,1]=a[order[w:i],lead];z[order[i:],lead,2]=a[order[i:],lead]
  parts.append(z)
 total=inverse([p.sum(2)for p in parts]);full=inverse([np.where(v[:,None],a,0)if k<6 else np.zeros_like(a)for k,(a,v)in enumerate(zip(c,m))]);partition_error=float(np.max(np.abs(total-full)))
 scale=max(1,float(np.max(np.abs(x))));assert error<1e-12*scale and interior_error<1e-12*scale and energy<1e-12 and padding_error==0 and partition_error<1e-12*scale
 return dict(roundtrip_max_error=error,masked_roundtrip_common_interval_error=interior_error,energy_relative_error=energy,padding_invariance_error=padding_error,partition_sum_error=partition_error)
# Empirical impulse support verifies the analytical analysis offsets.
imp=np.zeros((8192,1));imp[4096]=1;coeff=swt(imp);support=[]
for band,l,c in zip(bands,levels,coeff):
 ix=np.flatnonzero(c[:,0]!=0)-4096;actual=[int(-ix.max()),int(-ix.min())];expected=[-3*(2**l-1),4*(2**l-1)];assert actual==expected;support.append({'band':band,'analysis_dependency_offsets':actual,'interior_coefficients':int(masks()[bands.index(band)].sum())})
# Independently verify inverse atom support rather than assuming adjoint alignment.
for k,(band,l)in enumerate(zip(bands,levels)):
 atom=[np.zeros((8192,1))for _ in bands];atom[k][4096]=1;wave=inverse(atom)[:,0];ix=np.flatnonzero(wave!=0)-4096;observed=[int(ix.min()),int(ix.max())];expected=[-3*(2**l-1),4*(2**l-1)];assert observed==expected;support[k]['inverse_atom_output_offsets']=observed;support[k]['synthesis_coefficient_dependency_offsets']=[-observed[1],-observed[0]]
rng=np.random.default_rng(1729);synthetic=[verify(rng.normal(size=(N,12))),verify(np.zeros((N,12))),verify(np.ones((N,12)))];development=[]
info=json.loads((ROOT/'reports/first_development_execution.json').read_text());old=ROOT/'reports/local/first_development_v1'/info['cache_key'][:20]
with np.load(old/'matrix_PRIVATE.npz',allow_pickle=False)as z:fold=z['fold'];ids=z['ecg_id']
selected=np.sort(ids[(fold>=1)&(fold<=8)])[:8]
pi=json.loads((ROOT/'reports/phase_3_processing.json').read_text());cache=ROOT/'reports/local/phase_03'/pi['pipeline_fingerprint'][:20];needed=set(map(int,selected));found={}
with(cache/'records_PRIVATE.jsonl').open()as f:
 for line in f:
  if line.strip():
   r=json.loads(line)
   if r['ecg_id']in needed:found[int(r['ecg_id'])]=r['output_file']
for rid in selected:
 with np.load(cache/found[int(rid)],allow_pickle=False)as z:x=z['primary_mv']
 development.append(verify(x))
result={'status':'TECHNICAL_PROPOSAL_VERIFIED_NOT_APPROVED','synthetic_fixtures':len(synthetic),'development_ECGs':len(development),'folds_allowed':[1,2,3,4,5,6,7,8],'labels_loaded':False,'heldout_inputs_loaded':False,'diagnostic_models_or_metrics':False,'padding':{'original_length':4000,'padded_length':4032,'left':0,'right':32,'numpy_mode':'symmetric','crop_after_inverse':[0,4000]},'analysis_interior':'[100,3900),excluding all padding and original resampler edges','common_output_interval':[576,3424],'analysis_support':support,'synthesis_safety':'analysis offsets[-189,252]; synthesis coefficient offsets[-252,189]; full unmasked reconstruction safe over[541,3459),which contains[576,3424)','max_errors':{k:max(r[k]for r in synthetic+development)for k in synthetic[0]},'ranking':'per record/lead/band;all supported coefficients;stable ascending absolute value,temporal-index ties;W floor50%,I through floor90%,D remainder;min48;D1 discarded','limitations':['SWT redundancy changes coefficient counts and magnitude strata;not energetically equivalent to DWT','NormTrue full padded energy identity is not a claim of power equality after ranking/masking','This is technical feasibility only;no scientific SWT sensitivity or fold10 evaluation was performed']}
write_json(ROOT/'analyses/paper1_completion_v1/reports/SWT_PROPOSAL_TECHNICAL_VERIFICATION.json',result);print(json.dumps(result,indent=2))
