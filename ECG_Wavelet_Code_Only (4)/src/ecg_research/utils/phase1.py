"""Phase 1 audit primitives; no diagnostic classifiers or performance calculations."""
import ast
import numpy as np

INFARCTION_CODES = ['IMI','ASMI','ILMI','AMI','ALMI','LMI','IPLMI','IPMI','PMI']
INJURY_CODES = ['INJAS','INJAL','INJIN','INJLA','INJIL']
TARGETS = {'MI_pattern':INFARCTION_CODES,'AF':['AFIB'],'LBBB':['CLBBB'],'RBBB':['CRBBB'],'LVH':['LVH'],'first_degree_AVB':['1AVB']}

def parse_codes(value):
    codes=ast.literal_eval(value)
    if not isinstance(codes,dict): raise ValueError('Expected SCP code dictionary')
    if any(not isinstance(k,str) or not np.isfinite(float(v)) or not 0<=float(v)<=100 for k,v in codes.items()):
        raise ValueError('Invalid SCP likelihood')
    return codes

def label(codes,target,definition='moderate50'):
    """1 positive; 0 annotation-negative (not confirmed clinical negative); -1 uncertain.

    AF occurrence remains positive even if confidence is zero (unknown). Diagnostic
    low/unknown likelihood remains uncertain. Omitted incomplete BBB or injury-only
    MI patterns are uncertain under the specific complete-BBB/infarction endpoint.
    """
    present=[float(codes[k]) for k in TARGETS[target] if k in codes]
    if target=='AF': return 1 if present else 0
    threshold={'moderate50':50,'strict100':100,'any_annotated':0}[definition]
    if present:
        if definition=='any_annotated' or max(present)>=threshold: return 1
        return -1
    alternatives={'MI_pattern':INJURY_CODES,'LBBB':['ILBBB'],'RBBB':['IRBBB']}.get(target,[])
    return -1 if any(k in codes for k in alternatives) else 0

def stable_magnitude_masks(values):
    """Proposed count-ranked tie rule: stable chronological index, zeros not promoted.

    Demonstration on synthetic arrays only. Counts floor(.5*n), floor(.9*n) define
    W/I/D boundaries. Ranking zero coefficients does not create nonzero energy.
    """
    values=np.asarray(values);n=len(values)
    order=np.argsort(np.abs(values),kind='stable');masks=[]
    for lo,hi in [(0,int(np.floor(.5*n))),(int(np.floor(.5*n)),int(np.floor(.9*n))),(int(np.floor(.9*n)),n)]:
        mask=np.zeros(n,dtype=bool);mask[order[lo:hi]]=True;masks.append(mask)
    return masks

def signal_flags(x,digital,fs):
    """Technical flags for audit only, not frozen scientific exclusion thresholds."""
    x=np.asarray(x);finite=np.isfinite(x)
    if not finite.all():return {'nonfinite':True,'flat_any':False,'adc_rail':False,'extreme_amplitude':False,'limb_inconsistency':False,'baseline_drift':False}
    from scipy.ndimage import uniform_filter1d
    return {'nonfinite':False,'flat_any':bool(np.any(np.ptp(x,axis=0)==0)),
            'adc_rail':bool(np.any((digital<=-32768)|(digital>=32767))),
            'extreme_amplitude':bool(np.max(np.abs(x))>20),
            'limb_inconsistency':bool(np.sqrt(np.mean((x[:,2]-(x[:,1]-x[:,0]))**2))>.05),
            'baseline_drift':bool(np.max(np.ptp(uniform_filter1d(x,size=int(fs),axis=0,mode='nearest'),axis=0))>2)}

def require_development(fold):
    """Reject signal access outside authorized folds, independent of Python -O."""
    if int(fold) not in range(1,9):raise PermissionError('Scientific/technical signal access limited to folds 1–8')
