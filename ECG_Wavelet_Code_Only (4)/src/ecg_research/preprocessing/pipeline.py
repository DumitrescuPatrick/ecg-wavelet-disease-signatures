"""Frozen-config ECG preprocessing. No diagnostic labels, features or models."""
from pathlib import Path
import hashlib,io,json,subprocess
import numpy as np
from scipy.signal import resample_poly
import yaml
class TechnicalExclusion(ValueError):
    pass

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def frozen_spec(project,tag='protocol-v1'):
    project=Path(project)
    if tag!='protocol-v1':raise ValueError('Only the authorized protocol-v1 may be used')
    def git(*args):return subprocess.check_output(['git',*args],cwd=project)
    if git('cat-file','-t',tag).decode().strip()!='tag':raise ValueError('Annotated protocol tag required')
    commit=git('rev-parse',f'{tag}^{{commit}}').decode().strip()
    names=['docs/protocol.md','configs/preprocessing.yaml','configs/cohort.yaml','configs/decomposition.yaml','configs/resampling_fir.csv','configs/phase_control.json']
    data={n:git('show',f'{commit}:{n}') for n in names}
    control=json.loads(data['configs/phase_control.json'])
    if not control.get('protocol_frozen') or not control.get('phase3_authorized') or control.get('locked_waveform_access') or control.get('scientific_model_fitting_authorized'):raise ValueError('Tagged authorization does not permit this restricted run')
    cfg=yaml.safe_load(data['configs/preprocessing.yaml']);cohort=yaml.safe_load(data['configs/cohort.yaml']);decomp=yaml.safe_load(data['configs/decomposition.yaml'])
    coeff=np.loadtxt(io.StringIO(data['configs/resampling_fir.csv'].decode()),delimiter=',',skiprows=1)[:,1]
    if cfg['primary_harmonic_subtraction']['frequencies_hz']!=[50,100] or len(coeff)!=1001:raise ValueError('Unsupported frozen specification; no guessing')
    return {'tag':tag,'commit':commit,'config':cfg,'cohort':cohort,'decomposition':decomp,'fir':coeff,'fir_sha256':hashlib.sha256(data['configs/resampling_fir.csv']).hexdigest(),'spec_sha256':hashlib.sha256(b''.join(data[n] for n in names)).hexdigest()}

def calibrated_order(x,fs,names,units,cfg):
    x=np.asarray(x,dtype=np.float64)
    if fs!=500 or x.shape!=(5000,12):raise TechnicalExclusion('unsupported_sampling_or_layout')
    aliases=cfg['allowed_header_aliases'];canonical=[aliases.get(n,n) for n in names];expected=cfg['lead_order']
    if len(canonical)!=12 or len(set(canonical))!=12 or set(canonical)!=set(expected):raise TechnicalExclusion('missing_duplicate_or_unknown_lead')
    scales={'mV':1.,'uV':.001,'µV':.001,'μV':.001,'V':1000.}
    if len(units)!=12 or any(u not in scales for u in units):raise TechnicalExclusion('unconvertible_voltage_unit')
    y=np.column_stack([x[:,canonical.index(n)]*scales[units[canonical.index(n)]] for n in expected])
    if not np.isfinite(y).all():raise TechnicalExclusion('nonfinite_source_signal')
    independent=[expected.index(n) for n in ['I','II','V1','V2','V3','V4','V5','V6']]
    if np.any(np.ptp(y[:,independent],axis=0)==0):raise TechnicalExclusion('flat_independent_lead')
    return y

def branches(x,cfg,coeff):
    """Fixed native50/100Hz projection,DC removal,resampling in exact frozen order."""
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(5000,12) or not np.isfinite(x).all():raise TechnicalExclusion('invalid_calibrated_input')
    fs=cfg['source_sampling_hz'];t=np.arange(len(x))/fs
    terms=[fn(2*np.pi*f*t) for f in cfg['primary_harmonic_subtraction']['frequencies_hz'] for fn in (np.sin,np.cos)]
    design=np.column_stack([np.ones(len(x))]+terms);beta=np.linalg.lstsq(design,x,rcond=None)[0]
    cleaned=x-design[:,1:]@beta[1:]
    def apply(a):
        a=a-a.mean(axis=0,keepdims=True)
        r=cfg['resampling'];out=resample_poly(a,r['up'],r['down'],axis=0,window=coeff,padtype=r['padtype'])
        if out.shape!=(4000,12) or not np.isfinite(out).all():raise ValueError('Output contract failure')
        return out
    return apply(cleaned),apply(x)

def age_group(age):
    try:a=float(age)
    except (TypeError,ValueError):return 'unknown'
    if not np.isfinite(a):return 'unknown'
    if 18<=a<=89:return 'adult_unmasked'
    if 300<=a<=399:return 'adult_masked90plus'
    if 0<=a<18:return 'under18'
    return 'unknown'
