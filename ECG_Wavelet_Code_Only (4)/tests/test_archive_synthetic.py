from pathlib import Path
import sys,csv,json,importlib.util
import numpy as np
import pytest
import pywt,yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'supplementary/af_expanded_measurements_v1'))
sys.path.insert(0,str(ROOT/'figure_code'))
from engine import rr_features,indicators,model_inputs,numeric
from approved_swt_primitives import masks,swt,inverse
from ecg_research.development.core import reconstructions,patient_weights,fit_preprocessing,target_labels
from ecg_research.confirmation.statistics import SortedAUC,cluster_multiplicities
from sklearn.metrics import roc_auc_score

def test_swt_full_roundtrip_and_padding_hull():
 rng=np.random.default_rng(1729);x=rng.normal(size=(4000,12));p=np.pad(x,((0,32),(0,0)),mode='symmetric');c=swt(p)
 np.testing.assert_allclose(inverse(c)[:4000],x,atol=1e-12)
 q=p.copy();q[4000:]+=123.;other=swt(q)
 for a,b,m in zip(c,other,masks()):np.testing.assert_array_equal(a[m],b[m])
 assert all(m.sum()>=48 for m in masks())

def test_rr_formula_and_failure_masks():
 peaks=np.array([600,900,1250,1630,2020,2440,2900]);r=np.diff(peaks)/400.;v,n,reason=rr_features(peaks)
 expected=[1000*np.median(r),(np.quantile(r,.75)-np.quantile(r,.25))/np.median(r),np.sqrt(np.mean(np.diff(r)**2))/r.mean()]
 np.testing.assert_array_equal(v,expected);assert n==7 and reason=='available'
 for p in [np.array([],dtype=int),np.array([600,700]),np.array([600,600,700])]:assert np.isnan(rr_features(p)[0]).all()

def test_exact_feature_dimensions_and_indicator_only():
 D=np.zeros((3,240));M=np.zeros((3,30));R=np.ones((3,3));P=np.zeros((3,4));M[0,1]=np.nan;R[1,:]=np.nan;P[2,0]=np.inf;Z=indicators(M,R,P)
 assert Z.shape==(3,35) and Z.sum()==3
 for name,n in [('D_main',312),('DI_main',312),('D_no_indicators',277),('DI_no_indicators',277),('indicators_only',35)]:assert model_inputs(name,D,D,M,R,P,Z).shape==(3,n)
 assert numeric('nan')!=numeric('nan') and numeric('-999')==-999 and numeric('0')==0

def test_development_only_fitted_transform():
 X=np.array([[1.,np.nan],[3.,np.nan],[5.,np.nan]]);Y=np.array([[999.,np.nan]]);w=patient_weights(np.array([1,1,2]));a,b,im,sc=fit_preprocessing(X,Y,w)
 assert im.statistics_[0]==3 and im.statistics_[1]==0
 assert sc.mean_[0]!=999

def test_bootstrap_patient_multiplicity_arithmetic():
 y=np.array([0,1,0,1,0,1]);a=np.array([.1,.9,.3,.6,.7,.5]);patients=np.array([11,11,12,13,13,14]);rng=np.random.default_rng(19)
 # Entire patient clusters travel together; compare weighted rank arithmetic with explicit repeated records.
 u,inv=np.unique(patients,return_inverse=True);counts=np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u));weights=counts[inv]
 ix=np.repeat(np.arange(len(y)),weights);actual=SortedAUC(y,a)(weights)
 assert abs(actual-roc_auc_score(y[ix],a[ix]))<1e-12

def test_annotation_uncertainty_and_no_labels_in_features():
 cfg=yaml.safe_load((ROOT/'configs/label_mapping_draft.yaml').read_text())
 assert target_labels("{'AFIB': 0}",cfg)[1]==1
 assert target_labels("{'LVH': 50}",cfg)[4]<0

def test_all_scientific_sources_present():
 manifest=json.loads((ROOT/'SOURCE_ALLOWLIST.json').read_text())
 assert all((ROOT/r['file']).is_file()for r in manifest)
 # Import the exact final corrected AF gate without executing its evaluator.
 sys.path.insert(0,str(ROOT/'analyses/paper1_completion_v1/code'))
 import af_corrected_gate_PROPOSED,approved_registered_final
 assert callable(af_corrected_gate_PROPOSED.check_versions)
 assert callable(approved_registered_final.swt_task)

def test_aggregate_subtraction_and_all_six_rows():
 rows=list(csv.DictReader((ROOT/'aggregates/figure_1_primary.csv').open()));assert len(rows)==6
 for r in rows:assert abs(float(r['expanded_AUROC'])-float(r['baseline_AUROC'])-float(r['delta']))<1e-12
