"""Reproduce House/Tree intervals from saved arrays only; no matching/bootstrap rerun."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[3];O=ROOT/'analyses/paper1_completion_v1';P=ROOT/'reports/local/paper1_completion_v1/final_neural';checks=[]
for r in json.loads((O/'tables/final_house_tree.json').read_text()):
 for g in r.get('grades',[]):
  with np.load(P/f"HouseTree_{r['condition']}_grade{g['grade']}_PRIVATE.npz",allow_pickle=False)as z:boot=z['metrics'];valid=z['valid'];trace=z['point_trace']
  n=int(valid.sum());assert n==g['valid_draws']and 10000-n==g['invalid_draws'];points=np.asarray(g['hard_accuracy_easy_hard_gap_B_C_D_E'],float);available=n>=9500 and np.isfinite(points).all();assert available==(g['CI95']is not None)
  for design in trace:
   for t in design:
    if(t>=0).all():assert len(set(map(int,t)))==3
  contrast=np.stack([points[2]-points[0],points[3]-points[1]]);assert np.allclose(contrast,np.asarray(g['D_minus_B_E_minus_C_hard_gap'],float),atol=1e-14,rtol=0,equal_nan=True)
  if available:
   ci=np.quantile(boot[valid],[.025,.975],axis=0);dc=np.stack([boot[:,2]-boot[:,0],boot[:,3]-boot[:,1]],axis=1);dci=np.quantile(dc[valid],[.025,.975],axis=0);assert np.allclose(ci,g['CI95'],atol=1e-14,rtol=0)and np.allclose(dci,g['contrast_CI95'],atol=1e-14,rtol=0)
  else:assert g['contrast_CI95']is None
  checks.append({'condition':r['condition'],'grade':g['grade'],'status':'PASS','valid_draws':n,'CI_available':bool(available),'point_and_contrast_arithmetic':'PASS','distinct_original_point_triplet_indices':'PASS'})
(O/'reports/HOUSE_TREE_SAVED_ARRAY_VERIFICATION.json').write_text(json.dumps({'checks':checks,'no_resampling_or_matching_rerun':True,'coverage':'UNVERIFIED','support_rule':9500},indent=2)+'\n');print('Saved House/Tree array verification passed:',len(checks))
