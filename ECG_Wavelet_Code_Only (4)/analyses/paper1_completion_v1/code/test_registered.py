import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from registered import variant_reconstruction
from ecg_research.utils.protocol_contract import features,beat_masks
from ecg_research.development.core import reconstructions
import yaml

def test_retained_full_partition():
 rng=np.random.default_rng(7);x=rng.normal(size=(4000,12));a,b=variant_reconstruction(x,'full_waveform');assert a.shape==b.shape==(4000,12)
 assert np.isfinite(a).all()and np.isfinite(b).all()
 d,di,_=reconstructions(x,yaml.safe_load((Path(__file__).resolve().parents[3]/'configs/decomposition.yaml').read_text()));np.testing.assert_allclose(di,b,atol=1e-12)

def test_paired_feature_masks():
 x=np.sin(np.arange(4000)[:,None]/50)*np.ones((1,12));peaks=np.arange(700,3300,350);geom=beat_masks(peaks,4000)
 for v in ['nominal_0_50','unscaled_weak','shift_minus1','shift_plus1']:
  a,b=variant_reconstruction(x,v);fa=features(a,peaks,shared_masks=geom)[0];fb=features(b,peaks,shared_masks=geom)[0];assert fa.shape==fb.shape==(240,);np.testing.assert_array_equal(np.isnan(fa),np.isnan(fb))
