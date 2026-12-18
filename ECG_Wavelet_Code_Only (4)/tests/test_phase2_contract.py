import unittest,numpy as np,pywt
from ecg_research.utils.protocol_contract import *
class Phase2ContractTests(unittest.TestCase):
 def test_240_features_windows_and_derivative(self):
  x=np.repeat((np.arange(4000)/400)[:,None],12,axis=1);p=np.array([800,1200,1600,2000,2400,2800,3200])
  a,n,k=features(x,p);self.assertEqual(len(a),240);self.assertEqual(len(set(n)),240)
  self.assertTrue(np.isfinite(a).all());np.testing.assert_allclose(a[4::5],1)
  self.assertTrue(np.array_equal(k,p));self.assertEqual([b-a for a,b in WINDOWS],[88,64,48,120])
 def test_minimum_beats_and_shared_peaks(self):
  x=np.zeros((4000,12));peaks=np.array([0,800,1200,1600,3800])
  a,_,eligible=features(x,peaks);np.testing.assert_array_equal(eligible,[800,1200,1600]);self.assertTrue(np.isfinite(a).all())
  a,_,_=features(x,np.array([600,1000]));self.assertTrue(np.isnan(a).all())
 def test_rank_partitions_and_counts(self):
  c=pywt.wavedec(np.zeros(4000),'db4',mode='symmetric',level=6)
  for v,l in zip(c,[6,6,5,4,3,2,1]):
   mask=interior_mask(4000,l,len(v));m=rank_masks(v,mask);np.testing.assert_array_equal(np.sum(m,axis=0),mask.astype(int))
  self.assertEqual(masks_and_counts()['A6']['interior'],52)
 def test_symmetric_boundary_dependency(self):
  rng=np.random.default_rng(3);x=rng.normal(size=4000);y=x.copy();y[:20]+=100;y[-20:]-=100
  # Interior coefficients whose input dependency avoids changed samples are invariant.
  for a,b,l in zip(pywt.wavedec(x,'db4',mode='symmetric',level=6),pywt.wavedec(y,'db4',mode='symmetric',level=6),[6,6,5,4,3,2,1]):
   j=np.arange(len(a));lo=2**l*j-6*(2**l-1);hi=2**l*j+2**l-1;safe=(lo>=20)&(hi<3980)
   np.testing.assert_allclose(a[safe],b[safe],atol=1e-12)
 def test_resample_calibration_timing(self):
  x=np.zeros((5000,12));x[2500,:]=1;y=resample(x);self.assertEqual(y.shape,(4000,12));self.assertEqual(np.argmax(y[:,0]),2000)
  t=np.arange(5000)/500;z=resample(np.repeat(np.sin(2*np.pi*10*t)[:,None],12,axis=1));self.assertLess(abs(np.sqrt(np.mean(z[576:3424,0]**2))-np.sqrt(.5)),.002)
 def test_mains_synthetic(self):
  t=np.arange(5000)/500;x=np.repeat((np.sin(2*np.pi*10*t)+.2*np.sin(2*np.pi*50*t))[:,None],12,axis=1)
  a=mains(x,500);np.testing.assert_allclose(a['50']['fraction'],.04/1.04,atol=.001)
if __name__=='__main__':unittest.main()

class Phase2AdditionalTests(unittest.TestCase):
 def test_fixed_sinusoid_preserves_other_frequency(self):
  t=np.arange(5000)/500;base=np.repeat(np.sin(2*np.pi*10*t)[:,None],12,axis=1);x=base+.3*np.sin(2*np.pi*50*t)[:,None]
  from ecg_research.utils.protocol_contract import subtract_sinusoid
  np.testing.assert_allclose(subtract_sinusoid(x),base,atol=1e-12)
 def test_paired_feature_eligibility_identical(self):
  t=np.arange(4000)/400;x=np.repeat(np.sin(2*np.pi*2*t)[:,None],12,axis=1);r=np.array([800,1200,1600,2000,2400,2800,3200])
  a,n,pa=features(x,r);b,m,pb=features(2*x,r)
  self.assertEqual(n,m);np.testing.assert_array_equal(pa,pb);np.testing.assert_allclose(b,2*a,atol=1e-12)

class AuthorDecisionTests(unittest.TestCase):
 def test_fast_regular_shared_masks_no_RR_exclusion(self):
  x=np.repeat((np.arange(4000)/400)[:,None],12,axis=1);r=np.arange(700,3300,112,dtype=int)
  geometry=beat_masks(r,len(x));self.assertEqual(len(geometry[0]),len(r))
  # Next R is inside +80..+200 late window. Exactly its -80ms boundary remains.
  i=5;self.assertTrue(geometry[1][i,80+120]);self.assertFalse(geometry[1][i,81+120])
  a,na,ra=features(x,r,shared_masks=geometry);b,nb,rb=features(2*x,r,shared_masks=geometry)
  self.assertEqual(len(a),240);np.testing.assert_array_equal(ra,rb);np.testing.assert_array_equal(ra,r)
  np.testing.assert_array_equal(np.isnan(a),np.isnan(b));self.assertTrue(np.isnan(a.reshape(12,4,5)[:,3,:]).all())
  self.assertTrue(np.isfinite(a.reshape(12,4,5)[:,1,:]).all())
 def test_irregular_fast_shared_masks_and_supported_derivative(self):
  r=700+np.r_[0,np.cumsum([100,150,110,180,105,140,100,170,120,160,110,180])];r=r.astype(int)
  x=np.repeat((np.arange(4000)/400)[:,None],12,axis=1);geometry=beat_masks(r,len(x))
  self.assertTrue(np.any(np.diff(r)<200));self.assertEqual(len(geometry[0]),len(r))
  for i in range(1,len(r)-1):
   offset=np.arange(-120,200);absolute=r[i]+offset
   self.assertFalse(geometry[1][i,absolute<r[i-1]+80].any());self.assertFalse(geometry[1][i,absolute>r[i+1]-32].any())
  a,_,pa=features(x,r,shared_masks=geometry);b,_,pb=features(3*x,r,shared_masks=geometry)
  np.testing.assert_array_equal(pa,pb);np.testing.assert_array_equal(np.isnan(a),np.isnan(b));np.testing.assert_allclose(b,3*a,atol=1e-12,equal_nan=True)
  self.assertTrue(np.all(a[4::5][np.isfinite(a[4::5])]>=0))
 def test_harmonics50_100_vs_dc_only(self):
  t=np.arange(5000)/500;base=np.repeat(np.sin(2*np.pi*10*t)[:,None],12,axis=1)
  contaminated=base+.3*np.sin(2*np.pi*50*t)[:,None]+.2*np.cos(2*np.pi*100*t)[:,None]+2
  clean=subtract_sinusoid(contaminated);np.testing.assert_allclose(clean,base+2,atol=1e-12)
  a=resample(contaminated);b=resample(contaminated,processing='dc_only')
  np.testing.assert_allclose(a[576:3424],resample(base)[576:3424],atol=1e-12)
  self.assertGreater(np.max(abs(a-b)),.1)
 def test_shared_mask_mismatch_rejected(self):
  x=np.zeros((4000,12));r=np.arange(700,3300,150);p,m=beat_masks(r,len(x));m=m.copy();m[0,120]=~m[0,120]
  with self.assertRaises(ValueError):features(x,r,shared_masks=(p,m))
 def test_no_detection_retained_as_missing(self):
  a,n,r=features(np.zeros((4000,12)),np.array([],dtype=int));self.assertEqual(len(a),240);self.assertTrue(np.isnan(a).all());self.assertEqual(len(r),0)

class CoverageThresholdTests(unittest.TestCase):
 def test_exact25percent_window_coverage(self):
  x=np.ones((4000,12))
  for rr,expected_missing in [(140,True),(141,False)]:
   r=np.arange(700,3300,rr);a,_,returned=features(x,r)
   self.assertEqual(len(returned),len(r));late=a.reshape(12,4,5)[:,3,:]
   self.assertEqual(bool(np.isnan(late).all()),expected_missing)
   if not expected_missing:self.assertTrue(np.isfinite(late).all())
