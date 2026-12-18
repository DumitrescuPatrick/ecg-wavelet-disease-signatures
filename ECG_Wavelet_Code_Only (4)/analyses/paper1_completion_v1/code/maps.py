from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(Path(__file__).parent));from registered import *

def run():
 old,data=base_inputs();maps=[]
 for k,name in enumerate(['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']):
  q=OUT/'tables'/f'map_lead_{name}.json'
  if q.exists():rows=json.loads(q.read_text())
  else:rows=fit_pair('map_lead_'+name,data['D'][:,20*k:20*(k+1)],data['DI'][:,20*k:20*(k+1)],data);write_json(q,rows)
  maps.extend([{**r,'axis':'lead','region':name}for r in rows])
 for k,name in enumerate(['pre_R','central_R','early_post_R','late_post_R']):
  ix=np.array([l*20+k*5+j for l in range(12)for j in range(5)]);q=OUT/'tables'/f'map_time_{name}.json'
  if q.exists():rows=json.loads(q.read_text())
  else:rows=fit_pair('map_time_'+name,data['D'][:,ix],data['DI'][:,ix],data);write_json(q,rows)
  maps.extend([{**r,'axis':'R_relative_window','region':name}for r in rows])
 write_json(OUT/'tables/information_maps.json',{'regional_results':maps,'frequency_sources':['nominal_0_50.json','primary_results.csv'],'magnitude_sources':['full_waveform.json','unscaled_weak.json','primary_results.csv'],'resolution':'boundedfixedanchors,notexhaustiveoroptimalwindowsearch','exploratory':True,'hypothesis_tests':False})
 ledger_update(['INFORMATION_MAPS_'+c for c in CONDITIONS],'COMPLETED_VERIFIED_BOUNDED_EXPLORATORY','analyses/paper1_completion_v1/tables/information_maps.json','All12leads/fourfrozenwindows reported;coarsefrequency/magnitudeanchors;no optimalregion selected')
if __name__=='__main__':run()
