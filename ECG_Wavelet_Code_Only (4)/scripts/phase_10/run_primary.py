#!/usr/bin/env python3
"""Primary-only frozen evaluation;clinical mode requires a subsequent approval receipt."""
from pathlib import Path
import argparse,json,sys,traceback,datetime
from ecg_research.confirmation.primary import execute
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['synthetic','replay-fold9','clinical'],required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--approval',type=Path)
a=p.parse_args();P=Path(__file__).resolve().parents[2]
try:result=execute(P,a.manifest,a.mode,a.approval)
except Exception as error:
    # A traceback may contain source record paths. Keep it local,never print it.
    directory=P/'reports/local/phase_10_primary_errors';directory.mkdir(parents=True,exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    (directory/f'{stamp}_PRIVATE.txt').write_text(traceback.format_exc())
    print(json.dumps({'status':'BLOCKED','error_type':type(error).__name__,'reason':'Authorization,integrity,source-access or numerical contract failure;details saved privately;no automatic scientific repair'}))
    sys.exit(2)
print(json.dumps(result,indent=2,allow_nan=False))
