#!/usr/bin/env python3
"""Future review-manifest entry point. Does not create approval; no data before gate."""
from pathlib import Path
import argparse,json,platform,sys,importlib.metadata
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
from engine import require_approval

def main(manifest,approval):
    # No source locators, outcomes or predictions are loaded before this gate.
    m=require_approval(ROOT,manifest,approval)
    versions={'python':platform.python_version()}
    for key,package in [('numpy','numpy'),('scipy','scipy'),('sklearn','scikit-learn'),('neurokit','neurokit2'),('pywt','PyWavelets'),('wfdb','wfdb'),('joblib','joblib')]:versions[key]=importlib.metadata.version(package)
    if versions!=m['software_versions']:raise RuntimeError('Software versions changed; reviewed approval invalid')
    from evaluate import execute
    return execute(ROOT,HERE,manifest,approval)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',default=str(HERE/'stage3_review_manifest.json'));p.add_argument('--approval',default=str(ROOT/'reports/local/af_expanded_measurements_v1/approval.json'));a=p.parse_args();main(a.manifest,a.approval)
