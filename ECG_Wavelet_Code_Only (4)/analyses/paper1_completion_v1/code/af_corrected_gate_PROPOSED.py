"""PROPOSED gate consistency fix; requires NEW explicit author approval/hash.
Original447boundartifacts,selectedmodels andscientificmethods remain untouched.
"""
from pathlib import Path
import sys,json,platform,importlib,importlib.metadata,argparse
ROOT=Path(__file__).resolve().parents[3];S=ROOT/'supplementary/af_expanded_measurements_v1';sys.path.insert(0,str(S));sys.path.insert(0,str(ROOT/'src'))
from engine import require_approval
PACKAGES={'numpy':'numpy','scipy':'scipy','sklearn':'scikit-learn','neurokit2':'neurokit2','pywt':'PyWavelets','wfdb':'wfdb','joblib':'joblib'}

def runtime_versions():
 return {'python':platform.python_version(),'modules':{name:importlib.import_module(name).__version__ for name in PACKAGES},'distributions':{package:importlib.metadata.version(package)for package in PACKAGES.values()}}

def check_versions(actual,expected):
 if actual!=expected:raise RuntimeError('Runtime/module/distribution versions differ from NEW reviewedmanifest')

def main(manifest,approval):
 m=require_approval(ROOT,manifest,approval);check_versions(runtime_versions(),m['expected_runtime_versions'])
 from evaluate import execute
 return execute(ROOT,S,manifest,approval)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--approval',required=True);a=p.parse_args();main(a.manifest,a.approval)
