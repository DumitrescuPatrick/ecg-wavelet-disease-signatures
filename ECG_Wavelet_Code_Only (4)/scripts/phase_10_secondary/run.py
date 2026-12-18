#!/usr/bin/env python3
"""Authorized secondary families only,with private error logging."""
from pathlib import Path
import json,traceback,sys,datetime
from ecg_research.confirmation.secondary import run
P=Path(__file__).resolve().parents[2]
statement="""I authorize the three prespecified secondary logistic analysis families on PTB-XL fold 10 across all six conditions. Use the frozen protocol, staging register, and locked development-selected models. Preserve the completed primary analysis at ec6b38a.
Run (1) dominant + intermediate versus dominant + RMS-matched weak components, (2) the intermediate increment beyond dominant components plus conventional measurements, and (3) dominant + intermediate versus each prespecified phase and noise control. Apply Holm correction within the original families of 6, 6, and 12 tests, respectively. Use the frozen rules for paired eligibility, patient-clustered inference, surrogate aggregation, and nonestimable comparisons.
Report all 24 contrasts, including paired cohort counts, AUROC differences, 95% CIs, and raw and adjusted P values. Label the analyses as prespecified and completed after primary unblinding. If a required input is missing, identify the affected contrast and report the blocker before making any methodological change. Save and verify the aggregate results, then stop. External validation, neural refits, and the remaining committed analyses stay deferred."""
if __name__=='__main__':
 try:print(json.dumps(run(P,statement),indent=2))
 except Exception as e:
  p=P/'reports/local/phase_10_secondary_v1';p.mkdir(exist_ok=True,parents=True);(p/'execution_error_PRIVATE.txt').write_text(traceback.format_exc());print(json.dumps({'status':'BLOCKED','error_type':type(e).__name__,'reason':'Private error saved;no automatic scientific repair'}));sys.exit(2)
