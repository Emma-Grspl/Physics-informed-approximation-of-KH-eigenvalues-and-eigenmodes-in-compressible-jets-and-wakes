#!/usr/bin/env python3
"""Print frozen A42 original grid vs independent off-grid primary and stress results."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import RUN,OUT,CLASSICAL

from a42test_rescue_common_v2 import RESCUE_CLASSICAL as CLASSICAL, RESCUE_OUT as OUT

def main():
 hist=json.loads((RUN/'audit/acceptance.json').read_text())
 test=json.loads((OUT/'acceptance.json').read_text())
 print('A42 checksum:',test['checkpoint_sha256'])
 print('Independent primary:',test['scientific_status'],'Stress:',test['stress_status'])
 print('Classical:',json.loads((CLASSICAL/'audit.json').read_text())['status'])
 print('| Metric | A42 historical audit (3779 off 30 old anchors / full for modal max) | Independent primary (64) | Stress (16) |')
 print('|:--|--:|--:|--:|')
 fields=[('Spectral mean (%)',hist['spectral_holdout_mean'],'spectral_mean'),
   ('Spectral max (%)',hist['spectral_holdout_max'],'spectral_max'),
   ('Modal mean (%)',hist['modal_holdout_mean'],'modal_mean'),
   ('Modal max (%)',hist['modal_full_max'],'modal_max')]
 for name,old,key in fields:
  print(f'| {name} | {100*old:.5f} | {100*test["primary"][key]:.5f} | {100*test["stress"][key]:.5f} |')
 print('Primary negative ci:',test['primary']['ci_negative'],'stress:',test['stress']['ci_negative'])
 print('Modal metric calibration:',test['metric_calibration']['metric'],'max |Δ|:',test['metric_calibration']['max_discrepancy_abs'])
 print('NOTE: Historical audit has influenced 12-anchor selection; independent primary is held-out post-freeze. Stress is diagnostically selected.')
if __name__=='__main__':main()
