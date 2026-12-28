#!/usr/bin/env python3
"""Read-only cross-candidate numerical QC; blocks downstream if any failure."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import CLASSICAL,NEW_MODES,candidates,json_write_new,require

def main():
 out=CLASSICAL/'C30J42_classical_audit.json'
 require(not out.exists(),'Audit already exists')
 d=candidates(); detail=[]; fails=[]
 for row in d.itertuples(index=False):
  i=int(row.candidate_id)
  jp=CLASSICAL/'diagnostics'/f'C30J42_A_candidate_{i:02d}.json'
  npzp=NEW_MODES/f'C30J42_A_candidate_{i:02d}.npz'
  if not jp.exists() or not npzp.exists():fails.append(f'candidate {i} files missing');continue
  record=json.loads(jp.read_text());selected=record.get('selected',{});root=selected.get('root',{});modal=selected.get('modal',{})
  with np.load(npzp,allow_pickle=False) as z:
   y=z['y'];p=z['p_real']+1j*z['p_imag']
   tests={'status':record['status']=='VERIFIED_NUMERICAL','candidate':int(z['candidate_id'])==i,
     'coords':abs(float(z['Mach'])-row.Mach)<1e-12 and abs(float(z['alpha'])-row.alpha)<1e-12,
     'spectrum':abs(float(z['cr'])-float(root.get('cr',np.inf)))<1e-12 and abs(float(z['ci'])-float(root.get('ci',np.inf)))<1e-12,
     'y_grid':len(y)==751 and np.max(abs(y-np.linspace(-15,15,751)))<1e-10,
     'finite':np.isfinite(p).all(),'positive_ci':float(z['ci'])>0,
     'independent':selected.get('independent',{}).get('residual_norm',1)<1e-6,
     'matching':modal.get('complex_gamma_mismatch_at_match',1)<1e-7,
     'raw_odd':modal.get('raw_preferred_parity')=='odd' and modal.get('raw_odd_center_error',1)<0.02,
     'parity':modal.get('parity_error',1)<1e-8 and modal.get('center_condition_error',1)<1e-8,
     'far_field':modal.get('boundary_amplitude',1)<0.01,
     'phase':modal.get('phase_anchor_imag_abs',1)<1e-9 and modal.get('phase_anchor_real',0)>0,
     'repeat_root':record.get('n_verified_seeds',0)>=2 and record.get('max_verified_root_spread',1)<1e-6}
   tests = {k: bool(v) for k, v in tests.items()}
   if not all(tests.values()):fails.append({'candidate_id':i,'failed':[k for k,v in tests.items() if not v]})
   detail.append({'candidate_id':i,'Mach':row.Mach,'alpha':row.alpha,'cr_ref':float(z['cr']),
      'ci_ref':float(z['ci']),'matching':modal.get('complex_gamma_mismatch_at_match'),
      'boundary_amplitude':modal.get('boundary_amplitude'), 'tests':tests})
 json_write_new(out,{'status':'ALL_NUMERICAL_PASS' if not fails and len(detail)==12 else 'FAILED',
    'n_verified':len(detail),'failures':fails,'points':detail})
 print(out, 'ALL_NUMERICAL_PASS' if not fails and len(detail)==12 else 'FAILED',flush=True)
 require(not fails and len(detail)==12,'Classical QC failed; joint training prohibited')

if __name__=='__main__':main()
