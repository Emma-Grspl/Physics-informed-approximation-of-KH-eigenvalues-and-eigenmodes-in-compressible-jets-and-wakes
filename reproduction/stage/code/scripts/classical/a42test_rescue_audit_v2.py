#!/usr/bin/env python3
"""V2 QC: mix 76 unmodified V1 and 4 independently verified V2 classical references."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import table,require,sha,atomic_json_new
from a42test_rescue_common_v2 import RESCUE_CLASSICAL as CLASSICAL, ref_mode_path, ref_diag_path, source_root

def main():
 d=table();details=[];fails=[]
 for row in d.itertuples(index=False):
  i=int(row.test_id);p=ref_mode_path(i);j=ref_diag_path(i)
  if not p.exists() or not j.exists():fails.append({'test_id':i,'reason':'Missing reference'});continue
  rec=json.loads(j.read_text())
  if rec.get('status')!='VERIFIED_NUMERICAL':fails.append({'test_id':i,'reason':rec.get('status')});continue
  selected=rec['selected'];root=selected['root'];modal=selected['modal']
  with np.load(p,allow_pickle=False) as z:
   y=z['y'];P=z['p_real']+1j*z['p_imag'];cr=float(z['cr']);ci=float(z['ci'])
   tests={'id':int(z['test_id'])==i,'coords':abs(float(z['Mach'])-row.Mach)<1e-10 and abs(float(z['alpha'])-row.alpha)<1e-10,
    'cr':abs(cr-root['cr'])<1e-12,'ci':abs(ci-root['ci'])<1e-12,'ci_positive':ci>0,
    'grid':len(y)==751 and np.max(abs(y-np.linspace(-15,15,751)))<1e-10,
    'finite':bool(np.isfinite(P).all()),'gauge':abs(P[400])>1e-10,
    'roots_agree':rec['n_verified_seeds']>=2,
    'root_res':root['residual_norm']<1e-8,
    'independent_res':selected['independent']['residual_norm']<1e-6,
    'matching':modal['complex_gamma_mismatch_at_match']<1e-7,
    'odd':modal['raw_preferred_parity']=='odd' and modal['raw_odd_center_error']<.02,
    'parity':modal['parity_error']<1e-8 and modal['center_condition_error']<1e-8,
    'boundary':modal['boundary_amplitude']<max(.01,1.3*np.exp(-10.0*row.alpha)),
    'phase':modal['phase_anchor_imag_abs']<1e-9 and modal['phase_anchor_real']>0}
  tests={k:bool(v) for k,v in tests.items()}
  if not all(tests.values()):fails.append({'test_id':i,'tests':tests})
  details.append({'test_id':i,'cohort':row.cohort,'Mach':row.Mach,'alpha':row.alpha,'cr_ref':cr,'ci_ref':ci,
   'npz_sha256':sha(p),'diagnostics_sha256':sha(j),'source_version':('V2_CONTINUATION' if source_root(i)==CLASSICAL else 'V1_ORIGINAL'),'tests':tests})
 status='ALL_80_CLASSICAL_PASS' if len(details)==80 and not fails else 'NOT_ALL_80_CLASSICAL_PASS'
 atomic_json_new(CLASSICAL/'audit.json',{'status':status,'n_verified':len(details),'n_expected':80,'failures':fails,'points':details})
 print('CLASSICAL_QC',status,'verified',len(details),'failures',fails[:8],flush=True)
 require(status=='ALL_80_CLASSICAL_PASS','Some fixed test reference(s) failed; no model evaluation')
if __name__=='__main__':main()
