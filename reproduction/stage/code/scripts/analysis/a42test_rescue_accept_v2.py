#!/usr/bin/env python3
"""V2 independent-test verdict. Execution COMPLETED != scientific PASS."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import OUT,CLASSICAL,TEST,EXPECTED_CK,sha,require,frozen,atomic_json_new

from a42test_rescue_common_v2 import RESCUE_CLASSICAL as CLASSICAL, RESCUE_OUT as OUT

def summarize(df):
 require(len(df)>0,'Empty cohort')
 return {'n':int(len(df)),
 'spectral_mean':float(df.spectral_rel_error.mean()),'spectral_max':float(df.spectral_rel_error.max()),
 'spectral_p95':float(df.spectral_rel_error.quantile(.95)),
 'cr_mae':float((df.cr_pred-df.cr_ref).abs().mean()),
 'ci_mae':float((df.ci_pred-df.ci_ref).abs().mean()),
 'modal_mean':float(df.p_rel_l2.mean()),'modal_max':float(df.p_rel_l2.max()),
 'modal_p95':float(df.p_rel_l2.quantile(.95)),
 'overlap_min':float(df.overlap.min()),'modal_ge7pct':int((df.p_rel_l2>=.07).sum()),
 'ci_negative':int((df.ci_pred<0).sum())}

def main():
 frozen()
 require(not (OUT/'acceptance.json').exists(),'Acceptance already exists')
 status=json.loads((OUT/'evaluation_status.json').read_text())
 require(status['status']=='EVALUATION_COMPLETED' and status['checkpoint_sha256']==EXPECTED_CK,'Invalid checkpoint evaluation')
 d=pd.read_csv(OUT/'pointwise.csv');require(len(d)==80 and d.test_id.is_unique,'Pointwise length mismatch')
 require(sha(OUT/'pointwise.csv')==status['pointwise_sha256'],'Pointwise tampered')
 require(sha(CLASSICAL/'audit.json')==status['classical_audit_sha256'],'Classical audit tampered')
 require(sha(TEST)==status['sample_sha256'],'Precommitted test changed')
 for col in ('spectral_rel_error','p_rel_l2','overlap','ci_pred'):
  require(np.isfinite(d[col].to_numpy(float)).all(),'Nonfinite '+col)
 p=d[d.cohort=='primary'];s=d[d.cohort=='stress'];require(len(p)==64 and len(s)==16,'Cohort mismatch')
 primary=summarize(p);stress=summarize(s);overall=summarize(d)
 criteria={'spectral_mean_primary_lt2pct':primary['spectral_mean']<.02,
   'spectral_max_primary_lt5pct':primary['spectral_max']<.05,
   'modal_max_primary_lt7pct':primary['modal_max']<.07,
   'ci_negative_primary_zero':primary['ci_negative']==0}
 stress_criteria={'modal_max_stress_lt7pct':stress['modal_max']<.07,
   'spectral_mean_stress_lt2pct':stress['spectral_mean']<.02,
   'spectral_max_stress_lt5pct':stress['spectral_max']<.05,
   'ci_negative_stress_zero':stress['ci_negative']==0}
 # Diagnostic/secondary regions never mixed into the primary test statistic.
 by_region={str(label):summarize(part) for label,part in d.groupby('region')}
 report={'status':'AUDITS_COMPLETED',
  'scientific_status':'INDEPENDENT_PRIMARY_PASS' if all(criteria.values()) else 'INDEPENDENT_PRIMARY_NOT_ALL_PASS',
  'stress_status':'STRESS_PASS' if all(stress_criteria.values()) else 'STRESS_NOT_ALL_PASS',
  'criteria':criteria,'stress_criteria':stress_criteria,
  'metric_calibration':status['calibration'],
  'primary':primary,'stress':stress,'all_80':overall,'by_region':by_region,
  'worst_10_modal_primary':p.nlargest(10,'p_rel_l2')[['test_id','Mach','alpha','p_rel_l2','overlap']].to_dict('records'),
  'worst_10_spectral_primary':p.nlargest(10,'spectral_rel_error')[['test_id','Mach','alpha','spectral_rel_error']].to_dict('records'),
  'checkpoint_sha256':EXPECTED_CK,'precommitted_sample_sha256':sha(TEST),
  'methodology':'Primary: 64 new scrambled Sobol off-grid points, 32 per Mach regime. Stress: 16 fixed targeted points; neither set used in training/selection after freeze. All eigenpairs re-solved by classical shooting. No model update.'}
 atomic_json_new(OUT/'acceptance.json',report)
 print(json.dumps({'status':report['scientific_status'],'stress':report['stress_status'],
  'criteria':criteria,'stress_criteria':stress_criteria,'primary':primary,'stress':stress},indent=2),flush=True)
if __name__=='__main__':main()
