#!/usr/bin/env python3
"""Scientific ALL_PASS is distinct from successful execution of audits."""
import sys,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import RUN_DIR,sha,require,json_write_new

def main():
 audit=RUN_DIR/'audit';out=audit/'acceptance.json';require(not out.exists(),'Acceptance already written')
 spec=json.loads((audit/'spectral_status.json').read_text());modal=json.loads((audit/'modal_status.json').read_text())
 d=pd.read_csv(audit/'pointwise_full.csv');require(len(d)==3809,'Expected 3809')
 hold=d[~d.is_old_anchor];require(len(hold)==3779,'Expected 3779')
 mean_spec=float(hold.spectral_rel_error.mean());max_spec=float(hold.spectral_rel_error.max())
 max_modal=float(d.p_rel_l2.max());hold_modal=float(hold.p_rel_l2.max());negative=int((d.ci_pred<0).sum())
 pass_map={'spectral_mean_holdout_lt2pct':mean_spec<.02,'spectral_max_holdout_lt5pct':max_spec<.05,
  'modal_max_holdout_lt7pct':hold_modal<.07,'modal_max_full_lt7pct':max_modal<.07,'ci_negative_full_zero':negative==0}
 four=d[d.global_index.isin([3511,3533,3489,3532])][['global_index','Mach','alpha','spectral_rel_error','p_rel_l2','overlap']]
 require(len(four)==4,'Original C30-F0 difficult 4 points missing')
 report={'status':'AUDITS_COMPLETED','scientific_status':'ALL_PASS' if all(pass_map.values()) else 'NOT_ALL_PASS',
  'criteria':pass_map,'spectral_holdout_mean':mean_spec,'spectral_holdout_max':max_spec,
  'modal_full_max':max_modal,'modal_holdout_max':hold_modal,'modal_full_mean':float(d.p_rel_l2.mean()),
  'modal_holdout_mean':float(hold.p_rel_l2.mean()),'modal_overlap_min':float(d.overlap.min()),
  'n_modal_ge7pct_full':int((d.p_rel_l2>=.07).sum()),'n_modal_ge7pct_holdout':int((hold.p_rel_l2>=.07).sum()),
  'ci_negative_full':negative,'four_historical_failure_points':four.to_dict('records'),
  'worst_20_modal':d.nlargest(20,'p_rel_l2')[['global_index','Mach','alpha','p_rel_l2','overlap']].to_dict('records'),
  'n_eval_full':len(d),'n_holdout':len(hold),
  'methodological_note':'12 anchors off original grid; historical 3779 holdout has influenced candidate selection and is not an independent final test.'}
 json_write_new(out,report)
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
