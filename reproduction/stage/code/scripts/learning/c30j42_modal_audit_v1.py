#!/usr/bin/env python3
"""Full 3809-point modal audit using validated C13g modal reference resolver.
C13g handles original + recovered C11 modes, unlike naive C11a-index-only lookup.
"""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import RUN_DIR,require,sha,get_model,json_write_new
from code.scripts.learning.c13g_audit_full_modal_holdout import evaluate_modal_branch

def main():
 audit=RUN_DIR/'audit';p=audit/'pointwise.csv';require(p.is_file(),'Spectral audit missing')
 out=audit/'modal_status.json';require(not out.exists(),'Modal audit already exists')
 df=pd.read_csv(p);require(len(df)==3809 and df.global_index.is_unique,'Spectral audit mismatch')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 model,ck=get_model(device,RUN_DIR/'checkpoint.pt');model.eval()
 # Exact validated interface is called with branch, model, df, device in C30-F0 audit.
 modal=evaluate_modal_branch(branch='A',model=model,df=df,device=device)
 require(len(modal)==3809 and modal.global_index.is_unique,'Incomplete C13g modal evaluations')
 result=df.merge(modal,on='global_index',how='left',validate='one_to_one')
 for col in ('p_rel_l2','p_gauge_rel_l2','overlap','gauge_abs_error'):
  require(col in result.columns and np.isfinite(result[col].to_numpy(dtype=float)).all(),'Invalid modal metric '+col)
 result.to_csv(audit/'pointwise_full.csv',index=False)
 worst=result.nlargest(50,'p_rel_l2');worst.to_csv(audit/'worst_modal.csv',index=False)
 def region(mask,name):
  z=result.loc[mask];require(len(z)>0,'Empty modal region '+name)
  return {'region':name,'n':len(z),'modal_mean':float(z.p_rel_l2.mean()),'modal_max':float(z.p_rel_l2.max()),
   'overlap_min':float(z.overlap.min()),'n_modal_ge7pct':int((z.p_rel_l2>=.07).sum()),
   'n_ci_negative':int((z.ci_pred<0).sum())}
 regions=[region(np.ones(len(result),bool),'full'),region(~result.is_old_anchor,'holdout_3779'),
  region(result.Mach>=1.65,'high_M'),region(result.Mach<=.5,'low_M'),
  region(result.alpha.between(1.,1.2),'alpha_around_1p1'),
  region(result.global_index.isin([3511,3533,3489,3532]),'four_C30F0_failures')]
 pd.DataFrame(regions).to_csv(audit/'region_summary.csv',index=False)
 status={'status':'AUDIT_COMPLETED','n':len(result),'regions':regions,
   'reference_resolver':'code.scripts.learning.c13g_audit_full_modal_holdout.evaluate_modal_branch',
   'max_modal_point':{'global_index':int(worst.iloc[0].global_index),'Mach':float(worst.iloc[0].Mach),
     'alpha':float(worst.iloc[0].alpha),'p_rel_l2':float(worst.iloc[0].p_rel_l2),'overlap':float(worst.iloc[0].overlap)}}
 json_write_new(out,status)
 print('MODAL_AUDIT_COMPLETED',json.dumps(status,indent=2),flush=True)
if __name__=='__main__':main()
