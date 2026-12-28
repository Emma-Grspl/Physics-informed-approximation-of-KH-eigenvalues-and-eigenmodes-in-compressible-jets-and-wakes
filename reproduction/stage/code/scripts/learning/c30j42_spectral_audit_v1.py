#!/usr/bin/env python3
"""Independent 3809-point spectral audit, never using new off-grid anchors as test rows."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import RUN_DIR,OLD_ANCHORS,require,sha,get_model,json_write_new,candidates
FULL=ROOT/'assets/anchors/C16_v4_full_domain/C12D_EVAL_A_N030.csv'

def main():
 cp=RUN_DIR/'checkpoint.pt';require(cp.exists(),'Missing trained checkpoint')
 dest=RUN_DIR/'audit';require(not dest.exists(),'Audit already exists, refusing overwrite')
 require(FULL.is_file(),'Missing historical C16_v4_full_domain 3809 grid: '+str(FULL))
 source=pd.read_csv(FULL)
 need={'global_index','branch','Mach','alpha','cr_ref','ci_ref'}
 require(need.issubset(source.columns),'Full-domain audit schema mismatch')
 require(len(source)==3809 and source.global_index.is_unique and set(source.branch)=={'A'},'Unexpected audit grid')
 old=pd.read_csv(OLD_ANCHORS);ids=set(old.global_index.astype(int))
 require(len(ids)==30 and ids.issubset(set(source.global_index.astype(int))),'30 old anchor IDs not located')
 cand=candidates()
 for row in cand.itertuples(index=False):
  require(not bool(((abs(source.Mach-row.Mach)<1e-10)&(abs(source.alpha-row.alpha)<1e-10)).any()),'New off-grid anchor overlaps audit')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model,ck=get_model(device,cp)
 require(ck.get('parent_sha256')=='c87a4616154028e723cdf12377409702ccda701b3753f6ab0a91a9d13ccd6d14','Wrong warm start provenance')
 model.eval();cr=[];ci=[]
 with torch.no_grad():
  for lo in range(0,len(source),256):
   d=source.iloc[lo:lo+256]
   m=torch.as_tensor(d.Mach.to_numpy()[:,None],dtype=torch.float64,device=device)
   a=torch.as_tensor(d.alpha.to_numpy()[:,None],dtype=torch.float64,device=device)
   p,q=model.eigenvalue(m,a);cr.extend(p.flatten().cpu().numpy());ci.extend(q.flatten().cpu().numpy())
 result=source.copy();result['cr_pred']=cr;result['ci_pred']=ci
 result['spectral_rel_error']=np.hypot(result.cr_pred-result.cr_ref,result.ci_pred-result.ci_ref)/np.maximum(np.hypot(result.cr_ref,result.ci_ref),1e-15)
 result['is_old_anchor']=result.global_index.isin(ids)
 require(np.isfinite(result[['cr_pred','ci_pred','spectral_rel_error']].to_numpy()).all(),'Nonfinite spectral audit')
 dest.mkdir(parents=True,exist_ok=False)
 result.to_csv(dest/'pointwise.csv',index=False)
 def summ(z):
  return {'n':len(z),'spectral_mean':float(z.spectral_rel_error.mean()),'spectral_max':float(z.spectral_rel_error.max()),
    'spectral_p95':float(z.spectral_rel_error.quantile(.95)),'cr_mae':float((z.cr_pred-z.cr_ref).abs().mean()),
    'ci_mae':float((z.ci_pred-z.ci_ref).abs().mean()),'ci_negative':int((z.ci_pred<0).sum()),
    'spectral_gt5pct':int((z.spectral_rel_error>=.05).sum())}
 full=summ(result);hold=summ(result[~result.is_old_anchor])
 require(hold['n']==3779,'Holdout 3779 mismatch')
 json_write_new(dest/'spectral_status.json',{'status':'AUDIT_COMPLETED','reference_file':str(FULL.relative_to(ROOT)),
 'reference_sha256':sha(FULL),'checkpoint_sha256':sha(cp),'full':full,'holdout_3779':hold,
 'spectral_pass':hold['spectral_mean']<.02 and hold['spectral_max']<.05 and full['ci_negative']==0})
 print('SPECTRAL_AUDIT_COMPLETED',full,hold,flush=True)
if __name__=='__main__':main()
