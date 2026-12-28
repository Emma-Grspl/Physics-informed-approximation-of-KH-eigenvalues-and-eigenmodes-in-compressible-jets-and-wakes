#!/usr/bin/env python3
"""Create mixed-source manifest only; never overwrite original C12d or C30f1."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import (CLASSICAL,NEW_MODES,OLD_ANCHORS,NEW_MANIFEST,candidates,
 csv_write_new,json_write_new,require,sha,load_42)

def main():
 require(not NEW_MANIFEST.exists(),'Existing 42-anchor manifest: refusing overwrite')
 gate=CLASSICAL/'C30J42_classical_audit.json'
 require(gate.exists() and json.loads(gate.read_text())['status']=='ALL_NUMERICAL_PASS','Classical audit not passed')
 old=pd.read_csv(OLD_ANCHORS)
 require(len(old)==30 and old.global_index.is_unique and set(old.branch)=={'A'},'Need original 30 distinct A anchors')
 old=old[['global_index','branch','Mach','alpha','cr_ref','ci_ref','modal_slice_file']].copy()
 old['source']='C11_historical';old['candidate_id']=pd.NA
 new=[]
 for row in candidates().itertuples(index=False):
  f=NEW_MODES/f'C30J42_A_candidate_{int(row.candidate_id):02d}.npz'
  with np.load(f,allow_pickle=False) as z:
   require(int(z['candidate_id'])==int(row.candidate_id),'Candidate index mismatch')
   require(float(z['Mach'])==float(row.Mach) and float(z['alpha'])==float(row.alpha),'Coordinates mismatch')
   new.append({'global_index':pd.NA,'branch':'A','Mach':row.Mach,'alpha':row.alpha,
    'cr_ref':float(z['cr']),'ci_ref':float(z['ci']), 'modal_slice_file':str(f.relative_to(ROOT)),
    'source':'C30J42_new','candidate_id':int(row.candidate_id)})
 df=pd.concat([old,pd.DataFrame(new)],ignore_index=True)
 require(len(df)==42 and df[['Mach','alpha']].drop_duplicates().shape[0]==42,'Invalid 42-anchor merge')
 require((df.ci_ref>0).all(),'Unphysical ci')
 csv_write_new(df,NEW_MANIFEST)
 try:
  a,y,P=load_42()
  require(P.shape==(42,376),'Wrong modal tensor shape')
  require(np.isfinite(P).all(),'Modes contain NaN')
 except Exception:
  NEW_MANIFEST.unlink(missing_ok=True)
  raise
 json_write_new(NEW_MANIFEST.with_suffix('.json'),{'status':'BUILT_FULL_42',
 'old_manifest_sha256':sha(OLD_ANCHORS),'classical_audit_sha256':sha(gate),
 'n_old':30,'n_new':12,'n_total':42,'n_y_positive':len(y),'modal_shape':P.shape})
 print('42 complete spectral+modal anchors:',NEW_MANIFEST,flush=True)
if __name__=='__main__':main()
