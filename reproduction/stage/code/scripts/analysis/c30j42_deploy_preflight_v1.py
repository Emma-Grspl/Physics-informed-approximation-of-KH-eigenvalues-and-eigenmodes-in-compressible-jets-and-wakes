#!/usr/bin/env python3
"""Read-only integrity and environmental preflight before any Slurm submission."""
import sys,json,importlib,inspect
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import (require,sha,verify_parent,candidates,OLD_ANCHORS,CANDIDATES,
 C11_MODES,PARENT,NEW_MANIFEST)
from classical_solver.riccati_shooting import solve_with_fallbacks
from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
from code.scripts.classical.c11a_produce_pressure_modes import canonicalize

def main():
 package_sha_path=ROOT/'assets/anchors/C30j42/C30J42_PACKAGE_FILE_SHA256.json'
 require(package_sha_path.exists(),'Missing C30J42 package manifest')
 package_sha=json.loads(package_sha_path.read_text())
 broken=[rel for rel,digest in package_sha.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=digest]
 require(not broken,'C30J42 package corrupt or unzip -n skipped older version: '+repr(broken))
 inspection=json.loads((ROOT/'assets/anchors/C30j42/C30J42_SOURCE_INSPECTION.json').read_text())
 mismatches=[]
 for rel,digest in inspection['files_sha256'].items():
  p=ROOT/rel
  if not p.exists() or sha(p)!=digest:mismatches.append(rel)
 require(not mismatches,'Upstream source drift vs verified bundle: '+repr(mismatches))
 require(set(inspect.signature(solve_with_fallbacks).parameters)=={'Mach','alpha','seed_cr','seed_ci','config','base_flow'},'Shooting API mismatch')
 require(set(inspect.signature(integrate_branch).parameters)=={'side','Mach','alpha','c','settings','output_dy','method','base_flow'},'Modal integrator API mismatch')
 require(set(inspect.signature(reconstruct_mode).parameters)=={'left','right'},'Reconstruct API mismatch')
 require(set(inspect.signature(canonicalize).parameters)=={'frame','expected_parity'},'Canonicalize API mismatch')
 verify_parent()
 a=candidates();old=pd.read_csv(OLD_ANCHORS)
 require(len(old)==30 and old.global_index.is_unique,'Old anchor file invalid')
 for r in a.itertuples(index=False):
  require(not bool((((old.Mach-r.Mach).abs()<1e-12) & ((old.alpha-r.alpha).abs()<1e-12)).any()),'New anchor overlaps old')
 n=0
 for row in old.itertuples(index=False):
  f=C11_MODES/str(row.modal_slice_file)
  require(f.exists(),'Missing C11 historical slice '+str(f))
  with np.load(f,allow_pickle=False) as z:
   require(int(row.global_index) in np.asarray(z['global_index']).reshape(-1),'Old modal ID missing '+str(row.global_index))
  n+=1
 full=ROOT/'assets/anchors/C16_v4_full_domain/C12D_EVAL_A_N030.csv'
 require(full.exists(),'Missing full 3809 audit grid '+str(full))
 d=pd.read_csv(full);require(len(d)==3809 and d.global_index.is_unique,'Full audit grid unexpected')
 require(not NEW_MANIFEST.exists(),'Existing new manifest: do not submit this package twice')
 weights=ROOT/'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json'
 require(weights.exists(),'Weights file missing')
 w=json.loads(weights.read_text())['A']
 require(set(('pde','robin','cr_anchor','ci_anchor','mode_anchor','ci_negative')).issubset(w),'Weights missing')
 import torch,scipy
 modelmod=importlib.import_module('code.models.global_kh_pinn_A_corefactor_spectral_v1')
 auditmod=importlib.import_module('code.scripts.learning.c13g_audit_full_modal_holdout')
 require(set(('branch','model','df','device')).issubset(inspect.signature(auditmod.evaluate_modal_branch).parameters), 'C13g modal audit API mismatch')
 print('C30J42 PREFLIGHT PASS',json.dumps({'parent_sha256':sha(PARENT),'sources':len(inspection['files_sha256']),
   'old_anchors':n,'candidates':len(a),'eval_n':len(d),'torch':torch.__version__,'scipy':scipy.__version__,
   'cuda_available':torch.cuda.is_available(),'anchor_weights':w},indent=2),flush=True)
if __name__=='__main__':main()
