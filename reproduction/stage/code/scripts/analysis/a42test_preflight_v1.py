#!/usr/bin/env python3
"""Read-only preflight, before the classical array is submitted."""
import sys,inspect,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import *
from classical_solver.riccati_shooting import solve_with_fallbacks
from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import reconstruct

def main():
 d=table();f,meta=frozen();disjoint(d)
 package=json.loads((ROOT/'assets/tests/A42_offgrid_v1/A42TEST_PACKAGE_SHA256.json').read_text())
 broken=[rel for rel,digest in package.items() if not (ROOT/rel).is_file() or sha(ROOT/rel)!=digest]
 require(not broken,'ZIP extraction hash mismatch or filename collisions: '+repr(broken))
 import torch
 from code.scripts.analysis.c30j42_common_v1 import get_model
 model,ck=get_model(torch.device('cpu'),CHECKPOINT)
 require(ck.get('branch')=='A' and ck.get('budget')==42,'Wrong checkpoint metadata')
 require(sum(p.numel() for p in model.parameters())==189924,'Wrong A42 parameter count')
 del model,ck
 require(set(inspect.signature(solve_with_fallbacks).parameters)=={'Mach','alpha','seed_cr','seed_ci','config','base_flow'},'Shooting signature drift')
 require(set(inspect.signature(integrate_branch).parameters)=={'side','Mach','alpha','c','settings','output_dy','method','base_flow'},'Modal signature drift')
 require(set(inspect.signature(reconstruct_mode).parameters)=={'left','right'},'Reconstruction signature drift')
 require(C11_INDEX.exists(),'Missing C11 modal production index')
 idx=pd.read_csv(C11_INDEX);require({'Mach','alpha','branch','cr','ci'}.issubset(idx.columns),'C11 seed schema drift')
 require(len(idx[idx.branch=='A'])>3000,'Insufficient C11 reference seeds')
 require(not (CLASSICAL/'audit.json').exists() and not (OUT/'acceptance.json').exists(),'Existing test detected; refuse resubmission')
 print(json.dumps({'preflight':'PASS','freeze_sha256':f['checkpoint_sha256'],'sample_sha256':sha(TEST),
  'n_total':len(d),'n_primary':64,'n_stress':16,'C11_seed_count':len(idx[idx.branch=='A'])},indent=2),flush=True)
if __name__=='__main__':main()
