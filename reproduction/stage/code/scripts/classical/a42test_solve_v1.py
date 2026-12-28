#!/usr/bin/env python3
"""Independent classical reference (eigenpair) for ONE precommitted held-out test ID."""
import argparse,sys,traceback
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import CLASSICAL,C11_INDEX,table,require,atomic_json_new
from classical_solver.riccati_shooting import solve_with_fallbacks,matching_residual
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import (
 reconstruct,NUM_CONFIG,VERIFY_SETTINGS,FLOW,candidate_seeds)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task-id',type=int,required=True);args=ap.parse_args()
 # No access to PINN predictions, weights or training references in the solving process.
 d=table();require(0<=args.task_id<80,'Task ID not in fixed manifest')
 row=d.iloc[args.task_id];M,a=float(row.Mach),float(row.alpha)
 out=CLASSICAL/'modes'/f'A42TEST_{args.task_id:03d}.npz'
 diag=CLASSICAL/'diagnostics'/f'A42TEST_{args.task_id:03d}.json'
 require(not out.exists() and not diag.exists(),'Refusing repeated classical task '+str(args.task_id))
 idx=pd.read_csv(C11_INDEX);idx=idx[(idx.branch=='A')&(idx.ci>0)].copy()
 seeds=candidate_seeds(idx,M,a);require(len(seeds)>=6,'Fewer than 6 C11 root seeds')
 trials=[];accepted=[]
 for ordinal,(cr0,ci0,gid,distance) in enumerate(seeds):
  info={'ordinal':ordinal,'seed_gid':gid,'seed_cr':cr0,'seed_ci':ci0,'seed_distance':distance}
  try:
   root,attempts=solve_with_fallbacks(Mach=M,alpha=a,seed_cr=cr0,seed_ci=ci0,config=NUM_CONFIG,base_flow=FLOW)
   info['attempts']=attempts
   if root is not None:
    cr,ci=float(root['cr']),float(root['ci'])
    independent=matching_residual(Mach=M,alpha=a,c=complex(cr,ci),base_flow=FLOW,settings=VERIFY_SETTINGS)
    canon,modal=reconstruct(M,a,cr,ci)
    tests={'root':bool(root['accepted'] and root['residual_norm']<1e-8),
     'ci_positive':ci>0,'independent':independent['residual_norm']<1e-6,
     'matching':modal['complex_gamma_mismatch_at_match']<1e-7,
     'odd':modal['raw_preferred_parity']=='odd' and modal['raw_odd_center_error']<.02,
     'center_parity':modal['parity_error']<1e-8 and modal['center_condition_error']<1e-8,
     'boundary':modal['boundary_amplitude']<max(.01,1.3*np.exp(-10.0*a)),
     'phase':modal['phase_anchor_imag_abs']<1e-9 and modal['phase_anchor_real']>0,
     'finite':bool(np.isfinite(canon['p']).all()),
     'shape':len(canon['y'])==751 and len(canon['p'])==751}
    info.update(root=root,independent=independent,modal=modal,tests=tests)
    info['verified']=bool(all(tests.values()))
    if info['verified']:accepted.append((info,canon))
   else:info['verified']=False
  except Exception as ex:info.update(verified=False,error=repr(ex),traceback=traceback.format_exc()[-2500:])
  trials.append(info)
  if len(accepted)>=2:
   zs=[complex(z[0]['root']['cr'],z[0]['root']['ci']) for z in accepted]
   if any(abs(z-zs[0])>1e-6 for z in zs):
    atomic_json_new(diag,{'status':'AMBIGUOUS_ROOT','test_id':args.task_id,'Mach':M,'alpha':a,'trials':trials})
    raise RuntimeError(f'Different verified roots for test {args.task_id}')
   break
 if len(accepted)<2:
  atomic_json_new(diag,{'status':'INSUFFICIENT_REPEATED_CONVERGENCE','test_id':args.task_id,'Mach':M,'alpha':a,'trials':trials})
  raise RuntimeError(f'Not enough independently verified roots for test {args.task_id}')
 best,canon=min(accepted,key=lambda z:(z[0]['independent']['residual_norm'],z[0]['root']['residual_norm']))
 y=np.asarray(canon['y'],np.float64);p=np.asarray(canon['p'],np.complex128)
 require(np.max(abs(y-np.linspace(-15,15,751)))<1e-10 and np.isfinite(p).all(),'Invalid C11 mode output')
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('xb') as f:np.savez_compressed(f,test_id=np.int64(args.task_id),Mach=M,alpha=a,
   branch='A',cr=np.float64(best['root']['cr']),ci=np.float64(best['root']['ci']),
   y=y,p_real=p.real,p_imag=p.imag)
 atomic_json_new(diag,{'status':'VERIFIED_NUMERICAL','test_id':args.task_id,'region':str(row.region),
   'cohort':str(row.cohort),'Mach':M,'alpha':a,'selected':best,'n_verified_seeds':len(accepted),
   'trials':trials,'mode_path':str(out.relative_to(ROOT))})
 print('A42TEST_CLASSICAL_VERIFIED',args.task_id,M,a,best['root']['cr'],best['root']['ci'],flush=True)
if __name__=='__main__':main()
