#!/usr/bin/env python3
"""12 new off-grid Bickley-jet A roots AND C11-pressure modes."""
import sys, argparse, json, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c30j42_common_v1 import CLASSICAL,NEW_MODES,candidates,require,json_write_new
from classical_solver.riccati_shooting import solve_with_fallbacks,matching_residual,SolverSettings
from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
from classical_solver.mode_symmetry import classify_pressure_parity_from_center,symmetrize_mode_from_positive_half
from base_flows.profiles import BickleyJet
from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,SETTINGS,OUTPUT_DY,METHOD

C11_SPEC=ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv'
FLOW=BickleyJet()
NUM_CONFIG=dict(root_tolerance=1e-9,ci_upper=0.4,cr_global_lower=-0.3,cr_global_upper=1.3,
                cr_half_width=0.075,ci_factor=30,max_nfev=100,method='DOP853')
VERIFY_SETTINGS=SolverSettings('C30J42_independent_L40',40.0,1.0,0.2,1e-11,1e-13)

def candidate_seeds(df,M,a):
 pts=df[['Mach','alpha']].to_numpy(float)
 distance=np.linalg.norm((pts-[M,a])/[0.05,0.05],axis=1)
 seeds=[]
 for k in np.argsort(distance)[:14]:
  r=df.iloc[k]
  cr,ci=float(r.cr),float(r.ci)
  if ci>1e-8 and np.isfinite([cr,ci]).all():
   seeds.append((cr,ci,int(r.global_index),float(distance[k])))
 return seeds

def reconstruct(M,a,cr,ci):
 kw=dict(Mach=M,alpha=a,c=complex(cr,ci),settings=SETTINGS,output_dy=OUTPUT_DY,method=METHOD,base_flow=FLOW)
 left=integrate_branch(side='left',**kw)
 right=integrate_branch(side='right',**kw)
 raw,matching=reconstruct_mode(left,right)
 raw_parity=classify_pressure_parity_from_center(raw)
 canon=canonicalize(symmetrize_mode_from_positive_half(raw,parity='odd'),'odd')
 diag={**{f'raw_{k}':v for k,v in raw_parity.items()},**matching}
 for key in ('parity_error','center_condition_error','boundary_amplitude','phase_anchor_imag_abs','phase_anchor_real','max_abs_p','precanonical_scale'):
  diag[key]=float(canon[key])
 return canon,diag

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--candidate-id',required=True,type=int);args=ap.parse_args()
 candidate=candidates().set_index('candidate_id').loc[args.candidate_id]
 M,a=float(candidate.Mach),float(candidate.alpha)
 dest=NEW_MODES/f'C30J42_A_candidate_{args.candidate_id:02d}.npz'
 status=CLASSICAL/'diagnostics'/f'C30J42_A_candidate_{args.candidate_id:02d}.json'
 require(not dest.exists() and not status.exists(),'Previous candidate output exists; refusing overwrite')
 spec=pd.read_csv(C11_SPEC)
 require({'branch','Mach','alpha','global_index','cr_final','ci_final'}.issubset(spec.columns),'Expected C11 reference spectral fields missing')
 spec=spec[(spec.branch=='A') & (spec.ci_final>0)].rename(columns={'cr_final':'cr','ci_final':'ci'})
 seeds=candidate_seeds(spec,M,a)
 require(len(seeds)>=6,'Insufficient nearby trusted spectral seeds')
 trials=[];accepted=[]
 for ic,(cr0,ci0,gid,dist) in enumerate(seeds):
  try:
   root,attempts=solve_with_fallbacks(Mach=M,alpha=a,seed_cr=cr0,seed_ci=ci0,config=NUM_CONFIG,base_flow=FLOW)
   entry={'seed_gid':gid,'seed_cr':cr0,'seed_ci':ci0,'grid_distance':dist,'attempts':attempts,'seed_ordinal':ic}
   if root is not None:
    cr,ci=root['cr'],root['ci']
    independent=matching_residual(Mach=M,alpha=a,c=complex(cr,ci),base_flow=FLOW,settings=VERIFY_SETTINGS)
    canon,diag=reconstruct(M,a,cr,ci)
    entry.update(root=root,independent=independent,modal=diag)
    entry['verified']=bool(root['accepted'] and root['residual_norm']<1e-8 and independent['residual_norm']<1e-6
       and diag['complex_gamma_mismatch_at_match']<1e-7
       and diag['raw_preferred_parity']=='odd' and diag['raw_odd_center_error']<2e-2
       and diag['parity_error']<1e-8 and diag['center_condition_error']<1e-8
       and diag['boundary_amplitude']<1e-2 and diag['phase_anchor_imag_abs']<1e-9
       and diag['phase_anchor_real']>0 and np.all(np.isfinite(canon['p'])))
    if entry['verified']:
     accepted.append((entry,canon))
   else: entry['verified']=False
   trials.append(entry)
  except Exception as exc:
   trials.append({'seed_gid':gid,'seed_ordinal':ic,'verified':False,'exception':repr(exc),'traceback':traceback.format_exc()[-3000:]})
  # Two agreeing roots from independent nearby seeds, if possible.
  if len(accepted)>=2 and abs(complex(accepted[0][0]['root']['cr'],accepted[0][0]['root']['ci'])-complex(accepted[-1][0]['root']['cr'],accepted[-1][0]['root']['ci']))<1e-6:
   break
 # Safety: candidates must independently repeat or stay under explicit single-seed flag.
 if not accepted:
  json_write_new(status,{'status':'FAILED','candidate_id':args.candidate_id,'Mach':M,'alpha':a,'trials':trials})
  raise RuntimeError(f'NO VERIFIED ODD BRANCH ROOT for candidate {args.candidate_id}')
 best,canon=min(accepted,key=lambda z:(z[0]['independent']['residual_norm'],z[0]['root']['residual_norm']))
 roots=[complex(x['root']['cr'],x['root']['ci']) for x,_ in accepted]
 if any(abs(z-roots[0])>1e-5 for z in roots):
  json_write_new(status,{'status':'FAILED_AMBIGUOUS','candidate_id':args.candidate_id,'trials':trials})
  raise RuntimeError('Ambiguous accepted roots; manual branch inspection required')
 dest.parent.mkdir(parents=True,exist_ok=True)
 # Exclusive create: numpy.savez does not protect existing files on its own.
 with dest.open('xb') as f:
  np.savez_compressed(f,candidate_id=np.int64(args.candidate_id),branch='A',Mach=M,alpha=a,
    cr=best['root']['cr'],ci=best['root']['ci'],y=canon['y'],p_real=canon['p'].real,
    p_imag=canon['p'].imag,**{key:float(best['modal'][key]) for key in
    ('complex_gamma_mismatch_at_match','raw_odd_center_error','raw_even_center_error',
    'parity_error','center_condition_error','boundary_amplitude','phase_anchor_imag_abs','phase_anchor_real')})
 json_write_new(status,{'status':'VERIFIED_NUMERICAL','candidate_id':args.candidate_id,'Mach':M,'alpha':a,
    'selected':best,'n_verified_seeds':len(accepted),'max_verified_root_spread':float(max(abs(z-roots[0]) for z in roots)),
    'trials':trials,'mode_file':str(dest.relative_to(ROOT))})
 print('CLASSICAL_VERIFIED',args.candidate_id,best['root']['cr'],best['root']['ci'],flush=True)

if __name__=='__main__':main()
