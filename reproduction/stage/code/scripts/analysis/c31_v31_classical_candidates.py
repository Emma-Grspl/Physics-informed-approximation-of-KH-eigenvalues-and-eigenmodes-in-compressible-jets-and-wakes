#!/usr/bin/env python3
"""New-coordinate C31 V31 classical reference CANDIDATES, reference-only inputs.

NO PINN checkpoints, outputs or V19 eigenvalues are read in this file.
Results are provisional until independently reviewed and fully QC-certified.
"""
import argparse, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
from classical_solver.riccati_shooting import (solve_with_fallbacks,matching_residual,SolverSettings)
from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
from classical_solver.mode_symmetry import symmetrize_mode_from_positive_half,classify_pressure_parity_from_center
from base_flows.profiles import BickleyJet
from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,SETTINGS,OUTPUT_DY,METHOD
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import NUM_CONFIG
from code.scripts.analysis.c31_v31_final import BASE,check_geo,jwrite_new,preflight,hashfile

REF_SOURCE=ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv'
FLOW=BickleyJet()
VERIFY=SolverSettings('C31_V31_STRICT_L40',40.,1.,.2,1e-11,1e-13)
PARITY={'A':'odd','B':'even'}
N_PER_CHUNK=20


def classical_seeds(branch,m,a,n=8):
 ref=pd.read_csv(REF_SOURCE,usecols=['branch','Mach','alpha','global_index','cr_final','ci_final'])
 z=ref[(ref.branch==branch)&(ref.ci_final>0)].drop_duplicates('global_index').copy()
 coords=z[['Mach','alpha']].to_numpy(float)
 if len(coords)<n:raise RuntimeError('Insufficient C11 reference seed support')
 dist,idx=cKDTree(coords).query([m,a],k=n)
 return [dict(source_global_index=int(z.iloc[int(i)].global_index),
              cr=float(z.iloc[int(i)].cr_final),ci=float(z.iloc[int(i)].ci_final)) for i in np.atleast_1d(idx)]


def independent_modal_qc(branch,m,a,cr,ci):
 c=complex(cr,ci)
 verify=matching_residual(Mach=m,alpha=a,c=c,base_flow=FLOW,settings=VERIFY)
 if float(verify['residual_norm'])>=1e-6:
  return None,{'reason':'L40_INDEPENDENT_RESIDUAL','residual':float(verify['residual_norm'])}
 kw=dict(Mach=m,alpha=a,c=c,settings=SETTINGS,output_dy=OUTPUT_DY,method=METHOD,base_flow=FLOW)
 left=integrate_branch(side='left',**kw)
 right=integrate_branch(side='right',**kw)
 raw,match=reconstruct_mode(left,right)
 parity=classify_pressure_parity_from_center(raw)
 canon=canonicalize(symmetrize_mode_from_positive_half(raw,parity=PARITY[branch]),PARITY[branch])
 p=np.asarray(canon['p'],dtype=np.complex128)
 y=np.asarray(canon['y'],dtype=np.float64)
 j=int(np.argmin(abs(y-1.0)))
 checks={
 'match':float(match['complex_gamma_mismatch_at_match'])<1e-7,
 'parity':parity['preferred_parity']==PARITY[branch],
 'center':float(canon['center_condition_error'])<1e-8,
 'symmetry':float(canon['parity_error'])<1e-8,
 'phase':float(canon['phase_anchor_imag_abs'])<1e-9 and float(canon['phase_anchor_real'])>0,
 'grid':len(y)==751 and abs(y[j]-1)<1e-12,
 'finite':np.isfinite(p).all() and abs(p[j])>1e-12
 }
 diagnostics={'checks':checks,'L40_independent_residual':float(verify['residual_norm']),
              'boundary_amplitude':float(canon['boundary_amplitude']),
              'canonical_mode_source':'C11 pressure mode reconstruction: y=1 gauge',
              'wave_decay_warning':'Do not reject solely for large p(15) when alpha is small'}
 if not all(checks.values()):return None,diagnostics
 half=p[y>=0]/p[j]
 if half.shape!=(376,):return None,{'reason':'HALF_GRID_MISMATCH',**diagnostics}
 return half,diagnostics


def solve_point(r):
 sid=int(r['sample_id']);branch=r['branch'];m=float(r['Mach']);a=float(r['alpha'])
 attempts=[];accepted=[]
 for seed in classical_seeds(branch,m,a,8):
  entry={'source_global_index':seed['source_global_index'],'seed_cr':seed['cr'],'seed_ci':seed['ci']}
  try:
   root,trace=solve_with_fallbacks(Mach=m,alpha=a,seed_cr=seed['cr'],seed_ci=seed['ci'],config=NUM_CONFIG,base_flow=FLOW)
   entry['n_solver_attempts']=len(trace)
   if root is None:
    entry['reason']='NO_ACCEPTED_ROOT'
   else:
    entry['root_residual']=float(root['residual_norm'])
    entry.update(cr=float(root['cr']),ci=float(root['ci']))
    if bool(root['accepted']) and entry['ci']>0 and entry['root_residual']<1e-8:
     entry['accepted_root']=True;accepted.append(entry.copy())
    else:entry['reason']='ROOT_QC_FAILED'
  except Exception as exc:entry.update(reason='EXCEPTION',exception=repr(exc),traceback=traceback.format_exc()[-800:])
  attempts.append(entry)
  if len(accepted)>=2:
   for i in range(len(accepted)):
    for j in range(i+1,len(accepted)):
     u=accepted[i];v=accepted[j]
     if abs(complex(u['cr'],u['ci'])-complex(v['cr'],v['ci']))<1e-5:
      try:
       p,qc=independent_modal_qc(branch,m,a,u['cr'],u['ci'])
       if p is not None:
        return {'sample_id':sid,'branch':branch,'Mach':m,'alpha':a,'status':'CLASSICAL_CANDIDATE_QC_PASS',
                'cr_ref_candidate':u['cr'],'ci_ref_candidate':u['ci'],'root_convergent_n_seeds':2,
                'source_C11_ids':[u['source_global_index'],v['source_global_index']],
                'diagnostics':qc,'attempts':attempts},p
      except Exception as exc:
       attempts.append({'reason':'MODAL_EXCEPTION','exception':repr(exc),'traceback':traceback.format_exc()[-800:]})
 return {'sample_id':sid,'branch':branch,'Mach':m,'alpha':a,
         'status':'UNCERTIFIED_REFERENCE','reason':'NO_CONVERGENT_INDEPENDENT_MODAL_PAIR',
         'attempts':attempts},None


def run_chunk(chunk,pilot=False):
 preflight();rows,_=check_geo()
 if pilot:
  require_chunk=[0,100] # First point A and first point B, separate from full-array outputs
  if chunk not in require_chunk:raise RuntimeError('Pilot accepts chunk 0 and 100')
 idx=chunk*N_PER_CHUNK
 if not(0<=idx<4000):raise RuntimeError('Invalid chunk index')
 subset=rows[idx:idx+(1 if pilot else N_PER_CHUNK)]
 dest=BASE/('CLASSICAL_PILOT' if pilot else 'CLASSICAL_RAW')
 dest.mkdir(parents=True,exist_ok=True)
 pjson=dest/f'chunk_{chunk:03d}.json';pnpz=dest/f'chunk_{chunk:03d}.npz'
 if pjson.exists() or pnpz.exists():raise RuntimeError('Output exists, refusing overwrite')
 reports=[];arrays=[];ids=[]
 for r in subset:
  report,mode=solve_point(r)
  reports.append(report)
  if mode is not None:ids.append(int(r['sample_id']));arrays.append(mode)
  print('V31_CLASSICAL',r['sample_id'],report['status'],flush=True)
 # Atomic in-dir staging, avoids misleading completed JSON after an interrupt.
 import os
 tmp=pnpz.with_name(pnpz.stem+'.partial.npz')
 np.savez_compressed(tmp,sample_id=np.asarray(ids,dtype=int),y=np.linspace(0.,15.,376),
                     p_real=np.asarray([m.real for m in arrays],dtype=float).reshape(-1,376),
                     p_imag=np.asarray([m.imag for m in arrays],dtype=float).reshape(-1,376))
 os.rename(tmp,pnpz)
 jwrite_new(pjson,{'campaign':'C31_V31_FINAL_INDEPENDENT_V1','chunk':chunk,'pilot':pilot,
                   'n_total':len(reports),'n_candidates':len(ids),'pointwise':reports,
                   'npz_sha256':hashfile(pnpz),'reference_source':'C11 classical roots only; no PINN inference or V19 labels'})
 print('V31_CLASSICAL_CHUNK_COMPLETE',chunk,len(ids),'/',len(reports),flush=True)
 if pilot and len(ids)!=len(reports):
  raise RuntimeError('Pilot classical candidate QC failed: full production array must NOT start')


def status():
 preflight();rows,_=check_geo();base=BASE/'CLASSICAL_RAW'
 files=sorted(base.glob('chunk_*.json')) if base.exists() else []
 n=sum(len(json.loads(p.read_text())['pointwise']) for p in files)
 accepted=sum(json.loads(p.read_text())['n_candidates'] for p in files)
 print('V31 CLASSICAL PROVISIONAL:',len(files),'/200 chunks;',n,'/4000 points;',accepted,'QC candidates')
 print('REQUIRE: independent reference certification before any acceptance claim')

if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--chunk',type=int);g.add_argument('--status',action='store_true')
 p.add_argument('--pilot',action='store_true');a=p.parse_args()
 try:
  if a.chunk is not None:run_chunk(a.chunk,pilot=a.pilot)
  else:status()
 except Exception as exc:
  print('V31 CLASSICAL STOP',repr(exc),file=sys.stderr);raise SystemExit(2)
