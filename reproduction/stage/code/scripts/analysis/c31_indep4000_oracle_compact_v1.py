#!/usr/bin/env python3
"""Distinct out-of-timing C11-neighbor-seeded off-grid reference oracle.

IMPORTANT: This oracle IS ALLOWED to read C11 roots; none is ever available
in the timed cold-start strategies. Repeated convergent seeds are required.
These labels are numerical references, not mathematical ground truth.
"""
from __future__ import annotations
import argparse,sys,traceback,time,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
import torch
import c31_onepoint_run_v2 as core
from c31_onepoint_common_v2 import require
import c31_compact_store_v1 as store
from c31_indep4000_common_v9 import BASE,REFERENCE_SPECTRAL,check_sample
from c31_cold40_run_v8 import attempt_seed


def nearest_C11_roots(branch,M,alpha,n=10):
    """Only for reference generation, NEVER for the benchmark."""
    d=pd.read_csv(REFERENCE_SPECTRAL)
    required={'branch','Mach','alpha','global_index','cr_final','ci_final'}
    require(required.issubset(d.columns),'C11 reference schema mismatch')
    d=d[(d.branch==branch)&(d.ci_final>0)].copy()
    coords=d[['Mach','alpha']].to_numpy(float)
    require(len(coords)>n,'Missing C11 oracle seed support')
    dist,ix=cKDTree(coords).query([M,alpha],k=n)
    seeds=[]
    for k in np.atleast_1d(ix):
        z=d.iloc[int(k)]
        seeds.append({'cr':float(z.cr_final),'ci':float(z.ci_final),
                      'source_C11_global_index':int(z.global_index),
                      'source_Mach':float(z.Mach),'source_alpha':float(z.alpha)})
    return seeds


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sample-id',type=int,required=True)
    args=ap.parse_args();require(0<=args.sample_id<4000,'ID must be 0..3999')
    pts,meta=check_sample();r=pts.iloc[args.sample_id]
    branch=str(r.branch);M=float(r.Mach);a=float(r.alpha)
    out=BASE/'oracle'/'pointwise'/f'C31V9_REF_{args.sample_id:04d}_{branch}.json'
    modefile=BASE/'oracle'/'modes'/f'C31V9_REF_{args.sample_id:04d}_{branch}.npz'
    require(not store.has('oracle',args.sample_id),'Oracle report exists; refusing overwrite')
    core.MACH=M;core.ALPHA=a;torch.set_num_threads(1)
    seeds=nearest_C11_roots(branch,M,a,n=10)
    t0=time.perf_counter_ns();results=[];accepted=[]
    for i,z in enumerate(seeds):
        trial={'ordinal':i,'source_C11_global_index':z['source_C11_global_index'],
               'initial_cr':z['cr'],'initial_ci':z['ci']}
        try:
            q=attempt_seed(branch,M,a,z['cr'],z['ci'])
            trial.update(reason=q.get('reason'),numeric_pass=bool(q['success']),
                         objective_calls_total=int(q.get('objective_calls_total',0)),
                         elapsed_s=float(q.get('elapsed_including_polish_s',0.)))
            if q['success']:
                c=complex(float(q['cr']),float(q['ci']))
                trial.update(cr=c.real,ci=c.imag,root_residual=q.get('root_residual'),
                             independent_L40=q.get('independent_residual'))
                accepted.append((c,trial))
        except Exception as exc:
            trial.update(reason='EXCEPTION',error=repr(exc),traceback=traceback.format_exc()[-1100:])
        results.append(trial)
        # Require two independent C11-neighbor seeds converging to same branch.
        if len(accepted)>=2:
            roots=np.array([v[0] for v in accepted])
            if max(abs(roots-roots[0]))<=1e-5:break
            # Ambiguity: stop, report but DO NOT silently choose a branch.
            if max(abs(roots-roots[0]))>1e-5:break
    elapsed=float((time.perf_counter_ns()-t0)/1e9)
    status='NO_VERIFIED_REFERENCE';selected=None
    if len(accepted)>=2:
        roots=np.array([q[0] for q in accepted])
        if max(abs(roots-roots[0]))<=1e-5:
            status='REPEATED_NUMERICALLY_VERIFIED';selected=min(accepted,key=lambda q:float(q[1].get('independent_L40',1e99)))
        else:status='AMBIGUOUS_MULTIPLE_ROOTS'
    mode_bytes=None
    if selected is not None:
        cr=float(selected[0].real);ci=float(selected[0].imag)
        pvec,diag=core.reconstruct(branch,cr,ci)
        fh=io.BytesIO()
        np.savez_compressed(fh,y=core.Y,p_real=np.asarray(pvec).real,p_imag=np.asarray(pvec).imag)
        mode_bytes=fh.getvalue()
        truth={'cr':cr,'ci':ci,'reference_mode_file':str(modefile.relative_to(ROOT)),
               'independent_L40':selected[1]['independent_L40'],
               'root_residual':selected[1]['root_residual'],
               'n_accepted_independent_C11_seeds':len(accepted),
               'max_converged_seed_root_spread':float(max(abs(np.array([q[0] for q in accepted])-selected[0]))),
               'match_L15':float(diag['match']['complex_gamma_mismatch_at_match'])}
    else:truth=None
    store.put('oracle',{'status':status,'sample_id':int(args.sample_id),'branch':branch,'Mach':M,'alpha':a,
                  'geometry_sha256':meta['sample_sha256'],
                  'reference_is_outside_timing':True,'reference_seed_policy':'Nearest existing C11 ROOTS (NOT used in timed benchmark)',
                  'method':'Two independent classical initial seeds must converge to same eigenpair under V8 numerical/modal QC',
                  'elapsed_cpu_s':elapsed,'attempts':results,'selected':truth},mode_bytes)
    print('C31V9_ORACLE',args.sample_id,branch,status,flush=True)

if __name__=='__main__':main()
