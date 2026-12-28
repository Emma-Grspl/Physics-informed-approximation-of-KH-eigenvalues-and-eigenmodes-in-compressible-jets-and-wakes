#!/usr/bin/env python3
"""Classical-only alpha continuation for precisely four fixed A42 test IDs.
Use original trusted C11 odd-root seeds, no PINN prediction or labels at target.
Exact original numerical acceptance thresholds, root agreement and mode gauge.
"""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code/scripts/analysis'))
from a42test_common_v1 import table, frozen, sha, C11_INDEX, require, atomic_json_new
from a42test_rescue_common_v2 import RESCUE_CLASSICAL, FAILED_IDS, ORIGINAL_CLASSICAL
from classical_solver.riccati_shooting import solve_with_fallbacks, matching_residual
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import reconstruct, NUM_CONFIG, VERIFY_SETTINGS, FLOW

STEP = 0.025
MIN_STEP = 0.0015625
ALPHA0 = 0.05

def attempt(M,a,cr,ci):
    root, attempts = solve_with_fallbacks(Mach=M,alpha=a,seed_cr=cr,seed_ci=ci,
                                          config=NUM_CONFIG,base_flow=FLOW)
    return root, {'n_attempts':len(attempts),
                  'root_residual':float(root['residual_norm']) if root is not None else None,
                  'settings':root['settings_name'] if root is not None else None}

def walk(M,a_target,entry):
    """Follow one independent C11 starting root with adaptive alpha steps."""
    a=ALPHA0
    cr=float(entry.cr);ci=float(entry.ci)
    path=[]
    root,meta=attempt(M,a,cr,ci)
    path.append({'alpha':a,'source':'C11_from_distinct_M',**meta})
    if root is None:
        return None, path, 'target-M start did not converge'
    cr=float(root['cr']);ci=float(root['ci']);step=STEP
    while a < a_target - 1e-12:
        nxt=min(a+step,a_target)
        root,meta=attempt(M,nxt,cr,ci)
        path.append({'alpha':float(nxt),'attempted_from':float(a),**meta})
        if root is None:
            step=step/2
            if step < MIN_STEP:
                return None,path,'alpha step below minimum after failed solve'
            continue
        cr=float(root['cr']);ci=float(root['ci']);a=float(nxt)
        # After a successful half-step, slowly increase the step again.
        step=min(STEP,step*1.5)
    return root,path,None

def verify_final(M,a,root):
    cr=float(root['cr']);ci=float(root['ci'])
    independent=matching_residual(Mach=M,alpha=a,c=complex(cr,ci),
                                   base_flow=FLOW,settings=VERIFY_SETTINGS)
    canon,modal=reconstruct(M,a,cr,ci)
    tests={
       'root':bool(root['accepted'] and root['residual_norm']<1e-8),
       'ci_positive':ci>0,
       'independent':independent['residual_norm']<1e-6,
       'matching':modal['complex_gamma_mismatch_at_match']<1e-7,
       'odd':modal['raw_preferred_parity']=='odd' and modal['raw_odd_center_error']<0.02,
       'center_parity':modal['parity_error']<1e-8 and modal['center_condition_error']<1e-8,
       'boundary':modal['boundary_amplitude']<max(.01,1.3*np.exp(-10.0*a)),
       'phase':modal['phase_anchor_imag_abs']<1e-9 and modal['phase_anchor_real']>0,
       'finite':bool(np.isfinite(canon['p']).all()),
       'shape':len(canon['y'])==751 and len(canon['p'])==751,
    }
    tests={k:bool(v) for k,v in tests.items()}
    return {'root':root,'independent':independent,'modal':modal,'tests':tests,
            'verified':all(tests.values())},canon

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task-id',required=True,type=int)
    args=ap.parse_args()
    i=args.task_id
    require(i in FAILED_IDS,'Only four original failed IDs may be recomputed')
    frozen()
    d=table().set_index('test_id')
    row=d.loc[i];M=float(row.Mach);a=float(row.alpha)
    require(a>ALPHA0,'Continuation requires alpha > 0.05')
    old=ORIGINAL_CLASSICAL/'diagnostics'/f'A42TEST_{i:03d}.json'
    require(old.exists(),'Old failed diagnostic is missing')
    rec=json.loads(old.read_text())
    require(rec.get('status')=='INSUFFICIENT_REPEATED_CONVERGENCE',
            'Original status unexpectedly changed')
    out=RESCUE_CLASSICAL/'modes'/f'A42TEST_{i:03d}.npz'
    diag=RESCUE_CLASSICAL/'diagnostics'/f'A42TEST_{i:03d}.json'
    require(not out.exists() and not diag.exists(),'V2 result already exists; refusing overwrite')
    idx=pd.read_csv(C11_INDEX)
    idx=idx[(idx.branch=='A')&(idx.ci>0)&(abs(idx.alpha-ALPHA0)<1e-12)].copy()
    require(len(idx)>=6,'Too few original C11 alpha=.05 seeds')
    idx['M_distance']=(idx.Mach-M).abs()
    idx=idx.sort_values(['M_distance','global_index']).head(8)
    accepted=[];trials=[]
    for r in idx.itertuples(index=False):
        record={'seed_gid':int(r.global_index),'seed_Mach':float(r.Mach),
                'seed_alpha':float(r.alpha),'seed_cr':float(r.cr),'seed_ci':float(r.ci)}
        try:
            root,path,error=walk(M,a,r)
            record['continuation']=path
            record['progress_alpha']=max([x['alpha'] for x in path if x.get('root_residual') is not None],default=ALPHA0)
            record['error']=error
            if root is not None:
                final,canon=verify_final(M,a,root)
                record['selected']=final
                record['verified']=bool(final['verified'])
                if final['verified']:accepted.append((record,canon))
            else:record['verified']=False
        except Exception as exc:
            record.update(verified=False,error=repr(exc),traceback=traceback.format_exc()[-2500:])
        trials.append(record)
        if len(accepted)>=2:
            z=[complex(x[0]['selected']['root']['cr'],x[0]['selected']['root']['ci']) for x in accepted]
            if max(abs(v-z[0]) for v in z)>1e-6:
                atomic_json_new(diag,{'status':'AMBIGUOUS_ROOT','test_id':i,'Mach':M,'alpha':a,'trials':trials,
                                      'method':'V2_ALPHA_CONTINUATION'})
                raise RuntimeError(f'V2 roots do not agree for test {i}')
            break
    if len(accepted)<2:
        atomic_json_new(diag,{'status':'INSUFFICIENT_REPEATED_CONVERGENCE_V2','test_id':i,
                              'Mach':M,'alpha':a,'trials':trials,'method':'V2_ALPHA_CONTINUATION'})
        raise RuntimeError(f'V2 continuation did not verify two roots for test {i}')
    best,canon=min(accepted,key=lambda x:(x[0]['selected']['independent']['residual_norm'],
                                             x[0]['selected']['root']['residual_norm']))
    selected=best['selected'];y=np.asarray(canon['y'],np.float64);p=np.asarray(canon['p'],np.complex128)
    require(len(y)==751 and np.max(abs(y-np.linspace(-15,15,751)))<1e-10 and
            np.isfinite(p).all(),'Invalid canonical C11 mode')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f:
        np.savez_compressed(f,test_id=np.int64(i),Mach=M,alpha=a,branch='A',
               cr=np.float64(selected['root']['cr']),ci=np.float64(selected['root']['ci']),
               y=y,p_real=p.real,p_imag=p.imag)
    atomic_json_new(diag,{'status':'VERIFIED_NUMERICAL','test_id':i,'cohort':str(row.cohort),
          'region':str(row.region),'Mach':M,'alpha':a,'selected':selected,
          'n_verified_seeds':len(accepted),'trials':trials,
          'method':'V2_ALPHA_CONTINUATION','source_diagnostic_sha256':sha(old),
          'mode_path':str(out.relative_to(ROOT))})
    print('A42TEST_V2_CLASSICAL_VERIFIED',i,M,a,selected['root']['cr'],selected['root']['ci'],flush=True)
if __name__=='__main__':main()
