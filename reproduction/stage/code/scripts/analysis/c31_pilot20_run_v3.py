#!/usr/bin/env python3
"""40 independent CPU worker jobs; each compares 4 methods at one C11 calibration point.

No truth used in runtime seed selection OR early stopping. Not final 2000-point test.
"""
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import c31_onepoint_run_v2 as legacy
from c31_onepoint_common_v2 import require,dump_new,BRANCH_PARITY
from c31_pilot20_preflight_v3 import checked,OUT


def clamp(x):return float(np.clip(x,-.25,1.25))

def deterministic_seeds(M,alpha):
    """Non-reference-informed static multistart, not the historical C11 strategy."""
    return [(.5,.1),(clamp(.35*alpha),.2),(clamp(.9*alpha),.05),(clamp(.65*alpha),.3)]

def strategies(branch,M,alpha,pinn_seed,point_id):
    standard=deterministic_seeds(M,alpha)
    rng=np.random.default_rng(20261016+100000*(branch=='B')+9973*point_id)
    random=[(float(rng.uniform(-.3,1.3)),float(rng.uniform(.001,.4))) for _ in range(4)]
    # B34 projection remains exactly max(0,raw). The lower bound is ONLY for
    # the numerical solver's strictly positive initialization, never for PINN scoring.
    pinn_solver=(float(pinn_seed[0]),float(max(1e-6,pinn_seed[1])))
    return {'deterministic_multistart':standard,
            'PINN_seeded':[pinn_solver]+standard[1:],
            'random_multistart':random}

def run_strategy(name,branch,seeds,truth,seed_cost_s=0):
    attempts=[]
    t0=time.perf_counter_ns()
    for i,(cr0,ci0) in enumerate(seeds):
        r=legacy.shooting_one(branch,cr0,ci0)
        mode=r.pop('_p',None)
        r['start_index']=i
        if r['success']:
            require(mode is not None,'Successful shooting lacks mode')
            r['accuracy']=legacy.calc_metrics(r['cr'],r['ci'],mode,truth)
            r['target_eigenpair_match']=bool(
                abs(complex(r['cr'],r['ci'])-complex(truth['cr'],truth['ci']))<1e-5
                and r['accuracy']['modal_phase_rel_l2']<.07)
        else:
            r['target_eigenpair_match']=False
        attempts.append(r)
        # Stopping uses NUMERICAL + PARITY QC only, never reference truth.
        if r['success']:break
    # Time spent constructing seeds is negligible, but included as fixed overhead.
    elapsed=float((time.perf_counter_ns()-t0)/1e9)+float(seed_cost_s)
    success=bool(attempts and attempts[-1]['success'])
    return dict(method=name,success_numerical_and_parity=success,
                target_eigenpair_match=bool(success and attempts[-1]['target_eigenpair_match']),
                first_accepted_is_wrong_target=bool(success and not attempts[-1]['target_eigenpair_match']),
                n_initializations=len(attempts),max_initializations=4,
                root_objective_calls=sum(r.get('objective_calls_total',0) for r in attempts),
                end_to_end_time_s=elapsed,seed_inference_cost_s=float(seed_cost_s),trials=attempts)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sample-id',type=int,required=True)
    ap.add_argument('--pinn-reps',type=int,default=12)
    args=ap.parse_args()
    require(0<=args.sample_id<40 and 3<=args.pinn_reps<=100,'Unsafe arguments')
    pts,meta=checked()
    r=pts.iloc[args.sample_id]
    branch=str(r.branch); M=float(r.Mach);alpha=float(r.alpha)
    dest=OUT/'pointwise'/f'C31V3_{args.sample_id:03d}_{branch}.json'
    require(not dest.exists(),f'Refusing output overwrite {dest}')
    # The reference must never be used in generation or selection of initial guesses.
    # Set legacy-module single-point globals explicitly, no shared process or concurrency.
    legacy.MACH=M;legacy.ALPHA=alpha
    torch.set_num_threads(1)
    seed=12345 if branch=='A' else 34567
    ck=legacy.preflight(branch)
    model=legacy.load_model(branch,seed)
    truth=legacy.get_reference(branch)
    for _ in range(3):legacy.predict_full(model,branch)
    t_spec=[];t_full=[]
    for _ in range(args.pinn_reps):
        t0=time.perf_counter_ns();cr,ci=legacy.predict_spectrum(model,branch);t_spec.append((time.perf_counter_ns()-t0)/1e9)
        t0=time.perf_counter_ns();cr,ci,p=legacy.predict_full(model,branch);t_full.append((time.perf_counter_ns()-t0)/1e9)
    cr,ci,raw=legacy.predict_spectrum(model,branch,return_raw=True)
    pure=dict(method='PINN',spectral_time_median_s=float(np.median(t_spec)),
              spectral_time_p95_s=float(np.quantile(t_spec,.95)),
              full_time_median_s=float(np.median(t_full)),
              full_time_p95_s=float(np.quantile(t_full,.95)),
              n_repetitions=args.pinn_reps,cr=cr,ci=ci,ci_raw=raw,
              ci_clipped=bool(branch=='B' and raw<0),
              accuracy=legacy.calc_metrics(cr,ci,p,truth))
    t0=time.perf_counter_ns();pin_cr,pin_ci=legacy.predict_spectrum(model,branch)
    pinn_seed_cost=float((time.perf_counter_ns()-t0)/1e9)
    t0=time.perf_counter_ns();policies=strategies(branch,M,alpha,(pin_cr,pin_ci),args.sample_id)
    seed_prep_s=float((time.perf_counter_ns()-t0)/1e9)
    # Rotate algorithm order to moderate time-of-run hardware load bias.
    names=['deterministic_multistart','PINN_seeded','random_multistart']
    order=names[args.sample_id%3:]+names[:args.sample_id%3]
    results={}
    for name in order:
        results[name]=run_strategy(name,branch,policies[name],truth,
                                   (pinn_seed_cost if name=='PINN_seeded' else 0)+seed_prep_s/3)
    out={'status':'C31_V3_PILOT20_COMPLETED','sample_id':args.sample_id,'branch':branch,
         'seed':seed,'Mach':M,'alpha':alpha,'region':str(r.region),
         'global_index':int(r.global_index),'point_manifest_sha256':meta['sample_sha256'],
         'checkpoint_sha256':ck['checkpoint_sha256'],
         'reference':'C11: scoring only, NEVER used in initial guesses or stopping',
         'scientific_scope':'calibration on historical C11 locations, not an independent heldout test',
         'timing':'CPU 1 thread, warm model, solver+mode+QC, no training, no checkpoint load',
         'methodology':{'max_starts_per_policy':4,'fallback_solver':'same unchanged C30J42 NUM_CONFIG',
                        'success_stop':'first numerical+parity+modal QC success independent of truth',
                        'B_positive_solver_seed_floor':1e-6,
                        'B_PINN_output':'ci_final=max(0,ci_raw), unchanged mode',
                        'classical_deterministic':'static prescribed multistart; not historical C11 continuation',
                        'rotated_execution_order':order},
         'methods':{'PINN':pure,**results}}
    dump_new(dest,out)
    print('C31V3_DONE',args.sample_id,branch,M,alpha)
    for method in names:
        z=results[method];print(method,'correct',z['target_eigenpair_match'],'numerical',z['success_numerical_and_parity'],
                'nstarts',z['n_initializations'],'time',z['end_to_end_time_s'],'calls',z['root_objective_calls'])
if __name__=='__main__':main()
