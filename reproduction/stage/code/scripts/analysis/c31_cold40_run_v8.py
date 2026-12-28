#!/usr/bin/env python3
"""C31 V8: reference-blind cold-start 40-point calibrated CPU pilot.

A42/B34 fixed. Three shooting policies share numerical solver, modal QC,
polishing, budget (<=4 initial guesses). Reference is read solely for
post-timing scoring. V8 is NOT the absent historical C9 production policy.
"""
from __future__ import annotations
import argparse, json, math, sys, time, traceback
from pathlib import Path
# Make the project root importable BEFORE importing torch or project modules.
# Python also ships a standard-library module named `code`.
ROOT_EARLY=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT_EARLY))
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
sys.path.insert(0,str(ROOT/'code/src'))
import c31_onepoint_run_v2 as core
from c31_onepoint_common_v2 import (require,dump_new,preflight,sha,BRANCH_PARITY,A_SHA,B_SHA)
from c31_pilot20_preflight_v3 import checked
from classical_solver.riccati_shooting import solve_once,matching_residual
from code.scripts.classical.c11a_produce_pressure_modes import SETTINGS as C11_SETTINGS
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import NUM_CONFIG

OUT=ROOT/'results/analysis/C31_cold40_v8'
SAMPLE_SHA='d37909b773fac1e5fbf23a6942c5a2d038eee5a568250f3c79f0777132a209b8'
MAX_STARTS=4
MATCH_TOL=1e-7


def deterministic_seeds(branch,alpha):
    """Explicit newly designed heuristics, not C9 historical continuation."""
    if branch=='A':
        return [(.5,.1),(.9*alpha,.05),(.65*alpha,.2),(.35*alpha,.3)]
    return [(.75,.01),(.9,.05),(.68,.001),(.5,.1)]


def draw_seeds(branch,alpha,point_id,predicted):
    standard=deterministic_seeds(branch,alpha)
    rng=np.random.default_rng(20261019+100000*(branch=='B')+9973*int(point_id))
    random=[(float(rng.uniform(-.3,1.3)),float(rng.uniform(.001,.4))) for _ in range(MAX_STARTS)]
    pinn_seed=(float(predicted[0]),float(max(predicted[1],1e-6)))
    return {'deterministic_multistart':standard,
            'PINN_seeded':[pinn_seed]+standard[1:],
            'random_multistart':random}


def evaluate_mode_qc(branch,alpha,modal):
    """A: official A42 boundary policy. B: amplitude diagnostic only.

    Applies to BOTH initial roots and polished roots; independent matching
    remains strict. Domain-convergence study is separate.
    """
    c=modal['canonical'];par=modal['raw_parity']
    checks={
       'matching':float(modal['match']['complex_gamma_mismatch_at_match'])<MATCH_TOL,
       'parity':par['preferred_parity']==BRANCH_PARITY[branch],
       'center':float(c['center_condition_error'])<1e-8,
       'symmetry':float(c['parity_error'])<1e-8,
       'phase':float(c['phase_anchor_imag_abs'])<1e-9 and float(c['phase_anchor_real'])>0,
    }
    bnd=float(c['boundary_amplitude'])
    if branch=='A':
        checks['boundary_A42_official']=bnd<max(.01,1.3*math.exp(-10*float(alpha)))
    return checks


def polish_candidate(branch,M,alpha,cr,ci):
    """Same optional C11-settings linear->log precision polish for all policies.

    Called only after a candidate already exists, but QC (including matching
    or independent residual) rejects it. Never uses C11 target values.
    """
    conf=dict(NUM_CONFIG)
    conf.update(root_tolerance=1e-9,max_nfev=200,
                optimizer_xtol=1e-12,optimizer_ftol=1e-12,optimizer_gtol=1e-12)
    checks_and_solver=[]
    t0=time.perf_counter_ns()
    for mode in ('linear_ci','log_ci'):
        z={'parameterization':mode}
        try:
            root=solve_once(Mach=M,alpha=alpha,seed_cr=float(cr),seed_ci=float(ci),
                            settings=C11_SETTINGS,config=conf,base_flow=core.FLOW,
                            parameterization=mode)
            z['solver']={k:root.get(k) for k in ('cr','ci','accepted','residual_norm',
                'optimizer_nfev','objective_calls','active_lower_ci','active_upper_ci')}
            cr1=float(root['cr']);ci1=float(root['ci'])
            if ci1<=0 or not np.isfinite([cr1,ci1]).all():
                z['reason']='NONPOSITIVE_OR_NONFINITE'
            else:
                v=matching_residual(Mach=M,alpha=alpha,c=complex(cr1,ci1),
                                    base_flow=core.FLOW,settings=core.VERIFY)
                _,md=core.reconstruct(branch,cr1,ci1)
                qc=evaluate_mode_qc(branch,alpha,md)
                checks={'root_accepted':bool(root['accepted'] and root['residual_norm']<1e-8),
                        'independent_L40':bool(v['residual_norm']<1e-6),**qc}
                z['checks']=checks
                z['independent_L40']=float(v['residual_norm'])
                z['matching_L15']=float(md['match']['complex_gamma_mismatch_at_match'])
                z['boundary_amplitude_diagnostic']=float(md['canonical']['boundary_amplitude'])
                z['numeric_and_modal_pass']=bool(all(checks.values()))
                if z['numeric_and_modal_pass']:
                    z['elapsed_s']=float((time.perf_counter_ns()-t0)/1e9)
                    checks_and_solver.append(z)
                    return dict(success=True,cr=cr1,ci=ci1,
                                root_residual=float(root['residual_norm']),
                                independent_residual=z['independent_L40'],
                                qc=checks,matching=z['matching_L15'],
                                boundary_amplitude_diagnostic=z['boundary_amplitude_diagnostic'],
                                objective_calls_total=sum(int(w.get('solver',{}).get('objective_calls') or 0)
                                    for w in checks_and_solver),
                                polish_attempts=checks_and_solver,
                                polish_time_s=z['elapsed_s'])
        except Exception as exc:
            z['exception']=repr(exc)
            z['traceback']=traceback.format_exc()[-900:]
        z['elapsed_s']=float((time.perf_counter_ns()-t0)/1e9)
        checks_and_solver.append(z)
    return dict(success=False,reason='POLISH_FAILED',
                objective_calls_total=sum(int(w.get('solver',{}).get('objective_calls') or 0)
                    for w in checks_and_solver),
                polish_attempts=checks_and_solver,
                polish_time_s=float((time.perf_counter_ns()-t0)/1e9))


def attempt_seed(branch,M,alpha,seed_cr,seed_ci):
    """One common path for all shooting policies; first root+QC then polish."""
    start=time.perf_counter_ns()
    r=core.shooting_one(branch,seed_cr,seed_ci)
    r.pop('_p',None) # mode needed only for offline accuracy, after clock stops
    r['v8_original_reason']=r['reason']
    r['v8_refined']=False
    # Reevaluate original QC independent of truth: rectify only recorded mismatch.
    if 'modal_diagnostics' in r and r.get('cr') is not None:
        qc=evaluate_mode_qc(branch,alpha,r['modal_diagnostics'])
        r['v8_qc']=qc
        if bool(all(qc.values())) and float(r.get('independent_residual',math.inf))<1e-6:
            r['success']=True
            r['parity_and_mode_qc']=True
            r['reason']='V8_FIRST_ROOT_ACCEPTED'
        else:
            r['success']=False
    else:
        r['v8_qc']=None
    # Only polish when a positive spectral root exists and a numerical/modal QC failed.
    if (not r['success'] and all(k in r for k in ('cr','ci'))
        and r['ci']>0 and r['reason'] not in ('EXCEPTION','INVALID_SEED_NONPOSITIVE_CI_OR_NONFINITE')):
        polished=polish_candidate(branch,M,alpha,r['cr'],r['ci'])
        r['v8_polish']=polished
        r['v8_refined']=True
        r['objective_calls_total']=int(r.get('objective_calls_total',0))+int(polished['objective_calls_total'])
        if polished['success']:
            r.update(cr=polished['cr'],ci=polished['ci'],
                     root_residual=polished['root_residual'],
                     independent_residual=polished['independent_residual'],
                     v8_qc=polished['qc'],success=True,parity_and_mode_qc=True,reason='V8_POLISHED_ROOT_ACCEPTED')
        else:
            r['reason']='V8_POLISH_FAILED_OR_MODAL_QC'
    r['elapsed_including_polish_s']=float((time.perf_counter_ns()-start)/1e9)
    return r


def run_strategy(branch,M,alpha,seeds,seed_cost_s=0.):
    t0=time.perf_counter_ns()
    trials=[]
    for i,(cr,ci) in enumerate(seeds):
        r=attempt_seed(branch,M,alpha,cr,ci)
        r['start_index']=i
        trials.append(r)
        if r['success']:
            break
    elapsed=(time.perf_counter_ns()-t0)/1e9+float(seed_cost_s)
    best=trials[-1] if trials and trials[-1]['success'] else None
    return {'success_numerical_and_parity':bool(best),
            'n_initializations':len(trials),
            'max_initializations':MAX_STARTS,
            'accepted_cr':best['cr'] if best else None,
            'accepted_ci':best['ci'] if best else None,
            'total_objective_calls':sum(int(t.get('objective_calls_total',0)) for t in trials),
            'end_to_end_time_s':float(elapsed),
            'seed_inference_cost_s':float(seed_cost_s),
            'trials':trials}


def post_time_score(branch,truth,record):
    """All reference comparisons and any extra modal reconstruction OUTSIDE timing.

    Never used to determine stopping or seeds. Recompute mode for scoring only;
    timed path already reconstructed at least once as part of its QC.
    """
    if not record['success_numerical_and_parity']:
        record['accuracy']=None
        record['target_eigenpair_match']=False
        return
    cr=record['accepted_cr'];ci=record['accepted_ci']
    p,_=core.reconstruct(branch,cr,ci)
    accuracy=core.calc_metrics(cr,ci,p,truth)
    record['accuracy']=accuracy
    record['target_eigenpair_match']=bool(
        abs(complex(cr,ci)-complex(truth['cr'],truth['ci']))<1e-5
        and accuracy['modal_phase_rel_l2']<.07)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sample-id',type=int)
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--pinn-reps',type=int,default=12)
    args=ap.parse_args()
    require(args.preflight or args.sample_id is not None,'Provide --sample-id or --preflight')
    require(args.sample_id is None or 0<=args.sample_id<40,'Bad sample index')
    require(3<=args.pinn_reps<=100,'Bad reps')
    pts,meta=checked()
    require(meta['sample_sha256']==SAMPLE_SHA,'Frozen C31 geometry has changed')
    for branch in ('A','B'):
        expected=A_SHA if branch=='A' else B_SHA
        require(preflight(branch)['checkpoint_sha256']==expected,'Frozen checkpoint SHA mismatch')
    if args.preflight:
        print('C31 V8 PREFLIGHT PASS | 40 immutable C11 pilot points | no C9 historical-producer claim')
        print('QC: A42 official exponential boundary; B34 boundary diagnostic only; both matching<1e-7')
        print('Same solver/polish paths and 4 starts per shooting policy; reference scoring AFTER timing')
        return
    row=pts.iloc[args.sample_id]
    require(int(row.sample_id)==args.sample_id,'Sample order changed')
    br=str(row.branch);M=float(row.Mach);a=float(row.alpha)
    dest=OUT/'pointwise'/f'C31V8_{args.sample_id:03d}_{br}.json'
    require(not dest.exists(),f'Refusing to overwrite {dest}')
    seed=12345 if br=='A' else 34567
    torch.set_num_threads(1)
    core.MACH=M;core.ALPHA=a
    # Do not load truth before shooting; it is loaded only in post-processing.
    model=core.load_model(br,seed)
    for _ in range(3):core.predict_full(model,br)
    spect=[];full=[]
    for _ in range(args.pinn_reps):
        t=time.perf_counter_ns();s_cr,s_ci=core.predict_spectrum(model,br)
        spect.append((time.perf_counter_ns()-t)/1e9)
        t=time.perf_counter_ns();f_cr,f_ci,f_p=core.predict_full(model,br)
        full.append((time.perf_counter_ns()-t)/1e9)
    t=time.perf_counter_ns()
    pred_cr,pred_ci,ci_raw=core.predict_spectrum(model,br,return_raw=True)
    inference_seed_s=(time.perf_counter_ns()-t)/1e9
    policies=draw_seeds(br,a,args.sample_id,(pred_cr,pred_ci))
    order=['deterministic_multistart','PINN_seeded','random_multistart']
    rotated=order[args.sample_id%3:]+order[:args.sample_id%3]
    results={}
    for name in rotated:
        results[name]=run_strategy(br,M,a,policies[name],
            seed_cost_s=inference_seed_s if name=='PINN_seeded' else 0.)
    # OFFLINE SCORE ONLY -- no effect on runtime seed choice/stopping.
    truth=core.get_reference(br)
    pure=dict(spectral_time_p50_s=float(np.median(spect)),
              spectral_time_p95_s=float(np.quantile(spect,.95)),
              full_time_p50_s=float(np.median(full)),
              full_time_p95_s=float(np.quantile(full,.95)),
              cr=f_cr,ci=f_ci,ci_raw=ci_raw,ci_clipped=bool(br=='B' and ci_raw<0),
              accuracy=core.calc_metrics(f_cr,f_ci,f_p,truth))
    for name in order:
        post_time_score(br,truth,results[name])
    out={'status':'C31_V8_COLD40_COMPLETED','sample_id':args.sample_id,'branch':br,
         'Mach':M,'alpha':a,'region':str(row.region),'global_index':int(row.global_index),
         'checkpoint_sha256':A_SHA if br=='A' else B_SHA,
         'sample_sha256':meta['sample_sha256'],
         'policy':'New C31 cold-start heuristics; historical C9 producer unavailable',
         'source_scope':'C11 calibration points, not independent heldout',
         'timing':'CPU 1 thread, warm model, reference loaded AFTER all shooting timings',
         'qc':'A42 official bound; B34 boundary diagnostic; match<1e-7; root tolerance 1e-9',
         'methods':{'PINN':pure,**results}}
    dump_new(dest,out)
    print('C31V8_DONE',args.sample_id,br,'correct',
        {k:(v['target_eigenpair_match'],round(v['end_to_end_time_s'],3))
         for k,v in results.items()},flush=True)

if __name__=='__main__':main()
