#!/usr/bin/env python3
"""V2 ONE fixed point; four paths, CPU-only paired benchmark. No training or existing-source modifications.

C11 reference read exclusively before/after timing for scoring, NEVER for timed seeds.
Three shooting strategies use the same root solver and acceptance criteria.
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_onepoint_common_v2 import (OUTROOT,C11_INDEX,C11_MODES,MACH,ALPHA,BRANCH_PARITY,
 checkpoint_path,preflight,require,dump_new)
from classical_solver.riccati_shooting import solve_with_fallbacks, matching_residual, SolverSettings
from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
from classical_solver.mode_symmetry import symmetrize_mode_from_positive_half, classify_pressure_parity_from_center
from base_flows.profiles import BickleyJet
from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,SETTINGS,OUTPUT_DY,METHOD
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import NUM_CONFIG

FLOW=BickleyJet()
VERIFY=SolverSettings('C31_independent_L40',40.,1.,0.2,1e-11,1e-13)
Y = np.linspace(0,15,376,dtype=np.float64)


def get_reference(branch):
    """Offline fixed reference for SCORING ONLY, never passed into run_shooting."""
    d=pd.read_csv(C11_INDEX)
    q=d[(d.branch==branch)&((d.Mach-MACH).abs()<1e-10)&((d.alpha-ALPHA).abs()<1e-10)]
    require(len(q)==1,'C11 reference index mismatch')
    r=q.iloc[0]
    with np.load(C11_MODES/str(r.slice_file),allow_pickle=False) as z:
        ids=np.asarray(z['global_index']).reshape(-1)
        ix=np.flatnonzero(ids==int(r.global_index))
        require(len(ix)==1,'C11 modal index mismatch')
        i=int(ix[0]);yg=np.asarray(z['y'],dtype=float)
        pr=np.asarray(z['p_real']);pi=np.asarray(z['p_imag'])
        P=pr[i]+1j*pi[i]
    require(len(P)==751 and np.max(abs(yg-np.linspace(-15,15,751)))<1e-10,'C11 grid mismatch')
    P=P[yg>=0]
    require(len(P)==len(Y) and abs(P[25])>1e-12,'C11 gauge missing')
    P=P/P[25]
    return {'cr':float(r.cr),'ci':float(r.ci),'p':P,
            'global_index':int(r.global_index),'slice_file':str(r.slice_file)}


def load_model(branch,seed):
    checkpoint=checkpoint_path(branch,seed)
    ck=torch.load(checkpoint,map_location='cpu')
    require(ck['branch']==branch,'Wrong branch in checkpoint')
    if branch=='A':
        from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
        require(ck['model_class']=='GlobalKHPINNACoreFactorSpectralV1' and ck['budget']==42,'Wrong A42 model')
        model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.0,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998)
    else:
        from code.models.global_kh_pinn import GlobalKHPINN
        require(ck['budget']==34 and ck['seed']==34567 and ck['steps']==10000,'Wrong B34 checkpoint')
        model=GlobalKHPINN(branch='B',**ck['config'])
    model=model.to(device='cpu',dtype=torch.float64)
    model.load_state_dict(ck['model'],strict=True)
    return model.eval()


def predict_spectrum(model,branch,return_raw=False):
    t=torch.tensor([[MACH]],dtype=torch.float64)
    a=torch.tensor([[ALPHA]],dtype=torch.float64)
    with torch.inference_mode():
        cr,ci=model.eigenvalue(t,a)
    cr_out=float(cr.item())
    ci_raw=float(ci.item())
    # Exact frozen C26 postprocessing; the torch model is never modified.
    ci_out=max(0.0,ci_raw) if branch=='B' else ci_raw
    return (cr_out,ci_out,ci_raw) if return_raw else (cr_out,ci_out)


def predict_full(model,branch):
    y=torch.tensor(Y[:,None],dtype=torch.float64)
    m=torch.full_like(y,MACH)
    a=torch.full_like(y,ALPHA)
    with torch.inference_mode():
        z=model(m,a,y)
    p=z['pr'].detach().numpy().ravel()+1j*z['pi'].detach().numpy().ravel()
    cr,ci=predict_spectrum(model,branch)
    return cr,ci,p


def calc_metrics(cr,ci,p,truth):
    z=complex(cr,ci);ref=complex(truth['cr'],truth['ci'])
    out={'spectral_rel_error':float(abs(z-ref)/max(abs(ref),1e-15)),
         'cr_abs_error':float(abs(cr-truth['cr'])),
         'ci_abs_error':float(abs(ci-truth['ci'])), 'ci_negative':bool(ci<0)}
    if p is not None:
        p=np.asarray(p,dtype=np.complex128)
        r=truth['p']
        require(p.shape==r.shape and np.isfinite(p).all(),'Bad modal output')
        require(np.linalg.norm(p)>1e-14 and np.linalg.norm(r)>1e-14,'Zero mode')
        ov=np.vdot(r,p)
        phase=np.exp(-1j*np.angle(ov))
        out['modal_phase_rel_l2']=float(np.linalg.norm(phase*p-r)/np.linalg.norm(r))
        out['overlap']=float(abs(ov)/(np.linalg.norm(r)*np.linalg.norm(p)))
    return out


def reconstruct(branch,cr,ci):
    kw=dict(Mach=MACH,alpha=ALPHA,c=complex(cr,ci),settings=SETTINGS,
            output_dy=OUTPUT_DY,method=METHOD,base_flow=FLOW)
    left=integrate_branch(side='left',**kw)
    right=integrate_branch(side='right',**kw)
    raw,match=reconstruct_mode(left,right)
    parity=BRANCH_PARITY[branch]
    raw_parity=classify_pressure_parity_from_center(raw)
    canon=canonicalize(symmetrize_mode_from_positive_half(raw,parity=parity),parity)
    p=np.asarray(canon['p'],dtype=np.complex128)
    y=np.asarray(canon['y'])
    require(np.max(abs(y-np.linspace(-15,15,751)))<1e-10,'Unexpected reconstructed y')
    return p[y>=0]/p[np.argmin(abs(y-1))],dict(match=match,raw_parity=raw_parity,canonical={
        k:float(canon[k]) for k in ('parity_error','center_condition_error','boundary_amplitude','phase_anchor_imag_abs','phase_anchor_real')})


def shooting_one(branch,cr_seed,ci_seed):
    """No access to `truth`; no C11 file read; fixed solver for ALL seed policies."""
    start=time.perf_counter_ns()
    output={'seed_cr':float(cr_seed),'seed_ci':float(ci_seed),'success':False,
            'correct_branch':False,'n_fallback_attempts':0,'stage':'root'}
    try:
        if not np.isfinite([cr_seed,ci_seed]).all() or ci_seed<=0:
            output['reason']='INVALID_SEED_NONPOSITIVE_CI_OR_NONFINITE'
            return output
        root,attempts=solve_with_fallbacks(Mach=MACH,alpha=ALPHA,seed_cr=float(cr_seed),seed_ci=float(ci_seed),
                                           config=NUM_CONFIG,base_flow=FLOW)
        output['n_fallback_attempts']=len(attempts)
        output['root_attempts']=[{'accepted':bool(x.get('accepted',False)),
                                 'residual_norm':float(x['residual_norm']) if x.get('residual_norm') is not None and np.isfinite(x['residual_norm']) else None,
                                 'optimizer_nfev':int(x['optimizer_nfev']) if x.get('optimizer_nfev') is not None else None,
                                 'objective_calls':int(x['objective_calls']) if x.get('objective_calls') is not None else None} for x in attempts]
        output['objective_calls_total']=sum(int(x.get('objective_calls',0)) for x in attempts)
        if root is None:
            output['reason']='NO_ACCEPTED_ROOT'
            return output
        cr,ci=float(root['cr']),float(root['ci'])
        output.update(cr=cr,ci=ci,root_residual=float(root['residual_norm']))
        if not (bool(root['accepted']) and root['residual_norm']<1e-8 and ci>0):
            output['reason']='ROOT_QC_FAILED'
            return output
        ind=matching_residual(Mach=MACH,alpha=ALPHA,c=complex(cr,ci),base_flow=FLOW,settings=VERIFY)
        output['independent_residual']=float(ind['residual_norm'])
        if ind['residual_norm']>=1e-6:
            output['reason']='INDEPENDENT_QC_FAILED'
            return output
        output['stage']='modal'
        p,diag=reconstruct(branch,cr,ci)
        output['modal_diagnostics']=diag
        canonical=diag['canonical']
        raw=diag['raw_parity']
        checks={'matching':float(diag['match']['complex_gamma_mismatch_at_match'])<1e-7,
                'parity':raw['preferred_parity']==BRANCH_PARITY[branch],
                'center':float(canonical['center_condition_error'])<1e-8,
                'symmetry':float(canonical['parity_error'])<1e-8,
                'phase':float(canonical['phase_anchor_imag_abs'])<1e-9 and float(canonical['phase_anchor_real'])>0,
                'boundary':float(canonical['boundary_amplitude'])<0.01}
        output['qc']=checks
        output['parity_and_mode_qc']=bool(all(checks.values()))
        output['success']=output['parity_and_mode_qc']
        output['reason']='ACCEPTED_NUMERICALLY_AND_PARITY' if output['success'] else 'PARITY_OR_MODAL_QC_FAILED'
        if output['success']:
            # store mode only in-memory, stripped before serialization
            output['_p']=p
        return output
    except Exception as exc:
        output['reason']='EXCEPTION'
        output['exception']=repr(exc)
        output['traceback']=traceback.format_exc()[-1800:]
        return output
    finally:
        output['time_s']=float((time.perf_counter_ns()-start)/1e9)


def run_method(label,branch,seeds,truth,seed_cost_s=0.):
    runs=[]
    for cr,ci in seeds:
        r=shooting_one(branch,cr,ci)
        if r['success']:
            r['accuracy']=calc_metrics(r['cr'],r['ci'],r.pop('_p'),truth)
            # Truth may be used for SCORING only, after the clock has stopped.
            r['target_eigenpair_match']=bool(
                abs(complex(r['cr'],r['ci'])-complex(truth['cr'],truth['ci']))<1e-5
                and r['accuracy']['modal_phase_rel_l2']<0.07)
        else:
            r['target_eigenpair_match']=False
        r['end_to_end_time_s']=r['time_s']+seed_cost_s
        runs.append(r)
    return {'method':label,'n_trials':len(runs),'n_success_numerical':sum(x['success'] for x in runs),
            'n_target_eigenpair_match':sum(x['target_eigenpair_match'] for x in runs),
            'target_eigenpair_fraction':sum(x['target_eigenpair_match'] for x in runs)/len(runs),
            'trials':runs}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--branch',choices=['A','B'],required=True)
    ap.add_argument('--random-trials',type=int,default=4)
    ap.add_argument('--pinn-reps',type=int,default=50)
    args=ap.parse_args()
    require(1<=args.random_trials<=20 and 3<=args.pinn_reps<=1000,'Unsafe trial count')
    seed=12345 if args.branch=='A' else 34567
    meta=preflight(args.branch)
    dest=OUTROOT/f'{args.branch}_seed{seed}_M0600_a0650.json'
    require(not dest.exists(),'Output already exists; no overwrite '+str(dest))
    torch.set_num_threads(1)
    model=load_model(args.branch,seed)
    truth=get_reference(args.branch)
    # Warm-up: model-only, not counted. Strict single-point CPU inference.
    for _ in range(5): predict_full(model,args.branch)
    t_spec=[]; t_full=[]
    for _ in range(args.pinn_reps):
        start=time.perf_counter_ns(); cr,ci=predict_spectrum(model,args.branch);t_spec.append((time.perf_counter_ns()-start)/1e9)
        start=time.perf_counter_ns();cr,ci,p=predict_full(model,args.branch);t_full.append((time.perf_counter_ns()-start)/1e9)
    _, _, ci_raw = predict_spectrum(model,args.branch,return_raw=True)
    pure={'method':'PINN','success':bool(np.isfinite([cr,ci]).all()),
          'ci_raw':ci_raw, 'ci_projected':ci, 'ci_was_clipped':bool(args.branch=='B' and ci_raw < 0),
          'spectrum_time_p50_s':float(np.median(t_spec)),'spectrum_time_p95_s':float(np.quantile(t_spec,.95)),
          'full_time_p50_s':float(np.median(t_full)),'full_time_p95_s':float(np.quantile(t_full,.95)),
          'n_repetitions':args.pinn_reps,'cr':cr,'ci':ci,
          'accuracy':calc_metrics(cr,ci,p,truth)}
    pinn_seed_start=time.perf_counter_ns();seed_cr,seed_ci=predict_spectrum(model,args.branch)
    pinn_seed_cost=(time.perf_counter_ns()-pinn_seed_start)/1e9
    # Fixed, reference-independent initial values. NOT called an existing production policy.
    standard=run_method('deterministic_fixed_seed',args.branch,[(.5,.1)],truth)
    hybrid=run_method('PINN_seeded',args.branch,[(seed_cr,seed_ci)],truth,seed_cost_s=pinn_seed_cost)
    # Four reproducible independent *single-start* root attempts; no cherry-picking best result.
    rng=np.random.default_rng(20261016+(0 if args.branch=='A' else 100000))
    random_seeds=[(float(rng.uniform(-.3,1.3)),float(rng.uniform(.001,.4))) for _ in range(args.random_trials)]
    random=run_method('random_single_seed',args.branch,random_seeds,truth)
    meta.update({'status':'PILOT_COMPLETED','scope':'ONE_POINT_CPU','point_reference':{
        'cr':truth['cr'],'ci':truth['ci'],'global_index':truth['global_index'],
        'slice_file':truth['slice_file']}, 'methodology':{
        'shooting_config':'C30J42 NUM_CONFIG; same for deterministic/PINN-seeded/random',
        'B_projection':'B34 frozen C26 ci_final=max(0,ci_raw), cr identity; model mode output unchanged',
        'B_projected_mode_consistency':'NOT_REVALIDATED_BY_FROZEN_C26',
        'reference_only_for_scoring':True, 'fixed_standard_seed':[.5,.1],
        'random_policy':'uniform cr in [-0.3,1.3], ci in [.001,.4], independent one-shot trials',
        'branch_qc':'parity, independent residual, matching, canonical mode checks',
        'all_shooting_times_include':'root + independent residual + modal reconstruction + QC; unsuccessful attempts included',
        'pinn_seeded_time_includes':'PINN spectrum inference + root + mode + QC',
        'pinn_training_time':'excluded',
        'checkpoint_load_time':'excluded (warm CPU)',
        'note':'Diagnostic pilot only; fixed baseline (.5,.1) is NOT the historical classical strategy, and four random trials do NOT establish matched budgets; no ranking/speedup conclusion'},
         'methods':{'PINN':pure,'deterministic_fixed_seed':standard,'PINN_seeded':hybrid,'random_single_seed':random}})
    dump_new(dest,meta)
    print('C31_ONEPOINT_COMPLETED',args.branch,seed,str(dest),flush=True)
    for name,m in meta['methods'].items():
        print(name,'summary:', {k:v for k,v in m.items() if k not in ('trials','accuracy')},flush=True)
if __name__=='__main__':main()
