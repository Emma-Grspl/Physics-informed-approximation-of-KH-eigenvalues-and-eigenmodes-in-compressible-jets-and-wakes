#!/usr/bin/env python3
"""V58: PINN-seeded single-start shooting on the frozen V55 4000 TEST points.

This script never loads a PINN or reference c into the optimizer. Only V57 PINN
predictions are used as the initial guess; V55 reference is used after a timed
solve for scoring. Identical frozen shooting policy must be used by V59 random.
No model training, no output overwrites and no V55/V57 mutation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'code/src'))
V55 = ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
V57 = ROOT/'results/analysis/C31_V57_PINN_DIRECT_AB_V1'
OUT = ROOT/'results/analysis/C31_V58_PINN_SEEDED_SHOOTING_V1'
RAW = OUT/'RAW_80'
NCHUNKS=80
PERCHUNK=50
PARITY={'A':'odd','B':'even'}
SOURCE_SHA='2b4ec3f3fa2810b63ec45a414927b773c9113f2a7f055bd60173827c86f93d57'
NUM_CONFIG=dict(root_tolerance=1e-9,ci_upper=.4,cr_global_lower=-.3,
                cr_global_upper=1.3,cr_half_width=.075,ci_factor=30,
                max_nfev=100,method='DOP853')
POLICY='C30J42_NUM_CONFIG_C11_MODAL_L15_VERIFY_L40'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for blob in iter(lambda:f.read(1<<20),b''):
            h.update(blob)
    return h.hexdigest()


def loadcsv(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def need(condition,message):
    if not condition:
        raise RuntimeError('STOP: '+message)


def preflight():
    need(ROOT.name=='Part_III','wrong project root')
    m=json.loads((V55/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())
    need(m['n_total']==4000 and m['final_geometry_sha256']==SOURCE_SHA,
         'V55 geometry does not match fixed V54')
    for name,expected in m['output_sha256'].items():
        need(digest(V55/name)==expected,'V55 checksum changed: '+name)
    ref=loadcsv(V55/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv')
    need(len(ref)==4000 and [int(r['sample_id']) for r in ref]==list(range(4000)),
         'V55 has missing/duplicate IDs')
    pred={}
    run_m={}
    for branch,lo in [('A',0),('B',2000)]:
        path=V57/branch/f'PINN_DIRECT_{branch}_2000.csv'
        sm=V57/branch/'RUN_SUMMARY.json'
        sm_data=json.loads(sm.read_text())
        need(sm_data['branch']==branch and sm_data['n_predicted']==2000 and
             sm_data['source_geometry_sha256']==SOURCE_SHA,
             f'V57 {branch} report mismatch')
        for name,expected in sm_data['artifacts_sha256'].items():
            need(digest(V57/branch/name)==expected, f'V57 {branch} hash changed: {name}')
        rows=loadcsv(path)
        need(len(rows)==2000, f'V57 {branch} point count')
        for j,row in enumerate(rows):
            sid=lo+j
            r=ref[sid]
            need(int(row['sample_id'])==sid and row['branch']==branch and
                 r['branch']==branch and row['status']=='PINN_DIRECT_OK',
                 f'V57 mismatch branch/status id={sid}')
            for key in ('Mach','alpha'):
                need(abs(float(row[key])-float(r[key]))<1e-9,
                     f'V55/V57 coordinate mismatch {sid} {key}')
            for actual,source in [('cr_ref','cr_ref'),('ci_ref','ci_ref')]:
                need(abs(float(row[actual])-float(r[source]))<1e-9,
                     f'V55/V57 reference mismatch {sid} {actual}')
            need(np.isfinite([float(row['cr_pred']),float(row['ci_pred']),
                                  float(row['spectrum_forward_ms'])]).all(),
                 f'bad V57 prediction {sid}')
            need(float(row['spectrum_forward_ms'])>0,f'invalid seed timing {sid}')
            pred[sid]=row
        run_m[branch]=dict(checkpoint_sha256=sm_data['checkpoint_sha256'],
                            pinn_csv_sha256=sm_data['artifacts_sha256'][path.name],
                            timing=sm_data['timing_definition'])
    return ref,pred,m,run_m


def reference_modes():
    modes=[];y=None
    for br,start in [('A',0),('B',2000)]:
        with np.load(V55/f'MODES_{br}_2000_QC_PROVISIONAL.npz',allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],np.arange(start,start+2000)), 'V55 mode IDs changed')
            yb=np.asarray(z['y'],float)
            if y is None:y=yb
            else:need(np.array_equal(y,yb),'different mode grids')
            modes.append(np.asarray(z['p_real']+1j*z['p_imag'],complex))
    need(y.shape==(376,) and abs(y[25]-1)<1e-12, 'wrong canonical half-grid')
    return y,np.vstack(modes)


def physics():
    from classical_solver.riccati_shooting import solve_with_fallbacks,matching_residual,SolverSettings
    from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
    from classical_solver.mode_symmetry import classify_pressure_parity_from_center,symmetrize_mode_from_positive_half
    from base_flows.profiles import BickleyJet
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,SETTINGS,OUTPUT_DY,METHOD
    verify=SolverSettings('C31V58_independent_L40',40.,1.,.2,1e-11,1e-13)
    return dict(solve=solve_with_fallbacks,matching_residual=matching_residual,
        integrate_branch=integrate_branch,reconstruct_mode=reconstruct_mode,
        classify=classify_pressure_parity_from_center,symmetrize=symmetrize_mode_from_positive_half,
        canonicalize=canonicalize,flow=BickleyJet(),settings=SETTINGS,
        output_dy=OUTPUT_DY,method=METHOD,verify=verify)


def shape_errors(pred,ref):
    if pred.shape!=ref.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise RuntimeError('bad modal arrays')
    nr=np.linalg.norm(ref);npred=np.linalg.norm(pred)
    if nr<=1e-14 or npred<=1e-14:raise RuntimeError('zero pressure mode')
    cross=np.vdot(ref,pred)
    phase=np.exp(-1j*np.angle(cross))
    phase_l2=float(np.linalg.norm(phase*pred-ref)/nr)
    scale=np.vdot(pred,ref)/np.vdot(pred,pred)
    shape_l2=float(np.linalg.norm(scale*pred-ref)/nr)
    overlap=float(abs(cross)/(nr*npred))
    return phase_l2,shape_l2,overlap


def shoot(branch,M,a,cr0,ci0,P):
    """Contains NO access to V55 truth and no PINN weights; one fixed seed."""
    tic=time.perf_counter_ns()
    rec=dict(status='UNPROCESSED',numeric_qc=False,seed_cr=cr0,seed_ci=ci0,
             successful_root=False,accepted_target=False)
    mode=None
    try:
        if not np.isfinite([cr0,ci0]).all() or ci0<=0:
            rec.update(status='INVALID_PINN_SEED',reason='NONPOSITIVE_CI_OR_NONFINITE')
            return rec,mode
        root,attempts=P['solve'](Mach=M,alpha=a,seed_cr=cr0,seed_ci=ci0,
                                 config=NUM_CONFIG,base_flow=P['flow'])
        rec['n_fallback_attempts']=len(attempts)
        rec['objective_calls_total']=sum(int(x.get('objective_calls') or 0) for x in attempts)
        rec['root_attempts']=[dict(accepted=bool(x.get('accepted',False)),
                residual_norm=float(x['residual_norm']) if x.get('residual_norm') is not None and
                    math.isfinite(float(x['residual_norm'])) else None,
                objective_calls=int(x.get('objective_calls') or 0),
                optimizer_nfev=int(x.get('optimizer_nfev') or 0)) for x in attempts]
        if root is None:
            rec.update(status='NO_ACCEPTED_ROOT');return rec,mode
        cr,ci=float(root['cr']),float(root['ci'])
        rec.update(cr=cr,ci=ci,root_residual=float(root['residual_norm']),
                   successful_root=bool(root['accepted']))
        if not(root['accepted'] and root['residual_norm']<1e-8 and ci>0):
            rec.update(status='ROOT_QC_FAILED');return rec,mode
        independent=P['matching_residual'](Mach=M,alpha=a,c=complex(cr,ci),
                   base_flow=P['flow'],settings=P['verify'])
        rec['independent_L40_residual']=float(independent['residual_norm'])
        if not(np.isfinite(rec['independent_L40_residual']) and
              rec['independent_L40_residual']<1e-6):
            rec.update(status='INDEPENDENT_L40_QC_FAILED');return rec,mode
        kw=dict(Mach=M,alpha=a,c=complex(cr,ci),settings=P['settings'],
                output_dy=P['output_dy'],method=P['method'],base_flow=P['flow'])
        left=P['integrate_branch'](side='left',**kw)
        right=P['integrate_branch'](side='right',**kw)
        raw,match=P['reconstruct_mode'](left,right)
        parity=P['classify'](raw)
        expected=PARITY[branch]
        can=P['canonicalize'](P['symmetrize'](raw,parity=expected),expected)
        y=np.asarray(can['y'],float);p=np.asarray(can['p'],complex)
        if y.shape!=(751,) or np.max(abs(y-np.linspace(-15,15,751)))>1e-10:
            raise RuntimeError('Unexpected y domain')
        j=np.argmin(abs(y-1.));need(abs(p[j])>1e-12,'no modal phase anchor')
        mode=p[y>=0]/p[j]
        if mode.shape!=(376,) or not np.isfinite(mode).all():
            raise RuntimeError('Bad half-domain mode')
        qc={'matching':float(match['complex_gamma_mismatch_at_match'])<1e-7,
            'parity':parity['preferred_parity']==expected,
            'center':float(can['center_condition_error'])<1e-8,
            'symmetry':float(can['parity_error'])<1e-8,
            'phase':float(can['phase_anchor_imag_abs'])<1e-9 and float(can['phase_anchor_real'])>0,
            'boundary':float(can['boundary_amplitude'])<.01}
        rec['modal_checks']=qc
        if not all(qc.values()):
            rec.update(status='MODAL_QC_FAILED');mode=None;return rec,mode
        rec.update(status='NUMERIC_QC_PASS',numeric_qc=True)
        return rec,mode
    except Exception as exc:
        rec.update(status='EXCEPTION',reason=f'{type(exc).__name__}: {exc}'[:400],
                   traceback_tail=traceback.format_exc()[-650:])
        return rec,None
    finally:
        rec['shooting_root_mode_qc_ms']=(time.perf_counter_ns()-tic)/1e6


def process(ids,write,chunk=None):
    ref,pred,man,models=preflight()
    # Reference modes are read only to score results *after* the timed shooting.
    _,modes=reference_modes()
    P=physics()
    records=[];packed=[];packedids=[]
    for sid in ids:
        a=ref[sid];v=pred[sid]
        branch=a['branch'];m=float(a['Mach']);alpha=float(a['alpha'])
        c0=complex(float(v['cr_pred']),float(v['ci_pred']))
        result,mode=shoot(branch,m,alpha,c0.real,c0.imag,P)
        # *After* timed solver, score against frozen reference. Reference is never used as a seed.
        truth=complex(float(a['cr_ref']),float(a['ci_ref']))
        result.update(sample_id=sid,branch=branch,Mach=m,alpha=alpha,
            source_phase=a['source_phase'],pinn_seed_forward_ms=float(v['spectrum_forward_ms']),
            end_to_end_estimated_ms=result['shooting_root_mode_qc_ms']+float(v['spectrum_forward_ms']),
            reference_status=man['certification_status'])
        if result['numeric_qc'] and mode is not None:
            c=complex(result['cr'],result['ci'])
            phase,scale,ov=shape_errors(mode,modes[sid])
            spec_err=float(abs(c-truth))
            match=spec_err<1e-5 and phase<.07
            result.update(cr_abs_err=abs(c.real-truth.real),ci_abs_err=abs(c.imag-truth.imag),
                complex_abs_err=spec_err,complex_rel_err=spec_err/max(abs(truth),1e-12),
                mode_phase_relative_l2=phase,mode_scaled_relative_l2=scale,modal_overlap=ov,
                accepted_target=bool(match))
            packedids.append(sid);packed.append(mode)
        records.append(result)
        print(f'V58 ID={sid} {branch} {result["status"]} '+
              f'target={result["accepted_target"]} '+
              f'time={result["end_to_end_estimated_ms"]:.2f}ms',flush=True)
    if not write:
        print('V58_PILOT_DONE',len(records),'numeric_qc',sum(r['numeric_qc'] for r in records),
              'target',sum(r['accepted_target'] for r in records),'NO_FILES_WRITTEN')
        return
    RAW.mkdir(parents=True,exist_ok=True)
    jp=RAW/f'chunk_{chunk:03d}.json';zp=RAW/f'chunk_{chunk:03d}.npz'
    need(not jp.exists() and not zp.exists(),f'chunk {chunk} already exists; no overwrite')
    tfp=None;tfz=None
    try:
        with tempfile.NamedTemporaryFile('wb',dir=RAW,prefix='.v58_',suffix='.npz',delete=False) as f:
            tfz=Path(f.name)
            md=np.asarray(packed,dtype=np.complex128).reshape(len(packedids),376)
            np.savez_compressed(f,sample_id=np.asarray(packedids,dtype=np.int64),
                                p_real=md.real,p_imag=md.imag,
                                y=np.linspace(0.,15.,376))
        payload=dict(campaign='C31_V58_PINN_SEEDED_SHOOTING_V1',
            sample_ids=list(ids),chunk=chunk,provenance_geometry_sha256=SOURCE_SHA,
            pinn_V57_csv_sha256={x:models[x]['pinn_csv_sha256'] for x in models},
            policy=POLICY,solver_config=NUM_CONFIG,
            modal_metric='phase-aligned L2 on y=0..15; target iff abs(delta complex c)<1e-5 and phase L2<0.07',
            n_total=len(records),n_numeric_qc=sum(r['numeric_qc'] for r in records),
            n_target_match=sum(r['accepted_target'] for r in records),
            mode_sha256=digest(tfz),pointwise=records)
        with tempfile.NamedTemporaryFile('w',dir=RAW,prefix='.v58_',suffix='.json',delete=False) as f:
            tfp=Path(f.name);json.dump(payload,f,indent=2,allow_nan=False);f.write('\n')
        os.link(tfz,zp)
        os.link(tfp,jp)
    finally:
        if tfz is not None:tfz.unlink(missing_ok=True)
        if tfp is not None:tfp.unlink(missing_ok=True)
    print('V58_CHUNK_COMPLETE',chunk,'n',len(records),
          'qc',sum(r['numeric_qc'] for r in records),'target',sum(r['accepted_target'] for r in records))


def status(return_data=False):
    _,_,m,_=preflight()
    states=Counter();review=[];ids_seen=set();ok=[];duplicates=[]
    for k in range(NCHUNKS):
        path=RAW/f'chunk_{k:03d}.json';npz=RAW/f'chunk_{k:03d}.npz'
        if not path.exists() and not npz.exists():continue
        try:
            need(path.is_file() and npz.is_file(),f'chunk {k} half-written')
            d=json.loads(path.read_text());ids=list(range(k*PERCHUNK,(k+1)*PERCHUNK))
            need(d['sample_ids']==ids and d['chunk']==k and d['n_total']==50,
                 f'chunk {k} IDs/count')
            need(d['provenance_geometry_sha256']==SOURCE_SHA,f'chunk {k} geometry')
            need(d['mode_sha256']==digest(npz),f'chunk {k} mode hash')
            actual=[int(r['sample_id']) for r in d['pointwise']]
            need(actual==ids,f'chunk {k} pointwise IDs')
            with np.load(npz,allow_pickle=False) as z:
                mids=z['sample_id'].tolist()
                need(mids==[r['sample_id'] for r in d['pointwise'] if r['numeric_qc']],
                     f'chunk {k} modal IDs mismatch')
                need(z['p_real'].shape==(len(mids),376) and z['p_imag'].shape==(len(mids),376),
                     f'chunk {k} mode shape')
            need(sum(r['numeric_qc'] for r in d['pointwise'])==d['n_numeric_qc'],
                 f'chunk {k} QC count')
            need(sum(r['accepted_target'] for r in d['pointwise'])==d['n_target_match'],
                 f'chunk {k} target count')
            ids_seen.update(ids)
            states.update(r['status'] for r in d['pointwise'])
            review.extend(d['pointwise'])
            ok.append(k)
        except Exception as exc:
            duplicates.append((k,str(exc)))
    print(f'V58_STATUS chunks={len(ok)}/80 points={len(ids_seen)}/4000 invalid={duplicates[:4]}')
    print('V58_STATES',dict(states))
    if not duplicates and len(ok)==80 and len(ids_seen)==4000:
        print('V58_INTEGRITY_PASS 4000/4000 (scientific success rate reported separately)')
    if return_data:return ok,duplicates,review


def finalize():
    ok,bad,records=status(return_data=True)
    need(len(ok)==80 and not bad and len(records)==4000,'all chunks must be complete')
    need(not (OUT/'SUMMARY_V58.json').exists(),'summary exists; no overwrite')
    metrics=('complex_abs_err','complex_rel_err','mode_phase_relative_l2',
             'shooting_root_mode_qc_ms','pinn_seed_forward_ms','end_to_end_estimated_ms',
             'objective_calls_total')
    results={}
    for branch in ('A','B'):
        subset=[r for r in records if r['branch']==branch]
        need(len(subset)==2000,f'branch {branch} unexpected count')
        d=dict(n=2000,n_numeric_qc=sum(x['numeric_qc'] for x in subset),
               n_target_match=sum(x['accepted_target'] for x in subset),
               n_invalid_seed=sum(x['status']=='INVALID_PINN_SEED' for x in subset),
               statuses=dict(Counter(x['status'] for x in subset)))
        d['numeric_qc_rate']=d['n_numeric_qc']/2000.
        d['target_match_rate']=d['n_target_match']/2000.
        d['metrics']={}
        for k in metrics:
            vals=np.array([float(x[k]) for x in subset if x.get(k) is not None and
                           np.isfinite(float(x[k]))])
            d['metrics'][k]=dict(n=int(len(vals)),mean=float(vals.mean()) if len(vals) else None,
                                p50=float(np.median(vals)) if len(vals) else None,
                                p95=float(np.quantile(vals,.95)) if len(vals) else None,
                                p99=float(np.quantile(vals,.99)) if len(vals) else None,
                                maximum=float(vals.max()) if len(vals) else None)
        results[branch]=d
    rows=[]
    for r in records:
        rows.append({key:r.get(key) for key in (
           'sample_id','branch','Mach','alpha','source_phase','status','numeric_qc','accepted_target',
           'seed_cr','seed_ci','cr','ci','root_residual','independent_L40_residual',
           'n_fallback_attempts','objective_calls_total','cr_abs_err','ci_abs_err','complex_abs_err',
           'complex_rel_err','mode_phase_relative_l2','mode_scaled_relative_l2','modal_overlap',
           'shooting_root_mode_qc_ms','pinn_seed_forward_ms','end_to_end_estimated_ms','reason')})
    rows.sort(key=lambda x:int(x['sample_id']))
    need([int(x['sample_id']) for x in rows]==list(range(4000)),'4000 sorted IDs')
    csvp=OUT/'POINTWISE_V58_4000.csv'
    with csvp.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(campaign='C31_V58_PINN_SEEDED_SHOOTING_V1',
          reference_geometry_sha256=SOURCE_SHA,benchmark_status='PROVISIONAL_UNTIL_CONTINUITY_REVIEW',
          input_predictions='V57 frozen PINN direct, CPU float64, 4000 TEST',
          seed_policy='one PINN spectral seed per point, no clipping of negative ci; same classical fallback config as future V59 random',
          solve_policy=POLICY,num_config=NUM_CONFIG,
          score_policy='numeric_qc or correct eigenpair+phase L2; truth used after timing only',
          timing_policy='root+L40 independent QC+L15 modal QC; add V57 measured spectrum_forward_ms; checkpoint load excluded',
          random_comparison_note='V59 must retain exactly NUM_CONFIG and QC logic for fairness; random multi-start attempt budget is separate and must be reported',
          branches=results,pointwise_csv_sha256=digest(csvp))
    (OUT/'SUMMARY_V58.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for br,s in results.items():
        print(f'V58_{br}: numeric_QC={s["n_numeric_qc"]}/2000 target_eigenpair={s["n_target_match"]}/2000 '+
              f'latency_p50_ms={s["metrics"]["end_to_end_estimated_ms"]["p50"]:.3f}')
    print('V58_FINAL_SUMMARY_WRITTEN',OUT)


def main():
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--pilot',action='store_true')
    g.add_argument('--chunk',type=int)
    g.add_argument('--status',action='store_true')
    g.add_argument('--finalize',action='store_true')
    x=ap.parse_args()
    if x.preflight:
        _,v,m,run=preflight()
        print('V58_PREFLIGHT_PASS',len(v),'PINN-seeded points; V55',m['final_geometry_sha256'])
        print('NEGATIVE_PINN_CI',sum(float(q['ci_pred'])<=0 for q in v.values()))
    elif x.pilot:
        ref,v,m,run=preflight()
        negative=[sid for sid in range(2000,4000) if float(v[sid]['ci_pred'])<=0]
        ids=[0,250,1856,1999,2000,3672,3999]+negative[:1]
        process(sorted(set(ids)),False)
    elif x.chunk is not None:
        need(0<=x.chunk<NCHUNKS,'chunk out of bounds')
        process(list(range(x.chunk*PERCHUNK,(x.chunk+1)*PERCHUNK)),True,x.chunk)
    elif x.status:status()
    else:finalize()

if __name__=='__main__':main()
