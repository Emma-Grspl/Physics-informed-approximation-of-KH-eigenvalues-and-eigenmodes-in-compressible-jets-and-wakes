#!/usr/bin/env python3
"""C31 V23: extend *completed* V22 random shooting scores to V21/PINN-equivalent
spectral and modal metrics. Read-only on V19/V20/V21/V22; write-once V23.

Unlike PINN V20, V22 has ONE random multistart trial (<=4 initializations)
per point, so per-point p50/p95 latencies cannot legitimately be generated.
The recorded shooting_elapsed_ms includes every attempted shooting start and QC.
"""
from __future__ import annotations
import csv, hashlib, json, math, shutil, sys, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
AN = ROOT / 'results/analysis'
V19 = AN / 'C31_V19_FINAL_TEST_AB_2000_V1'
V21 = AN / 'C31_V21_FINAL_ERRORS_AB_V1'
V22 = AN / 'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
OUT = AN / 'C31_V23_RANDOM_FULL_METRICS_AB_V1'
EPS = 1e-12

def ensure(condition, description):
    if not condition: raise RuntimeError(description)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def rows_csv(path):
    ensure(path.is_file(), f'Missing {path}')
    with path.open(newline='') as f: return list(csv.DictReader(f))

def number(s, column):
    try: x = float(s[column])
    except (ValueError, TypeError) as exc: raise RuntimeError(f'Invalid {column}: {s.get(column)}') from exc
    ensure(math.isfinite(x), f'Nonfinite {column}')
    return x

def compare(x, y, message):
    ensure(abs(x-y) <= 1e-8 + 1e-10*abs(y), f'{message}: {x} vs {y}')

def stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a): return None
    ensure(np.isfinite(a).all(), 'Nonfinite statistics')
    return {'n':len(a),'mean':float(a.mean()),'p50':float(np.quantile(a,.5)),
            'p95':float(np.quantile(a,.95)),'p99':float(np.quantile(a,.99)),
            'max':float(a.max())}

def render():
    m19 = json.loads((V19/'MANIFEST_V19.json').read_text())
    m21 = json.loads((V21/'SUMMARY_V21.json').read_text())
    m22 = json.loads((V22/'scores/SUMMARY_V22.json').read_text())
    ensure(m19['total']==4000,'V19 total != 4000')
    ensure(all(m21['branches'][b]['GLOBAL_ACCEPTED'] for b in ('A','B')), 'V21 not accepted')
    all_rows=[]; by_branch={}; report={}; digests={}
    for branch in ('A','B'):
        rpath=V19/f'TEST_{branch}_2000.csv'
        mpath=V19/f'MODES_{branch}_2000.npz'
        spath=V22/'scores'/f'RANDOM_SHOOTING_{branch}_2000.csv'
        ensure(digest(rpath)==m19['branch'][branch]['test_sha256'],f'V19 reference mismatch {branch}')
        ensure(digest(mpath)==m19['branch'][branch]['modes_sha256'],f'V19 mode mismatch {branch}')
        ensure(digest(spath)==m22['branches'][branch]['scored_csv_sha256'],f'V22 score mismatch {branch}')
        for p in (rpath,mpath,spath): digests[str(p.relative_to(ROOT))]=digest(p)
        refs=rows_csv(rpath); shoots=rows_csv(spath)
        ensure(len(refs)==len(shoots)==2000,'Not 2000 rows '+branch)
        with np.load(mpath, allow_pickle=False) as f:
            ref_ids=np.asarray(f['sample_id'],dtype=np.int64)
            pref=np.asarray(f['p_real'],dtype=np.float64)+1j*np.asarray(f['p_imag'],dtype=np.float64)
        offset=0 if branch=='A' else 2000
        ensure(np.array_equal(ref_ids,np.arange(offset,offset+2000)),'Reference mode IDs mismatch')
        ensure(pref.shape==(2000,376),'Reference mode dimensions mismatch')
        output=[]
        # Deferred import avoids any solver execution until we have verified sources.
        sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'code/src'))
        sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
        import c31_cold40_run_v8 as v8
        for i,(ref,scored) in enumerate(zip(refs,shoots)):
            sid=offset+i
            ensure(int(ref['sample_id'])==int(scored['sample_id'])==sid, f'Wrong sample {sid}')
            ensure(ref['branch']==scored['branch']==branch, f'Wrong branch {sid}')
            M=number(ref,'Mach'); a=number(ref,'alpha')
            ensure(M==number(scored,'Mach') and a==number(scored,'alpha'),f'Coordinates mismatch {sid}')
            cr0=number(ref,'cr_ref');ci0=number(ref,'ci_ref')
            ensure(cr0==number(scored,'cr_ref') and ci0==number(scored,'ci_ref'),f'Reference mismatch {sid}')
            t=number(scored,'elapsed_ms'); n=int(scored['n_random_starts_used'])
            ensure(t>=0 and 1<=n<=4,f'Bad timing/start count {sid}')
            qc=scored['numeric_and_parity_qc']=='True'
            match=scored['target_eigenpair_match']=='True'
            ensure(not match or qc,f'Target matching without QC {sid}')
            obj={'sample_id':sid,'branch':branch,'Mach':M,'alpha':a,
                 'reference_source':ref['reference_source'],'cr_ref':cr0,'ci_ref':ci0,
                 'cr_pred':None,'ci_pred':None,'inference_status':'NUMERIC_QC_ACCEPTED' if qc else 'NO_ACCEPTED_ROOT',
                 'cr_error_signed':None,'ci_error_signed':None,
                 'cr_abs_error':None,'ci_abs_error':None,'cr_rel_error':None,'ci_rel_error':None,
                 'spectral_abs_error':None,'spectral_rel_error':None,
                 'omega_i_ref':a*ci0,'omega_i_pred':None,'omega_i_abs_error':None,
                 'modal_phase_rel_l2':None,'modal_shape_rel_l2':None,'modal_overlap':None,
                 'reference_match_strict':match,'spectral_rel_below_2pct':False,
                 'spectral_rel_below_5pct':False,'modal_phase_l2_below_5pct':False,
                 'modal_phase_l2_below_7pct':False,
                 'numeric_and_parity_qc':qc,'target_eigenpair_match':match,
                 'shooting_elapsed_ms':t,'n_random_starts_used':n,
                 'total_objective_calls':int(scored['total_objective_calls']),
                 'last_attempt_reason':scored['last_attempt_reason'],
                 'n_timing_repetitions':1,
                 'timing_note':'single random multistart trial; no per-point p50/p95'
                 }
            if qc:
                cr=number(scored,'accepted_cr');ci=number(scored,'accepted_ci')
                dr=cr-cr0;di=ci-ci0
                zabs=math.hypot(dr,di);zrel=zabs/max(math.hypot(cr0,ci0),EPS)
                compare(zabs,number(scored,'spectral_abs_error'),f'spectral absolute {sid}')
                compare(zrel,number(scored,'spectral_rel_error'),f'spectral relative {sid}')
                obj.update(cr_pred=cr,ci_pred=ci,
                   cr_error_signed=dr,ci_error_signed=di,
                   cr_abs_error=abs(dr),ci_abs_error=abs(di),
                   cr_rel_error=abs(dr)/max(abs(cr0),EPS),
                   ci_rel_error=abs(di)/max(abs(ci0),EPS),
                   spectral_abs_error=zabs,spectral_rel_error=zrel,
                   omega_i_pred=a*ci,omega_i_abs_error=abs(a*di),
                   spectral_rel_below_2pct=zrel<.02,spectral_rel_below_5pct=zrel<.05)
                # V22 explicitly records reconstruction failures during OFFLINE scoring.
                # Keep spectral metrics even if the offline mode could not be built.
                if scored['offline_mode_error']:
                    ensure(not match, f'Offline reconstruction failure marked target success {sid}')
                    obj['offline_mode_error']=scored['offline_mode_error']
                else:
                    v8.core.MACH=M;v8.core.ALPHA=a
                    p,_=v8.core.reconstruct(branch,cr,ci)
                    p=np.asarray(p,dtype=np.complex128)
                    refp=pref[i]
                    ensure(p.shape==(376,) and np.isfinite(p).all(),f'Bad V22 mode {sid}')
                    ensure(np.linalg.norm(refp)>1e-14 and np.linalg.norm(p)>1e-14,
                           f'Zero mode {sid}')
                    overlap=np.vdot(refp,p)
                    phase=np.exp(-1j*np.angle(overlap))
                    mode_l2=float(np.linalg.norm(phase*p-refp)/np.linalg.norm(refp))
                    mode_shape=float(np.linalg.norm((np.vdot(p,refp)/np.vdot(p,p))*p-refp)
                                     /np.linalg.norm(refp))
                    modal_overlap=float(abs(overlap)/(np.linalg.norm(refp)*np.linalg.norm(p)))
                    compare(mode_l2,number(scored,'modal_phase_rel_l2'),f'modal L2 {sid}')
                    ensure(match == (zabs<1e-5 and mode_l2<.07),f'Target flag mismatch {sid}')
                    obj.update(modal_phase_rel_l2=mode_l2,
                               modal_shape_rel_l2=mode_shape,modal_overlap=modal_overlap,
                               modal_phase_l2_below_5pct=mode_l2<.05,
                               modal_phase_l2_below_7pct=mode_l2<.07)
            output.append(obj)
            if (i+1)%500==0:print('V23',branch,i+1,'/2000',flush=True)
        ensure(sum(r['numeric_and_parity_qc'] for r in output)==m22['branches'][branch]['n_numeric_qc'],
               f'QC count mismatch {branch}')
        ensure(sum(r['target_eigenpair_match'] for r in output)==m22['branches'][branch]['n_target_match'],
               f'Target count mismatch {branch}')
        valid=[r for r in output if r['numeric_and_parity_qc']]
        modal_valid=[r for r in valid if r['modal_phase_rel_l2'] is not None]
        spectral=stats([r['spectral_rel_error'] for r in valid])
        modal=stats([r['modal_phase_rel_l2'] for r in modal_valid])
        global_accepted=bool(len(valid)==len(modal_valid)==2000 and spectral['mean']<.02
                             and spectral['max']<.05 and modal['mean']<.05 and modal['max']<.07)
        report[branch]={
            'n_total':2000,'n_numerically_converged':len(valid),
            'n_correct_target':sum(r['target_eigenpair_match'] for r in output),
            'n_wrong_root_but_qc':sum(r['numeric_and_parity_qc'] and not r['target_eigenpair_match'] for r in output),
            'n_no_numerical_root':2000-len(valid),
            'n_missing_offline_mode':len(valid)-len(modal_valid),
            'n_pointwise_spectral_relative_below_2pct':sum(r['spectral_rel_below_2pct'] for r in output),
            'n_pointwise_modal_below_5pct':sum(r['modal_phase_l2_below_5pct'] for r in output),
            'n_pointwise_joint_maxima_spectral_5_modal_7':sum(r['spectral_rel_below_5pct'] and r['modal_phase_l2_below_7pct'] for r in output),
            'metrics_on_numerically_converged_only':{
                'spectral_rel_error':spectral,'modal_phase_l2':modal,
                **{k:stats([r[k] for r in valid]) for k in (
                    'cr_abs_error','ci_abs_error','spectral_abs_error','omega_i_abs_error')},
                **{k:stats([r[k] for r in modal_valid]) for k in (
                    'modal_shape_rel_l2','modal_overlap')}},
            'latency_all_2000_ms':stats([r['shooting_elapsed_ms'] for r in output]),
            'latency_on_correct_target_only_ms':stats([r['shooting_elapsed_ms'] for r in output if r['target_eigenpair_match']]),
            'n_random_starts_used':dict(Counter(r['n_random_starts_used'] for r in output)),
            'GLOBAL_ACCEPTED_4_CRITERIA_WITH_ALL_FINITE':global_accepted,
            'note':'Error statistics exclude unresolved points; they do not count as zero error or passing.'}
        by_branch[branch]=output;all_rows.extend(output)
        print('V23 VERIFY',branch,'QC',len(valid),'/2000','TARGET',report[branch]['n_correct_target'],
              'global_accept',global_accepted,flush=True)
    return by_branch,all_rows,report,digests

def write_rows(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='raise');w.writeheader();w.writerows(rows)

def main():
    import argparse
    ap=argparse.ArgumentParser()
    z=ap.add_mutually_exclusive_group(required=True)
    z.add_argument('--preflight',action='store_true')
    z.add_argument('--write',action='store_true')
    args=ap.parse_args()
    if args.write:ensure(not OUT.exists(),f'Destination V23 exists: {OUT}')
    by_branch,all_rows,summary,digests=render()
    if args.preflight:
        print('V23 PREFLIGHT OK: complete V22 scores, identities, modes, errors verified; no write')
        return
    tmp=Path(tempfile.mkdtemp(prefix='._V23_',dir=AN))
    try:
        for b in ('A','B'):
            write_rows(tmp/f'RANDOM_FULL_METRICS_{b}_2000.csv',by_branch[b])
        write_rows(tmp/'RANDOM_FULL_METRICS_AB_4000.csv',all_rows)
        payload={'campaign':OUT.name,
                 'method':'C31 V8 reference-blind random multistart max 4; offline scoring',
                 'errors':'All V21 PINN numerical error formulas reproduced, failures left blank',
                 'timing':'Single classical shooting random trial per point; latency across points only; no p50/p95 per point',
                 'source_sha256':digests,'branches':summary,
                 'outputs_sha256':{f.name:digest(f) for f in tmp.glob('*.csv')}}
        with (tmp/'SUMMARY_V23.json').open('x') as f:
            json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
        tmp.rename(OUT)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V23 WRITTEN',OUT)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('V23 STOP',repr(exc),file=sys.stderr)
        raise SystemExit(2)
