#!/usr/bin/env python3
"""C31 V21: read-only independent recomputation of all V20 pointwise errors.

V19/V20 are frozen. --write creates a new immutable report directory only.
Criteria are GLOBAL MEAN and GLOBAL MAX, not per-point mean thresholds.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, tempfile, shutil
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AN = ROOT / 'results/analysis'
V19 = AN / 'C31_V19_FINAL_TEST_AB_2000_V1'
V20 = AN / 'C31_V20_PINN_DIRECT_2000_AB_V1'
OUT = AN / 'C31_V21_FINAL_ERRORS_AB_V1'
EPS = 1e-12


def require(condition, detail):
    if not condition: raise RuntimeError(detail)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def csv_read(path):
    require(path.is_file(),f'Missing {path}')
    with path.open(newline='') as f: return list(csv.DictReader(f))


def write_csv(path, rows):
    require(bool(rows),f'No rows for {path}')
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction='raise')
        writer.writeheader();writer.writerows(rows)


def data_summary(values):
    a=np.asarray(values,dtype=float)
    require(len(a)>0 and np.isfinite(a).all(),'Bad numerical summary values')
    return {'mean':float(np.mean(a)),'p50':float(np.quantile(a,.5)),
            'p95':float(np.quantile(a,.95)),'p99':float(np.quantile(a,.99)),
            'max':float(np.max(a))}


def compare(old, new, label, abs_tol=1e-10):
    old=float(old)
    require(math.isfinite(old) and math.isfinite(new) and
            abs(old-new) <= abs_tol + 1e-11*abs(new),
            f'V20/V21 metric mismatch {label}: old={old!r} recomputed={new!r}')


def build():
    manifest=json.loads((V19/'MANIFEST_V19.json').read_text())
    summary20=json.loads((V20/'scores/SUMMARY_V20.json').read_text())
    require(manifest['n_A']==manifest['n_B']==2000 and manifest['total']==4000,
            'V19 count invalid')
    require(summary20['campaign']=='C31_V20_PINN_DIRECT_2000_AB_V1','Unexpected V20')
    source_digests={}
    allrows=[]; branch_data={}; summary={}
    for b in ('A','B'):
        ref_path=V19/f'TEST_{b}_2000.csv'
        ref_mode=V19/f'MODES_{b}_2000.npz'
        scored=V20/'scores'/f'POINTWISE_PINN_DIRECT_{b}_2000.csv'
        pred_mode=V20/b/f'PINN_MODES_{b}_2000.npz'
        run_manifest_path=V20/b/f'RUN_MANIFEST_{b}.json'
        for p in (ref_path, ref_mode, scored, pred_mode, run_manifest_path):
            require(p.is_file(),f'Missing {p}')
            source_digests[str(p.relative_to(ROOT))]=sha(p)
        require(sha(ref_path)==manifest['branch'][b]['test_sha256'],f'V19 TEST {b} hash')
        require(sha(ref_mode)==manifest['branch'][b]['modes_sha256'],f'V19 MODE {b} hash')
        require(sha(scored)==summary20['branches'][b]['scored_csv_sha256'],f'V20 SCORED {b} hash')
        run=json.loads(run_manifest_path.read_text())
        require(sha(pred_mode)==run['pinn_modes_sha256'],f'V20 PINN MODES {b} hash')
        require(run['reference_test_sha256']==sha(ref_path),f'V20 wrong reference {b}')
        refs=csv_read(ref_path); scores=csv_read(scored)
        require(len(refs)==len(scores)==2000,f'Expected 2000 {b}')
        with np.load(ref_mode,allow_pickle=False) as a, np.load(pred_mode,allow_pickle=False) as z:
            refids=np.asarray(a['sample_id'],dtype=np.int64)
            predids=np.asarray(z['sample_id'],dtype=np.int64)
            expected=np.arange(0,2000) if b=='A' else np.arange(2000,4000)
            require(np.array_equal(refids,expected) and np.array_equal(predids,refids),
                    f'Sample/mode IDs mismatch {b}')
            require(np.array_equal(a['y'],z['y']),f'Grid mismatch {b}')
            pref=np.asarray(a['p_real'])+1j*np.asarray(a['p_imag'])
            ppre=np.asarray(z['p_real'])+1j*np.asarray(z['p_imag'])
        require(pref.shape==ppre.shape==(2000,376),f'Modal arrays shape mismatch {b}')
        out=[]
        for i,(r,s) in enumerate(zip(refs,scores)):
            sid=int(r['sample_id'])
            require(int(s['sample_id'])==sid and r['branch']==s['branch']==b,
                    f'Sample identity mismatch {sid}')
            for dim in ('Mach','alpha'):
                require(float(r[dim])==float(s[dim]),f'Coordinates mismatch {sid} {dim}')
            require(s['inference_status']=='FINITE',f'Nonfinite V20 prediction {sid}')
            cr0,ci0=float(r['cr_ref']),float(r['ci_ref'])
            cr1,ci1=float(s['cr_pred']),float(s['ci_pred'])
            dr=cr1-cr0;di=ci1-ci0;er=abs(dr);ei=abs(di)
            z_abs=math.hypot(dr,di)
            z_ref=math.hypot(cr0,ci0)
            z_rel=z_abs/max(z_ref,EPS)
            p=pref[i];q=ppre[i]
            require(np.isfinite(p).all() and np.isfinite(q).all(),f'Nonfinite modes {sid}')
            require(np.linalg.norm(p)>1e-14 and np.linalg.norm(q)>1e-14,f'Zero modes {sid}')
            overlap=np.vdot(p,q)
            phase=np.exp(-1j*np.angle(overlap))
            mode_phase=float(np.linalg.norm(q*phase-p)/np.linalg.norm(p))
            scale=np.vdot(q,p)/np.vdot(q,q)
            mode_shape=float(np.linalg.norm(q*scale-p)/np.linalg.norm(p))
            mode_overlap=float(abs(overlap)/(np.linalg.norm(p)*np.linalg.norm(q)))
            recompute={
                'cr_error_signed':dr,'ci_error_signed':di,
                'cr_abs_error':er,'ci_abs_error':ei,
                'cr_rel_error':er/max(abs(cr0),EPS),
                'ci_rel_error':ei/max(abs(ci0),EPS),
                'spectral_abs_error':z_abs,'spectral_rel_error':z_rel,
                'omega_i_ref':float(r['alpha'])*ci0,
                'omega_i_pred':float(r['alpha'])*ci1,
                'omega_i_abs_error':abs(float(r['alpha'])*di),
                'modal_phase_rel_l2':mode_phase,
                'modal_shape_rel_l2':mode_shape,
                'modal_overlap':mode_overlap,
            }
            for metric,val in recompute.items():
                compare(s[metric],val,f'{sid}/{metric}')
            require(s['reference_source']==r['reference_source'],f'Reference provenance {sid}')
            require(int(s['reference_mode_row'])==i and int(s['pinn_mode_row'])==i,
                    f'Mode alignment {sid}')
            out.append({
                'sample_id':sid,'branch':b,'Mach':r['Mach'],'alpha':r['alpha'],
                'reference_source':r['reference_source'],
                'cr_ref':cr0,'ci_ref':ci0,'cr_pred':cr1,'ci_pred':ci1,
                'ci_raw':float(s['ci_raw']), 'ci_clipped':s['ci_clipped'],
                **recompute,
                'spectral_complex_ref_norm':z_ref,
                'spectral_abs_below_0p01':z_abs<.01,
                'cr_ci_abs_both_below_0p01':er<.01 and ei<.01,
                'spectral_rel_below_2pct':z_rel<.02,
                'spectral_rel_below_5pct':z_rel<.05,
                'modal_phase_below_5pct':mode_phase<.05,
                'modal_phase_below_7pct':mode_phase<.07,
                'pointwise_maxima_limits_ok':z_rel<.05 and mode_phase<.07,
                'spectrum_p50_ms':float(s['spectrum_p50_ms']),
                'spectrum_p95_ms':float(s['spectrum_p95_ms']),
                'full_p50_ms':float(s['full_p50_ms']),
                'full_p95_ms':float(s['full_p95_ms']),
                'spectrum_mean_ms':float(s['spectrum_mean_ms']),
                'full_mean_ms':float(s['full_mean_ms']),
                'n_repetitions':int(s['n_repetitions']),
                'reference_mode_archive':str(ref_mode.relative_to(ROOT)),
                'reference_mode_row':i,
                'pinn_mode_archive':str(pred_mode.relative_to(ROOT)),
                'pinn_mode_row':i,
            })
        branch_data[b]=out;allrows.extend(out)
        spectral=data_summary([r['spectral_rel_error'] for r in out]);mode=data_summary([r['modal_phase_rel_l2'] for r in out])
        strict={'spectral_mean_below_2pct':spectral['mean']<.02,
                'spectral_max_below_5pct':spectral['max']<.05,
                'modal_mean_below_5pct':mode['mean']<.05,
                'modal_max_below_7pct':mode['max']<.07}
        summary[b]={
            'n':len(out),'metrics':{
                'cr_abs_error':data_summary([r['cr_abs_error'] for r in out]),
                'ci_abs_error':data_summary([r['ci_abs_error'] for r in out]),
                'complex_abs_error':data_summary([r['spectral_abs_error'] for r in out]),
                'complex_rel_error':spectral,
                'modal_phase_l2':mode,
                'modal_shape_l2':data_summary([r['modal_shape_rel_l2'] for r in out]),
                'omega_i_abs_error':data_summary([r['omega_i_abs_error'] for r in out]),
                'spectrum_p50_ms':data_summary([r['spectrum_p50_ms'] for r in out]),
                'full_p50_ms':data_summary([r['full_p50_ms'] for r in out])},
            'global_criteria':strict,'GLOBAL_ACCEPTED':all(strict.values()),
            'n_spectral_rel_below_2pct':sum(r['spectral_rel_below_2pct'] for r in out),
            'n_spectral_rel_below_5pct':sum(r['spectral_rel_below_5pct'] for r in out),
            'n_modal_below_5pct':sum(r['modal_phase_below_5pct'] for r in out),
            'n_modal_below_7pct':sum(r['modal_phase_below_7pct'] for r in out),
            'n_pointwise_maxima_limits_ok':sum(r['pointwise_maxima_limits_ok'] for r in out),
            'n_absolute_both_below_0p01':sum(r['cr_ci_abs_both_below_0p01'] for r in out),
            'reference_sources':dict(Counter(r['reference_source'] for r in out)),
        }
        print('V21 VERIFIED',b, '2000/2000', 'GLOBAL_ACCEPTED',summary[b]['GLOBAL_ACCEPTED'],
              'spectral_mean',spectral['mean'],'spectral_max',spectral['max'],
              'modal_mean',mode['mean'],'modal_max',mode['max'])
    require(len(allrows)==4000 and len({r['sample_id'] for r in allrows})==4000,
            'Global 4000 mismatch')
    return branch_data,allrows,summary,source_digests


def main():
    ap=argparse.ArgumentParser()
    x=ap.add_mutually_exclusive_group(required=True)
    x.add_argument('--preflight',action='store_true');x.add_argument('--write',action='store_true')
    x.add_argument('--status',action='store_true')
    a=ap.parse_args()
    if a.status:
        p=OUT/'SUMMARY_V21.json'
        require(p.is_file(),'V21 not yet written')
        doc=json.loads(p.read_text())
        print(json.dumps(doc['branches'],indent=2));return
    branch_data, allrows, summary, sources=build()
    require(all(summary[b]['GLOBAL_ACCEPTED'] for b in ('A','B')),
            'Global criteria failed (table still recomputed read-only)')
    if a.preflight:
        print('V21 PREFLIGHT PASS: 4000 predictions, 4000 reference modes, all metrics reproduced; no writes')
        return
    require(not OUT.exists(),'V21 already exists; immutable! Refusing overwrite '+str(OUT))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='._C31V21_',dir=OUT.parent))
    try:
        for b in ('A','B'):write_csv(tmp/f'FINAL_ERRORS_{b}_2000.csv',branch_data[b])
        write_csv(tmp/'FINAL_ERRORS_AB_4000.csv',allrows)
        files={p.name:sha(p) for p in sorted(tmp.glob('*.csv'))}
        doc={'campaign':OUT.name,'status':'RECOMPUTED_VERIFIED_GLOBAL_ACCEPTED',
             'source_sha256':sources,'outputs_sha256':files,
             'criteria_definition':'BRANCH GLOBAL: mean complex rel <2%, max complex rel <5%, mean modal phase L2 <5%, max modal phase L2 <7%. All points finite; per-point 2% and 5% are descriptive only.',
             'spectral_definition':'abs(c_pred-c_ref)/max(abs(c_ref),1e-12)',
             'modal_definition':'norm(exp(-i*angle(vdot(p_ref,p_pred)))*p_pred-p_ref)/norm(p_ref)',
             'branches':summary}
        with (tmp/'SUMMARY_V21.json').open('x') as f:json.dump(doc,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
        tmp.rename(OUT)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V21 FINAL FILES:',OUT)
    print('V21 VERDICT A',summary['A']['GLOBAL_ACCEPTED'],'B',summary['B']['GLOBAL_ACCEPTED'])

if __name__=='__main__':
    try: main()
    except Exception as ex:
        print('V21 STOP',repr(ex),file=sys.stderr);raise SystemExit(2)
