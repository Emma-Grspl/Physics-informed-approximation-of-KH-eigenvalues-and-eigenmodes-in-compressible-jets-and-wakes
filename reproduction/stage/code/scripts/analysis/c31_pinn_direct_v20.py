#!/usr/bin/env python3
"""C31 V20: PINN-only, CPU, frozen A42/B34 on immutable V19 2000+2000 TEST.

--run BRANCH: reference-blind timed inference. No training or classical shooting.
--score: separate reference scoring after both inference jobs have finished.
--preflight / --status: read-only checks.
The existing V1..V19 files/checkpoints are NEVER modified.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ROOT_ANALYSIS = ROOT / 'results/analysis'
V19 = ROOT_ANALYSIS / 'C31_V19_FINAL_TEST_AB_2000_V1'
OUT = ROOT_ANALYSIS / 'C31_V20_PINN_DIRECT_2000_AB_V1'
SCRIPTS = ROOT / 'code/scripts/analysis'
CHECKPOINTS = {
    'A': ROOT / 'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt',
    'B': ROOT / 'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt',
}
EXPECTED_SHA = {
    'A': 'd96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa',
    'B': 'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509',
}
PROJECTION = ROOT / 'code/models/kh_growth_output_projection_v1.py'
PROJECTION_SHA = '24ae93a5e561e1a03876005189170f07070da27f45481983617c6381f36d338f'
FREEZE_A = ROOT / 'results/learning/global_pinn/C15_B08_15_campaign/C30J42_FINAL_A_ANCHOR_BUDGET.json'
FREEZE_B = ROOT / 'results/learning/global_pinn/FINAL_AB_B_PROJECTION_V1/C26B_PROJECTED_OUTPUT_FREEZE_V1.json'
REPS = 50
WARMUP = 3
EPS = 1e-12


def require(flag, msg):
    if not flag:
        raise RuntimeError(msg)


def filehash(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def readcsv(p):
    with Path(p).open(newline='') as f:
        return list(csv.DictReader(f))


def writecsv_new(p, rows):
    require(rows, 'Refusing empty CSV '+str(p))
    with p.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def json_new(p, data):
    with p.open('x') as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def sources(branch):
    require(branch in ('A','B'), 'Unknown branch')
    m_path = V19 / 'MANIFEST_V19.json'
    require(m_path.is_file(), 'Missing V19 manifest')
    m = json.loads(m_path.read_text())
    require(m.get('campaign') == 'C31_V19_FINAL_TEST_AB_2000_V1', 'Unexpected V19 manifest')
    require(m.get('n_A') == m.get('n_B') == 2000 and m.get('total') == 4000,
            'V19 manifest point counts inconsistent')
    c_path = V19 / f'TEST_{branch}_2000.csv'
    mode_path = V19 / f'MODES_{branch}_2000.npz'
    for p in [c_path, mode_path, CHECKPOINTS[branch], PROJECTION,
              FREEZE_A, FREEZE_B, SCRIPTS/'c31_onepoint_run_v2.py', SCRIPTS/'c31_onepoint_common_v2.py']:
        require(p.is_file(), 'Required source absent: '+str(p))
    require(filehash(c_path) == m['branch'][branch]['test_sha256'], 'TEST digest mismatched '+branch)
    require(filehash(mode_path) == m['branch'][branch]['modes_sha256'], 'V19 reference mode digest mismatched '+branch)
    require(filehash(CHECKPOINTS[branch]) == EXPECTED_SHA[branch], 'Frozen checkpoint digest changed '+branch)
    require(filehash(PROJECTION) == PROJECTION_SHA, 'Frozen B projection digest changed')
    fa, fb = json.loads(FREEZE_A.read_text()), json.loads(FREEZE_B.read_text())
    require(fa.get('configuration') == 'A42' and fa.get('status') == 'FROZEN' and
            fa.get('checkpoint_sha256') == EXPECTED_SHA['A'], 'A42 frozen manifest inconsistent')
    require(fb.get('status') == 'FROZEN' and fb.get('anchors') == 34 and fb.get('selected_seed') == 34567 and
            fb.get('steps') == 10000 and fb.get('checkpoint') == CHECKPOINTS['B'].relative_to(ROOT).as_posix() and
            fb.get('checkpoint_sha256') == EXPECTED_SHA['B'], 'B34 frozen manifest inconsistent')
    require(fb.get('projection') == 'ci_final = max(0, ci_raw)' and
            fb.get('cr_transformation') == 'identity' and fb.get('model_weights_modified') is False and
            fb.get('projection_module_sha256') == PROJECTION_SHA, 'B34 projection policy mismatch')
    rows = readcsv(c_path)
    require(len(rows) == 2000, f'TEST_{branch} must have 2000 entries')
    ids = range(0,2000) if branch=='A' else range(2000,4000)
    require([int(r['sample_id']) for r in rows] == list(ids), 'TEST IDs or order invalid: '+branch)
    require(all(r['branch'] == branch and r['reference_status'] == 'VALIDEE' for r in rows),
            'Mixed branch or uncertified TEST: '+branch)
    require(all(math.isfinite(float(r['Mach'])) and math.isfinite(float(r['alpha'])) and
                math.isfinite(float(r['cr_ref'])) and math.isfinite(float(r['ci_ref']))
                for r in rows), 'Nonfinite TEST geometry/reference: '+branch)
    return rows, m, c_path, mode_path


def preflight():
    for branch in ('A','B'):
        rows, m, test, modes = sources(branch)
        print(f'PREFLIGHT {branch}: {len(rows)} certified TEST points; checkpoint {EXPECTED_SHA[branch][:12]}; '
              f'REFERENCE {m["branch"][branch]["test_sha256"][:12]}; modes OK')
    print('V20 PREFLIGHT PASS: CPU, float64, PINN only, independent reference scoring, no training/shooting')


def pointwise_prediction(branch):
    import torch
    # Same tested predictor as C31 V2, read-only import.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT/'code/src'))
    sys.path.insert(0, str(SCRIPTS))
    import c31_onepoint_run_v2 as core
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    model = core.load_model(branch, 12345 if branch=='A' else 34567)
    model.eval()
    require(next(model.parameters()).dtype == torch.float64, 'Model not float64')
    require(next(model.parameters()).device.type == 'cpu', 'Model not CPU')
    return core, model


def run_branch(branch):
    rows, m, c_path, _ = sources(branch)
    destination = OUT / branch
    require(not destination.exists() and not destination.is_symlink(),
            'Refusing to overwrite completed or pending branch output '+str(destination))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f'._V20_{branch}_',dir=OUT))
    try:
        core, model = pointwise_prediction(branch)
        mode_y = np.asarray(core.Y, dtype=np.float64)
        require(mode_y.shape == (376,) and np.isfinite(mode_y).all(), 'Expected 376-point mode grid')
        output, pr_arr, pi_arr = [], [], []
        print(f'V20_START {branch} {len(rows)} points, {REPS} repeats/point, CPU-1thread',flush=True)
        for i, r in enumerate(rows):
            sid = int(r['sample_id'])
            M, alpha = float(r['Mach']),float(r['alpha'])
            core.MACH, core.ALPHA = M, alpha
            # Warm up at this coordinate, and do not time the warm-ups.
            for _ in range(WARMUP):
                core.predict_full(model, branch)
            ts, tf = [], []
            # Same historical C31 V2 timing semantics, alternating spectrum and full.
            for rep in range(REPS):
                t0 = time.perf_counter_ns()
                core.predict_spectrum(model, branch)
                ts.append((time.perf_counter_ns()-t0)/1e6)
                t0 = time.perf_counter_ns()
                cr_full, ci_full, p = core.predict_full(model, branch)
                tf.append((time.perf_counter_ns()-t0)/1e6)
            cr, ci, raw = core.predict_spectrum(model, branch, return_raw=True)
            require(float(cr) == float(cr_full) and float(ci) == float(ci_full),
                    f'Spectrum/full mismatch sid={sid}')
            p = np.asarray(p, dtype=np.complex128)
            require(p.shape == mode_y.shape, 'Bad PINN mode shape sid='+str(sid))
            finite = bool(np.isfinite([cr,ci,raw]).all() and np.isfinite(p).all())
            output.append({
                'sample_id':sid, 'branch':branch,'Mach':r['Mach'],'alpha':r['alpha'],
                'inference_status':'FINITE' if finite else 'NONFINITE',
                'cr_pred':repr(float(cr)),'ci_pred':repr(float(ci)),
                'ci_raw':repr(float(raw)),'ci_clipped':bool(branch=='B' and raw<0),
                'spectrum_p50_ms':float(np.median(ts)),
                'spectrum_p95_ms':float(np.quantile(ts,.95)),
                'full_p50_ms':float(np.median(tf)),
                'full_p95_ms':float(np.quantile(tf,.95)),
                'spectrum_mean_ms':float(np.mean(ts)), 'full_mean_ms':float(np.mean(tf)),
                'n_repetitions':REPS,'mode_row':i,
            })
            pr_arr.append(p.real.copy()); pi_arr.append(p.imag.copy())
            if (i+1)%100 == 0 or i==0:
                print(f'V20_PROGRESS {branch} {i+1}/2000 last_id={sid} '
                      f'spec_p50={np.median(ts):.4f}ms full_p50={np.median(tf):.4f}ms',flush=True)
        csvpath = tmp/f'PINN_PREDICTIONS_{branch}_2000.csv'
        modespath = tmp/f'PINN_MODES_{branch}_2000.npz'
        writecsv_new(csvpath,output)
        with modespath.open('xb') as f:
            np.savez_compressed(f, sample_id=np.array([int(r['sample_id']) for r in rows],dtype=np.int64),
                                y=mode_y,p_real=np.stack(pr_arr),p_imag=np.stack(pi_arr))
        manifest = {
            'campaign':'C31_V20_PINN_DIRECT_2000_AB_V1', 'status':'TIMED_REFERENCE_BLIND',
            'branch':branch, 'n_points':2000, 'n_repetitions':REPS,
            'timing':'warm CPU, torch float64, one thread, checkpoint loaded once/branch; '
                     'per-point 3 unmeasured warmups, alternating spectrum/full timings; '
                     'spectrum includes PyTorch overhead/input creation; full is historical V2 '
                     'predict_full: 376-node model forward + separate spectrum call; '
                     'reference reading/scoring excluded',
            'torch_version':str(__import__('torch').__version__),
            'reference_test_sha256':filehash(c_path), 'checkpoint_sha256':EXPECTED_SHA[branch],
            'predictor_source_sha256':filehash(SCRIPTS/'c31_onepoint_run_v2.py'),
            'common_source_sha256':filehash(SCRIPTS/'c31_onepoint_common_v2.py'),
            'projection_sha256':PROJECTION_SHA,'device':'cpu','dtype':'float64',
            'n_nonfinite':sum(r['inference_status']!='FINITE' for r in output),
            'predictions_sha256':filehash(csvpath),'pinn_modes_sha256':filehash(modespath),
            'training_time_included':False,'shooting_called':False,'reference_scored_during_timing':False,
        }
        json_new(tmp/f'RUN_MANIFEST_{branch}.json',manifest)
        tmp.rename(destination)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f'V20_DONE {branch} points=2000 repeats={REPS} results={destination}',flush=True)


def modal_metrics(p, reference):
    p=np.asarray(p,dtype=np.complex128); reference=np.asarray(reference,dtype=np.complex128)
    if (not np.isfinite(p).all() or not np.isfinite(reference).all() or
        np.linalg.norm(p)<=1e-14 or np.linalg.norm(reference)<=1e-14):
        return (float('nan'),float('nan'),float('nan'))
    overlap=np.vdot(reference,p)
    phase=np.exp(-1j*np.angle(overlap))
    phase_l2=float(np.linalg.norm(p*phase-reference)/np.linalg.norm(reference))
    normalized_overlap=float(abs(overlap)/(np.linalg.norm(reference)*np.linalg.norm(p)))
    opt_scale=np.vdot(p,reference)/np.vdot(p,p)
    shape_l2=float(np.linalg.norm(p*opt_scale-reference)/np.linalg.norm(reference))
    return (phase_l2,shape_l2,normalized_overlap)


def score_branch(branch):
    rows, manifest, c_path, ref_modes_path = sources(branch)
    source = OUT/branch
    require(source.is_dir(),'Missing completed inference for '+branch)
    run_manifest_path=source/f'RUN_MANIFEST_{branch}.json'
    require(run_manifest_path.is_file(), 'Missing complete run manifest '+branch)
    run=json.loads(run_manifest_path.read_text())
    require(run['status']=='TIMED_REFERENCE_BLIND' and run['n_points']==2000 and run['n_repetitions']==REPS,
            'Invalid timed manifest '+branch)
    require(run['reference_test_sha256']==filehash(c_path) and
            run['checkpoint_sha256']==EXPECTED_SHA[branch] and
            run['projection_sha256']==PROJECTION_SHA,'Timings linked to wrong sources '+branch)
    for name, key in [(f'c31_onepoint_run_v2.py','predictor_source_sha256'),
                      (f'c31_onepoint_common_v2.py','common_source_sha256')]:
        require(run[key] == filehash(SCRIPTS/name), 'Predictor modified since inference: '+name)
    csvpath=source/f'PINN_PREDICTIONS_{branch}_2000.csv'
    modespath=source/f'PINN_MODES_{branch}_2000.npz'
    require(filehash(csvpath)==run['predictions_sha256'] and
            filehash(modespath)==run['pinn_modes_sha256'],'Timed output checksum mismatch '+branch)
    data=readcsv(csvpath)
    require(len(data)==len(rows)==2000,'Incomplete timed points '+branch)
    with np.load(ref_modes_path,allow_pickle=False) as ref, np.load(modespath,allow_pickle=False) as pred:
        ref_ids=np.asarray(ref['sample_id'],dtype=np.int64)
        pred_ids=np.asarray(pred['sample_id'],dtype=np.int64)
        require(np.array_equal(ref_ids,pred_ids) and
                np.array_equal(ref_ids,np.array([int(r['sample_id']) for r in rows],dtype=np.int64)),
                'Mode sample ids/order mismatch '+branch)
        yref=np.asarray(ref['y'],dtype=np.float64)
        require(np.array_equal(yref,np.asarray(pred['y'],dtype=np.float64)),
                'Mode grids mismatch '+branch)
        p_ref=np.asarray(ref['p_real'],dtype=np.float64)+1j*np.asarray(ref['p_imag'],dtype=np.float64)
        p_pred=np.asarray(pred['p_real'],dtype=np.float64)+1j*np.asarray(pred['p_imag'],dtype=np.float64)
    require(p_ref.shape==p_pred.shape==(2000,376),'Mode matrix shape invalid')
    output=[]
    for i,(t,b) in enumerate(zip(rows,data)):
        sid=int(t['sample_id'])
        require(int(b['sample_id'])==sid and b['branch']==t['branch']==branch and
                float(b['Mach'])==float(t['Mach']) and float(b['alpha'])==float(t['alpha']) and
                int(b['mode_row'])==i,'Pointwise prediction/reference identity mismatch sid='+str(sid))
        cr_ref,ci_ref=float(t['cr_ref']),float(t['ci_ref'])
        cr,ci,raw=float(b['cr_pred']),float(b['ci_pred']),float(b['ci_raw'])
        finite=bool(np.isfinite([cr,ci,raw]).all() and np.isfinite(p_pred[i]).all())
        require((b['inference_status']=='FINITE')==finite, 'Inconsistent finite flag sid='+str(sid))
        if finite:
            if branch=='B':
                require((ci==max(0.0,raw)) and (str(b['ci_clipped'])=='True')==(raw<0),
                        'B frozen ci projection mismatch sid='+str(sid))
            else:
                require(ci==raw and b['ci_clipped']=='False','A output should be raw sid='+str(sid))
        if finite:
            phase_l2,shape_l2,overlap=modal_metrics(p_pred[i],p_ref[i])
            dcr=cr-cr_ref;dci=ci-ci_ref
            spectral_abs=math.hypot(dcr,dci)
            spec_rel=spectral_abs/max(math.hypot(cr_ref,ci_ref),EPS)
            matched=(spectral_abs<1e-5 and phase_l2<0.07)
            errors={
                'cr_error_signed':dcr,'ci_error_signed':dci,
                'cr_abs_error':abs(dcr),'ci_abs_error':abs(dci),
                'cr_rel_error':abs(dcr)/max(abs(cr_ref),EPS),
                'ci_rel_error':abs(dci)/max(abs(ci_ref),EPS),
                'spectral_abs_error':spectral_abs,'spectral_rel_error':spec_rel,
                'omega_i_ref':float(t['alpha'])*ci_ref,
                'omega_i_pred':float(t['alpha'])*ci,
                'omega_i_abs_error':float(t['alpha'])*abs(dci),
                'modal_phase_rel_l2':phase_l2,
                'modal_shape_rel_l2':shape_l2,
                'modal_overlap':overlap,
                'reference_match_strict':bool(matched),
                'spectral_rel_below_2pct':bool(spec_rel<.02),
                'spectral_rel_below_5pct':bool(spec_rel<.05),
                'modal_phase_l2_below_5pct':bool(phase_l2<.05),
                'modal_phase_l2_below_15pct':bool(phase_l2<.15),
            }
        else:
            errors={k:'' for k in (
                'cr_error_signed','ci_error_signed','cr_abs_error','ci_abs_error',
                'cr_rel_error','ci_rel_error','spectral_abs_error','spectral_rel_error',
                'omega_i_ref','omega_i_pred','omega_i_abs_error','modal_phase_rel_l2',
                'modal_shape_rel_l2','modal_overlap')}
            errors.update(reference_match_strict=False,spectral_rel_below_2pct=False,
                          spectral_rel_below_5pct=False,modal_phase_l2_below_5pct=False,
                          modal_phase_l2_below_15pct=False)
        output.append({
            'sample_id':sid,'branch':branch,'Mach':t['Mach'],'alpha':t['alpha'],
            'reference_source':t['reference_source'],'cr_ref':t['cr_ref'],'ci_ref':t['ci_ref'],
            'cr_pred':b['cr_pred'],'ci_pred':b['ci_pred'],'ci_raw':b['ci_raw'],
            'ci_clipped':b['ci_clipped'],'inference_status':b['inference_status'],
            **errors,
            'spectrum_p50_ms':b['spectrum_p50_ms'],'spectrum_p95_ms':b['spectrum_p95_ms'],
            'full_p50_ms':b['full_p50_ms'],'full_p95_ms':b['full_p95_ms'],
            'spectrum_mean_ms':b['spectrum_mean_ms'],'full_mean_ms':b['full_mean_ms'],
            'n_repetitions':b['n_repetitions'],
            'reference_mode_archive':t['mode_archive'],'reference_mode_row':t['mode_row'],
            'pinn_mode_archive':f'PINN_MODES_{branch}_2000.npz',
            'pinn_mode_row':b['mode_row'],
        })
    return output,run


def summary_one(branch, rows, run):
    valid=[r for r in rows if r['inference_status']=='FINITE']
    def descr(field):
        vals=np.asarray([float(r[field]) for r in valid],dtype=float)
        vals=vals[np.isfinite(vals)]
        return {'mean':float(np.mean(vals)), 'p50':float(np.median(vals)),
                'p95':float(np.quantile(vals,.95)), 'max':float(np.max(vals))} if len(vals) else None
    return {'branch':branch,'n_total':len(rows),'n_finite':len(valid),
            'n_nonfinite':len(rows)-len(valid),
            'n_ci_clipped':sum(r['ci_clipped']=='True' for r in rows),
            'n_strict_reference_match':sum(r['reference_match_strict'] for r in valid),
            'n_spectral_relative_below_2pct':sum(r['spectral_rel_below_2pct'] for r in valid),
            'n_modal_phase_l2_below_5pct':sum(r['modal_phase_l2_below_5pct'] for r in valid),
            'spectral_relative_error':descr('spectral_rel_error'),
            'cr_absolute_error':descr('cr_abs_error'),'ci_absolute_error':descr('ci_abs_error'),
            'modal_phase_relative_l2':descr('modal_phase_rel_l2'),
            'modal_overlap':descr('modal_overlap'),
            'per_point_spectrum_p50_ms':descr('spectrum_p50_ms'),
            'per_point_spectrum_p95_ms':descr('spectrum_p95_ms'),
            'per_point_full_p50_ms':descr('full_p50_ms'),
            'per_point_full_p95_ms':descr('full_p95_ms'),
            'timing_definition':run['timing'],'checkpoint_sha256':run['checkpoint_sha256']}


def score():
    require(not (OUT/'scores').exists(), 'Scored outputs already exist; refusing overwrite')
    result={}
    for b in ('A','B'):
        print('V20_SCORE_LOADING',b,flush=True)
        result[b]=score_branch(b)
    tmp=Path(tempfile.mkdtemp(prefix='._V20_scores_',dir=OUT))
    try:
        report={'campaign':'C31_V20_PINN_DIRECT_2000_AB_V1',
                'method':'PINN inference only; no shooting/training',
                'baseline':'V19 frozen independent classical reference',
                'times':'per point 50 warm CPU repeats, p50/p95 milliseconds',
                'note':'B34 uses postprocessed ci=max(0,ci_raw); mode remains unchanged. '
                       'Relative ci errors near ci_ref=0 require caution.',
                'branches':{}}
        for b in ('A','B'):
            rows,run=result[b]
            p=tmp/f'POINTWISE_PINN_DIRECT_{b}_2000.csv'
            writecsv_new(p, rows)
            report['branches'][b]=summary_one(b,rows,run)
            report['branches'][b]['scored_csv_sha256']=filehash(p)
        json_new(tmp/'SUMMARY_V20.json',report)
        tmp.rename(OUT/'scores')
    finally:
        if tmp.exists(): shutil.rmtree(tmp)
    for b in ('A','B'):
        s=report['branches'][b]
        print('V20_SCORE_DONE',b,'finite',s['n_finite'],'/',s['n_total'],
              'spectral_rel_mean',s['spectral_relative_error']['mean'] if s['spectral_relative_error'] else None,
              'modal_L2_mean',s['modal_phase_relative_l2']['mean'] if s['modal_phase_relative_l2'] else None,
              'spec_latency_p50_ms',s['per_point_spectrum_p50_ms']['p50'] if s['per_point_spectrum_p50_ms'] else None,
              'full_latency_p50_ms',s['per_point_full_p50_ms']['p50'] if s['per_point_full_p50_ms'] else None)
    print('V20_ALL_SCORED',OUT/'scores',flush=True)


def status():
    print('========== C31 V20 PINN DIRECT ==========')
    for b in ('A','B'):
        source=OUT/b
        m=source/f'RUN_MANIFEST_{b}.json'
        if m.is_file():
            doc=json.loads(m.read_text())
            print(b,'TIMED',doc.get('n_points'),'points','n_nonfinite',doc.get('n_nonfinite'),
                  'n_repetitions',doc.get('n_repetitions'))
        else:
            print(b,'NOT YET TIMED')
    s=OUT/'scores/SUMMARY_V20.json'
    if s.is_file():
        doc=json.loads(s.read_text())
        print('SCORED:')
        for b in ('A','B'):
            q=doc['branches'][b]
            print(b,'finite',q['n_finite'],'spec_rel_mean',q['spectral_relative_error']['mean'] if q['spectral_relative_error'] else None,
                  'mode_L2_mean',q['modal_phase_relative_l2']['mean'] if q['modal_phase_relative_l2'] else None)
    else:
        print('SCORING PENDING')


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--run',choices=('A','B'))
    group.add_argument('--score',action='store_true')
    group.add_argument('--status',action='store_true')
    a=ap.parse_args()
    try:
        if a.preflight: preflight()
        elif a.run: run_branch(a.run)
        elif a.score: score()
        else:status()
    except Exception as exc:
        print('C31 V20 STOP:',repr(exc),file=sys.stderr)
        raise SystemExit(2)


if __name__=='__main__':main()
