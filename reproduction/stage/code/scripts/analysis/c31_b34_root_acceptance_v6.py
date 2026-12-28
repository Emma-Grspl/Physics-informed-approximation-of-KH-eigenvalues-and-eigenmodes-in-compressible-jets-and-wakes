#!/usr/bin/env python3
"""C31-V6 numerical confirmation for TWO B34 roots rejected solely by a tightened solver gate.

Reads V3 root coordinates (NOT C11 eigenvalues). Re-solves at C11 modal
integration precision, verifies independently at L=40, reconstructs B-even mode.
This is a pilot diagnostic, NOT a timed four-way benchmark and NOT a scientific
waiver of physical finite-domain convergence.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
import traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code/scripts/analysis'))
from c31_onepoint_common_v2 import require, sha, dump_new, preflight, B_SHA, A_SHA
from c31_pilot20_preflight_v3 import checked as check_sample
from classical_solver.riccati_shooting import solve_once, matching_residual
from base_flows.profiles import BickleyJet
from code.scripts.classical.c11a_produce_pressure_modes import SETTINGS as C11_SETTINGS
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import NUM_CONFIG
import c31_onepoint_run_v2 as core

V3 = ROOT / 'results/analysis/C31_pilot20_v3'
V4 = ROOT / 'results/analysis/C31_qc_replay_v4/C31_QC_REPLAY_SUMMARY_v4.json'
V5 = ROOT / 'results/analysis/C31_b34_matching_polish_v5/points'
OUT = ROOT / 'results/analysis/C31_b34_root_acceptance_v6'
TARGET_IDS = (25, 26)
FLOW = BickleyJet()


def inputs():
    check = preflight('B')
    assert check['checkpoint_sha256'] == B_SHA
    pts, meta = check_sample()
    require(V4.is_file(), 'Missing QC V4 report')
    v4 = json.loads(V4.read_text())
    require(v4['precommitted_sha256'] == meta['sample_sha256'], 'QC V4 precommitment mismatch')
    require(v4['checkpoint_expected_sha256']['A'] == A_SHA, 'A42 mismatch')
    require(v4['checkpoint_expected_sha256']['B'] == B_SHA, 'B34 mismatch')
    require(set(TARGET_IDS).issubset(set(v4['branch_B']['rejected_with_matching_ids'])),
            'Unexpected list of B matching rejects')
    # Confirm from V5 reports that restoring the historical solver gate
    # is relevant: all other numerical checks pass and roots are interior.
    for sid in TARGET_IDS:
        old = V5 / f'C31_B_MATCH_{sid:03d}_v5.json'
        require(old.is_file(), f'Missing V5 result: {old}')
        old_report = json.loads(old.read_text())
        require(old_report.get('point_id') == sid and not old_report.get('new_candidate_pass'),
                f'Unexpected V5 status at {sid}')
        eligible = []
        for at in old_report.get('attempts', []):
            solver = at.get('solver', {})
            checks = at.get('checks', {})
            if not solver or not checks:
                continue
            good_other = bool(all(value for key, value in checks.items()
                                  if key != 'root_accepted'))
            norm = float(solver['residual_norm'])
            eligible.append(bool(
                good_other
                and checks.get('root_accepted') is False
                and solver.get('accepted') is False
                and 1e-10 < norm < 1e-9
                and float(solver['ci']) > 1e-12
                and not solver.get('active_lower_ci', True)
                and not solver.get('active_upper_ci', True)
            ))
        require(any(eligible),
                f'V5 point {sid}: failure not solely explained by 1e-10 acceptance gate')
        row = pts.loc[pts.sample_id == sid]
        require(len(row) == 1 and row.iloc[0].branch == 'B', f'Wrong sample {sid}')
        p = V3 / 'pointwise' / f'C31V3_{sid:03d}_B.json'
        require(p.is_file(), f'Missing {p}')
        exp = v4['v3_input_sha256'].get(p.relative_to(ROOT).as_posix())
        require(exp is not None and sha(p) == exp, f'V3 point changed {sid}')
        d = json.loads(p.read_text())
        require(d['branch'] == 'B' and d['checkpoint_sha256'] == B_SHA, f'Wrong B checkpoint {sid}')
        require(d['point_manifest_sha256'] == meta['sample_sha256'], 'Sample mismatch')
        t = d['methods']['PINN_seeded']['trials'][0]
        require(t['seed_ci'] > 0 and t.get('root_residual') is not None,
                f'No candidate root at {sid}')
        require('matching' in [k for k,v in (t.get('qc') or {}).items() if v is False],
                f'Matching did not fail at {sid}')
        for key in ('cr','ci'):
            require(key in t and np.isfinite(t[key]), f'Missing root {key} {sid}')
    return pts, meta, v4


def work(task_index, pts, meta):
    require(0 <= task_index < len(TARGET_IDS), 'Task index out of range')
    sid = TARGET_IDS[task_index]
    point = pts.loc[pts.sample_id == sid].iloc[0]
    m,a = float(point.Mach), float(point.alpha)
    src = V3/'pointwise'/f'C31V3_{sid:03d}_B.json'
    trial = json.loads(src.read_text())['methods']['PINN_seeded']['trials'][0]
    old_c = complex(float(trial['cr']), float(trial['ci']))
    require(old_c.imag > 0, 'Original root nonpositive ci')
    dest = OUT / 'points' / f'C31_B_MATCH_{sid:03d}_v6.json'
    require(not dest.exists(), f'Output exists: {dest}')
    core.MACH=m
    core.ALPHA=a
    # Restore the already-used C30J42 acceptance tolerance (1e-9).
    # Keep the strict optimizer and independent/modal checks of V5.
    require(abs(NUM_CONFIG['root_tolerance'] - 1e-9) < 1e-20,
            'C30J42 root tolerance has changed; refusing execution')
    config = dict(NUM_CONFIG)
    config.update(root_tolerance=1e-9, max_nfev=200,
                  optimizer_xtol=1e-12,optimizer_ftol=1e-12,optimizer_gtol=1e-12)
    attempts=[]
    polished=None
    # No oracle: try linear, then log, always starting at the V3-computed root.
    for method in ('linear_ci', 'log_ci'):
        t0 = time.perf_counter_ns()
        item = {'parameterization':method}
        try:
            root = solve_once(Mach=m, alpha=a,
                              seed_cr=old_c.real, seed_ci=old_c.imag,
                              settings=C11_SETTINGS, config=config,
                              base_flow=FLOW, parameterization=method)
            item['solver'] = root
            candidate = complex(float(root['cr']),float(root['ci']))
            if candidate.imag <= 0 or not np.isfinite([candidate.real, candidate.imag]).all():
                item['reason'] = 'NONPOSITIVE_OR_NONFINITE_ROOT'
            else:
                verify = matching_residual(Mach=m,alpha=a,c=candidate,
                                           base_flow=FLOW,settings=core.VERIFY)
                _,modal = core.reconstruct('B',candidate.real,candidate.imag)
                checks = {
                    'root_accepted':bool(root['accepted'] and root['residual_norm']<1e-8),
                    'independent_L40':bool(verify['residual_norm']<1e-6),
                    'C11_matching':bool(modal['match']['complex_gamma_mismatch_at_match']<1e-7),
                    'even_parity':bool(modal['raw_parity']['preferred_parity']=='even'),
                    'center':bool(modal['canonical']['center_condition_error']<1e-8),
                    'symmetry':bool(modal['canonical']['parity_error']<1e-8),
                    'phase':bool(modal['canonical']['phase_anchor_imag_abs']<1e-9
                                 and modal['canonical']['phase_anchor_real']>0),
                }
                item.update(independent_L40=verify, modal=modal,
                            checks=checks, numeric_and_modal_pass=bool(all(checks.values())),
                            root_shift_abs=float(abs(candidate-old_c)))
                # Boundary amplitude remains a diagnostic, NOT a relaxed numerical tolerance.
                item['boundary_amplitude_diagnostic_only'] = float(modal['canonical']['boundary_amplitude'])
                if item['numeric_and_modal_pass']:
                    polished=item
        except Exception as exc:
            item['exception'] = repr(exc)
            item['traceback'] = traceback.format_exc()[-1600:]
        finally:
            item['compute_time_s']=float((time.perf_counter_ns()-t0)/1e9)
            attempts.append(item)
        if polished is not None:
            break
    report = {
        'status':'NUMERIC_POLISH_COMPLETED', 'branch':'B','point_id':sid,
        'Mach':m,'alpha':a, 'region':str(point.region),
        'V3_input_sha256':sha(src), 'sample_sha256':meta['sample_sha256'],
        'B34_checkpoint_sha256':B_SHA,
        'original_PINN_seed':{'cr':float(trial['seed_cr']),'ci':float(trial['seed_ci'])},
        'original_V3_root':{'cr':float(old_c.real),'ci':float(old_c.imag),
                            'root_residual':trial.get('root_residual'),
                            'L40_independent_residual':trial.get('independent_residual'),
                            'matching_L15':trial['modal_diagnostics']['match']['complex_gamma_mismatch_at_match']},
        'new_candidate_pass':bool(polished is not None),
        'total_polish_time_s':sum(t['compute_time_s'] for t in attempts),
        'attempts':attempts,
        'C11_reference_used_to_initialize':False,
        'C11_reference_used_for_stopping':False,
        'scientific_scope':'V6 acceptance-gate confirmation on 2 near-neutral roots; not a timed four-way benchmark',
        'acceptance_tolerance':1e-9,
        'reference_solver_tolerance_name':'C30J42',
        'boundary_policy':'Diagnostic only; finite-domain convergence not certified',
    }
    dump_new(dest,report)
    print('C31V6_B_ROOT',sid,'PASS' if polished else 'UNRESOLVED',
          'attempts',len(attempts),'polish_s',report['total_polish_time_s'],flush=True)
    for item in attempts:
        print('  ',item['parameterization'],item.get('checks'),item.get('exception'),flush=True)


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--task-index',type=int)
    args=ap.parse_args()
    pts,meta,_=inputs()
    if args.preflight:
        print('C31V6 PREFLIGHT PASS; 2 B34 acceptance-gate repairs; V3/V4 SHA locked')
        print('C30J42 root tolerance 1e-9; C11 matching 1e-7; boundary diagnostic only')
        return
    work(args.task_index,pts,meta)

if __name__=='__main__': main()
