#!/usr/bin/env python3
"""V47: refine only the 263 V46 candidate roots whose independent modal MATCH failed.

Never edits V46; never calls a PINN or V19 references. Provisional QC, not final
independent branch certification. The 9 without a pair are reported but untouched.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root as scipy_root

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/src'))

from classical_solver.modal_reconstruction import integrate_branch, reconstruct_mode
from code.scripts.analysis.c31_v46_classical_candidates_v1 import (
    BASE as BASE46,
    FLOW,
    METHOD,
    OUTPUT_DY,
    SETTINGS,
    atomic_json_npz_v2,
    check_geo,
    independent_modal_qc,
)
from code.scripts.analysis.c31_v31_final import hashfile

BASE47 = ROOT / 'results/analysis/C31_V47_MATCH_REFINEMENT_V1'
RAW = BASE46 / 'CLASSICAL_RAW_V1'
CHUNK_SIZE = 20
EXPECTED = (3728, 263, 9)
MATCH_TOL = 1e-9
L40_TOL = 1e-8
PAIR_TOL = 1e-6


def accepted_roots(point):
    out = []
    for attempt in point.get('attempts', []):
        if not attempt.get('accepted_root', False):
            continue
        try:
            c = complex(float(attempt['cr']), float(attempt['ci']))
            source = int(attempt['source_global_index'])
            rr = float(attempt['root_residual'])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite([c.real, c.imag, rr]).all() and c.imag > 0 and rr < 1e-8:
            out.append((attempt, c, source, rr))
    return out


def select_pair(point):
    """Select distinct C11 source seeds, from already V46-accepted roots."""
    roots = accepted_roots(point)
    candidates = []
    for i, a in enumerate(roots):
        for b in roots[i + 1:]:
            if a[2] == b[2]:
                continue
            gap = abs(a[1] - b[1])
            if gap < 1e-5:
                candidates.append(((a[3] + b[3], gap), a, b))
    if not candidates:
        return None
    _, a, b = min(candidates, key=lambda x: x[0])
    return (a, b)


def source_data():
    geometry, manifest = check_geo()
    byid = {}
    for k in range(200):
        j = RAW / f'chunk_{k:03d}.json'
        n = j.with_suffix('.npz')
        if not j.is_file() or not n.is_file():
            raise RuntimeError(f'V46 chunk absent: {k}')
        doc = json.loads(j.read_text())
        if (doc['chunk'] != k or doc['geometry_sha256'] != manifest['geometry_sha256']
                or len(doc['pointwise']) != 20 or hashfile(n) != doc['npz_sha256']):
            raise RuntimeError(f'V46 chunk incoherent: {k}')
        for p in doc['pointwise']:
            sid = int(p['sample_id'])
            if sid in byid or sid // 20 != k:
                raise RuntimeError(f'ID V46 dupliqué/mal placé: {sid}')
            g = geometry[sid]
            if p['branch'] != g['branch'] or abs(float(p['Mach']) - float(g['Mach'])) > 1e-12 or abs(float(p['alpha']) - float(g['alpha'])) > 1e-12:
                raise RuntimeError(f'V46 point/geometry incoherent: {sid}')
            byid[sid] = p
    if set(byid) != set(range(4000)):
        raise RuntimeError('V46 sample_ids non exhaustifs')
    old_pass = [p for p in byid.values() if p['status'] == 'CLASSICAL_CANDIDATE_QC_PASS']
    failed = [p for p in byid.values() if p['status'] != 'CLASSICAL_CANDIDATE_QC_PASS']
    paired = [p for p in failed if select_pair(p) is not None]
    unpaired = [p for p in failed if select_pair(p) is None]
    if (len(old_pass), len(paired), len(unpaired)) != EXPECTED:
        raise RuntimeError(f'Unexpected V46 counts: {len(old_pass)} pass, {len(paired)} paired, {len(unpaired)} unpaired; expected {EXPECTED}')
    return sorted(paired, key=lambda x: int(x['sample_id'])), sorted(unpaired, key=lambda x: int(x['sample_id'])), manifest


def mismatch(m, a, c):
    kw = dict(
        Mach=m, alpha=a, c=c, settings=SETTINGS,
        output_dy=OUTPUT_DY, method=METHOD, base_flow=FLOW,
    )
    left = integrate_branch(side='left', **kw)
    right = integrate_branch(side='right', **kw)
    _, match = reconstruct_mode(left, right)
    return np.array([
        float(match['delta_kappa_at_match']),
        float(match['delta_q_at_match']),
    ], dtype=float)


def refine_from(m, a, c0):
    def residual(x):
        return mismatch(m, a, complex(float(x[0]), float(x[1])))
    sol = scipy_root(residual, [c0.real, c0.imag], method='hybr',
                     options={'xtol': 1e-12, 'maxfev': 80})
    c1 = complex(float(sol.x[0]), float(sol.x[1]))
    r = residual(sol.x)
    norm = float(np.linalg.norm(r))
    displacement = float(abs(c1 - c0))
    local_limit = max(5e-5, 0.1 * c0.imag)
    ok = (np.isfinite([c1.real, c1.imag, norm, displacement]).all()
          and c1.imag > 0 and norm < MATCH_TOL and displacement < local_limit)
    return c1, ok, dict(
        optimizer_success=bool(sol.success),
        optimizer_message=str(sol.message).strip(),
        nfev=int(sol.nfev),
        initial_cr=float(c0.real), initial_ci=float(c0.imag),
        final_cr=float(c1.real), final_ci=float(c1.imag),
        displacement=displacement, mismatch_L15=norm,
        local_limit=float(local_limit), numerical_acceptance=bool(ok),
    )


def process(p):
    sid = int(p['sample_id'])
    branch = p['branch']
    m, a = float(p['Mach']), float(p['alpha'])
    report = dict(sample_id=sid, branch=branch, Mach=m, alpha=a,
                  status='V47_REFINED_QC_FAIL', input_status=p['status'],
                  provisional_only=True)
    pair = select_pair(p)
    assert pair is not None
    u, v = pair
    report['source_C11_ids'] = [int(u[2]), int(v[2])]
    report['initial_pair_gap'] = float(abs(u[1] - v[1]))
    report['input_chunk'] = sid // 20
    report['initial_root_residuals'] = [float(u[3]), float(v[3])]
    try:
        c1, ok1, t1 = refine_from(m, a, u[1])
        c2, ok2, t2 = refine_from(m, a, v[1])
        report['refinements'] = [t1, t2]
        gap = float(abs(c1 - c2))
        report['refined_pair_gap'] = gap
        if not (ok1 and ok2 and gap < PAIR_TOL):
            report['reason'] = 'REFINEMENT_RESIDUAL_OR_CONSENSUS_FAIL'
            return report, None
        c = (c1 + c2) / 2
        center_mismatch = float(np.linalg.norm(mismatch(m, a, c)))
        report['consensus_match_L15'] = center_mismatch
        if center_mismatch >= MATCH_TOL or c.imag <= 0:
            report['reason'] = 'CONSENSUS_CENTER_FAIL'
            return report, None
        mode, qc = independent_modal_qc(branch, m, a, c.real, c.imag)
        report['diagnostics'] = qc
        report['cr_ref_candidate'] = float(c.real)
        report['ci_ref_candidate'] = float(c.imag)
        report['optimizer_success_both'] = bool(t1['optimizer_success'] and t2['optimizer_success'])
        independent = float(qc.get('L40_independent_residual', math.inf))
        if mode is None or independent >= L40_TOL:
            report['reason'] = 'INDEPENDENT_OR_MODAL_QC_FAIL'
            return report, None
        mode = np.asarray(mode, dtype=np.complex128)
        if mode.shape != (376,) or not np.isfinite(mode.real).all() or not np.isfinite(mode.imag).all():
            report['reason'] = 'MODE_SHAPE_OR_FINITE_FAIL'
            return report, None
        report['status'] = 'V47_REFINED_QC_PASS'
        report['reason'] = ('PASS_WITH_OPTIMIZER_WARNING' if not report['optimizer_success_both']
                            else 'PASS')
        return report, mode
    except Exception as exc:
        report['reason'] = 'EXCEPTION'
        report['exception'] = f'{type(exc).__name__}: {exc}'[:500]
        return report, None


def audit():
    paired, unpaired, manifest = source_data()
    print('V47 PREFLIGHT PASS: fixed V46 geometry, all 200 V46 JSON/NPZ verified')
    print('V46 candidate QC PASS: 3728 / 4000')
    print('V47 paired targets:', len(paired),
          '(A:', sum(p['branch']=='A' for p in paired),
          ', B:', sum(p['branch']=='B' for p in paired), ')')
    print('Unpaired B for separate continuation:', len(unpaired),
          [int(p['sample_id']) for p in unpaired])
    print('Target chunks:', math.ceil(len(paired) / CHUNK_SIZE))
    print('Fixed geometry SHA256:', manifest['geometry_sha256'])
    print('No V19 data, PINN outputs or frozen checkpoints used for refining roots')


def run_chunk(chunk):
    paired, _, manifest = source_data()
    nchunks = math.ceil(len(paired) / CHUNK_SIZE)
    if chunk < 0 or chunk >= nchunks:
        raise RuntimeError(f'Invalid chunk {chunk}; expected [0,{nchunks-1}]')
    dest = BASE47 / 'REFINED_RAW_V1'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / f'chunk_{chunk:03d}.json').exists() or (dest / f'chunk_{chunk:03d}.npz').exists():
        raise RuntimeError(f'No overwrite allowed for V47 chunk {chunk}')
    subset = paired[CHUNK_SIZE * chunk:CHUNK_SIZE * (chunk + 1)]
    payload, ids, modes = [], [], []
    for point in subset:
        report, mode = process(point)
        payload.append(report)
        if mode is not None:
            ids.append(int(point['sample_id']))
            modes.append(mode)
        print('V47', report['sample_id'], report['status'], report['reason'], flush=True)
    doc = dict(
        campaign='C31_V47_MATCH_REFINEMENT_V1',
        input_campaign='C31_V46_UNIFORM_TEST_AB_V1',
        geometry_sha256=manifest['geometry_sha256'],
        provisional_only=True,
        chunk=chunk, n_total=len(payload), n_candidates=len(ids),
        criteria=dict(match_L15_lt=MATCH_TOL, L40_independent_lt=L40_TOL,
                      refined_pair_gap_lt=PAIR_TOL),
        pointwise=payload,
    )
    atomic_json_npz_v2(dest, chunk, doc, ids, modes)
    print(f'V47_CHUNK_COMPLETE {chunk}: {len(ids)}/{len(subset)} QC candidates', flush=True)


def status():
    paired, unpaired, manifest = source_data()
    n_chunks = math.ceil(len(paired) / CHUNK_SIZE)
    dest = BASE47 / 'REFINED_RAW_V1'
    present = n_done = n_pass = n_warn = 0
    missing = []
    failed = []
    for k in range(n_chunks):
        j, n = dest / f'chunk_{k:03d}.json', dest / f'chunk_{k:03d}.npz'
        if not j.exists() and not n.exists():
            missing.append(k)
            continue
        if not j.is_file() or not n.is_file():
            raise RuntimeError(f'Incomplete V47 chunk {k}')
        d = json.loads(j.read_text())
        if d['chunk'] != k or d['geometry_sha256'] != manifest['geometry_sha256'] or hashfile(n) != d['npz_sha256']:
            raise RuntimeError(f'Invalid V47 chunk/hash {k}')
        expect_ids = [int(p['sample_id']) for p in paired[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]]
        got_ids = [int(p['sample_id']) for p in d['pointwise']]
        if got_ids != expect_ids or d['n_total'] != len(expect_ids):
            raise RuntimeError(f'Unexpected V47 pointwise IDs {k}')
        with np.load(n, allow_pickle=False) as z:
            saved = z['sample_id'].astype(int).tolist()
            shape = z['p_real'].shape
        accepted = [p for p in d['pointwise'] if p['status'] == 'V47_REFINED_QC_PASS']
        if saved != [int(p['sample_id']) for p in accepted] or shape != (len(saved),376):
            raise RuntimeError(f'Modal archive mismatch {k}')
        n_done += len(got_ids)
        n_pass += len(accepted)
        n_warn += sum(p.get('reason') == 'PASS_WITH_OPTIMIZER_WARNING' for p in accepted)
        failed.extend([int(p['sample_id']) for p in d['pointwise'] if p['status'] != 'V47_REFINED_QC_PASS'])
        present += 1
    print(f'V47 complete chunks: {present}/{n_chunks}')
    print(f'V47 processed paired targets: {n_done}/{len(paired)}')
    print(f'V47 provisional refined QC PASS: {n_pass}/{len(paired)} (optimizer warnings: {n_warn})')
    print(f'V47 still failed: {len(failed)} IDs={failed[:40]}')
    print(f'V47 missing chunks: {missing}')
    print(f'V46 unpaired targets for separate continuation: {len(unpaired)} IDs={[int(p["sample_id"]) for p in unpaired]}')
    print('No V46 data overwritten; V47 is provisional, independently certify before benchmark activation')


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit', action='store_true')
    g.add_argument('--chunk', type=int)
    g.add_argument('--status', action='store_true')
    arg = parser.parse_args()
    if arg.audit: audit()
    elif arg.chunk is not None: run_chunk(arg.chunk)
    else: status()


if __name__ == '__main__':
    main()
