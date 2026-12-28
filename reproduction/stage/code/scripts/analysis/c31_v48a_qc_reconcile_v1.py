#!/usr/bin/env python3
"""V48A: re-evaluate V47's 21 near-pass cases against V46 frozen QC.

Never overwrites V46/V47, never reads V19 or PINN predictions.
All outputs provisional until independent full-branch certification.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/src'))

from code.scripts.analysis.c31_v46_classical_candidates_v1 import (
    BASE as BASE46, atomic_json_npz_v2, independent_modal_qc,
)
from code.scripts.analysis.c31_v47_match_refinement_v1 import (
    BASE47, MATCH_TOL, PAIR_TOL, refine_from, source_data,
)
from code.scripts.analysis.c31_v31_final import hashfile

BASE48 = ROOT / 'results/analysis/C31_V48A_QC_RECONCILE_V1'
RAW47 = BASE47 / 'REFINED_RAW_V1'
DEST = BASE48 / 'RECONCILED_RAW_V1'
TARGET_REASONS = ('INDEPENDENT_OR_MODAL_QC_FAIL', 'CONSENSUS_CENTER_FAIL')
POLICY_L40_V46 = 1e-6
EXTRA_L40_V47 = 1e-8


def inputs():
    paired, unpaired, manifest = source_data()  # validates ALL V46 chunks and geometry
    assert len(paired) == 263 and len(unpaired) == 9
    seen = {}
    for k in range(14):
        p = RAW47 / f'chunk_{k:03d}.json'
        n = p.with_suffix('.npz')
        assert p.is_file() and n.is_file(), f'V47 missing chunk {k}'
        d = json.loads(p.read_text())
        assert d['chunk'] == k and d['geometry_sha256'] == manifest['geometry_sha256']
        assert hashfile(n) == d['npz_sha256'], f'V47 NPZ hash mismatch {k}'
        with np.load(n, allow_pickle=False) as arr:
            stored = arr['sample_id'].astype(int).tolist()
            assert arr['p_real'].shape == (len(stored), 376)
            assert arr['p_imag'].shape == (len(stored), 376)
        passed = [int(q['sample_id']) for q in d['pointwise'] if q['status'] == 'V47_REFINED_QC_PASS']
        assert stored == passed, f'V47 modes do not match pass IDs in chunk {k}'
        for q in d['pointwise']:
            sid = int(q['sample_id'])
            assert sid not in seen and 0 <= sid < 4000
            assert sid // 2000 == (0 if q['branch'] == 'A' else 1)
            seen[sid] = q
    assert set(seen) == {int(p['sample_id']) for p in paired}
    assert Counter(p['status'] for p in seen.values())['V47_REFINED_QC_PASS'] == 174
    targets = sorted((q for q in seen.values() if q.get('reason') in TARGET_REASONS),
                     key=lambda q: int(q['sample_id']))
    reasons = Counter(q['reason'] for q in targets)
    assert reasons == {'INDEPENDENT_OR_MODAL_QC_FAIL': 18, 'CONSENSUS_CENTER_FAIL': 3}, reasons
    assert len(targets) == 21
    return targets, manifest, len(unpaired)


def candidate(q):
    """Choose a fresh polished consensus or strongest pre-polished seed.

    Never assumes scipy.success True is necessary or sufficient: uses residual,
    locality and V46 re-evaluation. Provenance of two independent C11 seeds is
    enforced upstream by V47 select_pair, plus pair gap < PAIR_TOL.
    """
    r = dict(sample_id=int(q['sample_id']), branch=q['branch'], Mach=float(q['Mach']),
             alpha=float(q['alpha']), source_C11_ids=list(q.get('source_C11_ids', [])),
             input_v47_reason=q['reason'],
             status='V48A_QC_FAIL', provisional_only=True)
    if q.get('reason') == 'INDEPENDENT_OR_MODAL_QC_FAIL':
        c = complex(float(q['cr_ref_candidate']), float(q['ci_ref_candidate']))
        r['candidate_source'] = 'V47_consensus'
        return r, c

    attempts = q['refinements']
    assert len(attempts) == 2
    assert all(t['numerical_acceptance'] for t in attempts)
    c0, c1 = [complex(float(t['final_cr']), float(t['final_ci'])) for t in attempts]
    assert abs(c0-c1) < PAIR_TOL
    center = (c0 + c1) / 2
    r['input_pair_gap'] = float(abs(c0-c1))
    r['input_center_match_L15'] = float(q['consensus_match_L15'])

    # Initial preference: polish the actual consensus to restore strict V47 match.
    # If optimizer stalls, retain the better individually certified residual root
    # from two independent C11 initial seeds instead of averaging them.
    try:
        cp, ok, diag = refine_from(r['Mach'], r['alpha'], center)
        r['center_refinement'] = diag
        if ok:
            r['candidate_source'] = 'polished_V47_consensus'
            return r, cp
    except Exception as e:
        r['center_exception'] = f'{type(e).__name__}: {e}'[:400]

    viable = [t for t in attempts if t['numerical_acceptance']
              and np.isfinite(float(t['mismatch_L15']))]
    assert viable
    best = min(viable, key=lambda t: float(t['mismatch_L15']))
    c = complex(float(best['final_cr']), float(best['final_ci']))
    r['candidate_source'] = 'V47_best_individual_after_independent_pair'
    return r, c


def process(q):
    r, c = candidate(q)
    r['cr_ref_candidate'] = float(c.real)
    r['ci_ref_candidate'] = float(c.imag)
    r['v47_extra_L40_limit'] = EXTRA_L40_V47
    r['v46_original_L40_limit'] = POLICY_L40_V46
    try:
        if not np.isfinite((c.real, c.imag)).all() or c.imag <= 0:
            r['reason'] = 'NONFINITE_OR_NONPOSITIVE_GROWTH'
            return r, None
        mode, qc = independent_modal_qc(r['branch'], r['Mach'], r['alpha'], c.real, c.imag)
        r['diagnostics'] = qc
        l40 = float(qc.get('L40_independent_residual', qc.get('residual', math.inf)))
        r['v47_extra_L40_met'] = bool(l40 < EXTRA_L40_V47)
        # V46 original policy: matching independent L40 <1e-6, and all modal checks.
        if mode is None or l40 >= POLICY_L40_V46:
            r['reason'] = 'V46_ORIGINAL_QC_FAIL'
            return r, None
        mode = np.asarray(mode, dtype=np.complex128)
        if mode.shape != (376,) or not np.isfinite(mode.real).all() or not np.isfinite(mode.imag).all():
            r['reason'] = 'MODE_SHAPE_OR_FINITE_FAIL'
            return r, None
        # This is V46-equivalent QC only, not independent full certification.
        r['status'] = 'V48A_V46_EQUIVALENT_QC_PASS'
        r['reason'] = 'V46_EQUIVALENT_WITH_V47_L40_STRICT_EXTRA_PASS' if r['v47_extra_L40_met'] else 'V46_EQUIVALENT_ONLY_V47_EXTRA_L40_FAIL'
        return r, mode
    except Exception as e:
        r['reason'] = 'EXCEPTION'
        r['exception'] = f'{type(e).__name__}: {e}'[:500]
        return r, None


def audit():
    targets, manifest, unpaired = inputs()
    for reason in TARGET_REASONS:
        sub = [p for p in targets if p['reason'] == reason]
        print(reason, len(sub), 'IDs:', [p['sample_id'] for p in sub])
    for p in targets:
        if p['reason'] == 'INDEPENDENT_OR_MODAL_QC_FAIL':
            d = p.get('diagnostics', {})
            l40 = float(d.get('L40_independent_residual', math.inf))
            print(f"CHECK ID={p['sample_id']} L40={l40:.9e} "+
                  f"V46_policy_precheck={l40 < POLICY_L40_V46 and all(d.get('checks', {}).values())}")
    print('V48A_AUDIT_PASS targets=21, unpaired_untouched=', unpaired,
          'geometry_sha256=', manifest['geometry_sha256'])
    print('No V46/V47 mutation, no V19/PINN source; all V48A outputs provisional')


def run():
    targets, manifest, unpaired = inputs()
    assert unpaired == 9
    DEST.mkdir(parents=True, exist_ok=True)
    assert not (DEST / 'chunk_000.json').exists() and not (DEST / 'chunk_000.npz').exists(), 'STOP: V48A output exists'
    reports, modes, ids = [], [], []
    for q in targets:
        try:
            r, mode = process(q)
        except Exception as exc:
            r = dict(sample_id=int(q['sample_id']), branch=q['branch'], Mach=float(q['Mach']),
                     alpha=float(q['alpha']), status='V48A_QC_FAIL', reason='PROCESS_EXCEPTION',
                     exception=f'{type(exc).__name__}: {exc}'[:500], provisional_only=True)
            mode = None
        reports.append(r)
        if mode is not None:
            ids.append(int(q['sample_id']))
            modes.append(mode)
        print('V48A', q['sample_id'], r['status'], r['reason'], flush=True)
    payload = dict(campaign='C31_V48A_QC_RECONCILE_V1', geometry_sha256=manifest['geometry_sha256'],
                   source_campaigns=['C31_V46_UNIFORM_TEST_AB_V1','C31_V47_MATCH_REFINEMENT_V1'],
                   provisional_only=True, chunk=0, n_total=len(reports), n_candidates=len(ids),
                   policy=dict(independent_L40_original_V46_lt=POLICY_L40_V46,
                               independent_L40_extra_V47_lt=EXTRA_L40_V47,
                               modal_checks='all V46 original QC checks'),
                   pointwise=reports)
    atomic_json_npz_v2(DEST, 0, payload, ids, modes)
    print('V48A_COMPLETE', len(ids), '/', len(targets),
          'provisional V46-equivalent QC; independent reference certification still pending')


def status():
    targets, manifest, _ = inputs()
    j, n = DEST/'chunk_000.json', DEST/'chunk_000.npz'
    if not j.is_file() or not n.is_file():
        print('V48A_NOT_COMPLETE')
        return
    d = json.loads(j.read_text())
    assert d['geometry_sha256'] == manifest['geometry_sha256'] and hashfile(n) == d['npz_sha256']
    assert [int(p['sample_id']) for p in d['pointwise']] == [int(p['sample_id']) for p in targets]
    passed = [p for p in d['pointwise'] if p['status'] == 'V48A_V46_EQUIVALENT_QC_PASS']
    with np.load(n, allow_pickle=False) as x:
        assert x['sample_id'].astype(int).tolist() == [int(p['sample_id']) for p in passed]
        assert x['p_real'].shape == (len(passed),376) and x['p_imag'].shape == (len(passed),376)
    print('V48A completed:', len(d['pointwise']), '/21')
    print('V48A V46-equivalent provisional QC:', len(passed), '/21')
    print('V48A extra V47 L40 < 1e-8:', sum(p['v47_extra_L40_met'] for p in passed))
    print('V48A failures:', [(p['sample_id'],p['reason']) for p in d['pointwise'] if p not in passed])
    print('Potential combined QC:', 3728+174+len(passed), '/4000')
    print('Provisional only; full independent final certification and branch tracking required')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit', action='store_true')
    g.add_argument('--run', action='store_true')
    g.add_argument('--status', action='store_true')
    opt = ap.parse_args()
    if opt.audit: audit()
    elif opt.run: run()
    else: status()


if __name__ == '__main__':
    main()
