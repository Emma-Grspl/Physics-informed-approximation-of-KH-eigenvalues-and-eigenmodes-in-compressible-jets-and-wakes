#!/usr/bin/env python3
"""C31 V35: pilot modal-only, on stored V33 shooting roots.

NO root shooting, NO PINN inference, NO training, NO reference modification.
Reference V19 is read only after the reconstruction for independent scoring.
Run on Jean-Zay CPU node, not login node.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
V33 = BASE / 'C31_V33_V19_PINN_SEEDED_4000_V1'


def check(x, reason):
    if not bool(x):
        raise RuntimeError(reason)


def load_refs():
    refs, modes = {}, {}
    for branch, start in (('A', 0), ('B', 2000)):
        with (V19 / f'TEST_{branch}_2000.csv').open(newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        check(len(rows) == 2000, f'Incomplete V19 {branch}')
        ids = np.arange(start, start + 2000)
        with np.load(V19 / f'MODES_{branch}_2000.npz', allow_pickle=False) as z:
            zids = np.asarray(z['sample_id'], dtype=int)
            y = np.asarray(z['y'], dtype=float)
            p = np.asarray(z['p_real'], dtype=float) + 1j * np.asarray(z['p_imag'], dtype=float)
        check(np.array_equal(zids, ids), f'Modal IDs {branch}')
        check(p.shape == (2000, 376), f'Modal shape {branch}')
        check(np.max(abs(y - np.linspace(0, 15, 376))) < 1e-10, f'Modal grid {branch}')
        for i, row in enumerate(rows):
            sid = int(row['sample_id'])
            check(sid == int(ids[i]) and row['reference_status'] == 'VALIDEE', f'Invalid V19 {sid}')
            refs[sid] = row
            modes[sid] = p[i]
    return refs, modes


def load_v33():
    output = {}
    for chunk in range(200):
        path = V33 / 'raw' / f'chunk_{chunk:03d}' / 'report.json'
        d = json.loads(path.read_text())
        check(d['campaign'] == 'C31_V33_V19_PINN_SEEDED_4000_V1'
              and d['chunk'] == chunk and len(d['pointwise']) == 20,
              f'Unexpected V33 chunk {chunk}')
        for row in d['pointwise']:
            sid = int(row['sample_id'])
            check(chunk * 20 <= sid < (chunk + 1) * 20 and sid not in output,
                  f'ID mismatch V33 {sid}')
            output[sid] = row
    check(len(output) == 4000, 'Incomplete V33')
    return output


def kind(r):
    if r.get('numeric_qc') or r.get('cr') is None or r.get('ci') is None:
        return None
    qc = r.get('qc')
    if not isinstance(qc, dict):
        return None
    bad = {k for k, v in qc.items() if v is False}
    if r['branch'] == 'A' and bad == {'boundary'}:
        return 'A_BOUNDARY_ONLY'
    if r['branch'] == 'B' and bad == {'boundary'}:
        return 'B_BOUNDARY_ONLY'
    if r['branch'] == 'B' and bad == {'boundary', 'matching'}:
        return 'B_BOUNDARY_AND_MATCHING'
    if r['branch'] == 'B' and bad == {'matching'}:
        return 'B_MATCHING_ONLY'
    return None


def main():
    refs, modes = load_refs()
    rows = load_v33()
    selected = {}
    for sid in sorted(rows):
        r = rows[sid]
        cls = kind(r)
        if cls is not None and len(selected.get(cls, [])) < 2:
            selected.setdefault(cls, []).append(sid)
    expected = ('A_BOUNDARY_ONLY', 'B_BOUNDARY_ONLY',
                'B_BOUNDARY_AND_MATCHING', 'B_MATCHING_ONLY')
    print('V35 MODAL-ONLY PILOT: references and V33 immutable; NO SHOOTING', flush=True)
    print('SELECTED GROUPS:', selected, flush=True)
    check(all(selected.get(cls) for cls in expected), 'Missing one V33 QC category')

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'code/src'))
    sys.path.insert(0, str(ROOT / 'code/scripts/analysis'))
    import c31_onepoint_run_v2 as core

    successes, errors = Counter(), Counter()
    for cls in expected:
        for sid in selected[cls]:
            r = rows[sid]
            ref = refs[sid]
            check(r['branch'] == ref['branch'] and
                  float(r['Mach']) == float(ref['Mach']) and
                  float(r['alpha']) == float(ref['alpha']),
                  f'Coordinates mismatch {sid}')
            zref = complex(float(ref['cr_ref']), float(ref['ci_ref']))
            zroot = complex(float(r['cr']), float(r['ci']))
            check(np.isfinite([zroot.real, zroot.imag]).all(), f'Nonfinite root {sid}')
            proot = modes[sid]
            check(np.isfinite(proot).all(), f'Invalid certified reference mode {sid}')
            # Reconstruct only; NO call to solve_with_fallbacks, NO training or PINN.
            core.MACH = float(r['Mach'])
            core.ALPHA = float(r['alpha'])
            try:
                pcand, diag = core.reconstruct(r['branch'], float(zroot.real), float(zroot.imag))
                check(pcand.shape == proot.shape and np.isfinite(pcand).all(), f'Bad reconstruction {sid}')
                overlap = np.vdot(proot, pcand)
                phase = np.exp(-1j * np.angle(overlap))
                phase_l2 = float(np.linalg.norm(pcand * phase - proot) / np.linalg.norm(proot))
                optimal_scale = np.vdot(pcand, proot) / np.vdot(pcand, pcand)
                shape_l2 = float(np.linalg.norm(pcand * optimal_scale - proot) / np.linalg.norm(proot))
                ref_tail = float(abs(proot[-1]) / np.max(abs(proot)))
                rec_tail = float(abs(pcand[-1]) / np.max(abs(pcand)))
                print(json.dumps({
                    'category': cls, 'sample_id': sid,
                    'Mach': r['Mach'], 'alpha': r['alpha'],
                    'root_abs_delta_v19': float(abs(zroot - zref)),
                    'reference_tail': ref_tail,
                    'reconstructed_tail': rec_tail,
                    'matching_mismatch': float(diag['match']['complex_gamma_mismatch_at_match']),
                    'phase_l2_against_v19': phase_l2,
                    'shape_l2_optimal_complex_scale_against_v19': shape_l2,
                    'legacy_qc': r['qc'],
                }, sort_keys=True, allow_nan=False), flush=True)
                successes[cls] += 1
            except Exception as exc:
                errors[cls] += 1
                print(json.dumps({'category': cls, 'sample_id': sid,
                                  'reconstruction_error': repr(exc)}, sort_keys=True), flush=True)
    print('V35 PILOT FINISHED (NO FILE WRITES); successes:', dict(successes),
          'reconstruction_exceptions:', dict(errors), flush=True)


if __name__ == '__main__':
    main()
