#!/usr/bin/env python3
"""C31 V34: audit read-only des rejets V33 face aux modes certifies V19.

Aucun solveur, aucun modele, aucun job SLURM, aucune ecriture.
Analyse le QC du shooting V33 et compare le rapport de queue |p(15)|/max|p|
aux profils CLASSIQUES V19. Ne requalifie aucun resultat en succes.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
V33 = BASE / 'C31_V33_V19_PINN_SEEDED_4000_V1'
CUT = 0.01  # Seuil exact impose par c31_onepoint_run_v2.shooting_one


def require(test, msg):
    if not bool(test):
        raise RuntimeError(msg)


def qstats(a):
    vals = np.asarray(a, dtype=float)
    if len(vals) == 0:
        return 'n=0'
    return (f'n={len(vals)} p50={np.quantile(vals,.50):.6g} '
            f'p95={np.quantile(vals,.95):.6g} max={vals.max():.6g}')


def test_rows(b):
    p = V19 / f'TEST_{b}_2000.csv'
    with p.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 2000, f'Missing references {b}')
    ids = list(range(2000)) if b == 'A' else list(range(2000, 4000))
    require([int(r['sample_id']) for r in rows] == ids, f'V19 IDs incoherent {b}')
    require(all(r['reference_status'] == 'VALIDEE' for r in rows), f'Non-certified V19 row {b}')
    with np.load(V19 / f'MODES_{b}_2000.npz', allow_pickle=False) as z:
        zids = np.asarray(z['sample_id'], dtype=np.int64)
        y = np.asarray(z['y'], dtype=float)
        p = np.asarray(z['p_real'], dtype=float) + 1j * np.asarray(z['p_imag'], dtype=float)
    require(np.array_equal(zids, ids), f'V19 modal IDs inconsistent {b}')
    require(p.shape == (2000, 376) and y.shape == (376,), f'V19 modal shape {b}')
    require(abs(y[-1] - 15.0) < 1e-10, f'V19 y_end != 15 {b}')
    norms = np.max(np.abs(p), axis=1)
    require(np.all(np.isfinite(norms)) and np.all(norms > 0), f'Invalid V19 modes {b}')
    tails = np.abs(p[:, -1]) / norms
    return {int(r['sample_id']): r for r in rows}, dict(zip(ids, tails))


def v33_rows():
    rows = {}
    for chunk in range(200):
        path = V33 / 'raw' / f'chunk_{chunk:03d}' / 'report.json'
        require(path.is_file(), f'Missing {path}')
        d = json.loads(path.read_text())
        require(d['chunk'] == chunk and d['campaign'] == 'C31_V33_V19_PINN_SEEDED_4000_V1',
                f'Unexpected chunk {chunk}')
        part = d['pointwise']
        require(len(part) == 20, f'Chunk {chunk} not full')
        for r in part:
            sid = int(r['sample_id'])
            require(sid in range(chunk * 20, chunk * 20 + 20), f'Unexpected sample ID {sid}')
            require(sid not in rows, f'Duplicate sample ID {sid}')
            rows[sid] = r
    require(set(rows) == set(range(4000)), 'Incomplete V33 pointwise results')
    return rows


def category(v, cut):
    return 'low' if v < cut else 'other'


def present(branch, refs, tails, results):
    ids = sorted(refs)
    success, failed, flags = 0, [], Counter()
    failure_reasons, stage, groups = Counter(), Counter(), defaultdict(lambda: [0, 0, 0])
    correct_root = 0
    root_present = 0
    bad_tail_reference = 0
    for sid in ids:
        r = results[sid]
        t = refs[sid]
        require(r['branch'] == branch, f'Branch mismatch {sid}')
        require(float(r['Mach']) == float(t['Mach']) and
                float(r['alpha']) == float(t['alpha']), f'Coordinate mismatch {sid}')
        norm = float(tails[sid])
        if norm >= CUT: bad_tail_reference += 1
        M, a = float(t['Mach']), float(t['alpha'])
        cats = [f'alpha {"<0.1" if a < .1 else "0.1-0.6" if a < .6 else ">=0.6"}',
                f'M {"<1" if M < 1 else ">=1"}']
        passed = bool(r['numeric_qc'])
        if passed:
            success += 1
        else:
            failed.append((sid, r))
            failure_reasons[str(r.get('reason'))] += 1
        for c in cats:
            groups[c][0] += 1
            if not passed: groups[c][1] += 1
            if norm >= CUT: groups[c][2] += 1
        if r['cr'] is not None and r['ci'] is not None:
            root_present += 1
            ref = complex(float(t['cr_ref']), float(t['ci_ref']))
            pred = complex(float(r['cr']), float(r['ci']))
            if abs(pred - ref) < 1e-5:
                correct_root += 1
        if not passed and isinstance(r.get('qc'), dict):
            for k, v in r['qc'].items():
                if v is False: flags[k] += 1
    print(f'\n========== BRANCHE {branch} ==========')
    print('Aucun shooting effectue ; confrontation V19/V33 uniquement.')
    print('QC V33:', success, '/2000')
    print('Racines stockees:', root_present, '/2000')
    print('Racines a distance <1e-5 de V19 (incluant reussites):', correct_root, '/2000')
    print('Raison des echecs:', dict(failure_reasons))
    print('Flags QC echoues:', dict(flags))
    if branch == 'B':
        both = [sid for sid, r in failed if isinstance(r.get('qc'), dict)
                and r['qc'].get('boundary') is False and r['qc'].get('matching') is False]
        print('B: boundary ET matching echoues:', len(both))
    print(f'Queue des references V19 >= {CUT:.2%} du maximum:', bad_tail_reference, '/2000')
    print('Queue V19 tous points:', qstats([tails[i] for i in ids]))
    print('Queue V19 points QC reussis:', qstats([tails[i] for i in ids if results[i]['numeric_qc']]))
    print('Queue V19 points QC echoues:', qstats([tails[i] for i in ids if not results[i]['numeric_qc']]))
    bf = [sid for sid, r in failed if isinstance(r.get('qc'), dict) and r['qc'].get('boundary') is False]
    print('Parmi rejets boundary V33, refs V19 dont queue >= seuil:',
          sum(tails[i] >= CUT for i in bf), '/', len(bf))
    print('Queue V19 des rejets boundary V33:', qstats([tails[i] for i in bf]))
    print('Distribution par zone (total / rejets V33 / refs V19 queue >= seuil):')
    for c, (n, nf, nr) in sorted(groups.items()):
        print(f'  {c:15s} : {n:4d} / {nf:4d} / {nr:4d}')


def main():
    results = v33_rows()
    for b in 'AB':
        refs, tails = test_rows(b)
        present(b, refs, tails, results)
    print('\nLECTURE SEULE TERMINEE. Aucun critere de succes modifie.')
    print('NOTE : ce script observe la queue du MODE REFERENCE V19. Il ne mesure PAS')
    print('la queue du mode reconstruit V33, dont le profil a ete ecarte en cas de QC FAIL.')
    print('Les deux quantites ne doivent pas etre confondues ; cet audit teste')
    print('la pertinence du seuil 0.01, il ne certifie pas les modes V33 rejetes.')


if __name__ == '__main__':
    main()
