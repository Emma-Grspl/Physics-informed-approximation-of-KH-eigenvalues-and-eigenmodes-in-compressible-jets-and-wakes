#!/usr/bin/env python3
"""Create a new 4000-coordinate TEST V18 from the immutable TEST V16 and the 23 failed IDs.

Only independently validated classical C11 points are used to propose off-grid
coordinates; no PINN inference is imported or consulted.
This preparation is a PROPOSAL, not classical certification.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis'
V16_TEST = BASE / 'C31_V16_COORDINATES_REBUILD_V1'
V16_DB = BASE / 'C31_V16_CLASSICAL_CERTIFICATION_V1/classical_v16.sqlite'
V17_CSV = BASE / 'C31_V17_B23_RECOVERY_V1/B23_TO_RESOLVE_V1.csv'
C11_CSV = ROOT / 'classical_ref/spectral/C11/reference_jet_all_full.csv'
TRAIN = ROOT / 'Branche_B/TRAIN/TRAIN_B_34.csv'
OUT = BASE / 'C31_V18_B23_CLASSICAL_REPLACEMENT_V1'
SEED = 20261107
MIN_C11 = .00031
MIN_TRAIN = .001
MIN_TEST = .0007
MIN_NEW = .0012


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    if not path.is_file():
        raise RuntimeError(f'Missing source: {path}')
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def csv_bytes(rows, columns):
    import io
    buffer = io.StringIO(newline='')
    w = csv.DictWriter(buffer, fieldnames=columns, lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buffer.getvalue().encode()


def main():
    if OUT.exists():
        raise RuntimeError(f'Refusing overwrite: {OUT}')
    rng = random.Random(SEED)
    A = read_csv(V16_TEST / 'TEST_A_2000.csv')
    B = read_csv(V16_TEST / 'TEST_B_2000.csv')
    failed = read_csv(V17_CSV)
    anchor = read_csv(TRAIN)
    classical = read_csv(C11_CSV)

    if len(A) != 2000 or len(B) != 2000 or len(failed) != 23 or len(anchor) != 34:
        raise RuntimeError('Unexpected input row count')
    if not all(r['branch'] == 'A' for r in A) or not all(r['branch'] == 'B' for r in B):
        raise RuntimeError('Mixed branches in V16 TEST')
    if not all(r.get('branch', 'B') == 'B' for r in anchor):
        raise RuntimeError('TRAIN_B_34 branch mismatch')
    if set(int(r['sample_id']) for r in A + B) != set(range(4000)):
        raise RuntimeError('TEST V16 sample ID mismatch')
    ids = [int(x['sample_id']) for x in failed]
    if len(set(ids)) != 23 or Counter(x['task_type'] for x in failed) != {'NEW_COORDINATE': 10, 'REFINE_ORIGINAL': 13}:
        raise RuntimeError('V17 failures do not match the expected 23 IDs')
    if Counter('SUPER' if float(x['Mach']) > 1 else 'SUB' for x in failed) != {'SUPER': 19, 'SUB': 4}:
        raise RuntimeError('Expected 19 supersonic and four subsonic failed IDs')
    B_by_id = {int(r['sample_id']): r for r in B}
    if len(B_by_id) != 2000:
        raise RuntimeError('Duplicate B sample ID')

    # Authoritative crosscheck: V17 failures must be precisely the V16 failed records.
    with sqlite3.connect(V16_DB.resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise RuntimeError('V16 SQLite integrity failed')
        records = db.execute('SELECT sample_id,branch,Mach,alpha,task_type,status,report,report_sha256 FROM certification').fetchall()
    if len(records) != 124:
        raise RuntimeError('V16 SQLite missing records')
    failed_db = set()
    success_ids = set()
    for sid, br, m, a, typ, status, report, sha in records:
        if hashlib.sha256(report).hexdigest() != sha:
            raise RuntimeError(f'Corrupt V16 report ID={sid}')
        row = (B_by_id.get(sid) if br == 'B' else next((x for x in A if int(x['sample_id'])==sid), None))
        if row is None or float(row['Mach']) != m or float(row['alpha']) != a:
            raise RuntimeError(f'TEST/SQLite mismatch ID={sid}')
        if status == 'RESCUED_VERIFIED':
            success_ids.add(sid)
        elif status == 'STILL_UNVERIFIED' and br == 'B':
            failed_db.add(sid)
        else:
            raise RuntimeError(f'Unexpected V16 state {sid} {status}')
    if failed_db != set(ids) or len(success_ids) != 101:
        raise RuntimeError('V16 and V17 failed/success ID sets disagree')
    for x in failed:
        r = B_by_id[int(x['sample_id'])]
        if (float(x['Mach']) != float(r['Mach']) or float(x['alpha']) != float(r['alpha'])
            or r['reference_status'] not in ('A_CERTIFIER', 'A_RAFFINER')):
            raise RuntimeError(f'V17/TEST mismatch ID={x["sample_id"]}')

    C = []
    for row in classical:
        if row.get('branch') != 'B':
            continue
        try:
            m, a, cr, ci = (float(row[x]) for x in ('Mach','alpha','cr_final','ci_final'))
        except (KeyError, ValueError, TypeError):
            continue
        if all(map(math.isfinite,(m,a,cr,ci))) and m >= 0 and a > 0 and ci > 1e-4:
            C.append((m,a,cr,ci))
    if len(C) < 150:
        raise RuntimeError('Insufficient accepted C11 B spectral references')
    reference_points = np.array([[x[0],x[1]] for x in C])
    c11_tree = cKDTree(reference_points)
    train_points = np.array([[float(x['Mach']),float(x['alpha'])] for x in anchor])
    train_tree = cKDTree(train_points)
    existing_points = np.array([[float(r['Mach']),float(r['alpha'])] for r in B if int(r['sample_id']) not in ids])
    existing_tree = cKDTree(existing_points)
    added = []
    proposals = []

    # Replace within the same subsonic Mach decile, and move the terminal
    # wedge into well-sampled M=1.472..1.486 classical support.
    super_failed = sorted((x for x in failed if float(x['Mach']) > 1), key=lambda x: int(x['sample_id']))
    super_rank = {int(r['sample_id']):i for i,r in enumerate(super_failed)}

    for x in sorted(failed,key=lambda y:int(y['sample_id'])):
        sid = int(x['sample_id'])
        m_old, a_old = float(x['Mach']), float(x['alpha'])
        is_super = m_old > 1
        if is_super:
            rank = super_rank[sid]
            target_m = 1.4728 + (1.485 - 1.4728) * rank / max(1, len(super_failed)-1)
            pool = [q for q in C if 1.470 <= q[0] <= 1.4855 and abs(q[0]-target_m)<.004]
            if len(pool) < 5:
                pool = [q for q in C if 1.470 <= q[0] <= 1.4855]
            if len(pool)<5:
                raise RuntimeError('Insufficient C11 support in B terminal wedge')
            local_alpha = sorted(q[1] for q in pool)
            target_a = local_alpha[int((.35 + .30*((rank*7)%19)/18)*(len(local_alpha)-1))]
        else:
            target_m = m_old
            target_a = a_old * .67
            # Keep each failed subsonic coordinate inside its original 0.1-Mach bin.
            m_bin = math.floor(m_old * 10 + 1e-10)
            pool = [q for q in C if math.floor(q[0] * 10 + 1e-10)==m_bin
                    and abs(q[0]-target_m)<.035 and .35*a_old < q[1] < .82*a_old]
            if len(pool)<5:
                raise RuntimeError(f'Insufficient C11 B subsonic source roots for ID={sid}')

        pool.sort(key=lambda q: ((q[0]-target_m)/.004)**2 + ((q[1]-target_a)/.020)**2)
        found = None
        for q in pool[:min(140,len(pool))]:
            for _ in range(80):
                nm = q[0] + rng.choice((-1,1))*rng.uniform(.00034,.00110)
                na = q[1] + rng.choice((-1,1))*rng.uniform(.00044,.00145)
                if nm <= 0 or na <= 0:
                    continue
                if is_super:
                    if not 1.470 <= nm <= 1.486:
                        continue
                else:
                    if nm > 1 or math.floor(nm*10+1e-10) != math.floor(m_old*10+1e-10):
                        continue
                    if not .3*a_old < na < .85*a_old:
                        continue
                z = np.array([nm,na])
                if c11_tree.query(z)[0] < MIN_C11:
                    continue
                if train_tree.query(z)[0] < MIN_TRAIN:
                    continue
                if existing_tree.query(z)[0] < MIN_TEST:
                    continue
                if added and min(math.hypot(nm-p[0],na-p[1]) for p in added) < MIN_NEW:
                    continue
                # Must remain inside an observed C11 alpha corridor at the
                # relevant Mach, rather than simply being near one root.
                nearby_alpha = [u[1] for u in C if abs(u[0]-nm)<=.002]
                if len(nearby_alpha)<6:
                    continue
                nearby_alpha.sort()
                lo = nearby_alpha[int(.12*(len(nearby_alpha)-1))]
                hi = nearby_alpha[int(.88*(len(nearby_alpha)-1))]
                if not lo < na < hi:
                    continue
                found = (nm,na,q[0],q[1],q[2],q[3])
                break
            if found is not None:
                break
        if found is None:
            raise RuntimeError(f'Could not place ID={sid}. No files have been created.')
        nm,na,refm,refa,refcr,refci = found
        added.append((nm,na))
        proposals.append(dict(sample_id=sid,branch='B',old_Mach=m_old,old_alpha=a_old,
                              Mach=nm,alpha=na,reason='V16_60_ATTEMPTS_NOT_CERTIFIED',
                              previous_task_type=x['task_type'],
                              near_C11_Mach=refm,near_C11_alpha=refa,
                              near_C11_cr=refcr,near_C11_ci=refci,
                              task_id=len(proposals),task_type='V18_REPLACEMENT'))

    prop_by_id = {int(p['sample_id']):p for p in proposals}
    A_new = [dict(row) for row in A]
    B_new = []
    for row in B:
        r = dict(row)
        sid = int(r['sample_id'])
        if sid in prop_by_id:
            p = prop_by_id[sid]
            r['Mach'],r['alpha'] = repr(p['Mach']),repr(p['alpha'])
            r['reference_status'] = 'A_CERTIFIER'
            r['coordinate_status'] = 'REPLACED_V18_TO_CERTIFY'
            r['task_id'] = str(p['task_id'])
            r['task_type'] = 'V18_REPLACEMENT'
        else:
            if sid in success_ids:
                r['reference_status'] = 'VALIDEE'
                r['coordinate_status'] = 'V16_CERTIFIED'
                r['task_id'] = ''
                r['task_type'] = ''
            elif r['reference_status'] != 'VALIDEE':
                raise RuntimeError(f'Unexpected retained B status: ID={sid}')
        B_new.append(r)
    for r in A_new:
        if int(r['sample_id']) in success_ids:
            r['reference_status'] = 'VALIDEE'
            r['coordinate_status'] = 'V16_CERTIFIED'
            r['task_id'] = ''
            r['task_type'] = ''
        elif r['reference_status'] != 'VALIDEE':
            raise RuntimeError(f'Unexpected retained A status: ID={r["sample_id"]}')

    if (len(A_new)!=2000 or len(B_new)!=2000 or len(proposals)!=23
        or Counter(r['reference_status'] for r in A_new) != {'VALIDEE':2000}
        or Counter(r['reference_status'] for r in B_new) != {'VALIDEE':1977,'A_CERTIFIER':23}):
        raise RuntimeError('Unexpected V18 TEST status counts')
    coords = []
    for r in sorted(A_new+B_new,key=lambda x:int(x['sample_id'])):
        coords.append({'sample_id':r['sample_id'],'branch':r['branch'],'Mach':r['Mach'],'alpha':r['alpha'],
                       'reference_status':r['reference_status']})
    if [int(r['sample_id']) for r in coords]!=list(range(4000)):
        raise RuntimeError('Invalid sorted 4000 IDs')

    tasks = [{k:p[k] for k in ('task_id','sample_id','branch','Mach','alpha','task_type')}
             for p in proposals]
    data = {
      'TEST_A_2000.csv':csv_bytes(A_new,list(A_new[0])),
      'TEST_B_2000.csv':csv_bytes(B_new,list(B_new[0])),
      'coordinates_4000_v1.csv':csv_bytes(coords,list(coords[0])),
      'classical_tasks_23.csv':csv_bytes(tasks,list(tasks[0])),
      'replacements_23_v1.csv':csv_bytes(proposals,list(proposals[0])),
    }
    manifest = {
        'campaign':'C31_V18_B23_CLASSICAL_REPLACEMENT_V1',
        'seed':SEED,
        'source_V16_TEST_A_sha256':digest(V16_TEST/'TEST_A_2000.csv'),
        'source_V16_TEST_B_sha256':digest(V16_TEST/'TEST_B_2000.csv'),
        'source_V16_SQLite_sha256':digest(V16_DB),
        'source_V17_B23_sha256':digest(V17_CSV),
        'source_C11_sha256':digest(C11_CSV),
        'source_TRAIN_B34_sha256':digest(TRAIN),
        'coordinates_sha256':hashlib.sha256(data['coordinates_4000_v1.csv']).hexdigest(),
        'test_A_sha256':hashlib.sha256(data['TEST_A_2000.csv']).hexdigest(),
        'test_B_sha256':hashlib.sha256(data['TEST_B_2000.csv']).hexdigest(),
        'tasks_sha256':hashlib.sha256(data['classical_tasks_23.csv']).hexdigest(),
        'n_total':4000,'n_A':2000,'n_B':2000,'n_A_certified':2000,'n_B_certified_existing':1977,
        'n_new_uncertified':23,'n_new_sub':4,'n_new_super':19,
        'min_distance_C11':MIN_C11,'min_distance_TRAIN_B34':MIN_TRAIN,
        'min_distance_other_TEST_B':MIN_TEST,'min_distance_new_points':MIN_NEW,
        'policy':'Proposed off-grid replacements informed only by C11 classical spectral support, not by PINN predictions; all 23 require independent spectral and modal QC.',
        'limitation':'19 terminal B cases have been moved into M=1.470..1.486: coverage near M=1.49 is reduced; do not claim identical Mach distribution to V16.',
        'source_input_files_are_immutable':True,
    }
    # Create result directory only after all validations and candidate proposals succeed.
    OUT.mkdir(parents=True,exist_ok=False)
    for name,content in data.items():
        (OUT/name).write_bytes(content)
    (OUT/'manifest_v1.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('V18_PREPARED 23 independent classical candidates: 19 SUPER, 4 SUB')
    print('A: 2000/2000 validated from previous data, unchanged coordinates')
    print('B: 1977 retained validated + 23 V18 proposals to certify')
    print('V16 TEST and SQLite unchanged; V17 CSV unchanged')
    print('New terminal SUPER coordinates restricted to M=1.470..1.486')
    for p in proposals:
        print(f"ID={p['sample_id']} {p['previous_task_type']:<16} M {p['old_Mach']:.6f}->{p['Mach']:.6f} alpha {p['old_alpha']:.6f}->{p['alpha']:.6f}")
    print('OUTPUT',OUT)

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit('V18 PREPARE STOP: '+repr(exc))
