#!/usr/bin/env python3
"""C31 V18: independent classical certification on the 23 newly replaced B TEST coordinates.
Reads V16 test/task CSVs and frozen C11 roots; never reads PINN predictions.
Writes new immutable results to a separate SQLite database.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / 'code/scripts/analysis'
sys.path[:0] = [str(ROOT), str(ROOT / 'code/src'), str(SCRIPTS)]
import c31_oracle_rescue_v15 as v15

COORDDIR = ROOT / 'results/analysis/C31_V18_B23_CLASSICAL_REPLACEMENT_V1'
OUT = COORDDIR
TASKS = OUT / 'classical_tasks_23.csv'
MANIFEST = OUT / 'manifest_v1.json'
COORDS = COORDDIR / 'coordinates_4000_v1.csv'
DB = OUT / 'classical_v18.sqlite'
LOCK = OUT / 'classical_v18.lock'

SCHEMA = '''CREATE TABLE IF NOT EXISTS certification (
 task_id INTEGER PRIMARY KEY,
 sample_id INTEGER NOT NULL UNIQUE,
 branch TEXT NOT NULL,
 Mach REAL NOT NULL,
 alpha REAL NOT NULL,
 task_type TEXT NOT NULL,
 status TEXT NOT NULL,
 report BLOB NOT NULL,
 mode BLOB,
 report_sha256 TEXT NOT NULL,
 mode_sha256 TEXT,
 input_coordinates_sha256 TEXT NOT NULL
)'''
STATUS_TO_TYPE = {
    'A_CERTIFIER': 'V18_REPLACEMENT',
}

def digest(b):
    return hashlib.sha256(b).hexdigest()

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def inputs():
    for path in (TASKS, MANIFEST, COORDS, COORDDIR / 'TEST_A_2000.csv', COORDDIR / 'TEST_B_2000.csv'):
        if not path.is_file():
            raise RuntimeError('Missing input: ' + str(path))
    manifest = json.loads(MANIFEST.read_text())
    coordinate_sha = digest(COORDS.read_bytes())
    if manifest.get('coordinates_sha256') != coordinate_sha:
        raise RuntimeError('V18 coordinate SHA256 mismatch')
    if manifest.get('tasks_sha256') != digest(TASKS.read_bytes()):
        raise RuntimeError('V18 task SHA256 mismatch')
    tests = {}
    for branch in ('A', 'B'):
        rows = read_csv(COORDDIR / f'TEST_{branch}_2000.csv')
        if len(rows) != 2000:
            raise RuntimeError(f'TEST_{branch}_2000 must have exactly 2000 rows')
        if digest((COORDDIR / f'TEST_{branch}_2000.csv').read_bytes()) != manifest.get(f'test_{branch}_sha256'):
            raise RuntimeError(f'TEST_{branch} SHA mismatch')
        for r in rows:
            sid = int(r['sample_id'])
            if sid in tests or r['branch'] != branch:
                raise RuntimeError(f'Duplicate or wrong branch in TEST_{branch}: {sid}')
            tests[sid] = r
    if set(tests) != set(range(4000)):
        raise RuntimeError('Incomplete V18 test samples')
    coords = read_csv(COORDS)
    if len(coords) != 4000 or set(int(r['sample_id']) for r in coords) != set(range(4000)):
        raise RuntimeError('Invalid V18 consolidated 4000-coordinate table')
    for c in coords:
        r = tests[int(c['sample_id'])]
        if r['branch'] != c['branch'] or any(float(r[k]) != float(c[k]) for k in ('Mach','alpha')):
            raise RuntimeError(f'V18 consolidated/test mismatch ID={c["sample_id"]}')
    tasks = read_csv(TASKS)
    if len(tasks) != 23 or {int(r['task_id']) for r in tasks} != set(range(23)):
        raise RuntimeError('Task indices must be 0..22')
    if len({int(r['sample_id']) for r in tasks}) != 23:
        raise RuntimeError('Duplicate task sample ID')
    task_sids = set()
    for t in tasks:
        sid = int(t['sample_id'])
        r = tests[sid]
        if (r['reference_status'] != 'A_CERTIFIER' or t['task_type'] != 'V18_REPLACEMENT'
            or t['branch'] != 'B' or r['task_id'] != t['task_id']
            or r['branch'] != t['branch']
            or any(float(r[k]) != float(t[k]) for k in ('Mach','alpha'))):
            raise RuntimeError(f'Task/TEST mismatch ID={sid}')
        task_sids.add(sid)
    if (sum(r['reference_status'] == 'VALIDEE' for r in tests.values()) != 3977
        or sum(r['reference_status'] == 'A_CERTIFIER' for r in tests.values()) != 23
        or task_sids != {sid for sid,r in tests.items() if r['reference_status']=='A_CERTIFIER'}):
        raise RuntimeError('Expected 3977 retained reference statuses + 23 V18 tasks')
    return sorted(tasks, key=lambda r: int(r['task_id'])), coordinate_sha

@contextlib.contextmanager
def writable_db():
    OUT.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o660)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        con = sqlite3.connect(DB, timeout=120)
        try:
            con.execute('PRAGMA busy_timeout=120000')
            con.execute('PRAGMA journal_mode=DELETE')
            con.execute('PRAGMA synchronous=FULL')
            con.execute(SCHEMA)
            yield con
        finally:
            con.close()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

def already_done(task_id):
    if not DB.is_file():
        return None
    with contextlib.closing(sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True)) as con:
        return con.execute('SELECT status FROM certification WHERE task_id=?', (task_id,)).fetchone()

def save_result(task, coordinate_sha, report, mode):
    blob = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    tid = int(task['task_id'])
    with writable_db() as con:
        existing = con.execute('SELECT report_sha256 FROM certification WHERE task_id=?', (tid,)).fetchone()
        if existing:
            if existing[0] != digest(blob):
                raise RuntimeError(f'Refusing overwrite of task {tid}')
            return
        con.execute('BEGIN IMMEDIATE')
        con.execute('INSERT INTO certification VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', (
            tid, int(task['sample_id']), task['branch'], float(task['Mach']), float(task['alpha']),
            task['task_type'], report['status'], blob, mode, digest(blob),
            digest(mode) if mode is not None else None, coordinate_sha))
        con.commit()

def run_one(task, coordinate_sha, extra):
    import numpy as np
    import torch
    import c31_onepoint_run_v2 as core
    from c31_cold40_run_v8 import attempt_seed

    tid = int(task['task_id'])
    sid = int(task['sample_id'])
    branch = task['branch']
    M, alpha = float(task['Mach']), float(task['alpha'])
    if not all(math.isfinite(x) for x in (M, alpha)) or M < 0 or alpha <= 0:
        raise RuntimeError('Invalid coordinate')
    if already_done(tid):
        print('ALREADY_SAVED', tid, sid, flush=True)
        return
    core.MACH = M
    core.ALPHA = alpha
    torch.set_num_threads(1)
    seeds = v15.eligible_seeds(branch, M, alpha, 10 + extra)
    accepted, attempts = [], []
    started = time.monotonic()
    for seed in seeds:
        source_id = seed['source_C11_global_index']
        # Distinct C11 sources; v8 first, log(ci) as low-growth fallback.
        for method in ('v8', 'log_ci'):
            t0 = time.monotonic()
            trial = {
                'source_C11_global_index': source_id,
                'source_Mach': seed['source_Mach'], 'source_alpha': seed['source_alpha'],
                'seed_cr': seed['seed_cr'], 'seed_ci': seed['seed_ci'], 'method': method,
            }
            try:
                if method == 'v8':
                    result = attempt_seed(branch, M, alpha, seed['seed_cr'], seed['seed_ci'])
                else:
                    result = v15.direct_log_ci(branch, M, alpha, seed['seed_cr'], seed['seed_ci'])
                trial.update(v15.slim_trial(result))
                trial['numeric_pass'] = bool(result.get('success'))
                if trial['numeric_pass']:
                    accepted.append({
                        'source_C11_global_index': source_id,
                        'cr': float(result['cr']), 'ci': float(result['ci']),
                        'root_residual': result.get('root_residual'),
                        'independent_residual': result.get('independent_residual'),
                        'origin': 'V18_' + method,
                    })
            except Exception as exc:
                trial.update(reason='EXCEPTION', numeric_pass=False,
                             error=repr(exc), traceback=traceback.format_exc()[-1000:])
            trial['wall_seconds'] = round(time.monotonic() - t0, 4)
            attempts.append(trial)
            print('V18_ATTEMPT', tid, sid, len(attempts), source_id, method,
                  trial.get('reason'), trial.get('numeric_pass'), flush=True)
            # Run the alternative method only if the first method failed.
            if trial['numeric_pass']:
                break
        state, cluster, _ = v15.decide(
            accepted, lambda group: v15.numerical_repetition_valid(group, branch))
        if state == 'RESCUED_VERIFIED':
            break
    state, cluster, clusters = v15.decide(
        accepted, lambda group: v15.numerical_repetition_valid(group, branch))
    mode = None
    selection = None
    if state == 'RESCUED_VERIFIED':
        chosen = min(cluster, key=lambda x: float(x.get('independent_residual') or 1e99))
        p, diag = core.reconstruct(branch, chosen['cr'], chosen['ci'])
        if not np.isfinite(p).all() or len(p) != len(core.Y):
            state = 'MODE_RECONSTRUCTION_FAILED'
        else:
            fh = io.BytesIO()
            np.savez_compressed(fh, y=core.Y,
                                p_real=np.asarray(p).real,
                                p_imag=np.asarray(p).imag)
            mode = fh.getvalue()
            selection = {
                'cr': chosen['cr'], 'ci': chosen['ci'],
                'source_C11_global_indices': sorted({x['source_C11_global_index'] for x in cluster}),
                'n_agreeing_roots': len(cluster),
                'spectral_max_pairwise_spread': max(
                    abs(complex(u['cr'], u['ci']) - complex(w['cr'], w['ci']))
                    for u in cluster for w in cluster),
                'root_residual': chosen.get('root_residual'),
                'independent_residual': chosen.get('independent_residual'),
                'matching_L15': float(diag['match']['complex_gamma_mismatch_at_match']),
                'mode_grid_n': len(p),
            }
    report = {
        'campaign': 'C31_V18_B23_CLASSICAL_REPLACEMENT_V1', 'status': state,
        'task_id': tid, 'task_type': task['task_type'],
        'sample_id': sid, 'branch': branch, 'Mach': M, 'alpha': alpha,
        'coordinate_sha256': coordinate_sha, 'reference_independent_of_PINN': True,
        'seed_sources': 'C11 classical spectral roots only; no PINN predictions or historical roots from altered coordinates',
        'spectral_repeat_tolerance': v15.REPEAT_SPECTRAL_TOL,
        'modal_repeat_tolerance': v15.REPEAT_MODAL_TOL,
        'extra_C11_neighbors': extra, 'all_accepted_roots': accepted,
        'groups': [{'n': len(g), 'source_ids': sorted({x['source_C11_global_index'] for x in g}),
                    'roots': [[x['cr'], x['ci']] for x in g]} for g in clusters],
        'attempts': attempts, 'selected': selection,
        'elapsed_wall_s': time.monotonic() - started,
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    save_result(task, coordinate_sha, report, mode)
    print('V18_DONE', tid, sid, branch, state, 'attempts', len(attempts), flush=True)

def status():
    tasks, coordinate_sha = inputs()
    print('V18 inputs OK:', len(tasks), 'tasks', 'coordinates_sha256=', coordinate_sha)
    if not DB.is_file():
        print('No V18 results yet')
        return
    with contextlib.closing(sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True)) as con:
        print('SQLite integrity:', con.execute('PRAGMA integrity_check').fetchone()[0])
        records = con.execute('SELECT task_id,sample_id,branch,Mach,alpha,task_type,status,report,mode,report_sha256,mode_sha256,input_coordinates_sha256 FROM certification').fetchall()
    bad = []
    from collections import Counter
    counts = Counter()
    for tid, sid, br, m, a, typ, state, report, mode, rsha, msha, input_sha in records:
        t = tasks[int(tid)]
        if (int(t['sample_id']) != sid or t['branch'] != br
            or float(t['Mach']) != m or float(t['alpha']) != a
            or t['task_type'] != typ or input_sha != coordinate_sha
            or digest(report) != rsha or (digest(mode) if mode is not None else None) != msha
            or ((mode is not None) != (state == 'RESCUED_VERIFIED'))):
            bad.append(tid)
        counts[(br, typ, state)] += 1
    print('Stored results:', len(records), 'of 23; bad records:', bad)
    for k, n in sorted(counts.items()):
        print(' | '.join(map(str, k)), n)
    print('Missing task IDs:', [int(t['task_id']) for t in tasks if int(t['task_id']) not in {r[0] for r in records}])

def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--status', action='store_true')
    group.add_argument('--task-index', type=int)
    ap.add_argument('--extra', type=int, default=20)
    args = ap.parse_args()
    try:
        if args.status:
            status()
            return
        tasks, coordinate_sha = inputs()
        if args.preflight:
            print('PREFLIGHT V18 OK: 4000 coordinates, 23 tasks, 3977 retained references; A=0 B=23')
            return
        if not 0 <= args.task_index < len(tasks):
            raise RuntimeError('Invalid task index')
        if not 0 <= args.extra <= 70:
            raise RuntimeError('--extra must be 0..70')
        run_one(tasks[args.task_index], coordinate_sha, args.extra)
    except Exception as exc:
        print('V18 STOP:', repr(exc), file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)

if __name__ == '__main__':
    main()
