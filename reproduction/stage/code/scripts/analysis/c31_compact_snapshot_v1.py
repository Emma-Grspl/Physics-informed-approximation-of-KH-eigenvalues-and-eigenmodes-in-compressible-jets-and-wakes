#!/usr/bin/env python3
"""Immutable, lossless C31 V9 compact snapshot to STORE (never changes source)."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE_REL = 'results/analysis/C31_independent4000_v9'
CATEGORIES = {
    'oracle': 'oracle/pointwise',
    'benchmark': 'benchmark/pointwise',
    'continuation': 'continuation/pointwise',
    'scores': 'scores',
}
MODE_CATEGORIES = {
    'oracle': 'oracle/modes',
    'pinn': 'benchmark/modes',
}
FROZEN = [
    'FROZEN_OFFGRID_COORDINATES_V9.csv',
    'FROZEN_OFFGRID_MANIFEST_V9.json',
    'FROZEN_CONTINUATION_ROUTES_V9.csv',
]

def fail(message):
    raise RuntimeError(message)

def read_stable(path):
    if path.is_symlink() or not path.is_file():
        fail(f'Not a regular source file: {path}')
    st0 = path.stat()
    data = path.read_bytes()
    st1 = path.stat()
    if (st0.st_ino, st0.st_size, st0.st_mtime_ns) != (st1.st_ino, st1.st_size, st1.st_mtime_ns):
        fail(f'Source changed during read (retry later): {path}')
    if len(data) != st0.st_size:
        fail(f'Incorrect read size: {path}')
    return data

def normalized_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=True)
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return value

def csv_from_reports(outpath, rows):
    if not rows:
        with outpath.open('w', encoding='utf-8', newline='') as fp:
            csv.writer(fp).writerow(['sample_id', 'branch', 'status'])
        return
    # Original JSON appears verbatim in raw_results.zip. Nested objects are JSON strings here.
    preferred = ['sample_id', 'branch', 'status', 'Mach', 'alpha']
    keys = set().union(*(row.keys() for row in rows))
    fieldnames = [k for k in preferred if k in keys] + sorted(keys - set(preferred))
    with outpath.open('w', encoding='utf-8', newline='') as fp:
        wr = csv.DictWriter(fp, fieldnames=fieldnames)
        wr.writeheader()
        for row in sorted(rows, key=lambda d: (int(d.get('sample_id', -1)), str(d.get('branch', '')))):
            wr.writerow({k: normalized_value(row.get(k)) for k in fieldnames})

def process_modes(outpath, dataset):
    arrays = {}
    for name, samples in dataset.items():
        if not samples:
            arrays[name + '_sample_id'] = np.empty(0, dtype=np.int64)
            arrays[name + '_branch'] = np.empty(0, dtype='<U1')
            for field in ('y', 'p_real', 'p_imag'):
                arrays[name + '_' + field] = np.empty((0, 376), dtype=np.float64)
            continue
        samples.sort(key=lambda v: (v[0], v[1]))
        keys = [(sid, branch) for sid, branch, _ in samples]
        if len(keys) != len(set(keys)):
            fail(f'Duplicate mode keys in {name}')
        arrays[name + '_sample_id'] = np.asarray([x[0] for x in samples], dtype=np.int64)
        arrays[name + '_branch'] = np.asarray([x[1] for x in samples], dtype='<U1')
        for field in ('y', 'p_real', 'p_imag'):
            arrays[name + '_' + field] = np.stack([sample[2][field] for sample in samples])
    np.savez_compressed(outpath, **arrays)

def slurm_has_c31():
    if not os.environ.get('USER'):
        fail('USER missing for Slurm check')
    result = subprocess.run(['squeue', '-h', '-u', os.environ['USER'], '-o', '%j'],
                            text=True, capture_output=True)
    if result.returncode != 0:
        fail('Cannot query Slurm: ' + result.stderr.strip())
    return [x for x in result.stdout.splitlines() if x.startswith(('C31', 'C30'))]

def run(args):
    root = Path(args.project).resolve()
    base = root / BASE_REL
    if not base.is_dir():
        fail(f'C31 V9 source directory not found: {base}')
    store_raw = os.environ.get('STORE')
    if not store_raw or not Path(store_raw).is_dir():
        fail('STORE variable is not defined or is inaccessible')
    store = Path(store_raw).resolve()
    dest = (Path(args.dest).resolve() if args.dest else store / 'Part_III_ARCHIVES/04_C31_COMPACT_SNAPSHOTS')
    if dest != store and store not in dest.parents:
        fail('Destination must reside under STORE, never under WORK')
    if args.final:
        jobs = slurm_has_c31()
        if jobs:
            fail(f'Cannot run final snapshot with C31/C30 jobs active or pending: {jobs[:12]}')

    all_files = {}
    counts = {}
    for key, rel in ([(k, v) for k, v in CATEGORIES.items()] +
                     [('mode_' + k, v) for k, v in MODE_CATEGORIES.items()]):
        source_dir = base / rel
        if not source_dir.is_dir():
            fail(f'Missing source directory: {source_dir}')
        suffix = '.npz' if key.startswith('mode_') else '.json'
        paths = sorted(source_dir.glob('*' + suffix))
        counts[key] = len(paths)
        for path in paths:
            relative = path.relative_to(root).as_posix()
            if relative in all_files:
                fail(f'Duplicate path: {relative}')
            all_files[relative] = read_stable(path)
    for name in FROZEN:
        path = base / name
        all_files[path.relative_to(root).as_posix()] = read_stable(path)

    # Check each JSON report for an unambiguous ID and branch.
    reports = {}
    json_keys = {}
    for category, rel in CATEGORIES.items():
        rows = []
        indexed = set()
        for relative, data in all_files.items():
            if not relative.startswith(f'{BASE_REL}/{rel}/') or not relative.endswith('.json'):
                continue
            try:
                row = json.loads(data)
            except Exception as exc:
                fail(f'Invalid JSON {relative}: {exc}')
            if not isinstance(row, dict):
                fail(f'Not an object: {relative}')
            try:
                sid = int(row['sample_id'])
                branch = row['branch']
            except (KeyError, ValueError, TypeError) as exc:
                fail(f'Missing report identity in {relative}: {exc}')
            if branch not in ('A', 'B') or sid not in range(4000):
                fail(f'Invalid report identity: {relative}')
            key = sid, branch
            if key in indexed:
                fail(f'Duplicate report identity in {category}: {key}')
            indexed.add(key)
            rows.append(row)
        reports[category] = rows
        json_keys[category] = indexed

    modes = {'oracle': [], 'pinn': []}
    patterns = {
        'oracle': re.compile(r'^C31V9_REF_(\d{4})_([AB])\.npz$'),
        'pinn': re.compile(r'^C31V9_(\d{4})_([AB])_PINN\.npz$'),
    }
    for category, rel in MODE_CATEGORIES.items():
        for relative, data in all_files.items():
            if not relative.startswith(f'{BASE_REL}/{rel}/') or not relative.endswith('.npz'):
                continue
            match = patterns[category].fullmatch(Path(relative).name)
            if not match:
                fail(f'Unexpected NPZ mode filename: {relative}')
            sid, branch = int(match.group(1)), match.group(2)
            parent = 'oracle' if category == 'oracle' else 'benchmark'
            if (sid, branch) not in json_keys[parent]:
                fail(f'Mode without corresponding {parent} JSON: {relative}')
            try:
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    if set(z.files) != {'y', 'p_real', 'p_imag'}:
                        fail(f'Unexpected NPZ fields {relative}: {z.files}')
                    datum = {k: np.array(z[k], copy=True) for k in ('y', 'p_real', 'p_imag')}
            except Exception as exc:
                fail(f'Cannot read mode {relative}: {exc}')
            for k, arr in datum.items():
                if arr.shape != (376,) or arr.dtype != np.float64:
                    fail(f'Unexpected mode shape/dtype: {relative}, {k}, {arr.shape}, {arr.dtype}')
            modes[category].append((sid, branch, datum))

    # A snapshot is only accepted when scalar reports and modal data agree.
    mode_keys = {name: {(sid, branch) for sid, branch, _ in items}
                 for name, items in modes.items()}
    for row in reports['oracle']:
        key = (int(row['sample_id']), row['branch'])
        verified = row.get('status') == 'REPEATED_NUMERICALLY_VERIFIED'
        if verified != (key in mode_keys['oracle']):
            fail(f'Oracle JSON/NPZ status mismatch at {key}; retry after tasks complete')
    for key in json_keys['benchmark']:
        if key not in mode_keys['pinn']:
            fail(f'Benchmark JSON/NPZ mismatch at {key}; retry after tasks complete')
    if args.final:
        for category in ('oracle', 'benchmark', 'continuation', 'scores'):
            if len(reports[category]) != 4000:
                fail(f'Final snapshot refused: {category} has {len(reports[category])}/4000 reports')

    now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name = f'C31_V9_COMPACT_{"FINAL" if args.final else "PREVIEW"}_V1_{now}'
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / name
    temp = dest / (name + '.partial')
    if out.exists() or temp.exists():
        fail('Snapshot destination already exists; avoid overwrite')
    temp.mkdir()
    for category, rows in reports.items():
        csv_from_reports(temp / f'{category}.csv', rows)
    process_modes(temp / 'modes.npz', modes)

    zip_path = temp / 'raw_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         allowZip64=True) as archive:
        for relative in sorted(all_files):
            archive.writestr(relative, all_files[relative])
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            fail('Raw archive CRC check failed')
        for relative, data in all_files.items():
            if hashlib.sha256(archive.read(relative)).digest() != hashlib.sha256(data).digest():
                fail(f'Raw ZIP internal mismatch: {relative}')

    with (temp / 'RAW_SHA256SUMS.tsv').open('w', encoding='utf-8') as fp:
        fp.write('sha256\tbytes\trelative_path\n')
        for relative, data in sorted(all_files.items()):
            fp.write(f'{hashlib.sha256(data).hexdigest()}\t{len(data)}\t{relative}\n')

    metadata = {
        'version': 'C31_V9_COMPACT_SNAPSHOT_V1',
        'created_utc': now,
        'snapshot_type': 'FINAL' if args.final else 'PREVIEW',
        'snapshot_is_not_atomic_during_live_jobs': not args.final,
        'source_root': str(base),
        'raw_files_count': len(all_files),
        'json_reports': {k: len(v) for k, v in reports.items()},
        'npz_modes': {k: len(v) for k, v in modes.items()},
        'all_sources_left_unchanged': True,
        'archive_includes': 'oracle, benchmark, continuation, scores, frozen coordinates/routes/manifest',
        'archive_excludes': 'slurm_logs, slurm_ids, code, external checkpoints',
        'how_to_restore': 'unzip raw_results.zip -d /your/restoration/root',
    }
    (temp / 'snapshot_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    with (temp / 'EXPORT_SHA256SUMS.txt').open('w', encoding='utf-8') as fp:
        for path in sorted(temp.iterdir()):
            if path.name == 'EXPORT_SHA256SUMS.txt':
                continue
            fp.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n')
    temp.rename(out)
    print('SNAPSHOT_VERIFIED:', out, flush=True)
    print('JSON reports:', metadata['json_reports'], flush=True)
    print('Individual modes:', metadata['npz_modes'], flush=True)
    print('Raw files archived:', len(all_files), flush=True)
    print('WORK FILES CHANGED: 0; WORK INODES FREED: 0', flush=True)
    print('NOTE: Do not remove original V9 per-point files while V9/V11 and score readers require them.', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default='.', help='Root of Part_III')
    p.add_argument('--dest', help='Snapshot parent directory under STORE')
    p.add_argument('--final', action='store_true', help='Require C31 jobs absent and all four JSON campaigns 4000/4000')
    try:
        run(p.parse_args())
    except Exception as exc:
        print('STOP:', exc, file=sys.stderr)
        sys.exit(2)
