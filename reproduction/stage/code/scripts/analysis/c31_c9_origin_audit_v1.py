#!/usr/bin/env python3
"""C31 read-only source discovery for the true original C9 production policy.

Reads existing project files; writes only a NEW, non-overwriting C31 zip and summary.
Does not perform shooting, load checkpoints, launch Slurm, or edit frozen sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

TEXT_EXTS = {'.py', '.sh', '.slurm', '.json', '.md', '.txt', '.yaml', '.yml', '.csv'}
SOURCE_EXTS = {'.py', '.sh', '.slurm'}
C9_NAME = re.compile(r'(?<![a-z0-9])c0?9(?![a-z0-9])|^c0?9(?=[_-])', re.I)
EARLIER_NAME = re.compile(r'^c0?[1-9](?=[a-z_-])', re.I)
HITS = ('seed_cr', 'seed_ci', 'continuation', 'nearest', 'neighbour', 'neighbor',
        'solve_with_fallbacks', 'solve_once', 'least_squares', 'cKDTree',
        'previous', 'interpolation', 'branch', 'C9', 'C09')
MAX_SIZE = 2_000_000


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.', help='Part_III root')
    args = ap.parse_args()
    root = Path(args.root).resolve()
    required = root / 'code/src/classical_solver/riccati_shooting.py'
    if not required.is_file():
        raise RuntimeError(f'Not the Part_III checkout, missing {required}')

    selected: dict[Path, str] = {}
    candidates = []
    for directory in ('code/scripts/classical', 'code/scripts/hpc',
                      'code/scripts/analysis', 'code/scripts/learning'):
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in SOURCE_EXTS:
                continue
            if path.stat().st_size > MAX_SIZE:
                continue
            name = path.stem
            content = path.read_text(errors='replace')
            lower = content.lower()
            is_c9 = bool(C9_NAME.search(name))
            is_earlier = bool(EARLIER_NAME.search(name))
            owns_c9_and_roots = (('c9' in lower or 'c09' in lower)
                                 and ('solve_with_fallbacks' in lower or 'solve_once' in lower
                                      or 'least_squares' in lower))
            upstream_root = is_earlier and ('seed_cr' in lower or 'seed_ci' in lower) and (
                'solve_with_fallbacks' in lower or 'solve_once' in lower or 'least_squares' in lower)
            if is_c9 or (owns_c9_and_roots and not name.lower().startswith(('c10', 'c11', 'c30', 'c31'))) or upstream_root:
                role = ('C9_FILENAME' if is_c9 else 'PRE_C10_ROOT_PRODUCER')
                selected[path] = role
                matching = [(i, line.strip()) for i, line in enumerate(content.splitlines(), 1)
                            if any(h.lower() in line.lower() for h in HITS)]
                candidates.append({'path': path.relative_to(root).as_posix(), 'reason': role,
                                   'evidence': [{'line': i, 'text': line[:230]} for i, line in matching[:40]],
                                   'hit_count': len(matching)})

    for directory in ('assets/manifests/classical_global_v1',
                      'classical_ref/spectral/C9',
                      'results/classical/global_v1'):
        base = root / directory
        if not base.is_dir():
            continue
        # No large dataset or numerical shard collection.
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in TEXT_EXTS:
                continue
            if path.stat().st_size > MAX_SIZE:
                continue
            rel = path.relative_to(base)
            if len(rel.parts) > 4:
                continue
            if C9_NAME.search(path.name) or (directory == 'classical_ref/spectral/C9'
                                                 and path.suffix.lower() in {'.json', '.md', '.txt'}):
                selected[path] = 'C9_MANIFEST_OR_STATUS'

    # A source/manifest listing in the user archive does not prove its historical policy.
    output = root / 'C31_C9_ORIGIN_SOURCES_V1_20261019.zip'
    summary_path = root / 'C31_C9_ORIGIN_AUDIT_V1_20261019.json'
    for p in (output, summary_path):
        if p.exists():
            raise RuntimeError(f'Refusing to overwrite existing audit: {p}')

    files = []
    for path, reason in sorted(selected.items(), key=lambda x: str(x[0])):
        files.append({'path': path.relative_to(root).as_posix(), 'reason': reason,
                      'size_bytes': path.stat().st_size, 'sha256': sha(path)})
    summary = {'status': 'SOURCE_DISCOVERY_ONLY_NOT_PRODUCTION_CERTIFICATION',
               'n_sources': len(candidates), 'n_files': len(files),
               'original_c9_filename_hits': sum(p['reason']=='C9_FILENAME' for p in files),
               'files': files, 'source_signatures': candidates,
               'warning': 'Only included small source and metadata files. This cannot establish that the producer code matches the frozen C9 data without checking provenance.'}

    with output.open('xb') as handle:
        with ZipFile(handle, 'w', ZIP_DEFLATED) as z:
            for entry in files:
                p = root / entry['path']
                z.write(p, entry['path'])
            z.writestr('C31_C9_ORIGIN_AUDIT_V1_20261019.json',
                       json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    with summary_path.open('x') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write('\n')

    print('========== C31 C9 ORIGINAL PRODUCER DISCOVERY ==========')
    print('Candidate scripts:', len(candidates), 'total packed files:', len(files))
    for c in candidates:
        print('\nFILE:', c['path'], 'ROLE:', c['reason'])
        for hit in c['evidence'][:12]:
            print(f"  {hit['line']}: {hit['text']}")
    print('\nArchive:', output)
    print('Audit summary:', summary_path)
    print('Archive SHA256:', sha(output))
    print('Source files and checkpoints: UNCHANGED; no jobs submitted.')
    if not candidates:
        print('NOTE: NO C9/UPSTREAM SOURCE FOUND in scanned code/scripts trees;'
              ' frozen C9 dataset alone cannot reveal original initialization policy.')


if __name__ == '__main__':
    main()
