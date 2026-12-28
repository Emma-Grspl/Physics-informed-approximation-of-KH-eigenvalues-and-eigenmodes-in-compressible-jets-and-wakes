#!/usr/bin/env python3
"""C31 V31: read-only audit of all classical QC candidates.

Inputs: ONLY committed V31 geometry, V31 V2 classical JSON/NPZ; no PINN
predictions, checkpoint tensors, or labels from earlier TEST V19 are read.
This is an integrity + diagnostic audit, NOT independent certification.

Install under $WORK/Part_III/code/scripts/analysis/.
  python -B code/scripts/analysis/c31_v31_reference_audit_v1.py
  python -B code/scripts/analysis/c31_v31_reference_audit_v1.py --write

--write creates a distinct V31_AUDIT_V1 directory in exclusive-create mode.
It never alters any existing V31 inputs.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis/C31_V31_FINAL_INDEPENDENT_V1'
GEOMETRY = BASE / 'GEOMETRY_V31_4000.csv'
MANIFEST = BASE / 'PRECOMMIT_V31.json'
RAWDIR = BASE / 'CLASSICAL_RAW_V2'
REPORT_DIR = ROOT / 'results/analysis/C31_V31_CLASSICAL_REFERENCE_AUDIT_V1'
STATUSES = {'CLASSICAL_CANDIDATE_QC_PASS', 'UNCERTIFIED_REFERENCE'}
CHECKS = ('match', 'parity', 'center', 'symmetry', 'phase', 'grid', 'finite')
STRATA = ('low_alpha', 'high_alpha', 'subsonic', 'supersonic')


def require(ok, message):
    if not ok:
        raise RuntimeError('AUDIT STOP: ' + message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def finite_float(value, field):
    try:
        x = float(value)
    except (ValueError, TypeError):
        raise RuntimeError(f'{field} is not numeric: {value!r}')
    require(math.isfinite(x), f'{field} not finite')
    return x


def read_geometry():
    require(GEOMETRY.is_file() and MANIFEST.is_file(), 'missing V31 precommit/geometry')
    doc = json.loads(MANIFEST.read_text())
    require(digest(GEOMETRY) == doc['geometry_sha256'], 'committed geometry SHA mismatch')
    require(doc['n'] == 4000, 'unexpected precommit count')
    with GEOMETRY.open(newline='') as f:
        geom = list(csv.DictReader(f))
    require(len(geom) == 4000, 'geometry row count != 4000')
    require([int(r['sample_id']) for r in geom] == list(range(4000)), 'invalid geometry IDs/order')
    seen = set()
    counts = Counter()
    for sid, row in enumerate(geom):
        b = row['branch']
        rg = row['region']
        require(b in 'AB' and rg in STRATA, f'invalid branch/stratum sample {sid}')
        require((sid < 2000) == (b == 'A'), f'wrong branch ordering sample {sid}')
        m, a = finite_float(row['Mach'], 'Mach'), finite_float(row['alpha'], 'alpha')
        pair = (b, m, a)
        require(pair not in seen, f'duplicate coordinate {sid}')
        seen.add(pair)
        counts[(b, rg)] += 1
    require(all(counts[(b, rg)] == 500 for b in 'AB' for rg in STRATA), 'wrong strata counts')
    return geom, doc


def accepted_roots(attempts):
    good = []
    for attempt in attempts:
        if attempt.get('accepted_root') is True:
            cr = finite_float(attempt.get('cr'), 'attempt cr')
            ci = finite_float(attempt.get('ci'), 'attempt ci')
            require(ci > 0, 'accepted growth rate must be positive')
            res = finite_float(attempt.get('root_residual'), 'root residual')
            require(0 <= res < 1e-8, 'accepted root residual invalid')
            good.append((cr, ci, int(attempt['source_global_index'])))
    return good


def has_pair(roots):
    return any(math.hypot(u[0]-v[0], u[1]-v[1]) < 1e-5
               for i, u in enumerate(roots) for v in roots[i+1:])


def failure_class(point):
    attempts = point.get('attempts', [])
    good = accepted_roots(attempts)
    if not good:
        return 'NO_ACCEPTED_ROOT'
    if len(good) == 1:
        return 'ONLY_ONE_ACCEPTED_ROOT'
    if not has_pair(good):
        return 'ROOTS_DISAGREE_OR_DIFFERENT_BRANCHES'
    # The V2 script does NOT store modal diagnostics on failed matched pairs.
    return 'MATCHED_ROOTS_BUT_MODAL_QC_OR_EXCEPTION_UNRESOLVED'


def audit():
    geom, precommit = read_geometry()
    require(RAWDIR.is_dir(), 'CLASSICAL_RAW_V2 missing')
    js = sorted(RAWDIR.glob('chunk_*.json'))
    ns = sorted(RAWDIR.glob('chunk_*.npz'))
    expected_json = [RAWDIR / f'chunk_{i:03d}.json' for i in range(200)]
    expected_npz = [RAWDIR / f'chunk_{i:03d}.npz' for i in range(200)]
    require(js == expected_json and ns == expected_npz,
            f'expected exactly 200 numbered JSON and NPZ: {len(js)} JSON, {len(ns)} NPZ')

    records, failures, candidates = [], [], []
    stat = Counter()
    reasons = Counter()
    source_chains = Counter()
    inputs = {'geometry': digest(GEOMETRY), 'precommit': digest(MANIFEST)}
    resid_l40, root_resids = [], []

    for chunk in range(200):
        path = expected_json[chunk]
        npz_path = expected_npz[chunk]
        doc = json.loads(path.read_text())
        require(doc['chunk'] == chunk and doc['n_total'] == 20 and doc['pilot'] is False,
                f'chunk metadata inconsistent: {chunk}')
        require(doc.get('producer_version') == 'C31_V31_CLASSICAL_NUMPY_JSON_FIX_V2',
                f'wrong V2 producer chunk {chunk}')
        require(doc.get('geometry_sha256') == precommit['geometry_sha256'],
                f'geometry mismatch chunk {chunk}')
        require(digest(npz_path) == doc['npz_sha256'], f'NPZ SHA mismatch chunk {chunk}')
        rows = doc['pointwise']
        require(len(rows) == 20, f'wrong number pointwise chunk {chunk}')
        passed_ids = []
        for j, p in enumerate(rows):
            sid = chunk*20 + j
            g = geom[sid]
            require(int(p['sample_id']) == sid, f'ID mismatch chunk {chunk}, pos {j}')
            require(p['branch'] == g['branch'], f'branch mismatch ID {sid}')
            require(abs(finite_float(p['Mach'], 'p.Mach') - float(g['Mach'])) < 5e-11,
                    f'Mach mismatch ID {sid}')
            require(abs(finite_float(p['alpha'], 'p.alpha') - float(g['alpha'])) < 5e-11,
                    f'alpha mismatch ID {sid}')
            status = p.get('status')
            require(status in STATUSES, f'invalid point status ID {sid}: {status}')
            b, region = g['branch'], g['region']
            stat[(b, region, 'total')] += 1
            stat[(b, 'all', 'total')] += 1
            attempts = p.get('attempts', [])
            require(isinstance(attempts, list), f'attempts not list ID {sid}')
            root_list = accepted_roots(attempts)
            for a in attempts:
                if a.get('accepted_root') is True:
                    root_resids.append(float(a['root_residual']))
            if status == 'CLASSICAL_CANDIDATE_QC_PASS':
                require(len(root_list) >= 2 and has_pair(root_list),
                        f'no independent C11-seed root pair ID {sid}')
                source_ids = [int(z) for z in p.get('source_C11_ids', [])]
                require(len(source_ids) == 2 and len(set(source_ids)) == 2,
                        f'non-distinct source ids ID {sid}')
                require(all(any(r[2] == s for r in root_list) for s in source_ids),
                        f'source IDs untraceable ID {sid}')
                diagnostics = p.get('diagnostics', {})
                checks = diagnostics.get('checks', {})
                require(all(checks.get(key) is True for key in CHECKS),
                        f'QC checks not all true ID {sid}')
                residual = finite_float(diagnostics.get('L40_independent_residual'), 'L40 residual')
                require(0 <= residual < 1e-6, f'L40 QC threshold violated ID {sid}')
                cr = finite_float(p.get('cr_ref_candidate'), 'cr candidate')
                ci = finite_float(p.get('ci_ref_candidate'), 'ci candidate')
                require(ci > 0, f'nonpositive candidate growth rate ID {sid}')
                require(any(abs(cr-r[0]) < 1e-12 and abs(ci-r[1]) < 1e-12 for r in root_list),
                        f'candidate not among roots ID {sid}')
                stat[(b, region, 'pass')] += 1
                stat[(b, 'all', 'pass')] += 1
                resid_l40.append(residual)
                passed_ids.append(sid)
                candidates.append({'sample_id':sid,'branch':b,'sampling_stratum':region,
                                   'Mach':g['Mach'],'alpha':g['alpha'],
                                   'cr_ref_candidate':cr,'ci_ref_candidate':ci,
                                   'L40_residual':residual,'source_1':source_ids[0],
                                   'source_2':source_ids[1]})
                source_chains[b] += 1
            else:
                category = failure_class(p)
                reasons[(b, category)] += 1
                failures.append({'sample_id':sid,'branch':b,'sampling_stratum':region,
                                 'Mach':g['Mach'],'alpha':g['alpha'],
                                 'reason':p.get('reason', ''),'diagnostic_category':category,
                                 'n_attempts':len(attempts),'n_accepted_roots':len(root_list),
                                 'any_modal_exception':any(x.get('reason') == 'MODAL_EXCEPTION' for x in attempts)})
            records.append({'sample_id':sid,'branch':b,'sampling_stratum':region,
                            'status':status,'attempt_count':len(attempts),'accepted_roots':len(root_list)})
        require(doc['n_candidates'] == len(passed_ids), f'chunk n_candidates mismatch {chunk}')
        with np.load(npz_path, allow_pickle=False) as modes:
            require(set(modes.files) == {'sample_id', 'y', 'p_real', 'p_imag'},
                    f'NPZ fields unexpected chunk {chunk}')
            ids = modes['sample_id']
            y = modes['y']
            pr, pi = modes['p_real'], modes['p_imag']
            require(ids.tolist() == passed_ids, f'NPZ ID/order mismatch chunk {chunk}')
            require(y.shape == (376,) and np.allclose(y, np.linspace(0.,15.,376), rtol=0, atol=1e-12),
                    f'NPZ grid mismatch chunk {chunk}')
            require(pr.shape == pi.shape == (len(passed_ids),376),
                    f'NPZ mode shape mismatch chunk {chunk}')
            require(np.isfinite(pr).all() and np.isfinite(pi).all(), f'nonfinite modes chunk {chunk}')
            require(np.allclose(pr[:,25], 1.0, rtol=0, atol=1e-8) and
                    np.allclose(pi[:,25], 0.0, rtol=0, atol=1e-8),
                    f'phase/anchor mismatch chunk {chunk}')
        inputs[f'chunk_{chunk:03d}.json'] = digest(path)
        inputs[f'chunk_{chunk:03d}.npz'] = doc['npz_sha256']

    require(len(records) == 4000 and len(candidates)+len(failures) == 4000,
            'inconsistent total records')
    def line(b, region):
        n = stat[(b,region,'total')]
        q = stat[(b,region,'pass')]
        return {'count': n, 'candidate_qc_pass':q, 'uncertified':n-q,
                'candidate_fraction':q/n if n else None}
    table = {b:{region:line(b,region) for region in ('all',)+STRATA} for b in 'AB'}
    counts = {b:dict(Counter({category:reasons[(b,category)] for category in
          ('NO_ACCEPTED_ROOT','ONLY_ONE_ACCEPTED_ROOT',
           'ROOTS_DISAGREE_OR_DIFFERENT_BRANCHES',
           'MATCHED_ROOTS_BUT_MODAL_QC_OR_EXCEPTION_UNRESOLVED')})) for b in 'AB'}
    report = {
        'campaign':'C31_V31_CLASSICAL_REFERENCE_AUDIT_V1',
        'classification':'PROVISIONAL_CANDIDATE_AUDIT_NOT_CERTIFICATION',
        'geometry_sha256':precommit['geometry_sha256'],
        'source_classical_v2_directory':str(RAWDIR.relative_to(ROOT)),
        'n_total':4000,'n_candidate_qc_pass':len(candidates),
        'n_uncertified':len(failures), 'by_branch_and_sampling_stratum':table,
        'failure_categories_by_branch':counts,
        'max_L40_matching_residual_of_candidates':max(resid_l40) if resid_l40 else None,
        'max_original_root_residual_of_accepted_attempts':max(root_resids) if root_resids else None,
        'input_sha256':inputs,
        'caveats':[
            'This audit checks data completeness, invariants, numerical QC metadata and modal data integrity.',
            'Two classical seeds can converge to the same wrong eigenvalue branch. Branch identity remains to be independently certified.',
            'L40 residual is an independent domain check, not a complete convergence/refinement study.',
            'No PINN predictions or modes were read, and failure points were not replaced.',
            'The four sampling strata overlap geometrically; reported rates refer to assigned strata.'
        ]
    }
    return report, candidates, failures


def print_report(report):
    print('========== V31 CLASSICAL REFERENCE AUDIT — PROVISIONAL ONLY ==========')
    print('GEOMETRY SHA',report['geometry_sha256'])
    print('CHUNKS 200 / 200; POINTS',report['n_total'])
    print('CANDIDATE QC PASS', report['n_candidate_qc_pass'],'/',report['n_total'],
          f"({100*report['n_candidate_qc_pass']/report['n_total']:.2f}%)")
    print('UNCERTIFIED',report['n_uncertified'])
    for branch in 'AB':
        print(f'\n========== BRANCH {branch} ==========')
        for rg, row in report['by_branch_and_sampling_stratum'][branch].items():
            print(f'{rg:12}  {row["candidate_qc_pass"]:4}/{row["count"]:4} '
                  f'({100*row["candidate_fraction"]:6.2f}%)  uncertified={row["uncertified"]:3}')
        print('UNCERTIFIED DIAGNOSTICS:')
        for key, n in report['failure_categories_by_branch'][branch].items():
            print('  ',key,n)
    print('\nMAX L40 RESIDUAL OF PASS CANDIDATES',report['max_L40_matching_residual_of_candidates'])
    print('MAX ROOT RESIDUAL OF ACCEPTED ATTEMPTS',report['max_original_root_residual_of_accepted_attempts'])
    print('ATTENTION: NO INDEPENDENT BRANCH CERTIFICATION OR FINAL PINN SCORING PERFORMED')


def write_outputs(report, candidates, failures):
    require(not REPORT_DIR.exists(), 'audit report output directory exists; refusing overwrite')
    REPORT_DIR.mkdir(parents=True, exist_ok=False)
    p = REPORT_DIR / 'AUDIT_PROVISIONAL_V31.json'
    with p.open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    for name, rows in [('QC_CANDIDATES_V1.csv',candidates),
                       ('UNCERTIFIED_POINTS_V1.csv',failures)]:
        q = REPORT_DIR / name
        with q.open('x',newline='') as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            else:
                f.write('sample_id\n')
    h = {p.name:digest(p) for p in REPORT_DIR.iterdir() if p.is_file()}
    with (REPORT_DIR/'OUTPUT_SHA256.json').open('x') as f:
        json.dump(h,f,indent=2,sort_keys=True)
        f.write('\n')
    print('AUDIT REPORT WRITTEN',REPORT_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',help='write a NEW audit-only directory, exclusively')
    args = parser.parse_args()
    result,candidates,failures = audit()
    print_report(result)
    if args.write:
        write_outputs(result,candidates,failures)
    else:
        print('READ-ONLY AUDIT COMPLETE; use --write for new provisional report')

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('V31 REFERENCE AUDIT STOP',repr(exc),file=sys.stderr)
        raise SystemExit(2)
