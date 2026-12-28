#!/usr/bin/env python3
"""C31 V38b — V22 raw SQLite forensic, no solver, no data modification.

Classifies saved coordinates by origin and recorded internal convergence flags.
A coordinate is NOT evidence of a correct eigenpair without modal reconstruction
and verification. Matching V19 is retrospective diagnostic, not seed selection.
"""
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path.cwd() / 'results' / 'analysis'
V22 = BASE / 'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
RAW = V22 / 'raw' / 'chunks'


def csv_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in ('1', 'true', 'yes')
    return value == 1 if isinstance(value, int) else False


def root_pair(mapping):
    if not isinstance(mapping, dict):
        return None
    for kr, ki in (('cr', 'ci'), ('accepted_cr', 'accepted_ci'),
                   ('root_cr', 'root_ci'), ('solution_cr', 'solution_ci')):
        if kr in mapping and ki in mapping:
            x, y = number(mapping[kr]), number(mapping[ki])
            if x is not None and y is not None:
                return complex(x, y)
    return None


refs, original = {}, {}
for b in 'AB':
    for row in csv_rows(V19 / f'TEST_{b}_2000.csv'):
        sid = int(row['sample_id'])
        assert sid not in refs and row['branch'] == b
        refs[sid] = complex(float(row['cr_ref']), float(row['ci_ref']))
    for row in csv_rows(V22 / f'scores/RANDOM_SHOOTING_{b}_2000.csv'):
        sid = int(row['sample_id'])
        assert sid not in original and row['branch'] == b
        original[sid] = row
assert set(refs) == set(original) == set(range(4000)), 'V19/V22 IDs mismatch'

files = sorted(RAW.glob('chunk_*.sqlite'))
assert {p.name for p in files} == {f'chunk_{i:03d}.sqlite' for i in range(200)}, 'Expected 200 V22 SQLite chunks'

found = defaultdict(list)  # sid -> list of candidate (category, root, internal_status, context)
seen = set()
metrics = defaultdict(Counter)
examples = {}  # (branch, category) -> compact sample
attempt_key_shapes = Counter()
trial_reasons = defaultdict(Counter)


def record(sid, source, root, internal, detail):
    if root is None:
        return
    found[sid].append((source, root, internal, detail))


for path in files:
    uri = f'file:{path.resolve()}?mode=ro'
    con = sqlite3.connect(uri, uri=True)
    con.execute('PRAGMA query_only=ON')
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert 'results' in tables, f'{path}: results table missing'
        for sid, branch, M, alpha, raw in con.execute(
            'SELECT sample_id, branch, Mach, alpha, result_json FROM results'
        ):
            sid = int(sid)
            assert sid in refs and sid not in seen, f'duplicate/out-of-range {sid}'
            assert branch == ('A' if sid < 2000 else 'B'), f'{sid}: branch mismatch'
            row = original[sid]
            assert abs(float(M)-float(row['Mach'])) < 1e-8
            assert abs(float(alpha)-float(row['alpha'])) < 1e-8
            seen.add(sid)
            payload = json.loads(raw)
            measurement = payload.get('measurement', {})
            assert isinstance(measurement, dict), f'No measurement dict {sid}'
            trials = measurement.get('trials', [])
            assert isinstance(trials, list), f'Invalid trials {sid}'
            b = branch
            qc = flag(row['numeric_and_parity_qc'])
            metrics[b]['qc_pass' if qc else 'qc_fail'] += 1
            metrics[b]['trial_count'] += len(trials)
            accepted = root_pair(measurement)  # accepted_cr / accepted_ci, if finite
            if accepted is not None:
                record(sid, 'measurement_accepted', accepted, 'top_level_accepted', '')
            for t_index, t in enumerate(trials):
                if not isinstance(t, dict):
                    metrics[b]['non_dictionary_trials'] += 1
                    continue
                reason = t.get('reason', t.get('v8_original_reason', '<no reason>'))
                trial_reasons[b][str(reason)[:120]] += 1
                p = root_pair(t)
                if p is not None:
                    internal = ('trial_success' if flag(t.get('success')) else
                                'trial_failure_or_unknown')
                    record(sid, 'trial_cr_ci', p, internal, f'trial={t_index}; reason={reason}')
                polish = t.get('v8_polish')
                if isinstance(polish, dict):
                    p = root_pair(polish)
                    if p is not None:
                        record(sid, 'polish_summary_cr_ci', p, 'polish_summary', f'trial={t_index}')
                    ps = polish.get('polish_attempts', [])
                    if isinstance(ps, list):
                        for pi, pa in enumerate(ps):
                            if not isinstance(pa, dict):
                                continue
                            solver = pa.get('solver', {})
                            checks = pa.get('checks', {})
                            p = root_pair(solver)
                            if p is not None:
                                solver_ok = flag(solver.get('accepted')) if isinstance(solver, dict) else False
                                check_ok = flag(checks.get('root_accepted')) if isinstance(checks, dict) else False
                                internal = 'solver_and_root_accepted' if solver_ok and check_ok else (
                                    'solver_accepted_only' if solver_ok else 'solver_not_accepted')
                                record(sid, 'polish_solver_cr_ci', p, internal,
                                       f'trial={t_index}; polish_attempt={pi}')
                attempts = t.get('root_attempts', [])
                if isinstance(attempts, list):
                    for ra in attempts:
                        if isinstance(ra, dict):
                            attempt_key_shapes[tuple(sorted(ra.keys()))] += 1
                            # Don't use bare solver-internal start vectors as solutions.
                            rp = root_pair(ra)
                            if rp is not None:
                                state = 'root_attempt_accepted' if flag(ra.get('accepted')) else 'root_attempt_unaccepted'
                                record(sid, 'root_attempt_cr_ci', rp, state, f'trial={t_index}')
            if not qc:
                for category, candidate_list in (
                    ('trial_with_cr_ci', [t for t in trials if root_pair(t) is not None]),
                    ('has_polish', [t for t in trials if isinstance(t,dict) and isinstance(t.get('v8_polish'),dict)]),
                    ('no_candidates_detected', [1] if not found.get(sid) else []),
                ):
                    if candidate_list and (b, category) not in examples:
                        sample = {'sample_id':sid, 'file':path.name,
                                  'trial_count':len(trials), 'measurement_keys':sorted(measurement.keys()),
                                  'trial_keys':[sorted(t.keys()) for t in trials[:2] if isinstance(t,dict)],
                                  'candidate_records':[(s, str(c), status) for s,c,status,_ in found.get(sid,[])[:5]]}
                        for t in trials:
                            if isinstance(t, dict) and isinstance(t.get('v8_polish'), dict):
                                pz = t['v8_polish']
                                sample['v8_polish_keys'] = sorted(pz.keys())
                                ps = pz.get('polish_attempts', [])
                                if isinstance(ps, list) and ps and isinstance(ps[0],dict):
                                    sample['polish_attempt_keys'] = sorted(ps[0].keys())
                                    sample['polish_solver_keys'] = sorted(ps[0].get('solver', {}).keys()) if isinstance(ps[0].get('solver'),dict) else []
                                break
                        examples[b, category] = sample
    finally:
        con.close()

assert seen == set(range(4000)), f'Incomplete SQLite IDs: {len(seen)}'
print('========== V38b SQLITE RAW V22 READ-ONLY =========')
print('200/200 chunks; 4000/4000 IDs checked; no shooting; V19/V22 geometry checked')
for b in 'AB':
    ids = range(0,2000) if b=='A' else range(2000,4000)
    failed = [sid for sid in ids if not flag(original[sid]['numeric_and_parity_qc'])]
    passed = [sid for sid in ids if flag(original[sid]['numeric_and_parity_qc'])]
    print(f'\n========== BRANCHE {b} =========')
    print('QC original V22:',len(passed),'| Rejets:',len(failed))
    print('Tentatives inspectées:',metrics[b]['trial_count'])
    print('Rejets avec AU MOINS une paire de coordonnées:',sum(bool(found.get(sid)) for sid in failed))
    print('Rejets sans paire numérique détectée:',sum(not found.get(sid) for sid in failed))
    for src in ('measurement_accepted','trial_cr_ci','polish_summary_cr_ci','polish_solver_cr_ci','root_attempt_cr_ci'):
        subset = [sid for sid in failed if any(c[0] == src for c in found.get(sid, []))]
        near = [sid for sid in subset if any(c[0] == src and
            abs(c[1]-refs[sid])/max(abs(refs[sid]),1e-12) < .05 for c in found[sid])]
        near_abs = [sid for sid in subset if any(c[0] == src and abs(c[1]-refs[sid]) < 1e-5 for c in found[sid])]
        print(f'  {src}: {len(subset)} rejects with coordinates, {len(near)} with some candidate <5% relative, {len(near_abs)} with some candidate <1e-5 absolute')
    internal = Counter(c[2] for sid in failed for c in found.get(sid,[]))
    print('Candidats par état interne (tentatives, non points):',dict(internal))
    all_close = sum(any(abs(c[1]-refs[sid])/max(abs(refs[sid]),1e-12)<.05 for c in found.get(sid,[])) for sid in failed)
    print('Rejets avec au moins un candidat <5% de V19 (tous types):',all_close)
    print('Rejets avec racine de polish acceptée en interne:',sum(any(c[2]=='solver_and_root_accepted' for c in found.get(sid,[])) for sid in failed))
    print('Raisons des trials principales:',trial_reasons[b].most_common(8))
    for category in ('trial_with_cr_ci','has_polish','no_candidates_detected'):
        if (b, category) in examples:
            print('EXEMPLE',category,':',json.dumps(examples[b,category],ensure_ascii=False))
print('\n========== FORMATS ROOT_ATTEMPTS =========')
for shape, count in attempt_key_shapes.most_common(6):
    print(count, 'x', ', '.join(shape))
print('\nIMPORTANT : une racine de tentative/polish non acceptée n’est pas une paire propre certifiée.')
print('Proximité V19 = audit a posteriori, jamais critère de sélection à l’inférence.')
print('AUDIT V38b TERMINÉ — aucun calcul ni modification')
