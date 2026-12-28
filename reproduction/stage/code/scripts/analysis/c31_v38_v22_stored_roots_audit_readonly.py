#!/usr/bin/env python3
"""C31 V38 — audit STRICTEMENT EN LECTURE SEULE des racines brutes V22.

Explore les 200 SQLite V22 et rapproche les racines éventuellement sauvegardées
avec les lignes V22 et les références V19. N'effectue aucun shooting ni replay.
Les détections automatiques sont séparées en explicites/possibles : aucune
racine candidate n'est assimilée à un mode propre validé.
"""
import csv
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd()
BASE = ROOT / 'results/analysis'
V22 = BASE / 'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
RAW = V22 / 'raw/chunks'


def load_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def valid_num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError, OverflowError):
        return None


def parse(x):
    if isinstance(x, (bytes, bytearray)):
        if len(x) > 2_000_000:
            return f'<BLOB {len(x)} bytes>'
        try:
            x = x.decode('utf-8')
        except UnicodeError:
            return f'<BLOB {len(x)} bytes>'
    if isinstance(x, str) and x.lstrip().startswith(('{', '[')):
        try:
            return json.loads(x)
        except (json.JSONDecodeError, ValueError):
            pass
    return x


original = {}
references = {}
for branch in 'AB':
    for r in load_csv(V22 / f'scores/RANDOM_SHOOTING_{branch}_2000.csv'):
        sid = int(r['sample_id'])
        assert sid not in original and r['branch'] == branch
        original[sid] = r
    for r in load_csv(V19 / f'TEST_{branch}_2000.csv'):
        sid = int(r['sample_id'])
        assert sid not in references and r['branch'] == branch
        references[sid] = complex(float(r['cr_ref']), float(r['ci_ref']))
assert set(original) == set(references) == set(range(4000)), 'V19/V22 incomplets'

chunks = sorted(RAW.glob('chunk_*.sqlite'))
assert len(chunks) == 200, f'200 fichiers attendus, {len(chunks)} trouvés'
assert {p.name for p in chunks} == {f'chunk_{i:03d}.sqlite' for i in range(200)}, 'Chunks non contigus'

# (sample_id, path, real, imag, trust_level, reason)
candidates = defaultdict(list)
schema = Counter()
keypaths = Counter()
seen_ids = set()
unknown_rows = Counter()
max_nodes = 0
skip_context = re.compile(r'(?:reference|ref_|seed|guess|initial|oracle|pinn|truth|target)', re.I)
root_context = re.compile(r'(?:attempt|trial|root|shoot|solve|solution|candidate|accepted|result|converged|polish)', re.I)
strong_pairs = (
    ('accepted_cr', 'accepted_ci'), ('root_cr', 'root_ci'),
    ('solution_cr', 'solution_ci'), ('converged_cr', 'converged_ci'),
    ('accepted_c_r', 'accepted_c_i'), ('root_real', 'root_imag'),
    ('eigenvalue_real', 'eigenvalue_imag'), ('eigenvalue_cr', 'eigenvalue_ci'),
)
weak_pairs = (('cr','ci'), ('c_r','c_i'), ('real','imag'), ('re','im'))


def add_pair(sid, path, x, y, level, source):
    if sid not in original:
        return
    a, b = valid_num(x), valid_num(y)
    if a is not None and b is not None:
        candidates[sid].append((path, a, b, level, source))


def visit(obj, sid, path, source, depth=0):
    if depth > 14:
        return
    if isinstance(obj, dict):
        here_id = obj.get('sample_id', obj.get('point_id', sid))
        try:
            here_id = int(here_id)
        except (TypeError, ValueError):
            here_id = sid
        if here_id in original:
            seen_ids.add(here_id)
        for k in obj:
            if re.search(r'(root|eigen|mode|trial|attempt|accept|qc|result|shoot|cr|ci)', str(k), re.I):
                keypaths[f'{path}.{k}'] += 1
        # Ne pas prendre les vraies references, ni les initialisations pour des racines.
        if not skip_context.search(path):
            for kr, ki in strong_pairs:
                if kr in obj and ki in obj:
                    add_pair(here_id, path + f'.{kr}/{ki}', obj[kr], obj[ki], 'EXPLICITE', source)
            if root_context.search(path):
                for kr, ki in weak_pairs:
                    if kr in obj and ki in obj:
                        add_pair(here_id, path + f'.{kr}/{ki}', obj[kr], obj[ki], 'POSSIBLE', source)
            for root_name in ('root', 'accepted_root', 'eigenvalue'):
                v = obj.get(root_name)
                if isinstance(v, (tuple, list)) and len(v) == 2:
                    add_pair(here_id, path + f'.{root_name}', v[0], v[1], 'EXPLICITE', source)
        for k,v in obj.items():
            v = parse(v)
            if isinstance(v, (dict, list)):
                visit(v, here_id, f'{path}.{k}', source, depth+1)
    elif isinstance(obj, list):
        for v in obj:
            v = parse(v)
            if isinstance(v, (dict, list)):
                visit(v, sid, f'{path}[]', source, depth+1)

for path in chunks:
    con = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    con.execute('PRAGMA query_only=ON')
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            # Tableau issu uniquement de sqlite_master; le guillemet double est echappe.
            safe_table = '"' + table.replace('"', '""') + '"'
            cols = [r[1] for r in con.execute(f'PRAGMA table_info({safe_table})')]
            schema[(table, tuple(cols))] += 1
            for values in con.execute(f'SELECT * FROM {safe_table}'):
                row = {k:parse(v) for k,v in zip(cols,values)}
                sid = row.get('sample_id',row.get('point_id'))
                try:
                    sid = int(sid)
                except (ValueError,TypeError):
                    sid = None
                if sid is None and not any(isinstance(v,(dict,list)) for v in row.values()):
                    unknown_rows[table] += 1
                visit(row,sid,table,path.name)
    finally:
        con.close()

print('========== INVENTAIRE SQLITE V22 =========')
print('Fichiers :',len(chunks),'| IDs explicites ou JSON :',len(seen_ids),'/ 4000')
for (table, cols), n in schema.most_common(20):
    print(f'{n:3d} fichiers | table={table} | colonnes={", ".join(cols)}')
if unknown_rows:
    print('Lignes sans identifiant/JSON détecté :',dict(unknown_rows))

print('\n========== CHAMPS SUSCEPTIBLES DE CONTENIR DES RACINES =========')
for path,n in keypaths.most_common(45):
    print(f'{n:7d}  {path}')

for b in 'AB':
    ids = range(0,2000) if b=='A' else range(2000,4000)
    qc = {sid for sid in ids if str(original[sid]['numeric_and_parity_qc']).lower() in ('true','1')}
    failed = set(ids)-qc
    explicit = {sid for sid in ids if any(p[3]=='EXPLICITE' for p in candidates[sid])}
    possible = {sid for sid in ids if candidates[sid]} - explicit
    def close_set(items, limit):
        return {sid for sid in items if any(abs(complex(p[1],p[2])-references[sid]) < limit for p in candidates[sid])}
    print(f'\n========== BRANCHE {b} ==========')
    print('QC V22 :',len(qc),'| rejets initiaux :',len(failed))
    print('Racine explicite dans RAW, parmi rejets :',len(explicit&failed))
    print('Racine seulement POSSIBLE dans RAW, parmi rejets :',len(possible&failed))
    print('Aucune paire racine reconnue, parmi rejets :',len(failed-explicit-possible))
    print('Racine candidate a distance < 1e-5 de V19, parmi rejets :',len(close_set(failed,1e-5)))
    print('Racine candidate relative < 5%, parmi rejets :',sum(any(abs(complex(p[1],p[2])-references[sid])/max(abs(references[sid]),1e-12)<.05 for p in candidates[sid]) for sid in failed))
    print('QC acceptés avec racine reconnue :',len(qc & set(candidates)),'/',len(qc))
    sample = [sid for sid in sorted(failed) if sid in candidates][:5]
    for sid in sample:
        c = candidates[sid][0]
        print(f'  ID {sid}: {c[3]} {c[0]} = {c[1]:.9g}+{c[2]:.9g}i; fichier={c[4]}')

print('\nIMPORTANT: les racines détectées dans les tentatives ne sont PAS des modes')
print('certifiés. Un résultat POSSIBLE peut être un intermédiaire non convergé.')
print('Si les QC acceptés ne sont pas reconnus, il faut adapter le lecteur au')
print('schéma SQLite affiché avant de conclure sur les rejets.')
print('AUDIT V22 TERMINE — LECTURE SEULE, AUCUN CALCUL NUMERIQUE')
