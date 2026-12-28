#!/usr/bin/env python3
"""C31 V32: read-only audit of ORIGINAL V19 TEST 2000 A + 2000 B and inventory.

No model inference, no classical solver, no SLURM, no writes to WORK.
Requires only Python stdlib and numpy (already used by C31 V20).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
V20 = BASE / 'C31_V20_PINN_DIRECT_2000_AB_V1'
V22 = BASE / 'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
V23 = BASE / 'C31_V23_RANDOM_FULL_METRICS_AB_V1'
ANCHORS = {
    'A': ROOT / 'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv',
    'B': ROOT / 'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv',
}
EXPECTED_SHA = {
    'A': 'd96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa',
    'B': 'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509',
}
CHECKPOINTS = {
    'A': ROOT / 'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt',
    'B': ROOT / 'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt',
}


def req(test, message):
    if not test:
        raise RuntimeError(message)


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def readcsv(p):
    req(p.is_file(), 'Fichier absent : '+str(p))
    with p.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    req(rows, 'CSV vide : '+str(p))
    return rows


def key_coords(rows):
    return [(float(r['Mach']), float(r['alpha'])) for r in rows]


def v19_audit():
    print('========== 1. AUDIT TEST V19 (LECTURE SEULE) ==========')
    manifest_path = V19 / 'MANIFEST_V19.json'
    req(manifest_path.is_file(), 'Manifeste V19 absent')
    m = json.loads(manifest_path.read_text())
    req(m.get('campaign') == 'C31_V19_FINAL_TEST_AB_2000_V1', 'Mauvaise campagne dans manifeste')
    req(m.get('n_A') == 2000 and m.get('n_B') == 2000 and m.get('total') == 4000,
        'Dénombrement manifeste V19 incorrect')
    req(isinstance(m.get('branch'), dict), 'Section branch absente du manifeste')
    all_sources = Counter()
    refs = {}
    for b in 'AB':
        p = V19 / f'TEST_{b}_2000.csv'
        q = V19 / f'MODES_{b}_2000.npz'
        req(p.is_file() and q.is_file(), f'TEST/MODES V19 {b} absent')
        req(digest(p) == m['branch'][b]['test_sha256'], f'TEST V19 {b} : SHA256 incorrect')
        req(digest(q) == m['branch'][b]['modes_sha256'], f'MODES V19 {b} : SHA256 incorrect')
        t = readcsv(p)
        req(len(t) == 2000, f'{b}: nombre TEST incorrect')
        target = list(range(0, 2000)) if b == 'A' else list(range(2000, 4000))
        ids = [int(r['sample_id']) for r in t]
        req(ids == target, f'{b}: IDs TEST incomplets ou dans le mauvais ordre')
        req(all(r['branch'] == b and r['reference_status'] == 'VALIDEE' for r in t),
            f'{b}: références non VALIDEE détectées')
        req(all(r.get('reference_source') for r in t), f'{b}: provenance manquante')
        require_keys = ('cr_ref','ci_ref','Mach','alpha')
        req(all(all(math.isfinite(float(r[k])) for k in require_keys) for r in t),
            f'{b}: valeurs propres/coordonnées non finies')
        c = key_coords(t)
        req(len(set(c)) == 2000, f'{b}: doublons de coordonnées dans TEST')
        anc = readcsv(ANCHORS[b]);ac = key_coords(anc)
        req(len(ac) == (42 if b == 'A' else 34), f'{b}: nombre d’ancres inattendu')
        min_d = min(math.hypot(M-m, a-x) for M,a in c for m,x in ac)
        req(min_d > 1e-10, f'{b}: fuite TRAIN/TEST')
        with np.load(q, allow_pickle=False) as z:
            for k in ('sample_id','y','p_real','p_imag'):
                req(k in z, f'{b}: champ NPZ {k} absent')
            mid = np.asarray(z['sample_id'], dtype=np.int64)
            y = np.asarray(z['y'], dtype=float)
            pr = np.asarray(z['p_real'], dtype=float)
            pi = np.asarray(z['p_imag'], dtype=float)
        req(np.array_equal(mid, np.asarray(target, dtype=np.int64)), f'{b}: IDs modes incohérents')
        req(y.shape == (376,) and np.all(np.isfinite(y)) and np.all(np.diff(y)>0) and
            np.max(np.abs(y-np.linspace(0.,15.,376)))<1e-10,
            f'{b}: grille des modes invalide')
        req(pr.shape == pi.shape == (2000,376), f'{b}: formes modales incorrectes')
        req(np.all(np.isfinite(pr)) and np.all(np.isfinite(pi)), f'{b}: modes non finis')
        norms = np.sqrt(np.sum(pr*pr+pi*pi, axis=1))
        req(np.all(norms > 1e-14), f'{b}: modes nuls ou dégénérés')
        if 'mode_row' in t[0]:
            req([int(r['mode_row']) for r in t] == list(range(2000)),
                f'{b}: mode_row incohérent')
        if 'mode_archive' in t[0]:
            req(all(Path(r['mode_archive']).name == q.name for r in t),
                f'{b}: mode_archive incohérent')
        source_counts = Counter(r['reference_source'] for r in t)
        all_sources.update(source_counts)
        ck = CHECKPOINTS[b]
        req(ck.is_file() and digest(ck)==EXPECTED_SHA[b], f'{b}: checkpoint figé absent ou altéré')
        refs[b] = {int(r['sample_id']):r for r in t}
        print(f'BRANCHE {b}: VALIDEE 2000/2000; MODE non nul 2000/2000; SHA TEST/MODES PASS')
        print(f'   TRAIN {len(ac)} | recouvrement 0 | distance minimale {min_d:.12g}')
        print(f'   sources: {dict(sorted(source_counts.items()))}')
        print('   champs du manifeste:', sorted(m['branch'][b]))
        print(f'   c_i min/max: {min(float(r["ci_ref"]) for r in t):.6g} / {max(float(r["ci_ref"]) for r in t):.6g}')
    print('TOTAL 4000/4000 VALIDEE, 4000/4000 MODES FINIS ET NON NULS')
    print('PROVENANCE TOTALE', dict(sorted(all_sources.items())))
    if all_sources == Counter({'V9':3876,'V16':101,'V18':23}):
        print('PROVENANCE HISTORIQUE V9+V16+V18: CONFORME')
    else:
        print('NOTE: comparer les étiquettes de source ci-dessus à la consolidation V19')
    print('MANIFESTE TOP-LEVEL:', ', '.join(sorted(m)))
    print('REMARQUE: ce contrôle vérifie les certificats V19 enregistrés et les modes,')
    print('  mais ne relance pas le solveur pour mesurer de nouveaux résidus.')
    return refs


def csv_headers_and_coverage(path, refs):
    try:
        rows = readcsv(path)
    except (OSError, ValueError, RuntimeError, UnicodeError) as exc:
        print('    lecture CSV impossible:',str(exc)[:120]);return
    keys = list(rows[0])
    print('    CSV',path.relative_to(ROOT),'rows',len(rows),'fields',','.join(keys[:17]))
    if 'sample_id' in keys:
        grouped = Counter()
        matched = Counter()
        for r in rows:
            try:
                sid = int(r['sample_id'])
            except (ValueError, TypeError):
                continue
            b = 'A' if sid < 2000 else 'B'
            if sid not in refs[b]:
                continue
            grouped[b]+=1
            original = refs[b][sid]
            if 'Mach' in keys and 'alpha' in keys:
                try:
                    ok = float(r['Mach']) == float(original['Mach']) and float(r['alpha']) == float(original['alpha'])
                except (TypeError, ValueError):
                    ok = False
                if ok: matched[b]+=1
        print('    sample_id V19 counts:',dict(grouped))
        if 'Mach' in keys and 'alpha' in keys:
            print('    coordonnees correspondant exactement a V19:',dict(matched))


def files_summary(folder, refs, max_files=18):
    print(f'  REPERTOIRE {folder.relative_to(ROOT)}:', 'PRESENT' if folder.is_dir() else 'ABSENT')
    if not folder.is_dir():return
    selected = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.tsv'))
    print('   JSON/CSV/TSV :', len(selected),'fichiers')
    for p in selected[:max_files]:
        if p.suffix=='.csv':
            csv_headers_and_coverage(p,refs)
        elif p.suffix=='.json':
            try:
                d=json.loads(p.read_text())
                print('    JSON',p.relative_to(ROOT), 'clefs',list(d)[:16] if isinstance(d,dict) else type(d).__name__)
            except (OSError,ValueError,UnicodeError) as exc:
                print('    JSON non lisible',p,repr(exc)[:120])
        else:
            print('    TSV',p.relative_to(ROOT))
    if len(selected)>max_files:print(f'    ... {len(selected)-max_files} autres fichiers non listés')


def show_v20(refs):
    print('========== 2. PINN DIRECT V20 ==========')
    p = V20/'scores/SUMMARY_V20.json'
    req(p.is_file(), 'SUMMARY_V20 absent')
    d = json.loads(p.read_text())
    req(d.get('campaign')=='C31_V20_PINN_DIRECT_2000_AB_V1','Summary V20 mauvais nom')
    for b in 'AB':
        s = d['branches'][b]
        req(s['n_total']==s['n_finite']==2000 and s['n_nonfinite']==0,
            f'{b}: V20 incomplete')
        f = V20/'scores'/f'POINTWISE_PINN_DIRECT_{b}_2000.csv'
        req(digest(f) == s['scored_csv_sha256'], f'{b}: V20 scoring modifié')
        rows=readcsv(f)
        req(len(rows)==2000, f'{b}: CSV V20 nombre')
        for r in rows:
            q=refs[b].get(int(r['sample_id']))
            req(q is not None and r['branch']==b and float(q['Mach'])==float(r['Mach']) and
                float(q['alpha'])==float(r['alpha']) and
                float(q['cr_ref'])==float(r['cr_ref']) and float(q['ci_ref'])==float(r['ci_ref']),
                f'{b}: V20 score non apparié à V19')
        spec=s['spectral_relative_error'];mode=s['modal_phase_relative_l2']
        lat_s=s['per_point_spectrum_p50_ms'];lat_m=s['per_point_full_p50_ms']
        print(f'{b}: 2000/2000 coordonnées et références conformes')
        print(f'   spectre moyen/max {spec["mean"]*100:.4f}% / {spec["max"]*100:.4f}%')
        print(f'   mode L2 moyen/max {mode["mean"]*100:.4f}% / {mode["max"]*100:.4f}%')
        print(f'   latence PINN spectre (p50 de p50/point) {lat_s["p50"]:.4f} ms;')
        print(f'   latence PINN spectre+mode (p50 de p50/point) {lat_m["p50"]:.4f} ms')
    print('NOTE: FULL correspond à predict_full (376 noeuds + appel spectre), CPU float64 thread unique.')


def recursive_counters(x, prefix='', depth=0, stop=25):
    out=[]
    if isinstance(x,dict):
        for k,v in x.items():
            if isinstance(v,dict):
                out.extend(recursive_counters(v,prefix+'.'+k if prefix else k,depth+1,stop))
            elif isinstance(v,(int,float,str,bool)) and re.search(r'(count|target|qc|success|num|p50|p95|mean|median|rate|n_points|n_total|time)',k,re.I):
                out.append((prefix+'.'+k,v))
            if len(out)>=stop:return out[:stop]
    return out


def inventory_methods(refs):
    print('========== 3. RANDOM SHOOTING V22/V23 ==========')
    for name,folder in (('V22',V22),('V23',V23)):
        p=folder/('scores/SUMMARY_V22.json' if name=='V22' else 'SUMMARY_V23.json')
        if p.is_file():
            d=json.loads(p.read_text())
            print(f'{name} SUMMARY:',p.relative_to(ROOT))
            for k,v in recursive_counters(d):print('   ',k,'=',v)
        files_summary(folder,refs, max_files=10 if name=='V22' else 25)
    print('RANDOM — COMPLETION SCIENTIFIQUE CONNUE (V22/V23): A 407/2000; B 322/2000')
    print('========== 4. PINN-SEEDED : RECHERCHE DE RESULTATS DEJA EXISTANTS ==========')
    if BASE.is_dir():
        candidates=[p for p in BASE.iterdir() if p.is_dir() and (
            re.search(r'(seed|shoot|hybrid|onepoint|benchmark|comparison)',p.name,re.I)
            or re.search(r'C31_V(2[4-6]|[12][0-9])_',p.name)
        ) and p not in (V22,V23,V20)]
        print('Dossiers potentiels (ne constituent PAS une preuve de 2000 évaluations):',len(candidates))
        for p in sorted(candidates)[:45]:print('  ',p.name)
        if len(candidates)>45:print('  ... liste tronquée')
    for p in [BASE/'C31_onepoint_B34_projected_v2',BASE/'C31_onepoint_v1']:
        if p.is_dir():
            print('PILOTES 1 POINT:',p.relative_to(ROOT))
            for f in sorted(p.glob('*.json'))[:4]:
                try:
                    d=json.loads(f.read_text())
                    print('   ',f.name,'methodes',list(d.get('methods',{})))
                except (OSError,ValueError) as exc:
                    print('   JSON non lisible',f.name,repr(exc))
    print('IMPORTANT: pilote 1 point ≠ PINN-seeded exhaustif sur V19.')
    print('========== 5. SHOOTING CLASSIQUE REFERENCE : LATENCE DEJA ENREGISTREE ? ==========')
    for b in 'AB':
        t=next(iter(refs[b].values()))
        print(b,'champs de référence:',','.join(t))
        print('  chronometrage potentiel:',[k for k in t if re.search(r'(time|duration|elapsed|wall|latenc|runtime)',k,re.I)])
    sql=BASE/'C31_independent4000_COMPACT_v1/c31_results.sqlite'
    if sql.is_file():
        conn=None
        try:
            conn=sqlite3.connect(f'file:{sql}?mode=ro',uri=True)
            names=[r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            print('SQLITE référence V9:',sql.relative_to(ROOT),'tables:',names)
            for tab in names[:15]:
                if not re.fullmatch(r'[A-Za-z_][\w]*',tab):continue
                fields=[r[1] for r in conn.execute(f'PRAGMA table_info("{tab}")')]
                timer=[k for k in fields if re.search(r'(time|duration|elapsed|wall|latenc|runtime)',k,re.I)]
                print('  ',tab,'colonnes de temps:',timer,'colonnes initiales:',fields[:14])
        except (OSError,sqlite3.Error) as exc:
            print('Erreur inspection SQLITE:',repr(exc))
        finally:
            if conn is not None:conn.close()
    else:
        print('SQLITE V9 absent au chemin historique; aucun temps classique conclu.')
    print('NOTE: les latences classiques ne sont PAS des erreurs versus elles-mêmes.')
    print('NOTE: un temps mesuré lors de la CONSTRUCTION de la référence (continuation/reprises)')
    print('      doit être distingué d’un shooting autonome à partir de données nouvelles.')


def main():
    req((ROOT/'code/scripts/analysis').is_dir(),f'Lancer depuis Part_III, racine déduite={ROOT}')
    refs=v19_audit()
    show_v20(refs)
    inventory_methods(refs)
    print('========== FIN — PAS DE FICHIER CREE, PAS DE SOLVEUR LANCE ==========')


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print('V19 AUDIT STOP:',repr(e),file=sys.stderr)
        sys.exit(2)
