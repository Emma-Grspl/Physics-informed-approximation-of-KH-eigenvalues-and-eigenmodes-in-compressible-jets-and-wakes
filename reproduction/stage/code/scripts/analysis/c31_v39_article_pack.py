#!/usr/bin/env python3
"""C31 V39 — non-destructive paper-table and portable article archive builder.

Run from $WORK/Part_III (any cwd acceptable if installed at code/scripts/analysis).
ONLY reads original research artifacts and creates a NEW export directory.
Never moves, deletes, rewrites or recalculates any V19–V38 experiment.

Modes: --check, --inventory, --build [--include-raw]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AN = 'results/analysis/'
EXPORT_REL = 'results/article_exports/C31_V39_V19_ARTICLE_PACKAGE_V1'
EXPORT_NAME = 'C31_V39_V19_ARTICLE_PACKAGE_V1'
ARCHIVE_NAME = EXPORT_NAME + '.tar.gz'

V19 = AN + 'C31_V19_FINAL_TEST_AB_2000_V1/'
V20 = AN + 'C31_V20_PINN_DIRECT_2000_AB_V1/'
V22 = AN + 'C31_V22_RANDOM_SHOOTING_AB_4000_V1/'
V23 = AN + 'C31_V23_RANDOM_FULL_METRICS_AB_V1/'
V33 = AN + 'C31_V33_V19_PINN_SEEDED_4000_V1/'
V36 = AN + 'C31_V36_V19_MODAL_REPLAY_V1/'
V37 = AN + 'C31_V37_V19_HARMONIZED_COMPARISON_V1/'

CHECKPOINTS = {
 'A': ('results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt',
       'd96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'),
 'B': ('results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt',
       'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'),
}
ANCHORS = [
 'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv',
 'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv',
]
REQUIRED = [
 V19 + 'MANIFEST_V19.json',
 V37 + 'SUMMARY_V37.json',
 V37 + 'COMPARAISON_HARMONISEE_V19.md',
 V20 + 'scores/SUMMARY_V20.json',
 V22 + 'scores/SUMMARY_V22.json',
 V23 + 'SUMMARY_V23.json',
 V33 + 'scores/SUMMARY_V33.json',
 V36 + 'scores/SUMMARY_V36.json',
 *ANCHORS,
 *[v[0] for v in CHECKPOINTS.values()],
]
for b in 'AB':
    REQUIRED.extend([V19 + f'TEST_{b}_2000.csv', V19 + f'MODES_{b}_2000.npz'])

OPTIONAL = [
 V36+'scores/README_RESULTS.md',
 V33+'scores/COMPARAISON_4_METHODES_V19.md',
 V20+'A/PINN_MODES_A_2000.npz',
 V20+'B/PINN_MODES_B_2000.npz',
 'code/scripts/analysis/c31_v39_article_pack.py',
 'code/scripts/analysis/c31_v37_v19_harmonized_rescore.py',
 'code/scripts/analysis/c31_v38b_v22_roots_diagnostic_readonly.py',
 'code/scripts/analysis/c31_v36_modal_replay.py',
 'code/scripts/analysis/c31_v33_v19.py',
 'code/scripts/analysis/c31_v34_v19_v33_qc_forensics_readonly.py',
 'code/scripts/analysis/c31_v32_v19_audit_inventory_readonly.py',
 'code/scripts/analysis/c31_onepoint_run_v2.py',
 'code/scripts/analysis/c31_v20_pinn_direct.py',
 'code/scripts/analysis/c31_v22_random_shooting.py',
]
for b in 'AB':
    OPTIONAL.extend([
      V37+f'POINTWISE_{b}_PINN_DIRECT_V20.csv',
      V37+f'POINTWISE_{b}_PINN_SEEDED_V33_V36.csv',
      V37+f'POINTWISE_{b}_RANDOM_SEEDED_V22_V23.csv',
      V20+f'scores/POINTWISE_PINN_DIRECT_{b}_2000.csv',
      V22+f'scores/RANDOM_SHOOTING_{b}_2000.csv',
      V23+f'RANDOM_FULL_METRICS_{b}_2000.csv',
      V33+f'scores/POINTWISE_PINN_SEEDED_{b}_2000.csv',
      V36+f'scores/POINTWISE_MODAL_REPLAY_{b}_2000.csv',
    ])

METHODS = [
 ('RANDOM_SEEDED_V22_V23', 'Random-seeded', 'V22/V23', '2000 points, jusqu\'à 4 initialisations aléatoires'),
 ('PINN_SEEDED_V33_V36', 'PINN-seeded', 'V33/V36', '2000 points, initialisation PINN, relecture modale V36 hors chronomètre'),
 ('PINN_DIRECT_V20', 'PINN direct', 'V20', '2000 points, prédiction spectre + mode'),
]


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def safe_source(relative):
    require(not Path(relative).is_absolute() and '..' not in Path(relative).parts,
            'Unsafe source path: '+relative)
    p = ROOT / relative
    require(p.is_file() and not p.is_symlink(), 'Missing/not regular file: '+relative)
    require(p.resolve().is_relative_to(ROOT.resolve()), 'Source outside ROOT: '+relative)
    return p


def validate_summary():
    require(ROOT.name == 'Part_III', f'Script must be under Part_III, actual root: {ROOT}')
    print('PART_III:', ROOT)
    d = read_json(V37 + 'SUMMARY_V37.json')
    require(d.get('campaign') == 'C31_V37_V19_HARMONIZED_COMPARISON_V1',
            'Wrong V37 campaign')
    branches = d.get('branches', {})
    require(set(branches) == {'A', 'B'}, 'Missing/extra V37 branches')
    m19 = read_json(V19+'MANIFEST_V19.json')
    require(m19.get('n_A') == 2000 and m19.get('n_B') == 2000, 'V19 count mismatch')
    for b in 'AB':
        for typ in ['test', 'modes']:
            name = f'TEST_{b}_2000.csv' if typ=='test' else f'MODES_{b}_2000.npz'
            want = m19['branch'][b][typ+'_sha256']
            got = sha256(safe_source(V19+name))
            require(want == got, f'REFERENCE SHA mismatch {b} {typ}')
        for method, _, _, _ in METHODS:
            s = branches[b][method]
            n = int(s['n_pair_scorable']); passed = int(s['n_pointwise_pair_pass'])
            missed = int(s['n_unscorable'])
            require(n+missed == 2000 and 0 <= passed <= n, f'Inconsistent counts {b}/{method}')
            for key in ('spectral_relative', 'modal_phase_relative_l2'):
                stat = s[key]
                require(stat is not None and stat['n'] == n, f'Missing stats {b}/{method}/{key}')
                require(0 <= stat['mean'] <= stat['max'], f'Bad {key} stats {b}/{method}')
            timings = s['latency_ms_from_original_runs']
            require(timings['n'] == 2000 and 0 <= timings['p50'] <= timings['p95'],
                    f'Bad time stats {b}/{method}')
    # Historical classical times must match V33 provenance, not just our article labels.
    s33=read_json(V33+'scores/SUMMARY_V33.json')
    expected_classic={
      'A':(1997,3547.700,6114.444),
      'B':(1879,1856.203,18433.822),
    }
    for b,(n,p50,p95) in expected_classic.items():
        x=s33['classical_historical_timing'][b]
        require(int(x['n_matched'])==n and abs(float(x['latency_ms']['p50'])-p50)<0.001
                and abs(float(x['latency_ms']['p95'])-p95)<0.001,
                f'Historical classical timing changed for {b}; STOP')
    for b, (rel, digest) in CHECKPOINTS.items():
        got = sha256(safe_source(rel))
        require(got == digest, f'FROZEN checkpoint SHA mismatch {b}; STOP')
    for rel in REQUIRED:
        safe_source(rel)
    print('SOURCE INTEGRITY PASS: V19 2x2000, A42/B34 checkpoint SHA, V37 scores')
    return d


def fmt_pct(val):
    if val is None: return '—'
    v = val*100.0
    return f'{v:.6g} %'


def render_tables(d):
    classic = {
     'A': {'n_matched': 1997, 'p50': 3547.700, 'p95': 6114.444},
     'B': {'n_matched': 1879, 'p50': 1856.203, 'p95': 18433.822},
    }
    rows=[]
    for b in 'AB':
        c=classic[b]
        rows.append(dict(branch=b, configuration='A42 seed12345' if b=='A' else 'B34 seed34567',
            method='CLASSICAL_V19_V9_CONTINUATION', method_display='Classique (référence)',
            provenance='V19 / V9', n_total=2000, n_scorable=2000,
            n_pair_pass='', n_unscorable='', n_original_numeric_qc='',
            spectral_mean_pct='', spectral_max_pct='', modal_mean_pct='',modal_max_pct='',
            latency_p50_ms=c['p50'],latency_p95_ms=c['p95'],latency_n=c['n_matched'],
            latency_scope='Production historique V9 par continuation, sous-ensemble de V19; NON comparable fresh-start'))
        for method, label, provenance, scope in METHODS:
            s = d['branches'][b][method]
            rows.append(dict(branch=b, configuration='A42 seed12345' if b=='A' else 'B34 seed34567',
                method=method,method_display=label,provenance=provenance,n_total=2000,
                n_scorable=s['n_pair_scorable'],n_pair_pass=s['n_pointwise_pair_pass'],
                n_unscorable=s['n_unscorable'],n_original_numeric_qc=s['original_numeric_qc_pass'],
                spectral_mean_pct=100*s['spectral_relative']['mean'],
                spectral_max_pct=100*s['spectral_relative']['max'],
                modal_mean_pct=100*s['modal_phase_relative_l2']['mean'],
                modal_max_pct=100*s['modal_phase_relative_l2']['max'],
                latency_p50_ms=s['latency_ms_from_original_runs']['p50'],
                latency_p95_ms=s['latency_ms_from_original_runs']['p95'],
                latency_n=s['latency_ms_from_original_runs']['n'],latency_scope=scope))
    lines=['# C31 V39 — tableau final article (TEST V19)', '',
           'Les erreurs portent sur les paires **scorables** uniquement ; elles sont en pourcentage.',
           'Une paire réussit si erreur spectrale relative <5 % ET erreur modale phase-L2 <7 %.',
           'Seuils globaux PINN : moyenne spectrale <2 %, max spectre <5 %, moyenne modale <5 %, max modal <7 %.',
           'Les manques de racines/modes sont signalés séparément, sans erreur imputée.', '']
    for b in 'AB':
        lines += [f'## Branche {b} — '+('A42 seed12345' if b=='A' else 'B34 seed34567'),'',
            '| Méthode | Paires conformes | Spectre moyenne / max | Mode moyenne / max | p50 / p95 (ms) |',
            '|:--|--:|--:|--:|--:|']
        for row in [x for x in rows if x['branch']==b]:
            success = (f"{row['n_pair_pass']}/2000 ({100*row['n_pair_pass']/2000:.2f} %)"
                       if row['n_pair_pass'] != '' else '2 000 références')
            spec = (f"{fmt_pct(row['spectral_mean_pct']/100)} / {fmt_pct(row['spectral_max_pct']/100)}"
                    if row['spectral_mean_pct'] != '' else '—')
            modal = (f"{fmt_pct(row['modal_mean_pct']/100)} / {fmt_pct(row['modal_max_pct']/100)}"
                     if row['modal_mean_pct'] != '' else '—')
            lines.append(f"| {row['method_display']} | {success} | {spec} | {modal} | "
                         f"{row['latency_p50_ms']:.3f} / {row['latency_p95_ms']:.3f} |")
        lines.append('')
    lines += [
      '## Limites de comparaison et méthodologie', '',
      '- Même référence TEST V19 (2 000 points par branche), mêmes formules et seuils de précision.',
      '- Les erreurs du random-seeded ne concernent que les 407 paires A / 322 paires B sauvées et scorables.',
      '- V38b : aucun candidat détecté dans les rejets random-seeded ne satisfait <5 % de la référence (dans les champs inspectés).',
      '- V33/V36 : l’accord à V19 ne constitue pas une certification indépendante des résidus ; ancien QC numérique conservé.',
      '- V22 random-seeded et V33 PINN-seeded ont des budgets et politiques de résolution différents.',
      '- Temps V9 classique = construction historique par continuation sur sous-ensembles, pas fresh-start.',
      '- Temps V33 = shooting + estimation médiane de l’inférence spectrale V20, *hors replay modal V36*.',
      '- Temps V20 PINN direct = inférence spectre et mode, et non seul spectre.',
      '- Les temps p50/p95 de tous les timings comprennent les 2 000 tentatives pour chaque méthode non classique.',
      '- Ne pas publier de ratios d’accélération stricts sans protocole de chronométrage et budget comparable.',
      '',
      '## Provenance', '',
      '- V37 SUMMARY_V37.json : valeurs spectrales, modales, comptages et temps.',
      '- V19 MANIFEST_V19.json : hachages de références TEST et MODES.',
      '- Checkpoints gelés A42 et B34 : SHA256 contrôlés.',
      '- V38b : audit de récupération des racines aléatoires conservées en SQLite.',
      ''
    ]
    fields=list(rows[0])
    out=io.StringIO(newline='')
    wr=csv.DictWriter(out,fieldnames=fields,lineterminator='\n')
    wr.writeheader(); wr.writerows(rows)
    # Simple LaTeX table, numeric values in scientific notation when needed.
    latex=['% C31 V39 — erreur moyenne/max en pourcentage; latences en millisecondes.',
           '% NB: classic V9 continuation; V22/V33 differing solver policies.',
           '\\begin{table*}[t]',
           '\\centering',
           '\\small',
           '\\begin{tabular}{llrrrrr}',
           '\\hline',
           'Branche & Méthode & Succès/2000 & $\\bar\\varepsilon_c$ / $\\max\\varepsilon_c$ (\\%) & $\\bar\\varepsilon_p$ / $\\max\\varepsilon_p$ (\\%) & p50 (ms) & p95 (ms) \\\\',
           '\\hline']
    for row in rows:
        def latex_method(x):
            return {'CLASSICAL_V19_V9_CONTINUATION':'Classique V9 (continuation)',
                    'RANDOM_SEEDED_V22_V23':'Random-seeded',
                    'PINN_SEEDED_V33_V36':'PINN-seeded',
                    'PINN_DIRECT_V20':'PINN direct'}[x]
        count = (str(row['n_pair_pass']) if row['n_pair_pass']!='' else 'ref.')
        a = (f"{row['spectral_mean_pct']:.4g} / {row['spectral_max_pct']:.4g}"
             if row['spectral_mean_pct']!='' else '--')
        m = (f"{row['modal_mean_pct']:.4g} / {row['modal_max_pct']:.4g}"
             if row['modal_mean_pct']!='' else '--')
        latex.append(f"{row['branch']} & {latex_method(row['method'])} & {count} & {a} & {m} & "
                     f"{row['latency_p50_ms']:.3f} & {row['latency_p95_ms']:.3f} \\\\")
        if row['method']=='PINN_DIRECT_V20': latex.append('\\hline')
    latex += ['\\end{tabular}',
           '\\caption{Comparaison hors grille sur la référence V19. Les erreurs sont calculées sur les paires disponibles ; les latences historiques V9 ne sont pas strictement comparables. Les politiques V22/V33 diffèrent.}',
           '\\label{tab:c31-v19-four-methods}', '\\end{table*}', '']
    return {
      'tables/TABLE_FINAL_C31_V19.csv':out.getvalue().encode('utf-8'),
      'tables/TABLE_FINAL_C31_V19.md':('\n'.join(lines)).encode('utf-8'),
      'tables/TABLE_FINAL_C31_V19.tex':('\n'.join(latex)).encode('utf-8'),
    }


def source_paths(include_raw=False):
    out=[]
    for rel in list(dict.fromkeys(REQUIRED + OPTIONAL)):
        p=ROOT/rel
        if rel in REQUIRED:
            out.append((rel, 'required', safe_source(rel)))
        elif p.is_file() and not p.is_symlink():
            out.append((rel,'optional',safe_source(rel)))
    # Compact training metadata adjacent to the two certified checkpoints.
    # Do not copy optimizer shards, epoch snapshots, or unrelated training outputs.
    for ckpt_rel, _ in CHECKPOINTS.values():
        folder=(ROOT/ckpt_rel).parent
        candidates=[]
        for pattern in ('*.json','*.yaml','*.yml','*.toml','*.md','*.txt','*.csv','*.py'):
            candidates.extend(folder.glob(pattern))
        for p in sorted(set(candidates))[:50]:
            if p.is_file() and not p.is_symlink() and p.stat().st_size <= (10 << 20):
                rel=str(p.relative_to(ROOT))
                if rel not in {r for r,_,_ in out}:
                    out.append((rel,'checkpoint_companion_metadata',safe_source(rel)))
    if include_raw:
        raw_patterns = [
          V22+'**/chunk_*.sqlite',
          V33+'raw/chunk_*/report.json',
          V33+'raw/chunk_*/modes.npz',
        ]
        found = {}
        for pattern in raw_patterns:
            for p in ROOT.glob(pattern):
                if p.is_file() and not p.is_symlink():
                    rel = str(p.relative_to(ROOT))
                    found[rel]=p
        require(found, '--include-raw found NO matching V22/V33 raw files; STOP')
        for rel,p in sorted(found.items()):
            if rel not in {r for r,_,_ in out}:
                out.append((rel,'optional_raw',safe_source(rel)))
        print('RAW INCLUDED:',len(found),'files. Their original status/validation is unchanged.')
    return out


def inventory():
    parent=ROOT/AN
    require(parent.is_dir(), 'Missing analysis dir')
    article=set([p.split('/')[2] for p in REQUIRED+OPTIONAL if p.startswith(AN)])
    print('C31 ANALYSIS TOP-LEVEL INVENTORY (metadata only, NO DELETION)')
    print('NAME\tROLE\tFILES\tBYTES')
    n=0
    for folder in sorted(parent.glob('C31*')):
        if not folder.is_dir() or folder.is_symlink(): continue
        nfiles=nbytes=0
        for basedir, dirs, filenames in os.walk(folder,followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(basedir)/d).is_symlink()]
            for name in filenames:
                p=Path(basedir)/name
                try:
                    if p.is_file() and not p.is_symlink():
                        nfiles+=1;nbytes+=p.stat().st_size
                except OSError: pass
        role='KEEP_ARTICLE_SOURCES' if folder.name in article else 'REVIEW_ONLY_NO_ACTION'
        print(f'{folder.name}\t{role}\t{nfiles}\t{nbytes}')
        n+=1
    print('INVENTORY COMPLETE:',n,'directories; no file moved/removed')


def make_archive(d, include_raw=False):
    target=ROOT/EXPORT_REL
    require(not target.exists(), 'V39 EXPORT directory already exists; STOP, never overwrite: '+str(target))
    sources=source_paths(include_raw=include_raw)
    optional_missing = sorted(set(OPTIONAL)-{rel for rel,_,_ in sources})
    print('ARCHIVE PLAN:',len(sources),'source files; optional not found:',len(optional_missing))
    print('OPTIONAL ABSENT (informational):',*optional_missing,sep='\n  ')
    bytes_total=sum(p.stat().st_size for _,_,p in sources)
    print('TOTAL input bytes (before compression):',bytes_total)
    # Build all table bytes and README before creating the destination.
    generated=render_tables(d)
    readme=f'''# C31 V39 — article export / IMPORTANT

Built {datetime.now(timezone.utc).isoformat()} from frozen Part_III sources.

Core results: `tables/TABLE_FINAL_C31_V19.md`, `.csv`, `.tex`.
Original inputs: `sources/` preserve Part_III relative paths.
File checksums: `MANIFEST_SHA256.csv` (SHA256 of all included files, except manifest itself).
Optional source files absent: {len(optional_missing)}; see `OPTIONAL_ABSENT.txt`.

This is a paper-oriented COMPACT archive by default, not a full raw experiment backup.
- Original V19 reference TEST/MODES, model checkpoints and TRAIN anchors included.
- Scored per-point datasets and summary metrics included where available.
- V22 SQLite and V33 per-chunk raw may be omitted in compact mode. Preserve originals on Jean-Zay/STORE.
- To add raws, use --include-raw on a NEW export version; cannot overwrite this frozen package.

NO data were retrained or recomputed. The table is derived from frozen V37.
DO NOT delete/move the original campaigns on the basis of this export.

Scientific caveats:
- V19 is the truth reference; classical V9 timing is historical continuation for 1997 A/1879 B.
- Spectral relative error = abs(c-c_ref)/max(abs(c_ref),1e-12).
- Phase-aligned modal relative L2 from V20/V22/V23/V36.
- Per-point pass: spectral < 5% AND mode < 7%; global means require separate evaluation.
- Errors conditional on scorable pairs, not artificially 0 for missing.
- V33 timings do not include V36 offline modal replays.
- V22/V33 random vs PINN seeded numerical policies and budgets are not matched.
- Reference agreement V36 is not a fresh numerical independent convergence proof.

Verify locally:
  shasum -a 256 {ARCHIVE_NAME}
  tar -tzf {ARCHIVE_NAME} | head
  tar -xzf {ARCHIVE_NAME}
  cd {EXPORT_NAME}
  shasum -a 256 -c MANIFEST_SHA256.csv # not standard format; use Python verification below
  python3 - <<'PYVERIFY'
import csv,hashlib,pathlib
root=pathlib.Path('.')
with open('MANIFEST_SHA256.csv',newline='') as f:
    for r in csv.DictReader(f):
        p=root/r['archive_relative_path']
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == r['sha256'], f'Integrity mismatch: {{p}}'
print('ALL ARCHIVED FILES SHA256 PASS')
PYVERIFY
'''
    readme=readme.replace('  shasum -a 256 -c MANIFEST_SHA256.csv # not standard format; use Python verification below\n','')
    generated['README_ARTICLE.md']=readme.encode('utf-8')
    generated['OPTIONAL_ABSENT.txt']=('\n'.join(optional_missing)+'\n').encode('utf-8')
    # Preserve only generated files (few inodes) as friendly work-directory artifacts.
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    for rel, content in generated.items():
        dest=target/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f: f.write(content)
    metadata=[]
    for rel, role,p in sources:
        metadata.append({'archive_relative_path':'sources/'+rel,
                         'source_type':role,'source_path_in_part_iii':rel,
                         'size_bytes':p.stat().st_size,'sha256':sha256(p)})
    for rel, content in generated.items():
        metadata.append({'archive_relative_path':rel, 'source_type':'generated_table_or_readme',
                         'source_path_in_part_iii':'', 'size_bytes':len(content),
                         'sha256':hashlib.sha256(content).hexdigest()})
    output=io.StringIO(newline='')
    cols=['archive_relative_path','source_type','source_path_in_part_iii','size_bytes','sha256']
    w=csv.DictWriter(output,fieldnames=cols,lineterminator='\n')
    w.writeheader();w.writerows(metadata)
    manifest_bytes=output.getvalue().encode('utf-8')
    (target/'MANIFEST_SHA256.csv').write_bytes(manifest_bytes)
    tgz=target/ARCHIVE_NAME
    part=target/(ARCHIVE_NAME+'.part')
    with tarfile.open(part,mode='w:gz',compresslevel=5,format=tarfile.PAX_FORMAT) as tar:
        def add_bytes(data,arcname):
            info=tarfile.TarInfo(name=f'{EXPORT_NAME}/{arcname}')
            info.size=len(data);info.mtime=0;info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
        for entry in metadata:
            arc_rel=entry['archive_relative_path']
            if entry['source_type']=='generated_table_or_readme':
                add_bytes(generated[arc_rel],arc_rel)
            else:
                tar.add(ROOT/entry['source_path_in_part_iii'],
                        arcname=f'{EXPORT_NAME}/{arc_rel}',recursive=False)
        add_bytes(manifest_bytes,'MANIFEST_SHA256.csv')
    os.replace(part,tgz)
    archive_hash=sha256(tgz)
    (target/(ARCHIVE_NAME+'.sha256')).write_text(f'{archive_hash}  {ARCHIVE_NAME}\n',encoding='utf-8')
    # Verify member naming and count without extracting. No alteration to research assets.
    with tarfile.open(tgz,'r:gz') as tar:
        names=tar.getnames()
        require(len(names) == len(metadata)+1,'Archive member count mismatch')
        require(len(set(names)) == len(names),'Archive contains duplicate members')
        require(all(n.startswith(EXPORT_NAME+'/') for n in names),'Unsafe tar member')
    print('V39 ARCHIVE COMPLETE:',tgz)
    print('SHA256:',archive_hash)
    print('Source files:',len(sources),'size:',bytes_total,'bytes; archive:',tgz.stat().st_size,'bytes')
    print('Copy this EXACT archive and .sha256 sidecar to your Mac; DO NOT DELETE ORIGINALS.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mx=ap.add_mutually_exclusive_group(required=True)
    mx.add_argument('--check',action='store_true',help='Integrity and presence validation, no output')
    mx.add_argument('--inventory',action='store_true',help='Read-only C31 directory inventory')
    mx.add_argument('--build',action='store_true',help='Create NEW article export and archive')
    ap.add_argument('--include-raw',action='store_true',help='Also include large V22 SQLite/V33 raw chunks; only with --build')
    args=ap.parse_args()
    require(not args.include_raw or args.build,'--include-raw requires --build')
    if args.inventory:
        require(ROOT.name=='Part_III',f'Unexpected root: {ROOT}')
        inventory(); return
    d=validate_summary()
    source_paths(include_raw=False)  # required file presence (no side effects)
    if args.check:
        tab=render_tables(d)
        print('TABLE GENERATION PASS: all 8 configurations',sum(len(x) for x in tab.values()),'bytes')
        print('PREFLIGHT ONLY: nothing written');return
    make_archive(d,args.include_raw)


if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('V39 STOP:',type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)
