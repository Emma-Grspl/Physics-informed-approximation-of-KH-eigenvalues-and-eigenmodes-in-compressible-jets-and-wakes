#!/usr/bin/env python3
"""C31 V37 — harmonized OFFLINE scoring on the frozen 2x2000 TEST V19.

Reads V19/V20/V22/V23/V33/V36 results; never invokes PINN/shooting/training.
The random-seeded method is only scored where a stored eigenvalue AND mode score
exist; old QC rejections without stored modes are UNSCORABLE, not new failures.
Writes a NEW V37 directory only on --write. Original scientific assets unchanged.

Definitions: spectral error = |c-c_ref| / max(|c_ref|,1e-12);
modal error = phase-aligned relative L2 already computed against the V19 mode
by the historical scorers. Per-point pair matches if spectral <5% AND modal <7%.
Global (model) thresholds: mean spectral <2%, max spectral <5%,
mean modal <5%, max modal <7%, and full 2000 point coverage.
Numerical convergence/QC is reported SEPARATELY and never redefined by an oracle.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis'
V19 = BASE / 'C31_V19_FINAL_TEST_AB_2000_V1'
V20 = BASE / 'C31_V20_PINN_DIRECT_2000_AB_V1'
V22 = BASE / 'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
V23 = BASE / 'C31_V23_RANDOM_FULL_METRICS_AB_V1'
V33 = BASE / 'C31_V33_V19_PINN_SEEDED_4000_V1'
V36 = BASE / 'C31_V36_V19_MODAL_REPLAY_V1'
OUT = BASE / 'C31_V37_V19_HARMONIZED_COMPARISON_V1'
TOL = {'spectral_mean': .02, 'spectral_max': .05, 'modal_mean': .05,
       'modal_max': .07, 'point_spectral': .05, 'point_modal': .07}
METHODS = ('PINN_DIRECT_V20', 'RANDOM_SEEDED_V22_V23', 'PINN_SEEDED_V33_V36')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    require(path.is_file(), f'Missing file {path}')
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def index(rows, branch, name):
    require(len(rows) == 2000, f'{name} {branch}: {len(rows)} not 2000')
    start = 0 if branch == 'A' else 2000
    items = {}
    for row in rows:
        sid = int(row['sample_id'])
        require(row['branch'] == branch and start <= sid < start + 2000,
                f'{name} {branch}: invalid branch or ID {sid}')
        require(sid not in items, f'{name} {branch}: duplicate ID {sid}')
        items[sid] = row
    require(set(items) == set(range(start, start + 2000)),
            f'{name} {branch}: missing reference IDs')
    return items


def optional_number(value):
    if value is None or str(value).strip() in ('', 'None', 'nan', 'NaN', 'null'):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def field_number(row, *names):
    for name in names:
        if name in row:
            v = optional_number(row[name])
            if v is not None:
                return v
    return None


def field_true(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ('1', 'true', 'yes')


def check_identity(row, ref, label):
    sid = ref['sample_id']
    require(int(row['sample_id']) == int(sid) and row['branch'] == ref['branch'],
            f'{label}: different sample ID/branch {sid}')
    for name in ('Mach', 'alpha'):
        require(float(row[name]) == float(ref[name]),
                f'{label}: coordinate mismatch {sid}: {name}')
    if 'cr_ref' in row and str(row['cr_ref']).strip() != '':
        require(float(row['cr_ref']) == float(ref['cr_ref']),
                f'{label}: cr_ref mismatch {sid}')
    if 'ci_ref' in row and str(row['ci_ref']).strip() != '':
        require(float(row['ci_ref']) == float(ref['ci_ref']),
                f'{label}: ci_ref mismatch {sid}')


def close_metric(a, b, label, sid):
    if a is not None and b is not None:
        require(abs(a-b) <= 1e-8 + 1e-6 * abs(b),
                f'{label}: disagreement at ID {sid}: {a} versus {b}')


def percentiles(values):
    if not values:
        return None
    vals = sorted(values)
    def quantile(p):
        loc = (len(vals) - 1) * p
        lo = int(loc)
        hi = min(lo + 1, len(vals)-1)
        return vals[lo] + (loc-lo)*(vals[hi]-vals[lo])
    return {'n': len(vals), 'mean': sum(vals)/len(vals),
            'p50': quantile(.5), 'p95': quantile(.95), 'max': vals[-1]}


def load_sources():
    manifest = load_json(V19/'MANIFEST_V19.json')
    require(manifest['campaign'] == 'C31_V19_FINAL_TEST_AB_2000_V1', 'Wrong V19 manifest')
    require(manifest['n_A'] == manifest['n_B'] == 2000, 'Wrong V19 counts')
    sums = {name:load_json(path) for name, path in {
        'V20': V20/'scores/SUMMARY_V20.json',
        'V22': V22/'scores/SUMMARY_V22.json',
        'V23': V23/'SUMMARY_V23.json',
        'V33': V33/'scores/SUMMARY_V33.json',
        'V36': V36/'scores/SUMMARY_V36.json'
    }.items()}
    data = {}
    sources = {}
    for branch in ('A', 'B'):
        test_path = V19/f'TEST_{branch}_2000.csv'
        modes_path = V19/f'MODES_{branch}_2000.npz'
        require(sha256(test_path) == manifest['branch'][branch]['test_sha256'],
                f'V19 TEST hash mismatch {branch}')
        require(sha256(modes_path) == manifest['branch'][branch]['modes_sha256'],
                f'V19 MODES hash mismatch {branch}')
        paths = {
            'REF': test_path,
            'DIRECT': V20/f'scores/POINTWISE_PINN_DIRECT_{branch}_2000.csv',
            'RANDOM22': V22/f'scores/RANDOM_SHOOTING_{branch}_2000.csv',
            'RANDOM23': V23/f'RANDOM_FULL_METRICS_{branch}_2000.csv',
            'SEEDED33': V33/f'scores/POINTWISE_PINN_SEEDED_{branch}_2000.csv',
            'REPLAY36': V36/f'scores/POINTWISE_MODAL_REPLAY_{branch}_2000.csv',
        }
        rows = {name:index(read_csv(path),branch,name) for name,path in paths.items()}
        for sid, ref in rows['REF'].items():
            require(ref['reference_status'] == 'VALIDEE', f'Invalid classical reference {sid}')
            for name in ('DIRECT','RANDOM22','RANDOM23','SEEDED33','REPLAY36'):
                check_identity(rows[name][sid], ref, name)
        for name, path in paths.items():
            sources[f'{branch}_{name}'] = {'path':str(path.relative_to(ROOT)),
                                          'sha256':sha256(path)}
        # Verify the scored files against their own frozen summaries if a hash exists.
        def known_hash(summary, field, actual_path):
            digest = summary.get('branches',{}).get(branch,{}).get(field)
            if digest:
                require(sha256(actual_path) == digest,
                        f'Frozen result hash mismatch {actual_path}')
        known_hash(sums['V20'],'scored_csv_sha256',paths['DIRECT'])
        known_hash(sums['V33'],'csv_sha256',paths['SEEDED33'])
        known_hash(sums['V36'],'scored_csv_sha256',paths['REPLAY36'])
        data[branch] = rows
    return data, sums, sources


def pair(method, branch, sid, rows):
    ref = rows['REF'][sid]
    zref = complex(float(ref['cr_ref']),float(ref['ci_ref']))
    status, cr, ci, modal, latency = None, None, None, None, None
    original_qc = None
    if method == 'PINN_DIRECT_V20':
        r = rows['DIRECT'][sid]
        status = 'FINITE' if r['inference_status'] == 'FINITE' else 'NO_VALID_PREDICTION'
        original_qc = (status == 'FINITE')
        if original_qc:
            cr,ci = field_number(r,'cr_pred'),field_number(r,'ci_pred')
            modal = field_number(r,'modal_phase_rel_l2')
        latency = field_number(r,'full_p50_ms')
    elif method == 'RANDOM_SEEDED_V22_V23':
        a,b = rows['RANDOM22'][sid],rows['RANDOM23'][sid]
        original_qc = field_true(a.get('numeric_and_parity_qc'))
        # V22 records accepted eigenvalues/modes. V23 is its separate full-metrics view.
        cr = field_number(a,'accepted_cr')
        ci = field_number(a,'accepted_ci')
        modal = field_number(a,'modal_phase_rel_l2')
        if cr is None or ci is None:
            cr,ci = field_number(b,'cr_pred'),field_number(b,'ci_pred')
        if modal is None:
            modal = field_number(b,'modal_phase_rel_l2','modal_phase_l2')
        status = 'SCORABLE' if cr is not None and ci is not None and modal is not None else 'UNSCORABLE_V22_V23'
        latency = field_number(a,'elapsed_ms')
        if original_qc:
            require(status == 'SCORABLE', f'V22 QC pass with missing metrics at {sid}')
    else:
        a,b = rows['SEEDED33'][sid],rows['REPLAY36'][sid]
        original_qc = field_true(a.get('numeric_qc'))
        # V36 scored the stored V33 root and the modal replay/accepted mode.
        if field_true(b.get('root_stored')):
            cr,ci = field_number(a,'cr_pred'),field_number(a,'ci_pred')
            modal = field_number(b,'modal_phase_l2_v19')
        latency = field_number(a,'total_combined_ms')
        status = 'SCORABLE' if cr is not None and ci is not None and modal is not None else 'NO_STORED_ROOT_OR_MODE'
        if original_qc:
            require(status == 'SCORABLE',f'V33 QC pass missing score at {sid}')
    require(latency is None or latency >= 0,f'Negative latency {method} {sid}')
    spectral = None
    if cr is not None and ci is not None:
        spectral = abs(complex(cr,ci) - zref)/max(abs(zref),1e-12)
        require(math.isfinite(spectral),f'Nonfinite spectral score {method} ID {sid}')
    if modal is not None:
        require(modal >= 0,f'Negative mode error {method} {sid}')
    if method == 'PINN_DIRECT_V20' and status == 'FINITE':
        close_metric(spectral,field_number(rows['DIRECT'][sid],'spectral_rel_error'),
                     'V20 relative spectral',sid)
    elif method == 'RANDOM_SEEDED_V22_V23' and status == 'SCORABLE':
        close_metric(spectral,field_number(rows['RANDOM22'][sid],'spectral_rel_error'),
                     'V22 relative spectral',sid)
    elif method == 'PINN_SEEDED_V33_V36' and status == 'SCORABLE':
        root_abs = field_number(rows['REPLAY36'][sid],'root_abs_delta_v19')
        close_metric(spectral*max(abs(zref),1e-12),root_abs,'V36 spectral root delta',sid)
    scorable = spectral is not None and modal is not None
    if not scorable:
        score_status = 'UNSCORABLE'
        common_pass = False
    else:
        score_status = 'PASS' if spectral < TOL['point_spectral'] and modal < TOL['point_modal'] else 'FAIL_COMMON_TOL'
        common_pass = score_status == 'PASS'
    return {'sample_id':sid,'branch':branch,'Mach':ref['Mach'],'alpha':ref['alpha'],
            'method':method,'reference_source':ref['reference_source'],
            'original_numeric_qc':original_qc,'source_status':status,
            'available_pair':scorable,'harmonized_status':score_status,'pair_pass':common_pass,
            'cr_ref':ref['cr_ref'],'ci_ref':ref['ci_ref'],
            'cr_pred':cr,'ci_pred':ci,'spectral_rel_error':spectral,
            'modal_phase_rel_l2':modal,'latency_ms':latency}


def summarize(branch,method,points,summary):
    require(len(points)==2000,f'Wrong scored count {branch} {method}')
    valid=[x for x in points if x['available_pair']]
    unscorable = [x for x in points if not x['available_pair']]
    passes = [x for x in valid if x['pair_pass']]
    failures = [x for x in valid if not x['pair_pass']]
    spec = percentiles([x['spectral_rel_error'] for x in valid])
    mode = percentiles([x['modal_phase_rel_l2'] for x in valid])
    result = {
      'n_test':2000,'n_pair_scorable':len(valid),'n_unscorable':len(unscorable),
      'n_pointwise_pair_pass':len(passes),'n_scorable_fail_common_tolerances':len(failures),
      'pointwise_pass_fraction_all_test_lower_bound':len(passes)/2000,
      'unknown_unscorable_may_pass':len(unscorable),
      'pointwise_pass_fraction_all_test_upper_bound':(len(passes)+len(unscorable))/2000,
      'spectral_relative':spec, 'modal_phase_relative_l2':mode,
      'original_numeric_qc_pass':sum(x['original_numeric_qc'] is True for x in points),
      'original_numeric_qc_fail_or_not_finite':sum(x['original_numeric_qc'] is False for x in points),
      'global_four_thresholds_on_scorable_only': bool(spec and mode and spec['mean']<.02 and
           spec['max']<.05 and mode['mean']<.05 and mode['max']<.07),
      'global_acceptance_on_full_2000': None,
      'latency_ms_from_original_runs': percentiles([x['latency_ms'] for x in points if x['latency_ms'] is not None]),
      'timing_coverage':sum(x['latency_ms'] is not None for x in points),
      'status_breakdown':dict(Counter(x['harmonized_status'] for x in points))
    }
    if not unscorable:
        result['global_acceptance_on_full_2000'] = result['global_four_thresholds_on_scorable_only']
    require(result['timing_coverage']==2000,f'Missing latency {branch} {method}')
    # Verify integrity counts from existing reports; NEVER replace them with harmonized counts.
    if method=='PINN_DIRECT_V20':
        require(result['original_numeric_qc_pass'] == summary['V20']['branches'][branch]['n_finite'],
                'V20 finite count inconsistent')
    if method=='RANDOM_SEEDED_V22_V23':
        require(result['original_numeric_qc_pass'] == summary['V22']['branches'][branch]['n_numeric_qc'],
                'V22 QC count inconsistent')
    if method=='PINN_SEEDED_V33_V36':
        require(result['original_numeric_qc_pass'] == summary['V33']['branches'][branch]['n_numeric_qc'],
                'V33 QC count inconsistent')
        require(sum(x['available_pair'] and
                    abs(complex(float(x['cr_pred']),float(x['ci_pred']))-complex(float(x['cr_ref']),float(x['ci_ref'])))<1e-5 and
                    x['modal_phase_rel_l2']<.07 for x in points)==
                summary['V36']['branches'][branch]['offline_eigenpair_agreement'],
                'V36 legacy strict-match count inconsistent')
    return result


def make_report(data,sums,sources):
    out_points={}; results={}
    for b in 'AB':
        results[b]={}
        for method in METHODS:
            pts=[pair(method,b,sid,data[b]) for sid in range(0 if b=='A' else 2000,
                                                             2000 if b=='A' else 4000)]
            out_points[(b,method)]=pts
            results[b][method]=summarize(b,method,pts,sums)
    meta={'campaign':'C31_V37_V19_HARMONIZED_COMPARISON_V1',
          'definition':{'spectral':'|c_pred-c_ref| / max(|c_ref|,1e-12)',
              'modal':'phase-aligned relative L2 from V20/V22/V23/V36 against identical V19 mode',
              'pointwise':'spectral <5% AND modal <7%',
              'global':'mean spectral <2%, max spectral <5%, mean modal <5%, max modal <7%',
              'unscorable':'never silently classified as inaccurate; lower/upper success bounds provided'},
          'thresholds':TOL,'branches':results,'input_files':sources,
          'limitations':[
              'V22 may discard modes on numerical-QC failure; V37 cannot infer their errors without stored modes.',
              'Global acceptance cannot be assessed on 2000 points when any mode is unavailable.',
              'V36 modes reconstructed from frozen V33 roots offline; numerical QC of V33 remains separate.',
              'V22 random multi-start and V33 PINN-seeded differ in attempt budget and solver policy.',
              'V33 timing excludes time for V36 offline reconstruction and adds separate V20 spectrum p50.',
              'V9 classical latency means reference construction by continuation, not independent fresh-start.'
          ]}
    classic = sums['V33']['classical_historical_timing']
    lines=['# C31 V37 — comparaison harmonisée sur TEST V19', '',
           'Deux TEST V19 figés de 2000 points; références classiques validées.',
           'Aucun shooting, aucun entraînement et aucune inférence PINN exécutés par ce scoring.',
           'Même formule de spectre et même erreur modale phase-L2 pour chaque méthode.',
           'Seuils individuels : spectre <5 % et modal <7 % ; seuils globaux :',
           'moyenne spectrale <2 %, max spectre <5 %, moyenne modale <5 %, max modal <7 %.',
           '**UNSCORABLE** = pas de paire/mode sauvegardé ; pas une erreur mesurée.', '',
           '| Branche | Méthode | Paires scorables | Succès commun confirmés / 2000 | Inconnus (sans paire) | QC numérique original | Erreur spectrale moyenne (scorables) | Erreur modale moyenne (scorables) | Temps p50 / p95 |',
           '|:--|:--|--:|--:|--:|--:|--:|--:|--:|']
    def fmt(x):
        return f'{100*x:.6f} %' if x is not None else '—'
    for b in 'AB':
        c=classic[b]
        lat=c.get('latency_ms')
        lines.append(f"| {b} | Référence classique V19 (temps V9 continuation sur {c['n_matched']}) | 2000 (réf.) | — | — | référence | — | — | " +
                     (f"{lat['p50']:.3f} / {lat['p95']:.3f} ms |" if lat else '— |'))
        for method,label in [('RANDOM_SEEDED_V22_V23','Random-seeded'),
                             ('PINN_SEEDED_V33_V36','PINN-seeded'),
                             ('PINN_DIRECT_V20','PINN direct')]:
            s=results[b][method];t=s['latency_ms_from_original_runs']
            lines.append(f"| {b} | {label} | {s['n_pair_scorable']} | {s['n_pointwise_pair_pass']}/2000 | "
                        f"{s['n_unscorable']} | {s['original_numeric_qc_pass']}/2000 | "
                        f"{fmt(s['spectral_relative']['mean'] if s['spectral_relative'] else None)} | "
                        f"{fmt(s['modal_phase_relative_l2']['mean'] if s['modal_phase_relative_l2'] else None)} | "
                        f"{t['p50']:.3f} / {t['p95']:.3f} ms |")
    lines+=['','### Lecture scientifique',
            '- La référence classique est l’oracle : **aucune erreur vs elle-même**.',
            '- Les moyennes et maxima des erreurs portent sur les paires **scorables**, pas artificiellement sur les échecs.',
            '- Les taux communs sont **confirmés sur 2000** et les valeurs manquantes sont reportées à part.',
            '- Le contrôle numérique propre à chaque solveur n’est **pas** remplacé par la comparaison hors ligne.',
            '- Les temps de V33 correspondent au shooting chronométré plus la médiane spectrale V20 mesurée séparément ; V36 est hors chronométrage.',
            '- Les temps V9 sont ceux de production de références par continuation, sur un sous-ensemble V19, et non une mesure comparable de shooting autonome.',
            '- Les politiques et budgets V22/V33 diffèrent ; éviter les facteurs d’accélération non contrôlés.',
            '', '### Critères globaux sur 2000 points', '']
    for b in 'AB':
        for method in METHODS:
            r=results[b][method]
            val=r['global_acceptance_on_full_2000']
            status='NON ÉVALUABLE (modes absents)' if val is None else ('PASS' if val else 'FAIL')
            lines.append(f"- {b} / {method}: {status}; n={r['n_pair_scorable']}/2000, "
                         f"moy/max spectre = {fmt(r['spectral_relative']['mean'] if r['spectral_relative'] else None)} / "
                         f"{fmt(r['spectral_relative']['max'] if r['spectral_relative'] else None)}, "
                         f"moy/max modal = {fmt(r['modal_phase_relative_l2']['mean'] if r['modal_phase_relative_l2'] else None)} / "
                         f"{fmt(r['modal_phase_relative_l2']['max'] if r['modal_phase_relative_l2'] else None)}")
    return out_points,meta,'\n'.join(lines)+'\n'


def write_new(points,report,markdown):
    require(not OUT.exists() and not OUT.is_symlink(),f'Refusing overwrite {OUT}')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='._c31_v37_',dir=OUT.parent) as tmpstr:
        tmp=Path(tmpstr)
        for (b,method),rr in points.items():
            dest=tmp/f'POINTWISE_{b}_{method}.csv'
            with dest.open('x',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
        (tmp/'SUMMARY_V37.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        (tmp/'COMPARAISON_HARMONISEE_V19.md').write_text(markdown,encoding='utf-8')
        require(not OUT.exists(),'Race: V37 output created by another process')
        tmp.rename(OUT)
    print('V37 NEW REPORT WRITTEN:',OUT/'COMPARAISON_HARMONISEE_V19.md')


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--write',action='store_true')
    args=ap.parse_args()
    data,summaries,sources=load_sources()
    points,report,markdown=make_report(data,summaries,sources)
    print('V37 SOURCE AUDIT PASS: 4000 V19 IDs, 3 methods, frozen reference hashes')
    for branch in 'AB':
        for method in METHODS:
            s=report['branches'][branch][method]
            print(f"{branch} {method}: scorable={s['n_pair_scorable']}/2000 "
                  f"common_pass={s['n_pointwise_pair_pass']}/2000 "
                  f"unscorable={s['n_unscorable']} "
                  f"original_QC={s['original_numeric_qc_pass']}")
    if args.write:
        write_new(points,report,markdown)
    else:
        print('V37 PREFLIGHT ONLY — NO FILE WRITTEN')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('V37 STOP:',repr(exc),file=sys.stderr,flush=True)
        raise SystemExit(2)
