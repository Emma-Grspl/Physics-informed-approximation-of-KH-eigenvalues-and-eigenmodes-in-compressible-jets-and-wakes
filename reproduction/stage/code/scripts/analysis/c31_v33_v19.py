#!/usr/bin/env python3
"""V33: exact V19 geometry; paired PINN-seeded shooting based on C31 onepoint V2.

Only read V19 references in --preflight, --classic-times or --score, NEVER to
initialize shooting. Only the existing V20 *predictions* seed the numerical root
solver; a separately timed V20 spectrum latency is added to each shooting time.
Do not present V9 continuation as independent non-continuation shooting.

V33 has NO training, NO new TEST, and NO change to V19/V20/V22/V23 or frozen models.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
ANALYSIS=ROOT/'results/analysis'
V19=ANALYSIS/'C31_V19_FINAL_TEST_AB_2000_V1'
V20=ANALYSIS/'C31_V20_PINN_DIRECT_2000_AB_V1'
V22=ANALYSIS/'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
V23=ANALYSIS/'C31_V23_RANDOM_FULL_METRICS_AB_V1'
V9DB=ANALYSIS/'C31_independent4000_COMPACT_v1/c31_results.sqlite'
OUT=ANALYSIS/'C31_V33_V19_PINN_SEEDED_4000_V1'
CORE_SOURCE=ROOT/'code/scripts/analysis/c31_onepoint_run_v2.py'
SCRIPT_SOURCE=ROOT/'code/scripts/analysis/c31_pinn_direct_v20.py'


def req(condition, detail):
    if not bool(condition):
        raise RuntimeError(detail)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def rows_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def numeric(value, label):
    v=float(value)
    req(math.isfinite(v),f'Nonfinite {label}: {value!r}')
    return v


def index_sources():
    """Strict data integrity. References are never used as shooting seeds."""
    sys.path.insert(0,str(ROOT))
    sys.path.insert(0,str(ROOT/'code/src'))
    sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
    import c31_pinn_direct_v20 as v20
    v20.preflight()  # source hashes + freeze manifests + 4000 VALIDEE
    geom=rows_csv(V22/'GEOMETRY_V22.csv')
    req(len(geom)==4000,'V22 geometry must have exactly 4000 entries')
    geo={}
    for r in geom:
        sid=int(r['sample_id']);b=r['branch']
        req(sid in range(4000) and b==('A' if sid<2000 else 'B'),f'V22 geometry identity {sid}')
        req(sid not in geo,f'V22 duplicate {sid}')
        geo[sid]={'id':sid,'branch':b,'Mach':numeric(r['Mach'],'Mach'),
                  'alpha':numeric(r['alpha'],'alpha')}
    seeds={}
    refs={}
    for b in 'AB':
        rows,m,_,_=v20.sources(b)
        rmap={int(r['sample_id']):r for r in rows}
        manifest=json.loads((V20/b/f'RUN_MANIFEST_{b}.json').read_text())
        req(manifest['checkpoint_sha256']==v20.EXPECTED_SHA[b],f'V20 checkpoint mismatch {b}')
        req(manifest['reference_test_sha256']==m['branch'][b]['test_sha256'],f'V20 TEST hash {b}')
        req(manifest['predictor_source_sha256']==sha(CORE_SOURCE),f'V20 solver source changed {b}')
        preds=V20/b/f'PINN_PREDICTIONS_{b}_2000.csv'
        req(sha(preds)==manifest['predictions_sha256'],f'V20 predictions digest {b}')
        p_rows=rows_csv(preds)
        req(len(p_rows)==2000,f'V20 missing predictions {b}')
        for r in p_rows:
            sid=int(r['sample_id'])
            req(sid in rmap and sid in geo,f'V20 unknown ID {sid}')
            g=geo[sid];t=rmap[sid]
            req(g['branch']==b and r['branch']==b,f'Branch mismatch ID {sid}')
            for name in ('Mach','alpha'):
                req(float(t[name])==g[name]==float(r[name]),f'V19/V20/V22 coordinate mismatch {sid}:{name}')
            req(sid not in seeds,f'Duplicate V20 ID {sid}')
            req(r['inference_status']=='FINITE',f'V20 inference non-finite at {sid}')
            seed_cr=numeric(r['cr_pred'],f'cr_pred {sid}')
            seed_ci=numeric(r['ci_pred'],f'ci_pred {sid}')
            latency=numeric(r['spectrum_p50_ms'],f'spectrum_p50_ms {sid}')
            req(latency>=0,'Negative seed latency')
            seeds[sid]={'cr':seed_cr,'ci':seed_ci,'seed_ms':latency}
            refs[sid]=t
    req(set(geo)==set(seeds)==set(range(4000)), 'Missing V19/V20/V22 geometry identity')
    req((V22/'scores/SUMMARY_V22.json').is_file() and
        (V23/'SUMMARY_V23.json').is_file(),'Missing V22/V23 scored outputs')
    return geo,seeds,refs


def preflight():
    geo,seeds,refs=index_sources()
    req(CORE_SOURCE.is_file() and SCRIPT_SOURCE.is_file(),'Original C31 model/solver source missing')
    req((ROOT/'code/src/classical_solver/riccati_shooting.py').is_file(),'Original root solver absent')
    print('V33 PREFLIGHT PASS: 4000 V19 IDs == V20 predictions == V22 random geometry')
    print('V33 frozen model checks and V19 original references PASS')
    print('V33 solver: historical c31_onepoint_run_v2.shooting_one (one seed + internal fallbacks)')
    print('V33 caveat: V22 multi-start random policy is DIFFERENT in number of initial guesses;')
    print('  do not claim a strictly budget-matched random-vs-PINN-seeded comparison.')
    print('V33 input split: V22 geometry + V20 predictions ONLY during timed root work.')
    print('V33 NOTE: 606 V9 reports not reused absent exact proof of same numeric protocol.')
    return geo,seeds,refs


def numeric_sources():
    names=[
        'code/scripts/analysis/c31_onepoint_run_v2.py',
        'code/scripts/analysis/c31_onepoint_common_v2.py',
        'code/src/classical_solver/riccati_shooting.py',
        'code/src/classical_solver/modal_reconstruction.py',
        'code/src/classical_solver/mode_symmetry.py',
        'code/scripts/classical/c11a_produce_pressure_modes.py',
        'code/scripts/classical/c30j42_solve_and_reconstruct_v1.py',
        'code/src/base_flows/profiles.py',
    ]
    for name in names:
        req((ROOT/name).is_file(),f'Numerical source missing: {name}')
    return {name:sha(ROOT/name) for name in names}


def to_json(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,Path):return str(value)
    raise TypeError(f'Unserializable: {type(value)}')


def json_bytes(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=to_json)+'\n').encode()


def atomic_new_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=json_bytes(obj)
    with path.open('xb') as f:f.write(payload)


def run_chunk(chunk,pilot=False):
    req(0<=chunk<200,'Invalid chunk')
    geo,seeds,_=preflight()
    a=chunk*20;b=min(4000,a+20)
    branch='A' if chunk<100 else 'B'
    ids=[a] if pilot else list(range(a,b))
    dest=OUT/('pilot' if pilot else 'raw')/f'chunk_{chunk:03d}'
    req(not dest.exists() and not dest.is_symlink(),f'Output already exists {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    import c31_onepoint_run_v2 as core
    req(np.array_equal(core.Y,np.linspace(0,15,376)), 'Unexpected modal grid in original solver')
    result=[];modes=[]
    for sid in ids:
        g=geo[sid];s=seeds[sid]
        req(g['branch']==branch,'Incorrect branch in chunk')
        core.MACH=float(g['Mach']);core.ALPHA=float(g['alpha'])
        # NO oracle access, NO truth supplied to the numerical solver.
        r=core.shooting_one(branch,s['cr'],s['ci'])
        p=r.pop('_p',None)
        req('time_s' in r,'Shooting did not return elapsed time')
        elapsed_ms=1000*numeric(r['time_s'],f'root elapsed {sid}')
        req(elapsed_ms>=0,'Negative root runtime')
        if p is None:
            modes.append(np.full(376,np.nan+1j*np.nan,dtype=np.complex128))
        else:
            p=np.asarray(p,dtype=np.complex128)
            req(p.shape==(376,) and np.isfinite(p).all(),f'Invalid returned mode {sid}')
            modes.append(p)
        result.append({'sample_id':sid,'branch':branch,'Mach':g['Mach'],'alpha':g['alpha'],
                       'seed_cr':s['cr'],'seed_ci':s['ci'],
                       'seed_inference_p50_ms_from_V20':s['seed_ms'],
                       'shooting_elapsed_ms':elapsed_ms,'total_combined_ms':elapsed_ms+s['seed_ms'],
                       'numeric_qc':bool(r['success']),'reason':str(r.get('reason')),
                       'cr':float(r['cr']) if 'cr' in r else None,
                       'ci':float(r['ci']) if 'ci' in r else None,
                       'root_residual':float(r['root_residual']) if 'root_residual' in r else None,
                       'independent_residual':float(r['independent_residual']) if 'independent_residual' in r else None,
                       'n_fallback_attempts':int(r.get('n_fallback_attempts',0)),
                       'objective_calls_total':int(r.get('objective_calls_total',0)),
                       'qc':r.get('qc'), 'exception':r.get('exception'),
                       'traceback':r.get('traceback')})
        print('V33', 'PILOT' if pilot else 'RUN',sid,branch,
              'qc',bool(r['success']),'reason',r.get('reason'),
              'time_s',round(elapsed_ms/1000,5),flush=True)
    tmp=Path(tempfile.mkdtemp(prefix='._v33_',dir=dest.parent))
    try:
        mode_path=tmp/'modes.npz'
        with mode_path.open('xb') as f:
            np.savez_compressed(f,sample_id=np.asarray(ids,dtype=np.int64),
                                y=np.asarray(core.Y,dtype=np.float64),
                                p_real=np.stack([z.real for z in modes]),
                                p_imag=np.stack([z.imag for z in modes]))
        manifest={'campaign':'C31_V33_V19_PINN_SEEDED_4000_V1',
                  'status':'TIMED_REFERENCE_BLIND','pilot':bool(pilot),'chunk':chunk,
                  'branch':branch,'n_points':len(result),'ids':ids,
                  'method':'PINN-seeded one starting pair + classical solver fallbacks + modal QC',
                  'timing':'CPU 1 thread: root+independent residual+modal+QC; V20 perpoint spectrum p50 separately added',
                  'input':'V22_GEOMETRY_V22.csv + V20_PINN_PREDICTIONS_{branch}_2000.csv'.format(branch=branch),
                  'original_solver_sha256':sha(CORE_SOURCE),
                  'numeric_source_sha256':numeric_sources(),
                  'v20_predictions_sha256':sha(V20/branch/f'PINN_PREDICTIONS_{branch}_2000.csv'),
                  'v22_geometry_sha256':sha(V22/'GEOMETRY_V22.csv'),
                  'reference_never_used_as_seed':True,'modes_sha256':sha(mode_path),
                  'pointwise':result}
        atomic_new_json(tmp/'report.json',manifest)
        tmp.rename(dest)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V33', 'PILOT' if pilot else 'CHUNK','DONE',chunk,branch,len(ids),flush=True)


def get_chunk(chunk,pilot=False):
    directory=OUT/('pilot' if pilot else 'raw')/f'chunk_{chunk:03d}'
    p=directory/'report.json';zpath=directory/'modes.npz'
    req(p.is_file() and zpath.is_file(),f'Missing chunk {chunk}: {directory}')
    d=json.loads(p.read_text())
    req(d['campaign']=='C31_V33_V19_PINN_SEEDED_4000_V1' and
        d['status']=='TIMED_REFERENCE_BLIND' and d['pilot']==pilot and
        d['chunk']==chunk and d['modes_sha256']==sha(zpath),f'Corrupt chunk {chunk}')
    req(d['original_solver_sha256']==sha(CORE_SOURCE),f'Solver changed after job {chunk}')
    req(d['numeric_source_sha256']==numeric_sources(),f'Numeric source changed after job {chunk}')
    req(d['v20_predictions_sha256']==sha(V20/d['branch']/f"PINN_PREDICTIONS_{d['branch']}_2000.csv"),f'V20 seed data changed {chunk}')
    req(d['v22_geometry_sha256']==sha(V22/'GEOMETRY_V22.csv'),f'V22 geometry changed {chunk}')
    with np.load(zpath,allow_pickle=False) as z:
        ids=np.asarray(z['sample_id'],dtype=int)
        y=np.asarray(z['y'],dtype=float)
        p=np.asarray(z['p_real'],dtype=float)+1j*np.asarray(z['p_imag'],dtype=float)
    req(np.array_equal(ids,np.asarray(d['ids'],dtype=int)),f'IDs corrupted chunk {chunk}')
    req(np.array_equal(y,np.linspace(0.,15.,376)),f'Modal y grid {chunk}')
    req(p.shape==(len(ids),376),f'Modal shape {chunk}')
    req(len(d['pointwise'])==len(ids),f'Chunk count {chunk}')
    return d,p


def status():
    total=Counter();qcs=Counter();pilot=Counter()
    for i in range(200):
        if (OUT/'raw'/f'chunk_{i:03d}'/'report.json').is_file():
            try:d,p=get_chunk(i)
            except Exception as e:
                print('INVALID RAW',i,repr(e));continue
            b='A' if i<100 else 'B'
            total[b]+=len(d['pointwise']);qcs[b]+=sum(bool(x['numeric_qc']) for x in d['pointwise'])
    for i in (0,100):
        if (OUT/'pilot'/f'chunk_{i:03d}'/'report.json').is_file():
            try:get_chunk(i,pilot=True);pilot['A' if i==0 else 'B']+=1
            except Exception as e:print('INVALID PILOT',i,repr(e))
    print('V33 PILOTS:',dict(pilot))
    print('V33 RAW POINTS:',dict(total),'numeric QC:',dict(qcs))
    print('V33 COMPLETION:',sum(total.values()),'/4000; chunks',sum(v//20 for v in total.values()),'/200')
    print('V33 FINAL SCORE:',(OUT/'scores/SUMMARY_V33.json').is_file())


def percentiles(values):
    if not values:return None
    x=np.asarray(values,dtype=float)
    return {'n':len(x),'mean':float(np.mean(x)),'p50':float(np.median(x)),
            'p95':float(np.quantile(x,.95)),'max':float(np.max(x))}


def classical_times(refs):
    """A V9 provenance-matched *continuation reference-production* timing, not standalone fresh starts."""
    req(V9DB.is_file(),'Missing V9 SQLite')
    conn=sqlite3.connect(f'file:{V9DB.resolve()}?mode=ro',uri=True)
    stats={b:{'matched_times':[],'n_mismatch':0,'n_not_V9':0,'not_reference_free':0} for b in 'AB'}
    seen=set()
    for kind,sid,b,raw in conn.execute('SELECT kind,sample_id,branch,report FROM reports WHERE kind=?',('continuation',)):
        if b not in 'AB' or raw is None:continue
        sid=int(sid)
        t=refs.get(sid)
        if t is None or t['branch']!=b:continue
        if t['reference_source']!='V9':
            stats[b]['n_not_V9']+=1;continue
        d=json.loads(raw)
        if not ('Mach' in d and 'alpha' in d and
                float(t['Mach'])==float(d['Mach']) and float(t['alpha'])==float(d['alpha'])):
            stats[b]['n_mismatch']+=1;continue
        if d.get('reference_values_accessed') is True:
            stats[b]['not_reference_free']+=1;continue
        tm=d.get('end_to_end_time_s')
        if tm is None or not math.isfinite(float(tm)) or float(tm)<0:continue
        req(sid not in seen,'Duplicate V9 continuation report for same ID')
        seen.add(sid)
        stats[b]['matched_times'].append(float(tm)*1000)
    conn.close()
    return {b:{'n_matched':len(s['matched_times']),
               'n_uncovered_of_2000':2000-len(s['matched_times']),
               'latency_ms':percentiles(s['matched_times']),
               'n_original_geometry_mismatch':s['n_mismatch'],
               'n_ref_values_accessed':s['not_reference_free'],
               'note':'Historical V9 reference construction by continuation, source V9 only, not an autonomous fresh-start benchmark'}
            for b,s in stats.items()}


def legacy_audit(refs):
    req(V9DB.is_file(),'Missing V9 SQLite')
    con=sqlite3.connect(f'file:{V9DB.resolve()}?mode=ro',uri=True)
    out={b:{'reports':0,'coordinate_match':0,'hash_match':0,'root_numeric_success':0,
             'checkpoint_hashes':Counter(),'status':Counter()} for b in 'AB'}
    for kind,sid,b,raw in con.execute('SELECT kind,sample_id,branch,report FROM reports WHERE kind=?',('benchmark',)):
        if b not in 'AB' or raw is None:continue
        d=json.loads(raw);s=out[b]
        s['reports']+=1;s['status'][str(d.get('status'))]+=1
        expected='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa' if b=='A' else 'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'
        if str(d.get('checkpoint_sha256'))==expected:s['hash_match']+=1
        s['checkpoint_hashes'][str(d.get('checkpoint_sha256'))]+=1
        r=refs.get(int(sid))
        if r is not None and r['branch']==b and 'Mach' in d and 'alpha' in d and \
            float(d['Mach'])==float(r['Mach']) and float(d['alpha'])==float(r['alpha']):
            s['coordinate_match']+=1
        m=d.get('methods',{}).get('PINN_seeded',{})
        if isinstance(m,dict) and (m.get('n_success_numerical',0) or m.get('success',False)):
            s['root_numeric_success']+=1
    con.close()
    for b in 'AB':
        q=out[b]
        print('LEGACY V9',b,'reports',q['reports'],'coordinates exact V19',q['coordinate_match'],
              'checkpoint SHA selected',q['hash_match'],'root numeric',q['root_numeric_success'])
        print('  Hashes:',dict(q['checkpoint_hashes']))
    print('LEGACY V9: informational only; no blending of V9 and V33 performance samples.')


def score():
    geo,seeds,refs=preflight()
    req(not (OUT/'scores').exists(),'Final V33 scores already exist; no overwrite')
    chunks=[]
    for i in range(200):
        d,mode=get_chunk(i)
        req(d['n_points']==20,'Incomplete chunk '+str(i))
        chunks.append((d,mode))
    bybranch={b:[] for b in 'AB'}
    summaries={}
    refmodes={}
    for b in 'AB':
        with np.load(V19/f'MODES_{b}_2000.npz',allow_pickle=False) as z:
            refids=np.asarray(z['sample_id'],dtype=np.int64)
            p_ref=np.asarray(z['p_real'],dtype=float)+1j*np.asarray(z['p_imag'],dtype=float)
            y=np.asarray(z['y'],dtype=float)
        req(np.array_equal(refids,np.arange(0,2000) if b=='A' else np.arange(2000,4000)),
            'Mode ref sample IDs mismatch '+b)
        req(np.array_equal(y,np.linspace(0,15,376)),'Reference y grid changed '+b)
        refmodes[b]=p_ref
    sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
    import c31_pinn_direct_v20 as v20
    for chunk,mod in chunks:
        for j,r in enumerate(chunk['pointwise']):
            sid=int(r['sample_id']);b=r['branch']
            req(sid==chunk['chunk']*20+j and b==geo[sid]['branch'],f'Unexpected ID/order {sid}')
            t=refs[sid]
            req(float(r['Mach'])==geo[sid]['Mach'] and float(r['alpha'])==geo[sid]['alpha'],
                f'Changed geometry {sid}')
            req(float(r['seed_cr'])==seeds[sid]['cr'] and float(r['seed_ci'])==seeds[sid]['ci'],
                f'Changed seed {sid}')
            valid=bool(r['numeric_qc'])
            mode=mod[j]
            req(bool(np.isfinite(mode).all())==valid,f'QC/mode mismatch {sid}')
            if valid:
                cr,ci=float(r['cr']),float(r['ci'])
                crref,ciref=float(t['cr_ref']),float(t['ci_ref'])
                spec=abs(complex(cr,ci)-complex(crref,ciref))
                spec_rel=spec/max(abs(complex(crref,ciref)),1e-12)
                phase,shape,overlap=v20.modal_metrics(mode,refmodes[b][sid-(0 if b=='A' else 2000)])
                req(all(math.isfinite(x) for x in (phase,shape,overlap)),f'Unscorable valid mode {sid}')
                match=bool(spec<1e-5 and phase<.07)
            else:
                spec=spec_rel=phase=shape=overlap=None; match=False
            bybranch[b].append({'sample_id':sid,'branch':b,'Mach':r['Mach'],'alpha':r['alpha'],
               'reference_source':t['reference_source'],
               'cr_ref':t['cr_ref'],'ci_ref':t['ci_ref'],
               'cr_pred':r['cr'],'ci_pred':r['ci'],'numeric_qc':valid,
               'target_eigenpair_match':match,'reason':r['reason'],
               'spectral_abs_error':spec,'spectral_rel_error':spec_rel,
               'modal_phase_rel_l2':phase,'modal_shape_rel_l2':shape,
               'modal_overlap':overlap,'shooting_elapsed_ms':r['shooting_elapsed_ms'],
               'pinn_seed_cost_p50_ms':r['seed_inference_p50_ms_from_V20'],
               'total_combined_ms':r['total_combined_ms'],
               'root_residual':r['root_residual'],'independent_residual':r['independent_residual'],
               'n_fallback_attempts':r['n_fallback_attempts'],
               'objective_calls_total':r['objective_calls_total']})
    for b in 'AB':
        rr=bybranch[b]
        req(len(rr)==2000 and [x['sample_id'] for x in rr]==list(range(0,2000) if b=='A' else range(2000,4000)),
            f'Incomplete scored IDs {b}')
        passed=[r for r in rr if r['numeric_qc']]
        hits=[r for r in rr if r['target_eigenpair_match']]
        summaries[b]={'n_points':2000,'n_numeric_qc':len(passed),
           'n_target_eigenpair_match':len(hits),'target_success_fraction':len(hits)/2000,
           'time_all_points_ms':percentiles([float(x['total_combined_ms']) for x in rr]),
           'time_target_only_ms':percentiles([float(x['total_combined_ms']) for x in hits]),
           'spectral_abs_on_numeric_qc':percentiles([float(x['spectral_abs_error']) for x in passed]),
           'spectral_rel_on_numeric_qc':percentiles([float(x['spectral_rel_error']) for x in passed]),
           'modal_phase_l2_on_numeric_qc':percentiles([float(x['modal_phase_rel_l2']) for x in passed]),
           'n_wrong_root_but_numeric_qc':sum(r['numeric_qc'] and not r['target_eigenpair_match'] for r in rr)}
    classical=classical_times(refs)
    report={'campaign':'C31_V33_V19_PINN_SEEDED_4000_V1',
       'V19_reference':'4000 VALIDEE; classical reference errors not reported',
       'method':'C31 onepoint v2 root solver initialized with V20 PINN predicted eigenvalue',
       'success_definition':'numeric/parity/modal QC AND eigenvalue abs error <1e-5 AND phase modal L2 <7%',
       'timing_caveat':'PINN spectral seed latency from separately measured V20 perpoint p50 added to numerical solver elapsed. Not an uninterrupted end-to-end stopwatch.',
       'reused_legacy':False,
       'branches':summaries,'classical_historical_timing':classical}
    # Four-method summary: no artificial error for the classical reference.
    direct=json.loads((V20/'scores/SUMMARY_V20.json').read_text())['branches']
    random=json.loads((V22/'scores/SUMMARY_V22.json').read_text())['branches']
    lines=['# C31 — TEST V19, comparaison des quatre méthodes', '',
      'Chaque ligne correspond aux **mêmes 2000 coordonnées TEST V19 par branche**.',
      'Référence classique : aucune erreur vs elle-même. V9 = temps de **production par continuation**',
      'sur le sous-ensemble de points dont la référence V19 vient de V9 (pas un fresh-start autonome).',
      'Le taux « cible retrouvée » s’applique aux deux stratégies de shooting avec le même matching',
      'strict (valeur propre abs <1e-5, mode phase-L2 <7 %). La colonne PINN direct indique les',
      'prédictions finies et les erreurs sur les 2000 points, pas ce taux strict.',
      'V22 random permet jusqu’à 4 graines ; V33 PINN-seeded une graine avec fallbacks internes.',
      'V33 utilise le solveur des pilotes C31 onepoint V2 ; V22 peut utiliser une autre politique V8.',
      'Les latences V33 combinent la mesure de shooting et la médiane spectrale V20 mesurée séparément.',
      '',
      '| Branche | Méthode | Couverture / réussite | p50 par point | p95 par point | Erreur spectrale relative moyenne | Erreur modale phase-L2 moyenne |',
      '|:--|:--|:--|--:|--:|--:|--:|']
    def sf(x,unit='ms'):
        return f'{x:.3f} {unit}' if x is not None else '—'
    for b in 'AB':
        c=classical[b]['latency_ms']
        lines.append(f"| {b} | Référence V19 (V9 continuation*) | 2000 VALIDEE ; temps sur {classical[b]['n_matched']}/2000 | {sf(c['p50'] if c else None)} | {sf(c['p95'] if c else None)} | — | — |")
        v=random[b];r=summaries[b];t=direct[b]
        lines.append(f"| {b} | Random-seeded V22/V23 | {v['n_target_match']}/2000 cible | {sf(v['time_all_points_ms']['p50'])} | {sf(v['time_all_points_ms']['p95'])} | voir V23 (succès seuls) | voir V23 (succès seuls) |")
        lines.append(f"| {b} | PINN-seeded V33 | {r['n_target_eigenpair_match']}/2000 cible ; {r['n_numeric_qc']} QC | {sf(r['time_all_points_ms']['p50'])} | {sf(r['time_all_points_ms']['p95'])} | {sf(100*r['spectral_rel_on_numeric_qc']['mean'],'%') if r['spectral_rel_on_numeric_qc'] else '—'} | {sf(100*r['modal_phase_l2_on_numeric_qc']['mean'],'%') if r['modal_phase_l2_on_numeric_qc'] else '—'} |")
        lines.append(f"| {b} | PINN direct V20 (spectre+mode) | {t['n_finite']}/2000 finis | {sf(t['per_point_full_p50_ms']['p50'])} | {sf(t['per_point_full_p95_ms']['p95'])} | {sf(100*t['spectral_relative_error']['mean'],'%')} | {sf(100*t['modal_phase_relative_l2']['mean'],'%')} |")
    lines+=['','* Les temps V9 sont ceux de la construction des références par continuation,',
       'sur le sous-ensemble V9 dont les coordonnées correspondent exactement à V19.',
       'Ils ne doivent pas servir à un facteur d’accélération « shooting autonome » sans qualification.',
       'Les méthodes de shooting sont chronométrées échecs inclus; les erreurs sont seulement',
       'définies lorsque la reconstruction numérique a produit une paire valide.',
       'Aucun chiffre provenant de V31 et aucun réentraînement PINN n’intervient dans ce tableau.', '']
    comparison_markdown='\n'.join(lines)
    tmp=Path(tempfile.mkdtemp(prefix='._V33_scores_',dir=OUT))
    try:
        for b in 'AB':
            p=tmp/f'POINTWISE_PINN_SEEDED_{b}_2000.csv'
            with p.open('x',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(bybranch[b][0]));w.writeheader();w.writerows(bybranch[b])
            summaries[b]['csv_sha256']=sha(p)
        with (tmp/'COMPARAISON_4_METHODES_V19.md').open('x',encoding='utf-8') as f:f.write(comparison_markdown)
        atomic_new_json(tmp/'SUMMARY_V33.json',report)
        tmp.rename(OUT/'scores')
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    print('V33 FINAL SCORED', OUT/'scores/SUMMARY_V33.json')
    for b in 'AB':
        print(b,summaries[b]['n_numeric_qc'],'numeric QC',
              summaries[b]['n_target_eigenpair_match'],'target matches out of 2000')
    print('V33 CLASSICAL HISTORICAL V9:',{b:classical[b]['n_matched'] for b in 'AB'})


def time_audit():
    _,_,refs=preflight()
    print('========== CLASSICAL HISTORICAL REFERENCE-PRODUCTION TIMING (V9 MATCHED ONLY) ==========')
    r=classical_times(refs)
    for b in 'AB':
        print(b, json.dumps(r[b],indent=2,ensure_ascii=False))
    print('IMPORTANT: NOT shooting independently restarted at each point; V9 continuation.')
    legacy_audit(refs)


def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--legacy-and-classical-times',action='store_true')
    g.add_argument('--pilot',type=int,choices=(0,100))
    g.add_argument('--run-chunk',type=int)
    g.add_argument('--status',action='store_true')
    g.add_argument('--score',action='store_true')
    a=ap.parse_args()
    try:
        if a.preflight:preflight()
        elif a.legacy_and_classical_times:time_audit()
        elif a.pilot is not None:run_chunk(a.pilot,pilot=True)
        elif a.run_chunk is not None:run_chunk(a.run_chunk,pilot=False)
        elif a.status:status()
        else:score()
    except Exception as exc:
        print('V33 STOP:',repr(exc),file=sys.stderr,flush=True)
        raise SystemExit(2)

if __name__=='__main__':main()
