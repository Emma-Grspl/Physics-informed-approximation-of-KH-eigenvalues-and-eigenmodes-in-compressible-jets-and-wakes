#!/usr/bin/env python3
"""V54: replace precisely 15 failed B coordinates in V46 geometry, retain all other IDs.

--prepare: no root solves, propose off-grid points near C11 positive-ci references.
--solve: ONLY 15 candidate points, QC with existing V46 physics and optional L15 local refinement.
--status: verify outputs without computing roots. Originals never overwritten.

IMPORTANT: 15 points are an explicitly conditioned replacement cohort, not an iid
uniform draw. Publish the selection and exclusions in the article benchmark protocol.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE46 = ROOT / 'results/analysis/C31_V46_UNIFORM_TEST_AB_V1'
BASE = ROOT / 'results/analysis/C31_V54_B15_REPLACEMENTS_V1'
GEO46 = BASE46 / 'GEOMETRY_V46_4000.csv'
GEO54 = BASE / 'GEOMETRY_V54_4000.csv'
MAN = BASE / 'PRECOMMIT_V54.json'
REF = ROOT / 'classical_ref/spectral/C11/reference_jet_branchB_full.csv'
B_ANCHOR_CANDIDATES = [
    ROOT / 'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv',
    ROOT / 'assets/anchors/C12d/C12D_ANCHORS_B_N034.csv',
]
FAILED_IDS = (
    3672, 3827, 3902, 3950, 3956, 3962, 3963, 3985,
    3992, 3993, 3995, 3996, 3997, 3998, 3999,
)
V51_FAILED_13 = set(FAILED_IDS) - {3963, 3996}
GROUPS = [
    ('LOW_M_LOW_ALPHA', 7, (0.05, 0.35), (0.07, 0.28)),
    ('MID_M_MID_ALPHA', 8, (0.35, 0.85), (0.30, 0.65)),
]
SEED = 20261119
MIN_CI = 1e-3
MIN_DIST_TEST = 0.004
MIN_DIST_TRAIN = 0.015
MIN_DIST_NEW = 0.04


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def csv_rows(path):
    if not path.is_file():
        raise RuntimeError(f'STOP missing source: {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def point(r):
    return np.array((float(r['Mach']), float(r['alpha'])), dtype=float)


def require_prior_failures():
    p51 = ROOT / 'results/analysis/C31_V51_DIRECT_TARGET_RECOVERY_V1/DIRECT_RAW_V1'
    actual = set()
    for k in range(4):
        f = p51 / f'chunk_{k:03d}.json'
        d = json.loads(f.read_text())
        for q in d['pointwise']:
            if q['status'] != 'V51_V46_EQUIVALENT_QC_PASS':
                actual.add(int(q['sample_id']))
    if actual != V51_FAILED_13:
        raise RuntimeError(f'STOP: V51 failure IDs changed: {sorted(actual)}')
    p48 = ROOT / 'results/analysis/C31_V48B_LOCAL_CONTINUATION_V1/CONTINUATION_RAW_V1'
    l40_failed = set()
    for k in range(4):
        d = json.loads((p48 / f'chunk_{k:03d}.json').read_text())
        for q in d['pointwise']:
            if q.get('reason') == 'V46_INDEPENDENT_OR_MODAL_QC_FAIL':
                l40_failed.add(int(q['sample_id']))
    if l40_failed != {3963, 3996}:
        raise RuntimeError(f'STOP: V48B L40 failure IDs changed: {sorted(l40_failed)}')
    print('SOURCE QC PASS: 13 V51 unresolved + 2 V48B L40; 15 IDs fixed')


def load_sources():
    require_prior_failures()
    geometry = csv_rows(GEO46)
    if len(geometry) != 4000 or [int(r['sample_id']) for r in geometry] != list(range(4000)):
        raise RuntimeError('STOP: V46 geometry index/order invalid')
    if [r['branch'] for r in geometry] != ['A']*2000 + ['B']*2000:
        raise RuntimeError('STOP: V46 geometry branch order invalid')
    old_manifest = json.loads((BASE46 / 'PRECOMMIT_V46.json').read_text())
    if old_manifest['geometry_sha256'] != sha256(GEO46):
        raise RuntimeError('STOP: V46 geometry SHA mismatch')
    anchors_file = next((p for p in B_ANCHOR_CANDIDATES if p.is_file()), None)
    if anchors_file is None:
        raise RuntimeError('STOP: B34 training anchors missing')
    anchors = np.array([point(q) for q in csv_rows(anchors_file)])
    if anchors.shape != (34,2):
        raise RuntimeError(f'STOP: B34 anchors shape {anchors.shape}')
    reference = []
    for r in csv_rows(REF):
        try:
            m,a,cr,ci = (float(r[k]) for k in ('Mach','alpha','cr_final','ci_final'))
        except (ValueError,TypeError,KeyError):
            continue
        if not all(map(math.isfinite,(m,a,cr,ci))) or ci <= MIN_CI:
            continue
        # C11 final roots are source references, not substitutes for the new solve.
        certified = r.get('direct_certified_bool','').strip().lower() in ('true','1','yes')
        if r.get('needs_refinement','').strip().lower() in ('true','1','yes'):
            certified = False
        reference.append((m,a,cr,ci,certified,r.get('global_index','')))
    if not reference:
        raise RuntimeError('STOP: no positive C11 B references')
    return geometry, old_manifest, anchors_file, anchors, reference


def targets(n,mrange,arange):
    # Balanced 2-D targets, fixed independent of classifier/PINN predictions.
    if n==7:
        uv=[(.17,.20),(.50,.20),(.83,.20),(.32,.53),(.68,.53),(.25,.83),(.75,.83)]
    elif n==8:
        uv=[(.13,.20),(.38,.20),(.63,.20),(.88,.20),(.13,.80),(.38,.80),(.63,.80),(.88,.80)]
    else:
        raise ValueError(n)
    return [np.array((mrange[0]+u*(mrange[1]-mrange[0]),
                      arange[0]+v*(arange[1]-arange[0]))) for u,v in uv]


def generate(geometry, train, reference):
    rng = np.random.default_rng(SEED)
    kept = np.array([point(r) for r in geometry if int(r['sample_id']) not in FAILED_IDS])
    selected = []
    details=[]
    for name,n,mrange,arange in GROUPS:
        pool=[z for z in reference if mrange[0] <= z[0] <= mrange[1]
                                      and arange[0] <= z[1] <= arange[1]]
        if len(pool) < n:
            raise RuntimeError(f'STOP {name}: only {len(pool)} positive C11 sources for {n} targets; no fabricated support')
        print(f'{name}: {len(pool)} C11 B sources with ci_final>{MIN_CI}')
        span=np.array((mrange[1]-mrange[0],arange[1]-arange[0]))
        used_src=set()
        for t in targets(n,mrange,arange):
            ranked=sorted(pool,key=lambda z:(
                np.linalg.norm((np.array(z[:2])-t)/span) - (0.035 if z[4] else 0),
                -z[3]))
            chosen=None
            for z in ranked:
                source_key=(z[0],z[1])
                if source_key in used_src: continue
                # Deterministic small off-grid perturbation, not an exact C11 node.
                for _ in range(8):
                    jitter=rng.uniform(-0.0018,0.0018,size=2)
                    x=np.round(np.array(z[:2])+jitter,10)
                    if not(mrange[0] < x[0] < mrange[1] and arange[0] < x[1] < arange[1]):continue
                    if np.linalg.norm(x-np.array(z[:2])) < 0.0004:continue
                    if np.min(np.linalg.norm(kept-x,axis=1)) < MIN_DIST_TEST:continue
                    if np.min(np.linalg.norm(train-x,axis=1)) < MIN_DIST_TRAIN:continue
                    if selected and min(np.linalg.norm(x-y) for y in selected)<MIN_DIST_NEW:continue
                    chosen=(x,z)
                    break
                if chosen is not None: break
            if chosen is None:
                raise RuntimeError(f'STOP {name}: no candidate near target {t}; preserve region boundaries, do not invent new reference')
            x,z=chosen
            selected.append(x);used_src.add((z[0],z[1]))
            details.append(dict(group=name,Mach=float(x[0]),alpha=float(x[1]),
                        nearest_C11_M=float(z[0]),nearest_C11_alpha=float(z[1]),
                        nearest_C11_cr=float(z[2]),nearest_C11_ci=float(z[3]),
                        source_C11_direct_certified=bool(z[4]),source_C11_index=z[5],
                        distance_to_parent_C11=float(np.linalg.norm(x-np.array(z[:2]))),
                        distance_to_existing_TEST=float(np.min(np.linalg.norm(kept-x,axis=1))),
                        distance_to_B34_TRAIN=float(np.min(np.linalg.norm(train-x,axis=1)))))
    if len(details)!=15 or [q['group'] for q in details].count('LOW_M_LOW_ALPHA')!=7:
        raise RuntimeError('Internal 7+8 allocation failed')
    # Sort within each region to associate deterministic old sample IDs with new proposals.
    details=sorted(details[:7],key=lambda q:(q['Mach'],q['alpha'])) + sorted(details[7:],key=lambda q:(q['Mach'],q['alpha']))
    return details


def prepare():
    if BASE.exists():
        raise RuntimeError(f'STOP: target directory exists, refusing overwrite {BASE}')
    geo, parent, anchors_file, train, reference = load_sources()
    proposed=generate(geo,train,reference)
    newgeo=[dict(r) for r in geo]
    old_by_id={int(r['sample_id']):r for r in geo}
    for sid,d in zip(FAILED_IDS,proposed):
        row=newgeo[sid]
        row['Mach']=f"{d['Mach']:.10f}"
        row['alpha']=f"{d['alpha']:.10f}"
        row['source_uniform']='B_V2_REPLACEMENT_15_FROM_C11'
        d['sample_id']=sid
        d['old_Mach']=float(old_by_id[sid]['Mach'])
        d['old_alpha']=float(old_by_id[sid]['alpha'])
    for i,(a,b) in enumerate(zip(geo,newgeo)):
        if i not in FAILED_IDS and a!=b:
            raise RuntimeError(f'STOP: non-replacement changed {i}')
    if len({(r['Mach'],r['alpha'],r['branch']) for r in newgeo})!=4000:
        raise RuntimeError('STOP: duplicated branch coordinates in new geometry')
    # Never create the destination until all source checks and selections pass.
    BASE.mkdir(parents=True,exist_ok=False)
    (BASE/'logs').mkdir()
    with GEO54.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(newgeo[0]))
        w.writeheader();w.writerows(newgeo)
    with (BASE/'TEST_B_2000_V2.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample_id','branch','Mach','alpha','reference_status'])
        for r in newgeo[2000:]:
            w.writerow([r['sample_id'],'B',r['Mach'],r['alpha'],
                         'PENDING_CLASSICAL' if int(r['sample_id']) in FAILED_IDS else 'PARENT_QC_PROVISIONAL'])
    with (BASE/'REPLACEMENTS_15.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(proposed[0]));w.writeheader();w.writerows(proposed)
    m=dict(campaign='C31_V54_B15_REPLACEMENTS_V1',status='PENDING_CLASSICAL',
           parent_campaign=parent['campaign'],parent_geometry_sha256=parent['geometry_sha256'],
           new_geometry_sha256=sha256(GEO54),source_C11_sha256=sha256(REF),
           anchors_B34_sha256=sha256(anchors_file),
           sample_ids=list(FAILED_IDS),selection_seed=SEED,
           zones=[{'label':name,'count':n,'Mach_range':list(mr),'alpha_range':list(ar)}
                  for name,n,mr,ar in GROUPS],
           provenance='15 source-informed replacement coordinates: offset from positive-ci C11 B source points',
           disclosure='Excluded 15 troublesome V46/V51 B points and replaced in specified low/mid regions. Not uniformly sampled over original B support. All old failures remain preserved.')
    MAN.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    print('V54 GEOMETRY PRECOMMIT PASS:',m['new_geometry_sha256'])
    print('UNCHANGED: all A and 1985 B coordinates; V46-V52 untouched')
    print('V54 PROPOSED 15 COORDINATES (NOT YET CLASSICAL REFERENCES):')
    for d in proposed:
        print(f"  ID={d['sample_id']} {d['group']:19s} M={d['Mach']:.8f} alpha={d['alpha']:.8f} C11_ci={d['nearest_C11_ci']:.5g}")
    print('FILES:',GEO54,BASE/'REPLACEMENTS_15.csv',BASE/'TEST_B_2000_V2.csv')


def check():
    if not MAN.exists(): raise RuntimeError('V54 not prepared')
    manifest=json.loads(MAN.read_text())
    if sha256(GEO46)!=manifest['parent_geometry_sha256'] or sha256(GEO54)!=manifest['new_geometry_sha256']:
        raise RuntimeError('STOP: parent or new geometry changed')
    old=csv_rows(GEO46);new=csv_rows(GEO54)
    if len(old)!=4000 or len(new)!=4000:raise RuntimeError('Unexpected geometry lengths')
    for i in range(4000):
        if i not in FAILED_IDS and old[i]!=new[i]:raise RuntimeError(f'Non-target mutation: {i}')
    proposed=csv_rows(BASE/'REPLACEMENTS_15.csv')
    if [int(r['sample_id']) for r in proposed]!=list(FAILED_IDS):
        raise RuntimeError('15 replacement IDs changed')
    return manifest,new,proposed


def refine_fallback(row):
    """Two independent C11 seed sources -> L15 root -> V46 L40/modal QC."""
    from scipy.optimize import root as scipy_root
    from code.scripts.analysis.c31_v46_classical_candidates_v1 import classical_seeds,independent_modal_qc
    from code.scripts.analysis.c31_v47_match_refinement_v1 import mismatch
    m,a=float(row['Mach']),float(row['alpha'])
    seeds=classical_seeds('B',m,a,8)
    records=[];admissible=[]
    for seed in seeds:
        c0=complex(seed['cr'],seed['ci'])
        def fn(z):return mismatch(m,a,complex(float(z[0]),float(z[1])))
        try:
            sol=scipy_root(fn,[c0.real,c0.imag],method='hybr',options={'xtol':1e-12,'maxfev':100})
            c=complex(float(sol.x[0]),float(sol.x[1]))
            r=float(np.linalg.norm(fn(sol.x)))
            ok=bool(np.isfinite([c.real,c.imag,r]).all() and c.imag>0 and r<1e-9 and abs(c-c0)<0.07)
            rec=dict(source_C11_id=seed['source_global_index'],cr=float(c.real),ci=float(c.imag),
                     residual_L15=r,optimizer_success=bool(sol.success),delta_c=float(abs(c-c0)),pass_root=ok)
            records.append(rec)
            if ok:admissible.append(rec)
        except Exception as exc:
            records.append(dict(source_C11_id=seed['source_global_index'],error=f'{type(exc).__name__}: {exc}'[:200]))
    for i,p in enumerate(admissible):
        for q in admissible[i+1:]:
            if p['source_C11_id']==q['source_C11_id']:continue
            if abs(complex(p['cr'],p['ci'])-complex(q['cr'],q['ci']))>=1e-6:continue
            for v in sorted((p,q),key=lambda x:x['residual_L15']):
                mode,qc=independent_modal_qc('B',m,a,v['cr'],v['ci'])
                if mode is not None:
                    return (dict(sample_id=int(row['sample_id']),branch='B',Mach=m,alpha=a,
                                status='V54_CLASSICAL_CANDIDATE_QC_PASS',method='C11_TWO_SEEDS_L15_REFINED',
                                cr_ref_candidate=v['cr'],ci_ref_candidate=v['ci'],
                                source_C11_ids=[p['source_C11_id'],q['source_C11_id']],
                                pair_gap=float(abs(complex(p['cr'],p['ci'])-complex(q['cr'],q['ci']))),
                                diagnostics=qc,attempts=records),mode)
    return dict(sample_id=int(row['sample_id']),branch='B',Mach=m,alpha=a,
                status='V54_UNRESOLVED',reason='NO_INDEPENDENT_QC_PASS_PAIR',
                attempts=records),None


def solve():
    manifest,geometry,proposed=check()
    out=BASE/'CLASSICAL_15_V1'
    if (out/'chunk_000.json').exists() or (out/'chunk_000.npz').exists():
        raise RuntimeError('STOP V54 results already exist; not overwriting')
    from code.scripts.analysis.c31_v46_classical_candidates_v1 import solve_point, atomic_json_npz_v2
    out.mkdir(exist_ok=True)
    reports=[];ids=[];modes=[]
    for record in proposed:
        sid=int(record['sample_id']);row=geometry[sid]
        report,mode=solve_point(row)
        if mode is None:
            report,mode=refine_fallback(row)
        else:
            report=dict(report)
            report['status']='V54_CLASSICAL_CANDIDATE_QC_PASS'
            report['method']='V46_C11_SPECTRAL_SHOOTING'
        reports.append(report)
        if mode is not None:
            ids.append(sid);modes.append(np.asarray(mode,dtype=np.complex128))
        print(f"V54 ID={sid} M={row['Mach']} alpha={row['alpha']} {report['status']}",flush=True)
    payload=dict(campaign='C31_V54_B15_REPLACEMENTS_V1',producer='V54_B15_CLASSICAL_V1',
                 geometry_sha256=manifest['new_geometry_sha256'],parent_sha256=manifest['parent_geometry_sha256'],
                 chunk=0,n_total=15,n_candidates=len(ids),pointwise=reports,
                 reference_status='PROVISIONAL_QC_NEEDS_INDEPENDENT_CERTIFICATION')
    atomic_json_npz_v2(out,0,payload,ids,modes)
    print(f'V54_CLASSICAL_COMPLETE QC={len(ids)}/15 pending certification',flush=True)


def status():
    manifest,geometry,_=check()
    f=BASE/'CLASSICAL_15_V1/chunk_000.json'
    n=f.with_suffix('.npz')
    if not f.exists() or not n.exists():
        print('V54: geometry ready; 15 classical calculations not yet published')
        return
    d=json.loads(f.read_text())
    if d['geometry_sha256']!=manifest['new_geometry_sha256'] or sha256(n)!=d['npz_sha256']:
        raise RuntimeError('STOP: V54 result hash mismatch')
    if [int(p['sample_id']) for p in d['pointwise']]!=list(FAILED_IDS):
        raise RuntimeError('STOP: V54 result IDs mismatch')
    good=[p for p in d['pointwise'] if p['status']=='V54_CLASSICAL_CANDIDATE_QC_PASS']
    if len(good)!=d['n_candidates']:raise RuntimeError('STOP: V54 candidate count mismatch')
    print(f'V54 classical candidate QC: {len(good)}/15')
    print('NOT YET CERTIFIED: independent/branch/domain audit required')
    for p in d['pointwise']:
        print(f"  {p['sample_id']} {p['status']}" + (' ' + p.get('reason','') if 'reason' in p else ''))
    if len(good)==15:
        print('POTENTIAL 4000/4000 PROVISIONAL QC (3985 prior + 15 new); not a final benchmark')


def main():
    p=argparse.ArgumentParser()
    q=p.add_mutually_exclusive_group(required=True)
    q.add_argument('--prepare',action='store_true')
    q.add_argument('--solve',action='store_true')
    q.add_argument('--status',action='store_true')
    args=p.parse_args()
    if ROOT.name!='Part_III':raise RuntimeError('Script must live under Part_III/code/scripts/analysis')
    if args.prepare:prepare()
    elif args.solve:solve()
    elif args.status:status()


if __name__=='__main__':
    main()
