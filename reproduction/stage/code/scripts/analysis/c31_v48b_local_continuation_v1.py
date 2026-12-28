#!/usr/bin/env python3
"""V48B: 77 previously-unresolved B TEST points, classical-only continuation.

Read-only V46/V47/V48A, never uses PINN or old V19 labels. The method follows
classical roots from distinct, provisionally QC-accepted B neighbors and, where
available, a V47 locally refined C11-seeded root. A matching pair followed by
V46-equivalent independent/modal QC produces a PROVISIONAL candidate only.

The mode/branch/domain must be independently certified before the TEST is frozen.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from scipy.optimize import root as scipy_root
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/src'))

from code.scripts.analysis.c31_v46_classical_candidates_v1 import (
    BASE as BASE46, check_geo, atomic_json_npz_v2, independent_modal_qc,
)
from code.scripts.analysis.c31_v47_match_refinement_v1 import (
    BASE47, source_data as v47_source_data, mismatch,
)
from code.scripts.analysis.c31_v48a_qc_reconcile_v1 import (
    DEST as V48A_DEST, inputs as v48a_inputs,
)
from code.scripts.analysis.c31_v31_final import hashfile

BASE = ROOT / 'results/analysis/C31_V48B_LOCAL_CONTINUATION_V1'
DEST = BASE / 'CONTINUATION_RAW_V1'
CHUNK_SIZE = 20
EXPECTED_UNRESOLVED = 77
EXPECTED_SOURCES = 3923
MATCH_TOL = 1e-9
PAIR_TOL = 1e-6
MAX_NEIGHBOR_DISTANCE = 0.12  # only classical neighbors near (M,alpha), in raw units
MAX_NEIGHBOR_TRIALS = 5
STEP_SIZE = 0.025             # max change of M or alpha at each continuation step
MAX_C_STEP = 0.06             # branch-jump guard, not a certification criterion
L40_V46 = 1e-6
MAXFEV = 65


def load_input():
    # These upstream entrypoints check V46 geometries and hashes, V47 JSON/NPZ,
    # and the exact 21 V48A targets without changing a single source file.
    paired, unpaired, manifest = v47_source_data()
    v48a_targets, man48a, _ = v48a_inputs()
    assert manifest['geometry_sha256'] == man48a['geometry_sha256']
    assert len(paired) == 263 and len(unpaired) == 9 and len(v48a_targets) == 21
    geometry, m2 = check_geo()
    assert m2['geometry_sha256'] == manifest['geometry_sha256']
    assert len(geometry) == 4000

    v46 = {}
    for k in range(200):
        d = json.loads((BASE46 / 'CLASSICAL_RAW_V1' / f'chunk_{k:03d}.json').read_text())
        for p in d['pointwise']:
            v46[int(p['sample_id'])] = p
    assert len(v46) == 4000

    v47 = {}
    for k in range(14):
        d = json.loads((BASE47 / 'REFINED_RAW_V1' / f'chunk_{k:03d}.json').read_text())
        for p in d['pointwise']:
            v47[int(p['sample_id'])] = p
    assert len(v47) == 263

    f = V48A_DEST / 'chunk_000.json'
    n = V48A_DEST / 'chunk_000.npz'
    assert f.is_file() and n.is_file(), 'V48A outputs missing'
    d = json.loads(f.read_text())
    assert d['geometry_sha256'] == manifest['geometry_sha256'] and hashfile(n) == d['npz_sha256']
    v48a = {int(p['sample_id']): p for p in d['pointwise']}
    assert len(v48a) == 21
    assert all(p['status'] == 'V48A_V46_EQUIVALENT_QC_PASS' for p in v48a.values())

    successful = {}
    for sid, p in v46.items():
        if p['status'] == 'CLASSICAL_CANDIDATE_QC_PASS':
            successful[sid] = ('V46', p)
    for sid, p in v47.items():
        if p['status'] == 'V47_REFINED_QC_PASS':
            assert sid not in successful
            successful[sid] = ('V47', p)
    for sid, p in v48a.items():
        assert sid not in successful
        successful[sid] = ('V48A', p)
    assert len(successful) == EXPECTED_SOURCES, len(successful)

    failures = sorted(set(range(4000)) - set(successful))
    assert len(failures) == EXPECTED_UNRESOLVED, len(failures)
    assert all(sid >= 2000 for sid in failures), 'V48B: non-B unresolved point'
    assert set(failures) == ({int(p['sample_id']) for p in unpaired} |
                             {sid for sid, p in v47.items()
                              if p['status'] != 'V47_REFINED_QC_PASS' and sid not in v48a}), 'Mismatch V48B target provenance'

    donors = []
    for sid, (source, p) in sorted(successful.items()):
        if sid < 2000:
            continue
        c = complex(float(p['cr_ref_candidate']), float(p['ci_ref_candidate']))
        if not (np.isfinite([c.real, c.imag]).all() and c.imag > 0):
            raise ValueError(f'Bad donor {sid}')
        donors.append(dict(sample_id=sid, source=source, m=float(p['Mach']),
                           a=float(p['alpha']), c=c))
    assert len(donors) == 2000-EXPECTED_UNRESOLVED
    return geometry, failures, donors, v47, manifest


def local_solver(m, a, c0, maxfev=MAXFEV):
    """Strict numerical zero check, independent of scipy.success flag."""
    def fun(z):
        return mismatch(m, a, complex(float(z[0]), float(z[1])))
    try:
        sol = scipy_root(fun, [c0.real, c0.imag], method='hybr',
                         options={'xtol': 1e-12, 'maxfev': maxfev})
        c = complex(float(sol.x[0]), float(sol.x[1]))
        residual = float(np.linalg.norm(fun(sol.x)))
        finite = bool(np.isfinite([c.real, c.imag, residual]).all())
        accepted = finite and c.imag > 0 and residual < MATCH_TOL
        return c, accepted, dict(optimizer_success=bool(sol.success),
             message=str(sol.message).strip()[:180], nfev=int(sol.nfev),
             mismatch_L15=residual, delta_c=float(abs(c-c0)))
    except Exception as exc:
        return c0, False, dict(error=f'{type(exc).__name__}: {exc}'[:220])


def propagate(donor, mt, at):
    n = max(1, math.ceil(max(abs(mt-donor['m']),abs(at-donor['a'])) / STEP_SIZE))
    c = donor['c']
    trace = []
    for step in range(1, n+1):
        t = step/n
        m = donor['m'] + t*(mt-donor['m'])
        a = donor['a'] + t*(at-donor['a'])
        c1, ok, info = local_solver(m, a, c)
        dc = abs(c1-c)
        step_pass = ok and dc < MAX_C_STEP
        trace.append(dict(step=step, n_steps=n, Mach=m, alpha=a,
                          cr=float(c1.real), ci=float(c1.imag),
                          branch_jump_guard=bool(dc < MAX_C_STEP),
                          pass_step=bool(step_pass), **info))
        if not step_pass:
            return None, dict(source='DONOR', donor_id=donor['sample_id'],
                              donor_campaign=donor['source'], distance=float(np.hypot(mt-donor['m'],at-donor['a'])),
                              result='PATH_FAILED', trace=trace)
        c = c1
    return c, dict(source='DONOR', donor_id=donor['sample_id'], donor_campaign=donor['source'],
                   distance=float(np.hypot(mt-donor['m'],at-donor['a'])),
                   result='PATH_CONVERGED', trace=trace)


def partial_v47(q, mt, at):
    """Candidate started on an already refined C11 seed, not a QC pass."""
    traces = [t for t in q.get('refinements', []) if t.get('numerical_acceptance')]
    traces.sort(key=lambda t: float(t['mismatch_L15']))
    if not traces:
        return None, None
    c0 = complex(float(traces[0]['final_cr']), float(traces[0]['final_ci']))
    c1, ok, info = local_solver(mt, at, c0)
    good = ok and abs(c1-c0) < max(5e-5,0.1*c0.imag)
    return (c1 if good else None), dict(
        source='V47_C11_SEEDED', initial_C11_ids=q.get('source_C11_ids', []),
        initial_mismatch=float(traces[0]['mismatch_L15']), result='ROOT_CONVERGED' if good else 'ROOT_FAILED',
        **info)


def process(row, donors, tree, v47):
    sid=int(row['sample_id']); m=float(row['Mach']); a=float(row['alpha'])
    result=dict(sample_id=sid, branch='B', Mach=m, alpha=a,
                status='V48B_UNRESOLVED', provisional_only=True,
                input_source='V46/V47/V48A classical reference only')
    candidates=[]; trails=[]

    if sid in v47:
        c, info = partial_v47(v47[sid], m, a)
        if info:
            trails.append(info)
            if c is not None:
                candidates.append(('C11', -1, c))

    dists, inds=tree.query([m,a], k=min(10,len(donors)))
    if np.ndim(dists)==0:
        dists,inds=[float(dists)],[int(inds)]
    considered=0
    pair=None
    for dist, ix in zip(dists,inds):
        if float(dist)>MAX_NEIGHBOR_DISTANCE or considered>=MAX_NEIGHBOR_TRIALS:
            break
        donor=donors[int(ix)]
        considered+=1
        c, info=propagate(donor,m,a)
        trails.append(info)
        if c is not None:
            candidates.append(('DONOR',donor['sample_id'],c))
        # Need two consistent, distinct origins. C11+donor or two distinct donors.
        pair=None
        for i,ca in enumerate(candidates):
            for cb in candidates[i+1:]:
                if ca[0] == cb[0] == 'C11':
                    continue
                if ca[1] == cb[1]:
                    continue
                if abs(ca[2]-cb[2]) < PAIR_TOL:
                    pair=(ca,cb)
                    break
            if pair is not None:
                break
        if pair is not None:
            break
    result['trials']=trails
    result['convergent_candidates']=len(candidates)
    if pair is None:
        result['reason']='NO_INDEPENDENT_MATCHING_PAIR'
        return result,None

    result['confirmation_sources']=[dict(type=x[0], id=x[1]) for x in pair]
    result['pair_gap']=float(abs(pair[0][2]-pair[1][2]))
    # Never average two numerically converged roots; select better residual.
    selected=[]
    for cnd in pair:
        try:
            val=float(np.linalg.norm(mismatch(m,a,cnd[2])))
        except Exception:
            val=float('inf')
        selected.append((val,cnd))
    score,best=min(selected,key=lambda x:x[0])
    c=best[2]
    result['final_mismatch_L15']=score
    result['cr_ref_candidate']=float(c.real)
    result['ci_ref_candidate']=float(c.imag)
    if not (np.isfinite(score) and score<MATCH_TOL and c.imag>0):
        result['reason']='FINAL_MATCH_FAIL'
        return result,None
    try:
        mode,qc=independent_modal_qc('B',m,a,c.real,c.imag)
        result['diagnostics']=qc
        l40=float(qc.get('L40_independent_residual',qc.get('residual',math.inf)))
        if mode is None or l40>=L40_V46:
            result['reason']='V46_INDEPENDENT_OR_MODAL_QC_FAIL'
            return result,None
        mode=np.asarray(mode,dtype=np.complex128)
        if mode.shape!=(376,) or not np.isfinite(mode.real).all() or not np.isfinite(mode.imag).all():
            result['reason']='MODE_SHAPE_OR_FINITE_FAIL'
            return result,None
        result['status']='V48B_V46_EQUIVALENT_QC_PASS'
        result['reason']='PASS'
        return result,mode
    except Exception as exc:
        result['reason']='INDEPENDENT_QC_EXCEPTION'
        result['exception']=f'{type(exc).__name__}: {exc}'[:350]
        return result,None


def audit():
    rows,failed,donors,v47,manifest=load_input()
    print('V48B_AUDIT_PASS geometry_sha256='+manifest['geometry_sha256'])
    print('Existing provisional V46/V47/V48A:', EXPECTED_SOURCES)
    print('Unresolved B:',len(failed))
    print('Unresolved IDs:',failed)
    print('B classical donors:',len(donors))
    arr=np.asarray([[d['m'],d['a']] for d in donors])
    distances,_=cKDTree(arr).query([[float(rows[k]['Mach']),float(rows[k]['alpha'])] for k in failed],k=1)
    print('Nearest B donor distance max=',float(np.max(distances)),
          'median=',float(np.median(distances)))
    print('Unresolved beyond allowed donor distance:',[failed[i] for i,d in enumerate(distances) if d>MAX_NEIGHBOR_DISTANCE])
    print('No V46/V47/V48A mutation, no V19/PINN input; provisional candidates only')


def pilot():
    rows,failed,donors,v47,manifest=load_input()
    samples=[2098,3538,3576,3609,3672,3982] # V47 both outcomes + a V46 no-root case
    selected=[sid for sid in samples if sid in failed]
    tree=cKDTree(np.asarray([[d['m'],d['a']] for d in donors]))
    print('V48B PILOT IDS',selected,flush=True)
    for sid in selected:
        result,_=process(rows[sid],donors,tree,v47)
        print('V48B_PILOT',sid,result['status'],result.get('reason'),
              'candidates',result.get('convergent_candidates'),
              'pair_gap',result.get('pair_gap'),flush=True)
        for tr in result['trials']:
            print('  ',tr['source'],tr.get('donor_id'),tr['result'],
                  'last=',tr.get('trace',[{}])[-1].get('mismatch_L15') if tr.get('trace') else tr.get('mismatch_L15'),flush=True)
    print('V48B_PILOT_COMPLETE: diagnostic only; results not published',flush=True)


def run_chunk(k):
    rows,failed,donors,v47,manifest=load_input()
    n=math.ceil(len(failed)/CHUNK_SIZE)
    if k<0 or k>=n:
        raise ValueError('Expected chunk 0..'+str(n-1))
    DEST.mkdir(parents=True,exist_ok=True)
    j,npath=DEST/f'chunk_{k:03d}.json',DEST/f'chunk_{k:03d}.npz'
    if j.exists() or npath.exists():
        raise RuntimeError(f'V48B refuses overwrite of chunk {k}')
    tree=cKDTree(np.asarray([[d['m'],d['a']] for d in donors]))
    ids=[];modes=[];reports=[]
    for sid in failed[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]:
        try:
            r,mode=process(rows[sid],donors,tree,v47)
        except Exception as exc:
            r=dict(sample_id=sid, branch='B',Mach=float(rows[sid]['Mach']),alpha=float(rows[sid]['alpha']),
                   status='V48B_UNRESOLVED',reason='PROCESS_EXCEPTION',
                   exception=f'{type(exc).__name__}: {exc}'[:300], provisional_only=True)
            mode=None
        reports.append(r)
        if mode is not None:
            ids.append(sid);modes.append(mode)
        print('V48B',sid,r['status'],r.get('reason'),flush=True)
    doc=dict(campaign='C31_V48B_LOCAL_CONTINUATION_V1',provisional_only=True,
             geometry_sha256=manifest['geometry_sha256'],chunk=k,n_total=len(reports),
             n_candidates=len(ids),parameters=dict(match_lt=MATCH_TOL,pair_gap_lt=PAIR_TOL,
                         L40_lt=L40_V46, max_neighbor_distance=MAX_NEIGHBOR_DISTANCE,
                         max_continuation_step=STEP_SIZE),pointwise=reports)
    atomic_json_npz_v2(DEST,k,doc,ids,modes)
    print('V48B_CHUNK_COMPLETE',k,len(ids),'/',len(reports),flush=True)


def status():
    rows,failed,donors,v47,manifest=load_input()
    nchunks=math.ceil(len(failed)/CHUNK_SIZE)
    present=processed=accepted=0;missing=[];reasons=Counter()
    for k in range(nchunks):
        j=DEST/f'chunk_{k:03d}.json';n=j.with_suffix('.npz')
        if not j.exists() and not n.exists():
            missing.append(k)
            continue
        assert j.is_file() and n.is_file(), f'Incomplete V48B chunk {k}'
        d=json.loads(j.read_text())
        assert d['geometry_sha256']==manifest['geometry_sha256'] and hashfile(n)==d['npz_sha256']
        expected=failed[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]
        got=[int(p['sample_id']) for p in d['pointwise']]
        assert d['chunk']==k and got==expected
        passids=[int(p['sample_id']) for p in d['pointwise'] if p['status']=='V48B_V46_EQUIVALENT_QC_PASS']
        with np.load(n,allow_pickle=False) as z:
            assert z['sample_id'].astype(int).tolist()==passids
            assert z['p_real'].shape==(len(passids),376) and z['p_imag'].shape==(len(passids),376)
        present+=1; processed+=len(got);accepted+=len(passids)
        reasons.update(p.get('reason','UNKNOWN') for p in d['pointwise'] if p['status']!='V48B_V46_EQUIVALENT_QC_PASS')
    print(f'V48B complete chunks: {present}/{nchunks}; processed {processed}/{len(failed)}')
    print(f'V48B provisional V46-equivalent QC: {accepted}/{processed if processed else len(failed)}')
    print('Combined provisional QC:',EXPECTED_SOURCES+accepted,'/4000')
    print('Missing chunks:',missing)
    print('Unresolved reasons:',dict(reasons))
    print('Independent branch continuity, low-alpha domain sensitivity, modal certification still required')


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true')
    g.add_argument('--pilot',action='store_true')
    g.add_argument('--chunk',type=int)
    g.add_argument('--status',action='store_true')
    arg=p.parse_args()
    if arg.audit:audit()
    elif arg.pilot:pilot()
    elif arg.chunk is not None:run_chunk(arg.chunk)
    else:status()

if __name__=='__main__':
    main()
