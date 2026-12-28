#!/usr/bin/env python3
"""V49: classical-only, non-destructive follow-up for 26 unresolved V48B B points.

24 NO_INDEPENDENT_MATCHING_PAIR -> staged continuation with 1974 provisional
classical donors, smaller steps, more donor origins, unchanged V46 QC.
2 V46_INDEPENDENT_OR_MODAL_QC_FAIL -> separate L40/L60 diagnostic ONLY.
No PINN output, V19 labels, mutable upstream result, or QC relaxation.
Every V49 success remains provisional until independent branch/mode audit.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root as scipy_root
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/src'))
from code.scripts.analysis.c31_v46_classical_candidates_v1 import (
    atomic_json_npz_v2, independent_modal_qc, FLOW, VERIFY,
)
from code.scripts.analysis.c31_v47_match_refinement_v1 import mismatch
from code.scripts.analysis.c31_v48b_local_continuation_v1 import (
    BASE as BASE48B, DEST as RAW48B, load_input, MATCH_TOL, PAIR_TOL,
)
from code.scripts.analysis.c31_v31_final import hashfile
from classical_solver.riccati_shooting import matching_residual, SolverSettings

BASE = ROOT / 'results/analysis/C31_V49_ADAPTIVE_RECOVERY_V1'
DEST = BASE / 'ADAPTIVE_RAW_V1'
CHUNK_SIZE = 6
EXPECTED_HASH = 'cc27c53df1a8b4a1b821e841b21dc06126f6cf46f26a22b3b5078f3de8995e91'
MAX_DONOR_DISTANCE = 0.12
MAX_DONOR_TRIALS = 16
MAXFEV = 160
STEP_SIZE = 0.003
MIN_STEPS = 3
MAX_C_STEP = 0.03
L40_QC = 1e-6
EXPECTED_COUNTS = {'NO_INDEPENDENT_MATCHING_PAIR': 24,
                   'V46_INDEPENDENT_OR_MODAL_QC_FAIL': 2}

def safe(v):
    try:
        v=float(v)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError,OverflowError):
        return None


def inputs():
    geometry, missing77, donors, v47, manifest = load_input()
    assert manifest['geometry_sha256'] == EXPECTED_HASH
    assert len(missing77) == 77 and len(donors) == 1923
    byid = {}
    for k in range(4):
        jp = RAW48B / f'chunk_{k:03d}.json'
        npz = RAW48B / f'chunk_{k:03d}.npz'
        if not jp.is_file() or not npz.is_file():
            raise RuntimeError(f'V48B missing chunk {k}')
        doc = json.loads(jp.read_text())
        assert doc['chunk'] == k and doc['geometry_sha256'] == EXPECTED_HASH
        assert doc['npz_sha256'] == hashfile(npz)
        expected = missing77[k*20:(k+1)*20]
        assert [int(q['sample_id']) for q in doc['pointwise']] == expected
        successes = [int(q['sample_id']) for q in doc['pointwise']
                     if q['status'] == 'V48B_V46_EQUIVALENT_QC_PASS']
        with np.load(npz, allow_pickle=False) as arr:
            assert arr['sample_id'].astype(int).tolist() == successes
            assert arr['p_real'].shape == (len(successes),376)
            assert arr['p_imag'].shape == (len(successes),376)
        for q in doc['pointwise']:
            sid = int(q['sample_id'])
            assert sid not in byid and 2000 <= sid < 4000
            g = geometry[sid]
            assert q['branch'] == g['branch'] == 'B'
            assert abs(float(q['Mach'])-float(g['Mach'])) < 1e-12
            assert abs(float(q['alpha'])-float(g['alpha'])) < 1e-12
            byid[sid] = q
            if sid in successes:
                c = complex(float(q['cr_ref_candidate']),float(q['ci_ref_candidate']))
                assert np.isfinite([c.real,c.imag]).all() and c.imag>0
                donors.append(dict(sample_id=sid, source='V48B',
                                   m=float(q['Mach']), a=float(q['alpha']), c=c))
    assert len(byid) == 77 and len(donors) == 1974
    failed = sorted((q for q in byid.values()
                     if q['status'] != 'V48B_V46_EQUIVALENT_QC_PASS'),
                    key=lambda q: int(q['sample_id']))
    assert len(failed) == 26
    assert Counter(q['reason'] for q in failed) == EXPECTED_COUNTS
    paired = [q for q in failed if q['reason']=='NO_INDEPENDENT_MATCHING_PAIR']
    qcfailed = [q for q in failed if q['reason']=='V46_INDEPENDENT_OR_MODAL_QC_FAIL']
    assert len(paired) == 24 and len(qcfailed) == 2
    assert set(d['sample_id'] for d in donors).isdisjoint({int(q['sample_id']) for q in failed})
    return paired, qcfailed, donors, manifest


def local_root(m,a,c0):
    def fun(z):
        return mismatch(m,a,complex(float(z[0]),float(z[1])))
    try:
        sol = scipy_root(fun,[c0.real,c0.imag],method='hybr',
                         options={'xtol':1e-12,'maxfev':MAXFEV})
        c = complex(float(sol.x[0]),float(sol.x[1]))
        r = float(np.linalg.norm(fun(sol.x)))
        good = bool(np.isfinite([c.real,c.imag,r]).all() and c.imag>0 and r<MATCH_TOL)
        info = dict(success=bool(sol.success), message=str(sol.message).strip()[:180],
                    nfev=int(sol.nfev), residual_L15=safe(r), delta_c=safe(abs(c-c0)))
        return c,good,info
    except Exception as e:
        return c0,False,dict(error=f'{type(e).__name__}: {e}'[:250])


def continue_from(donor,m,a):
    dist = max(abs(m-donor['m']),abs(a-donor['a']))
    n = max(MIN_STEPS,math.ceil(dist/STEP_SIZE))
    c=donor['c'];trace=[]
    for j in range(1,n+1):
        t=j/n
        mj=donor['m']+t*(m-donor['m'])
        aj=donor['a']+t*(a-donor['a'])
        new,good,info=local_root(mj,aj,c)
        delta=abs(new-c)
        step_ok=bool(good and delta<MAX_C_STEP)
        trace.append(dict(step=j,n_steps=n,Mach=mj,alpha=aj,
                          cr=safe(new.real),ci=safe(new.imag),
                          pass_step=step_ok,branch_step_guard=bool(delta<MAX_C_STEP),
                          **info))
        if not step_ok:
            return None,dict(source='DONOR',donor_id=donor['sample_id'],
                             donor_campaign=donor['source'],
                             distance=float(np.hypot(m-donor['m'],a-donor['a'])),
                             result='PATH_FAILED',trace=trace)
        c=new
    return c,dict(source='DONOR',donor_id=donor['sample_id'],
                  donor_campaign=donor['source'],
                  distance=float(np.hypot(m-donor['m'],a-donor['a'])),
                  result='PATH_CONVERGED',trace=trace)


def retained_candidates(q,m,a):
    """Retain only already-recorded V48B converged target roots, recheck L15.

    Keep provenance: different donor IDs or C11 seed vs donor are required.
    Do not count a failed path, repeated path, or fresh re-solve from same
    seed as independent evidence.
    """
    pool=[]
    for t in q.get('trials',[]):
        if t.get('result') not in ('ROOT_CONVERGED','PATH_CONVERGED'):
            continue
        if t['source']=='DONOR':
            key=('DONOR',int(t['donor_id']))
            last=t.get('trace',[{}])[-1]
            c=complex(float(last['cr']),float(last['ci']))
        elif t['source']=='V47_C11_SEEDED':
            key=('C11',-1)
            # V48B reports do not persist the C11 solution itself; recover
            # this candidate via a new C11-seeded computation if available.
            continue
        else:
            continue
        try:
            residual=float(np.linalg.norm(mismatch(m,a,c)))
        except Exception:
            continue
        if np.isfinite(residual) and c.imag>0 and residual<MATCH_TOL:
            pool.append(dict(key=key,c=c,residual=residual,source='V48B retained'))
    return pool


def pairs_of(pool):
    options=[]
    for i,ca in enumerate(pool):
        for cb in pool[i+1:]:
            if ca['key']==cb['key']:
                continue
            gap=abs(ca['c']-cb['c'])
            if gap<PAIR_TOL:
                options.append((max(ca['residual'],cb['residual']),gap,ca,cb))
    return sorted(options,key=lambda x:(x[0],x[1]))


def process(q,donors,tree):
    sid=int(q['sample_id']); m=float(q['Mach']);a=float(q['alpha'])
    r=dict(sample_id=sid,branch='B',Mach=m,alpha=a,
           provisional_only=True,status='V49_UNRESOLVED',
           input_reason=q['reason'], input_campaign='V48B',
           match_limit=MATCH_TOL, pair_limit=PAIR_TOL)
    pool=retained_candidates(q,m,a)
    r['retained_roots']=len(pool)
    trials=[]
    dists,idxs=tree.query([m,a],k=min(40,len(donors)))
    considered=0
    solutions=[]
    attempted_pairs=set()
    # Run the distinct donor paths even if one retained candidate exists.
    for dist,ind in zip(np.atleast_1d(dists),np.atleast_1d(idxs)):
        if float(dist)>MAX_DONOR_DISTANCE or considered>=MAX_DONOR_TRIALS:
            break
        d=donors[int(ind)]; considered+=1
        key=('DONOR',int(d['sample_id']))
        if any(p['key']==key for p in pool):
            continue
        c,trace=continue_from(d,m,a)
        trials.append(trace)
        if c is None:
            continue
        end_resid=float(np.linalg.norm(mismatch(m,a,c)))
        if not np.isfinite(end_resid) or c.imag<=0 or end_resid>=MATCH_TOL:
            continue
        pool.append(dict(key=key,c=c,residual=end_resid,source=d['source']))
        solutions=pairs_of(pool)
        if solutions:
            # Attempt certification from genuinely different origins.
            for _,gap,u,v in solutions:
                pair_signature=tuple(sorted((u['key'],v['key'])))
                if pair_signature in attempted_pairs:
                    continue
                attempted_pairs.add(pair_signature)
                best=min((u,v),key=lambda x:x['residual'])
                z=best['c']
                try:
                    mode,qc=independent_modal_qc('B',m,a,z.real,z.imag)
                    l40=float(qc.get('L40_independent_residual',qc.get('residual',math.inf)))
                    accepted=(mode is not None and l40<L40_QC)
                    rec=dict(keys=[list(u['key']),list(v['key'])],gap=float(gap),
                             c=[float(z.real),float(z.imag)],
                             best_match_L15=best['residual'],
                             l40=safe(l40),checks=qc.get('checks'),
                             reason=qc.get('reason'))
                    r.setdefault('pair_checks',[]).append(rec)
                    if accepted:
                        mode=np.asarray(mode,dtype=np.complex128)
                        if mode.shape!=(376,) or not np.isfinite(mode).all():
                            continue
                        r.update(status='V49_V46_EQUIVALENT_QC_PASS',reason='PASS',
                                 sources=[list(u['key']),list(v['key'])],
                                 pair_gap=float(gap),
                                 cr_ref_candidate=float(z.real),ci_ref_candidate=float(z.imag),
                                 mismatch_L15=float(best['residual']),diagnostics=qc,
                                 trials=trials,convergent_candidates=len(pool),
                                 donors_considered=considered)
                        return r,mode
                except Exception as ex:
                    r.setdefault('pair_errors',[]).append(f'{type(ex).__name__}: {ex}'[:220])
            # The same pair can be revisited as more paths arrive; use distinct
            # donor origins, but do not accept until independent QC succeeds.
    r.update(reason='NO_CONFIRMED_V46_QC_PAIR',trials=trials,
             convergent_candidates=len(pool),donors_considered=considered)
    return r,None


def audit():
    pending, qcfailed, donors, manifest=inputs()
    print('V49_AUDIT_PASS geometry_sha256='+manifest['geometry_sha256'])
    print('Original V48B provisional total=3974/4000; A=2000; B=1974')
    print('V49 targets:',len(pending),'no pair; ',len(qcfailed),'L40 failures (diagnostic only)')
    print('B donors:',len(donors),'including 51 V48B provisional PASS')
    print('Fixed max donors:',MAX_DONOR_TRIALS,'min continuation steps:',MIN_STEPS,
          'max coordinate step:',STEP_SIZE,'L15 limit:',MATCH_TOL,'L40 limit:',L40_QC)
    print('No PINN/V19 input and no relaxation of V46 QC; no source mutation')


def pilot():
    pending,qcf,donors,manifest=inputs()
    tree=cKDTree(np.asarray([(d['m'],d['a']) for d in donors],dtype=float))
    byid={int(q['sample_id']):q for q in pending}
    targets=[sid for sid in (3576,3672,3985) if sid in byid]
    print('V49_ADAPTIVE_PILOT_IDS:',targets,flush=True)
    for sid in targets:
        r,_=process(byid[sid],donors,tree)
        counts=Counter(t['result'] for t in r.get('trials',[]))
        print('V49_PILOT',sid,r['status'],r.get('reason'),
              'retained',r['retained_roots'], 'new_paths',dict(counts),
              'candidate_count',r.get('convergent_candidates'),
              'pair_gap',r.get('pair_gap'),flush=True)
        if r.get('pair_checks'):
            print('  PAIR_CHECKS:',r['pair_checks'][-3:],flush=True)
        if r.get('trials'):
            for t in r['trials']:
                end=t['trace'][-1]
                print('  donor=',t['donor_id'],'origin=',t['donor_campaign'],
                      'result=',t['result'],'steps=',len(t['trace']),
                      'last_L15=',end.get('residual_L15'),
                      'last_ci=',end.get('ci'),flush=True)
    print('V49_ADAPTIVE_PILOT_COMPLETE diagnostic-only',flush=True)


def l40_pilot():
    pending, qcfailed, donors, manifest=inputs()
    for q in qcfailed:
        sid=int(q['sample_id']);m=float(q['Mach']);a=float(q['alpha'])
        c=complex(float(q['cr_ref_candidate']),float(q['ci_ref_candidate']))
        print(f'\nL40_CASE ID={sid} M={m:.10f} alpha={a:.10f} c0={c}',flush=True)
        try:
            initial15=float(np.linalg.norm(mismatch(m,a,c)))
            verify0=float(matching_residual(Mach=m,alpha=a,c=c,base_flow=FLOW,settings=VERIFY)['residual_norm'])
            L60=SolverSettings('V49_DIAG_L60',60.,1.,0.2,1e-11,1e-13)
            verify60=float(matching_residual(Mach=m,alpha=a,c=c,base_flow=FLOW,settings=L60)['residual_norm'])
            print('L15=',initial15,'L40=',verify0,'L60=',verify60,flush=True)
            def fun(x):
                cc=complex(float(x[0]),float(x[1]))
                data=matching_residual(Mach=m,alpha=a,c=cc,base_flow=FLOW,settings=VERIFY)
                # API-provided real components delta_kappa, delta_q
                return np.array([float(data['delta_kappa']),float(data['delta_q'])])
            # The residual dictionary fields are validated below; this pilot
            # never writes or declares certified eigenvalues.
            sample=matching_residual(Mach=m,alpha=a,c=c,base_flow=FLOW,settings=VERIFY)
            print('L40_MATCHING_FIELDS:',sorted(sample.keys()),flush=True)
            if 'delta_kappa' not in sample or 'delta_q' not in sample:
                print('L40_REFINEMENT_SKIPPED: real residual component keys not provided',flush=True)
                continue
            sol=scipy_root(fun,[c.real,c.imag],method='hybr',options={'xtol':1e-12,'maxfev':160})
            cn=complex(*map(float,sol.x))
            print('L40 root optimizer_success=',sol.success,'nfev=',sol.nfev,
                  'c_refined=',cn,'delta_c=',abs(cn-c),flush=True)
            if np.isfinite([cn.real,cn.imag]).all() and cn.imag>0:
                print('L40 root residual=',float(np.linalg.norm(fun(sol.x))),
                      'L15 at refined=',float(np.linalg.norm(mismatch(m,a,cn))),
                      'L60 at refined=',float(matching_residual(Mach=m,alpha=a,c=cn,base_flow=FLOW,settings=L60)['residual_norm']),
                      flush=True)
        except Exception as exc:
            print(f'L40_DIAG_ERROR ID={sid}: {type(exc).__name__}: {exc}',flush=True)
    print('V49_L40_PILOT_COMPLETE diagnostic-only',flush=True)


def run_chunk(k):
    pending,qcf,donors,manifest=inputs()
    nchunks=math.ceil(len(pending)/CHUNK_SIZE)
    if not 0<=k<nchunks:
        raise ValueError('V49 chunks: 0..'+str(nchunks-1))
    DEST.mkdir(parents=True,exist_ok=True)
    j=DEST/f'chunk_{k:03d}.json'; n=DEST/f'chunk_{k:03d}.npz'
    if j.exists() or n.exists():
        raise RuntimeError(f'V49 refuses overwrite chunk {k}')
    tree=cKDTree(np.asarray([(d['m'],d['a']) for d in donors],dtype=float))
    reports=[];ids=[];modes=[]
    for q in pending[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]:
        try:
            r,mode=process(q,donors,tree)
        except Exception as exc:
            r=dict(sample_id=int(q['sample_id']),branch='B',Mach=float(q['Mach']),
                   alpha=float(q['alpha']), status='V49_UNRESOLVED',reason='PROCESS_EXCEPTION',
                   exception=f'{type(exc).__name__}: {exc}'[:400],provisional_only=True)
            mode=None
        reports.append(r)
        if mode is not None:
            ids.append(int(q['sample_id']));modes.append(mode)
        print('V49',r['sample_id'],r['status'],r.get('reason'),flush=True)
    doc=dict(campaign='C31_V49_ADAPTIVE_RECOVERY_V1',provisional_only=True,
             geometry_sha256=manifest['geometry_sha256'],chunk=k,n_total=len(reports),
             n_candidates=len(ids),criteria=dict(L15_lt=MATCH_TOL,L40_lt=L40_QC,
              pair_gap_lt=PAIR_TOL,step_size=STEP_SIZE,min_steps=MIN_STEPS,
              max_donors=MAX_DONOR_TRIALS),pointwise=reports)
    atomic_json_npz_v2(DEST,k,doc,ids,modes)
    print('V49_CHUNK_COMPLETE',k,len(ids),'/',len(reports),flush=True)


def status():
    pending,qcf,donors,manifest=inputs()
    n=math.ceil(len(pending)/CHUNK_SIZE);complete=accepted=0;missing=[];reasons=Counter()
    for k in range(n):
        j=DEST/f'chunk_{k:03d}.json'; npz=DEST/f'chunk_{k:03d}.npz'
        if not j.exists() and not npz.exists():
            missing.append(k);continue
        assert j.is_file() and npz.is_file(),f'Incomplete V49 chunk {k}'
        d=json.loads(j.read_text())
        assert d['geometry_sha256']==EXPECTED_HASH and d['chunk']==k and hashfile(npz)==d['npz_sha256']
        expected=[int(q['sample_id']) for q in pending[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]]
        got=[int(q['sample_id']) for q in d['pointwise']]
        assert got==expected and d['n_total']==len(expected)
        ids=[int(q['sample_id']) for q in d['pointwise'] if q['status']=='V49_V46_EQUIVALENT_QC_PASS']
        with np.load(npz,allow_pickle=False) as z:
            assert z['sample_id'].astype(int).tolist()==ids
            assert z['p_real'].shape==(len(ids),376)
            assert z['p_imag'].shape==(len(ids),376)
        complete+=len(got);accepted+=len(ids)
        reasons.update(q.get('reason','UNKNOWN') for q in d['pointwise'] if q['status']!='V49_V46_EQUIVALENT_QC_PASS')
    print(f'V49 chunks: {n-len(missing)}/{n}; processed {complete}/{len(pending)}')
    print(f'V49 provisional PASS: {accepted}/{complete if complete else len(pending)}')
    print(f'Combined provisional PASS: {3974+accepted}/4000')
    print('V49 remaining among 24:',dict(reasons))
    print('V49 separate L40 unresolved:',[int(q['sample_id']) for q in qcf])
    print('Missing chunks:',missing)
    print('NOT independently branch/mode certified')


def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--audit',action='store_true')
    group.add_argument('--pilot',action='store_true')
    group.add_argument('--l40-pilot',action='store_true')
    group.add_argument('--chunk',type=int)
    group.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if args.audit:audit()
    elif args.pilot:pilot()
    elif args.l40_pilot:l40_pilot()
    elif args.chunk is not None:run_chunk(args.chunk)
    else:status()
if __name__=='__main__':
    main()
