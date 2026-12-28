#!/usr/bin/env python3
"""V52 research pilot/optional production for 12 unpaired B points after V51.

No change to V46-V51, training data, or TEST geometry. Keeps three L40-unstable
points (3963,3993,3996) outside the automatic recovery set. Numerical QC is
provisional; independent branch & eigenmode certification remains required.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/src'))

from code.scripts.analysis.c31_v49_adaptive_recovery_v1 import inputs as v49_inputs
from code.scripts.analysis.c31_v47_match_refinement_v1 import mismatch
from code.scripts.analysis.c31_v46_classical_candidates_v1 import independent_modal_qc, atomic_json_npz_v2
from code.scripts.analysis.c31_v31_final import hashfile

BASE51 = ROOT/'results/analysis/C31_V51_DIRECT_TARGET_RECOVERY_V1/DIRECT_RAW_V1'
BASE = ROOT/'results/analysis/C31_V52_DAMPED_NEWTON_V1'
RAW = BASE/'NEWTON_RAW_V1'
GEOMETRY_SHA='cc27c53df1a8b4a1b821e841b21dc06126f6cf46f26a22b3b5078f3de8995e91'
EXCLUDED_L40={3963,3993,3996}
NCHUNKS=3
CHUNK_SIZE=4
MAX_DONORS=8
MAX_DISPLACEMENT=1e-3
MATCH_TOL=1e-9
PAIR_TOL=1e-6
L40_TOL=1e-6
PASS='V52_V46_EQUIVALENT_QC_PASS'


def get_data():
    pending, qcf, donors, manifest = v49_inputs()
    assert manifest['geometry_sha256'] == GEOMETRY_SHA
    assert len(pending)==24 and len(qcf)==2 and len(donors)==1974
    assert {int(p['sample_id']) for p in qcf} == {3963,3996}
    by48={int(p['sample_id']):p for p in pending}
    by51={}
    valid_pass=[]
    for k in range(4):
        jp=BASE51/f'chunk_{k:03d}.json'
        zp=BASE51/f'chunk_{k:03d}.npz'
        assert jp.is_file() and zp.is_file(), f'Missing V51 chunk {k}'
        d=json.loads(jp.read_text())
        assert d['chunk']==k and d['geometry_sha256']==GEOMETRY_SHA
        assert d['npz_sha256']==hashfile(zp)
        for p in d['pointwise']:
            sid=int(p['sample_id'])
            assert sid in by48 and sid not in by51
            assert abs(float(by48[sid]['Mach'])-float(p['Mach'])) < 1e-12
            assert abs(float(by48[sid]['alpha'])-float(p['alpha'])) < 1e-12
            by51[sid]=p
            if p['status']=='V51_V46_EQUIVALENT_QC_PASS':
                valid_pass.append(sid)
    assert set(by51)==set(by48) and len(valid_pass)==11
    failed=sorted((p for p in by51.values() if p['status']!='V51_V46_EQUIVALENT_QC_PASS'),key=lambda x:int(x['sample_id']))
    assert len(failed)==13
    assert {int(p['sample_id']) for p in failed}.intersection(EXCLUDED_L40)=={3993}
    targets=[p for p in failed if int(p['sample_id']) not in EXCLUDED_L40]
    assert len(targets)==12
    return targets, by48, sorted(EXCLUDED_L40), manifest


def seeds(q51,q48):
    """Only documented donor-at-target endpoints; max 8 distinct donor IDs."""
    m=float(q51['Mach']); a=float(q51['alpha'])
    out={}
    # V51 outputs include both input and locally refined guesses.
    for t in q51.get('trials',[]):
        try:
            donor=int(t['donor_id'])
            candidates=[]
            for cr,ci in (('refined_cr','refined_ci'),('initial_cr','initial_ci')):
                if cr in t and ci in t:
                    candidates.append(complex(float(t[cr]),float(t[ci])))
            for c in candidates:
                if not (np.isfinite((c.real,c.imag)).all() and c.imag>0):continue
                # Preserve best documented residual if available, but recheck numerically later.
                resid=float(t.get('final_mismatch_L15',math.inf))
                if donor not in out:
                    out[donor]=dict(donor_id=donor,initial_c=c,source='V51',sort_resid=resid)
        except (KeyError,ValueError,TypeError,OverflowError):
            pass
    # Extend beyond the first five V51 seeds using V48B recorded paths.
    for t in q48.get('trials',[]):
        if t.get('source')!='DONOR' or not t.get('trace'):continue
        try:
            donor=int(t['donor_id'])
            last=t['trace'][-1]
            ml=float(last['Mach']);al=float(last['alpha'])
            c=complex(float(last['cr']),float(last['ci']))
            resid=float(last['mismatch_L15'])
            if not (np.isfinite((ml,al,c.real,c.imag,resid)).all() and c.imag>0
                    and abs(ml-m)<1e-9 and abs(al-a)<1e-9):continue
            if donor not in out:
                out[donor]=dict(donor_id=donor,initial_c=c,source='V48B',sort_resid=resid)
        except (KeyError,ValueError,TypeError,OverflowError):
            continue
    return sorted(out.values(),key=lambda x:(x['sort_resid'],x['donor_id']))[:MAX_DONORS]


def f(m,a,c):
    return np.asarray(mismatch(m,a,c),dtype=float)


def damped_newton(m,a,c0):
    """Finite-difference Newton with backtracking; no threshold relaxation.

    Evaluates several central-difference scales to escape LS stagnation. The
    root must remain locally connected to the documented target guess.
    """
    c=complex(c0)
    v=f(m,a,c)
    r=float(np.linalg.norm(v))
    best=(c,r)
    scales=(1e-7,3e-8,3e-7,1e-8)
    calls=1
    steps=[]
    if not np.isfinite(v).all():
        raise FloatingPointError('Nonfinite initial mismatch')
    for k in range(14):
        if r<MATCH_TOL:break
        improved=False
        for h in scales:
            J=np.empty((2,2),dtype=float)
            for j,unit in enumerate((1.,1j)):
                fp=f(m,a,c+h*unit)
                fm=f(m,a,c-h*unit)
                calls+=2
                J[:,j]=(fp-fm)/(2*h)
            if not np.isfinite(J).all():continue
            try:
                delta=np.linalg.solve(J,-v)
            except np.linalg.LinAlgError:
                continue
            dz=complex(float(delta[0]),float(delta[1]))
            if not np.isfinite((dz.real,dz.imag)).all():continue
            if abs(dz)>2e-4:dz*=2e-4/abs(dz)
            for exponent in range(8):
                fraction=2.**(-exponent)
                trial=c+fraction*dz
                if trial.imag<=0 or abs(trial-c0)>MAX_DISPLACEMENT:continue
                try:
                    vt=f(m,a,trial)
                    calls+=1
                    rt=float(np.linalg.norm(vt))
                except Exception:
                    continue
                if np.isfinite(rt) and rt<best[1]:best=(trial,rt)
                if np.isfinite(rt) and (rt<MATCH_TOL or rt<r*0.98):
                    steps.append(dict(iteration=k,h=h,fraction=fraction,before=r,after=rt,delta=abs(trial-c)))
                    c,v,r=trial,vt,rt
                    improved=True
                    break
            if improved:break
        if not improved:break
    # Always return best evaluated point, not just the last attempted iterate.
    c,r=best if best[1]<r else (c,r)
    return c,dict(initial_residual=float(np.linalg.norm(f(m,a,c0))),
                  final_residual=r,displacement=float(abs(c-c0)),
                  n_evaluations=calls+1,iterations=len(steps),steps=steps)


def process(q51,q48):
    sid=int(q51['sample_id']); m=float(q51['Mach']); a=float(q51['alpha'])
    p=dict(sample_id=sid,branch='B',Mach=m,alpha=a,status='V52_UNRESOLVED',
           reason='NO_CONFIRMED_PAIR',provisional_only=True)
    roots=[];records=[]
    candidates=seeds(q51,q48)
    p['donor_ids']=[s['donor_id'] for s in candidates]
    for s in candidates:
        donor=s['donor_id'];c0=s['initial_c']
        entry=dict(donor_id=donor,source=s['source'],initial_cr=c0.real,initial_ci=c0.imag)
        try:
            c,info=damped_newton(m,a,c0)
            entry.update(final_cr=c.real,final_ci=c.imag,**info)
            good=(np.isfinite((c.real,c.imag,info['final_residual'])).all()
                  and c.imag>0 and info['final_residual']<MATCH_TOL
                  and info['displacement']<MAX_DISPLACEMENT)
            entry['numerical_acceptance']=bool(good)
            if good:roots.append((donor,c,info['final_residual']))
        except Exception as exc:
            entry.update(numerical_acceptance=False,error=f'{type(exc).__name__}: {exc}'[:350])
        records.append(entry)
    p['trials']=records
    p['n_accepted_numerical_roots']=len(roots)
    pairs=[]
    for i,u in enumerate(roots):
        for v in roots[i+1:]:
            gap=float(abs(u[1]-v[1]))
            if u[0]!=v[0] and gap<PAIR_TOL:
                pairs.append((min(u[2],v[2]),gap,u,v))
    pairs.sort(key=lambda x:(x[0],x[1]))
    p['n_independent_pairs']=len(pairs)
    for _,gap,u,v in pairs:
        # Both were accepted against the original L15 threshold independently.
        for donor,c,r in sorted((u,v),key=lambda x:x[2]):
            try:
                mode,qc=independent_modal_qc('B',m,a,c.real,c.imag)
                l40=float(qc.get('L40_independent_residual',qc.get('residual',math.inf)))
                diag=dict(donor_ids=[u[0],v[0]],tested_donor=donor,pair_gap=gap,
                          L15=r,L40=l40,qc_reason=qc.get('reason'),checks=qc.get('checks'))
                p.setdefault('pair_qc_tests',[]).append(diag)
                if mode is None or not np.isfinite(l40) or l40>=L40_TOL:continue
                arr=np.asarray(mode,dtype=np.complex128)
                if arr.shape!=(376,) or not np.isfinite(arr).all():continue
                p.update(status=PASS,reason='PASS',cr_ref_candidate=c.real,
                         ci_ref_candidate=c.imag,mismatch_L15=r,
                         source_donors=[u[0],v[0]],pair_gap=gap,diagnostics=qc)
                return p,arr
            except Exception as exc:
                p.setdefault('pair_qc_exceptions',[]).append(f'{type(exc).__name__}: {exc}'[:350])
    if pairs:p['reason']='PAIR_FOUND_QC_FAILED'
    elif len(roots)==1:p['reason']='ONE_ROOT_ONLY'
    elif len(roots)==0:p['reason']='ZERO_ROOTS'
    return p,None


def audit():
    targets,by48,excluded,man=get_data()
    print('V52_PREFLIGHT_PASS geometry_sha256='+man['geometry_sha256'])
    print('V51 completed PASS 11/24, new V52 targets:',len(targets))
    print('Excluded L40 cases:',excluded)
    print('Seed counts:',dict(Counter(len(seeds(p,by48[int(p['sample_id'])])) for p in targets)))
    print('Prior provisional QC=3985/4000; no V19/PINN input, no source mutation')


def pilot():
    targets,by48,excluded,man=get_data()
    by={int(p['sample_id']):p for p in targets}
    for sid in (3672,3950,3985):
        r,_=process(by[sid],by48[sid])
        print('V52_PILOT',sid,r['status'],r['reason'],
              'roots',r['n_accepted_numerical_roots'],
              'pairs',r['n_independent_pairs'],flush=True)
        for trial in sorted(r['trials'],key=lambda t:t.get('final_residual',math.inf))[:5]:
            print(' DONOR',trial['donor_id'],'r',trial.get('final_residual'),
                  'ok',trial.get('numerical_acceptance'),
                  'n_eval',trial.get('n_evaluations'),flush=True)
        if r.get('pair_qc_tests'):print(' QC',r['pair_qc_tests'][:2],flush=True)
    print('V52_PILOT_COMPLETE diagnostic-only; no results published',flush=True)


def chunk(k):
    targets,by48,excluded,man=get_data()
    if k not in range(NCHUNKS):raise ValueError('V52 chunk must be 0..2')
    subset=targets[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]
    assert len(subset)==CHUNK_SIZE
    RAW.mkdir(parents=True,exist_ok=True)
    if any((RAW/f'chunk_{k:03d}.{ext}').exists() for ext in ('json','npz')):
        raise RuntimeError('V52 refuses to overwrite existing results')
    reports=[];ids=[];modes=[]
    for q in subset:
        sid=int(q['sample_id'])
        try:report,mode=process(q,by48[sid])
        except Exception as exc:
            report=dict(sample_id=sid,branch='B',Mach=float(q['Mach']),alpha=float(q['alpha']),
                        status='V52_UNRESOLVED',reason='PROCESS_EXCEPTION',
                        exception=f'{type(exc).__name__}: {exc}'[:350],provisional_only=True)
            mode=None
        reports.append(report)
        if mode is not None:ids.append(sid);modes.append(mode)
        print('V52_POINT',sid,report['status'],report.get('reason'),flush=True)
    doc=dict(campaign='C31_V52_DAMPED_NEWTON_V1',geometry_sha256=man['geometry_sha256'],
             provisional_only=True,chunk=k,n_total=len(reports),n_candidates=len(ids),
             criteria=dict(L15_lt=MATCH_TOL,L40_lt=L40_TOL,pair_gap_lt=PAIR_TOL,
                           n_donors_max=MAX_DONORS),pointwise=reports)
    atomic_json_npz_v2(RAW,k,doc,ids,modes)
    print('V52_CHUNK_COMPLETE',k,len(ids),'/',len(reports),flush=True)


def status():
    targets,by48,ex,man=get_data()
    good=[];missing=[];errors=Counter()
    for k in range(NCHUNKS):
        jp=RAW/f'chunk_{k:03d}.json';zp=RAW/f'chunk_{k:03d}.npz'
        if not jp.exists() and not zp.exists():missing.append(k);continue
        if not jp.is_file() or not zp.is_file():raise RuntimeError(f'Incomplete output {k}')
        doc=json.loads(jp.read_text())
        assert doc['chunk']==k and doc['geometry_sha256']==GEOMETRY_SHA
        assert doc['npz_sha256']==hashfile(zp)
        subset=targets[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]
        assert [int(p['sample_id']) for p in doc['pointwise']]==[int(p['sample_id']) for p in subset]
        with np.load(zp,allow_pickle=False) as z:
            ids=z['sample_id'].astype(int).tolist()
            assert len(ids)==doc['n_candidates']
            assert z['p_real'].shape==(len(ids),376)
            assert z['p_imag'].shape==(len(ids),376)
        observed=[int(p['sample_id']) for p in doc['pointwise'] if p['status']==PASS]
        assert observed==ids
        good.extend(observed)
        errors.update(p['reason'] for p in doc['pointwise'] if p['status']!=PASS)
    assert len(good)==len(set(good))
    print('V52 complete chunks:',NCHUNKS-len(missing),'/',NCHUNKS)
    print('V52 new provisional PASS:',len(good),'IDs',good)
    print('V52 remaining among 12:',dict(errors))
    print('Combined provisional QC:',3985+len(good),'/4000')
    print('L40 cases separate:',ex)
    print('Missing chunks:',missing)
    print('All provisional, independent spectral/modal/branch certification pending')


def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true')
    g.add_argument('--pilot',action='store_true')
    g.add_argument('--chunk',type=int)
    g.add_argument('--status',action='store_true')
    a=ap.parse_args()
    if a.audit:audit()
    elif a.pilot:pilot()
    elif a.chunk is not None:chunk(a.chunk)
    else:status()

if __name__=='__main__':main()
