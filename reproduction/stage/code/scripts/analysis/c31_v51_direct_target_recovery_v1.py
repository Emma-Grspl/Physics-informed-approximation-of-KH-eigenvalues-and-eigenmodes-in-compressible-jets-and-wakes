#!/usr/bin/env python3
"""V51: read-only upstream V46-V50; V50 target LS applied to 24 V48B B failures.

The V50 pilot recovered sample 3576 provisionally. This production checks all 24
unpaired B points, without changing TEST coordinates, frozen sources, or any QC
threshold. Two distinct V48B donor origins must agree and independent_modal_qc
must pass. The 2 domain-sensitive L40 failures are intentionally excluded.

Every V51 PASS is a provisional candidate, not a final reference certification.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'code/src'))
from code.scripts.analysis.c31_v49_adaptive_recovery_v1 import inputs
from code.scripts.analysis.c31_v50_neutral_edge_pilot_v1 import ls_refine, normfun
from code.scripts.analysis.c31_v46_classical_candidates_v1 import (
    independent_modal_qc, atomic_json_npz_v2,
)
from code.scripts.analysis.c31_v31_final import hashfile

BASE = ROOT/'results/analysis/C31_V51_DIRECT_TARGET_RECOVERY_V1'
RAW = BASE/'DIRECT_RAW_V1'
CHUNK_SIZE=6
NCHUNKS=4
EXPECTED_HASH='cc27c53df1a8b4a1b821e841b21dc06126f6cf46f26a22b3b5078f3de8995e91'
MATCH_TOL=1e-9
PAIR_TOL=1e-6
L40_TOL=1e-6
MAX_SEEDS=5
MAX_LOCAL_DISPLACEMENT=1e-3
PASS='V51_V46_EQUIVALENT_QC_PASS'


def sources():
    pending, qcfailed, donors, manifest=inputs()
    assert len(pending)==24 and len(qcfailed)==2 and len(donors)==1974
    assert manifest['geometry_sha256']==EXPECTED_HASH
    assert {int(p['sample_id']) for p in qcfailed}=={3963,3996}
    ids=[int(p['sample_id']) for p in pending]
    assert len(set(ids))==24 and all(2000<=i<4000 for i in ids)
    return pending, qcfailed, manifest


def donor_origins(q):
    """Only trace endpoints *at the target*, with a genuine donor ID.

    A failed path may have stopped on an intermediate coordinate; it is unsafe
    to treat such an endpoint as a root at the target or as an independent path.
    """
    m=float(q['Mach']); a=float(q['alpha']); out=[]; seen=set()
    for t in q.get('trials',[]):
        if t.get('source')!='DONOR' or not t.get('trace'):
            continue
        last=t['trace'][-1]
        try:
            donor=int(t['donor_id'])
            ml=float(last['Mach']); al=float(last['alpha'])
            c=complex(float(last['cr']),float(last['ci']))
            r=float(last['mismatch_L15'])
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
        if not (np.isfinite([ml,al,c.real,c.imag,r]).all()
                and abs(ml-m)<1e-9 and abs(al-a)<1e-9 and c.imag>0):
            continue
        if donor not in seen:
            out.append(dict(donor_id=donor,origin_campaign=t.get('donor_campaign'),
                            origin_status=t.get('result'),c=c,recorded_residual=r))
            seen.add(donor)
    out.sort(key=lambda x:x['recorded_residual'])
    return out[:MAX_SEEDS]


def numerical_candidates(q, seeds):
    m=float(q['Mach']); a=float(q['alpha']); roots=[];trials=[]
    for s in seeds:
        rec=dict(donor_id=s['donor_id'],donor_campaign=s['origin_campaign'],
                 input_result=s['origin_status'],recorded_residual=s['recorded_residual'],
                 initial_cr=float(s['c'].real),initial_ci=float(s['c'].imag))
        try:
            cn,info=ls_refine(m,a,s['c'])
            info={k:(v.item() if isinstance(v,np.generic) else v) for k,v in info.items()}
            resid=float(normfun(m,a,cn))
            ok=bool(np.isfinite([cn.real,cn.imag,resid]).all()
                    and cn.imag>0 and resid<MATCH_TOL
                    and abs(cn-s['c'])<MAX_LOCAL_DISPLACEMENT)
            rec.update(refined_cr=float(cn.real),refined_ci=float(cn.imag),
                       final_mismatch_L15=resid,
                       numerical_acceptance=ok,**info)
            if ok:
                roots.append((s['donor_id'],cn,resid))
        except Exception as exc:
            rec.update(error=f'{type(exc).__name__}: {exc}'[:400],numerical_acceptance=False)
        trials.append(rec)
    return roots,trials


def process(q):
    sid=int(q['sample_id']);m=float(q['Mach']);a=float(q['alpha'])
    r=dict(sample_id=sid,branch='B',Mach=m,alpha=a,provisional_only=True,
           status='V51_UNRESOLVED',reason='NO_INDEPENDENT_QC_PAIR')
    seeds=donor_origins(q)
    r['seed_donors']=[s['donor_id'] for s in seeds]
    roots,trials=numerical_candidates(q,seeds)
    r['trials']=trials
    r['n_accepted_numerical_roots']=len(roots)
    pairs=[]
    for i,(d1,c1,r1) in enumerate(roots):
        for d2,c2,r2 in roots[i+1:]:
            gap=abs(c1-c2)
            if d1!=d2 and gap<PAIR_TOL:
                # Prefer smallest L15 among same-branch pair, never averaging.
                pairs.append((max(r1,r2),gap,(d1,c1,r1),(d2,c2,r2)))
    r['n_independent_pairs']=len(pairs)
    pairs.sort(key=lambda p:(p[0],p[1]))
    for _,gap,u,v in pairs:
        # Test both candidates independently with fixed V46 QC, without relaxing it.
        for d,c,residual in sorted((u,v),key=lambda x:x[2]):
            try:
                mode,qc=independent_modal_qc('B',m,a,c.real,c.imag)
                l40=float(qc.get('L40_independent_residual',qc.get('residual',math.inf)))
                rec=dict(donor_ids=[int(u[0]),int(v[0])],gap=float(gap),
                         tested_donor=int(d),L15=float(residual),L40=l40,
                         checks=qc.get('checks'),qc_reason=qc.get('reason'))
                r.setdefault('pair_qc_tests',[]).append(rec)
                if mode is None or not math.isfinite(l40) or l40>=L40_TOL:
                    continue
                arr=np.asarray(mode,dtype=np.complex128)
                if arr.shape!=(376,) or not np.isfinite(arr).all():
                    continue
                r.update(status=PASS,reason='PASS',source_donors=[int(u[0]),int(v[0])],
                         pair_gap=float(gap),cr_ref_candidate=float(c.real),
                         ci_ref_candidate=float(c.imag),
                         mismatch_L15=float(residual),diagnostics=qc)
                return r,arr
            except Exception as exc:
                r.setdefault('pair_qc_exceptions',[]).append(f'{type(exc).__name__}: {exc}'[:300])
    return r,None


def audit():
    pending,qcf,manifest=sources()
    print('V51_AUDIT_PASS geometry_sha256='+manifest['geometry_sha256'])
    print('V51 targets:',len(pending),'of 24 unpaired B only')
    print('V49/L40 separate:',[int(q['sample_id']) for q in qcf])
    print('V48B donors per target (valid at target):',
          Counter(len(donor_origins(q)) for q in pending))
    print('No V46/V47/V48A/V48B/V49/V50 modification; V19/PINN not consulted')


def pilot():
    pending,_,_=sources(); byid={int(q['sample_id']):q for q in pending}
    for sid in (3576,3672,3985):
        r,_=process(byid[sid])
        print('V51_PILOT',sid,r['status'], 'accepted_roots',r['n_accepted_numerical_roots'],
              'pairs',r['n_independent_pairs'], 'best_qc',r.get('pair_qc_tests'),flush=True)
    print('V51_PILOT_COMPLETE diagnostic only')


def run_chunk(k):
    pending,_,manifest=sources()
    if k not in range(NCHUNKS):
        raise ValueError(f'Chunk must be in 0..{NCHUNKS-1}')
    subset=pending[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]
    assert len(subset)==CHUNK_SIZE
    RAW.mkdir(parents=True,exist_ok=True)
    if any((RAW/f'chunk_{k:03d}.{ext}').exists() for ext in ('json','npz')):
        raise RuntimeError(f'V51 refuses overwrite chunk {k}')
    reports=[];ids=[];modes=[]
    for q in subset:
        try:
            r,mode=process(q)
        except Exception as exc:
            r=dict(sample_id=int(q['sample_id']),Mach=float(q['Mach']),alpha=float(q['alpha']),
                   branch='B',status='V51_UNRESOLVED',reason='PROCESS_EXCEPTION',
                   exception=f'{type(exc).__name__}: {exc}'[:300],provisional_only=True)
            mode=None
        reports.append(r)
        if mode is not None:
            ids.append(int(q['sample_id']));modes.append(mode)
        print('V51_POINT',r['sample_id'],r['status'],r.get('reason'),flush=True)
    doc=dict(campaign='C31_V51_DIRECT_TARGET_RECOVERY_V1',provisional_only=True,
             geometry_sha256=manifest['geometry_sha256'],chunk=k,n_total=len(reports),
             n_candidates=len(ids),criteria=dict(L15_lt=MATCH_TOL,L40_lt=L40_TOL,
                 pair_gap_lt=PAIR_TOL,max_initial_donors=MAX_SEEDS,
                 max_local_displacement=MAX_LOCAL_DISPLACEMENT),pointwise=reports)
    atomic_json_npz_v2(RAW,k,doc,ids,modes)
    print('V51_CHUNK_COMPLETE',k,'PASS',len(ids),'/',len(reports),flush=True)


def status():
    pending,qcf,manifest=sources(); done=0;passids=[];failure=Counter();missing=[]
    for k in range(NCHUNKS):
        j=RAW/f'chunk_{k:03d}.json'; z=RAW/f'chunk_{k:03d}.npz'
        if not j.exists() and not z.exists():
            missing.append(k);continue
        if not j.is_file() or not z.is_file():
            raise RuntimeError(f'Partial V51 output {k}')
        d=json.loads(j.read_text())
        expected=[int(q['sample_id']) for q in pending[k*CHUNK_SIZE:(k+1)*CHUNK_SIZE]]
        got=[int(q['sample_id']) for q in d['pointwise']]
        assert d['chunk']==k and d['geometry_sha256']==manifest['geometry_sha256']
        assert hashfile(z)==d['npz_sha256'] and got==expected
        ids=[int(q['sample_id']) for q in d['pointwise'] if q['status']==PASS]
        with np.load(z,allow_pickle=False) as f:
            assert f['sample_id'].astype(int).tolist()==ids
            assert f['p_real'].shape==(len(ids),376)
            assert f['p_imag'].shape==(len(ids),376)
        passids.extend(ids);done+=len(got)
        failure.update(p.get('reason','UNKNOWN') for p in d['pointwise'] if p['status']!=PASS)
    assert len(passids)==len(set(passids))
    print(f'V51 chunks: {NCHUNKS-len(missing)}/{NCHUNKS}; processed {done}/24')
    print(f'V51 provisional QC PASS: {len(passids)}/{done}')
    print('New provisional PASS IDs:',passids)
    print(f'Combined provisional QC: {3974+len(passids)}/4000')
    print('Still unresolved among V51:',dict(failure))
    print('Separate L40 unresolved:',[int(q['sample_id']) for q in qcf])
    print('Missing chunks:',missing)
    print('Scientific certification/branch continuity is separate')


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true')
    g.add_argument('--pilot',action='store_true')
    g.add_argument('--chunk',type=int)
    g.add_argument('--status',action='store_true')
    a=p.parse_args()
    if a.audit:audit()
    elif a.pilot:pilot()
    elif a.chunk is not None:run_chunk(a.chunk)
    else:status()

if __name__=='__main__':
    main()
