#!/usr/bin/env python3
"""V59 blind one-random-seed shooting baseline, frozen V58 solver/QC policy.

The optimizer receives only deterministic random (cr0,ci0). V55 truth is loaded
only after the timed solve for scoring. No PINN inference, no training, no oracle
source seeding. Random budget = 1 seed/point + identical V58 internal fallbacks.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
V55=ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
V58FILE=ROOT/'code/scripts/analysis/c31_v58_pinn_seeded_v1.py'
V58SHA='f670519dfcd6f6a6e2e5b1e27d4a5f8af3a3f8edc7ae2192671d30add6a9407f'
V58OUT=ROOT/'results/analysis/C31_V58_PINN_SEEDED_SHOOTING_V1'
OUT=ROOT/'results/analysis/C31_V59_RANDOM_SHOOTING_ONE_SEED_V1'
RAW=OUT/'RAW_80'
SOURCE_SHA='2b4ec3f3fa2810b63ec45a414927b773c9113f2a7f055bd60173827c86f93d57'
NCHUNKS=80;PERCHUNK=50
MASTER_SEED=20261120
RANDOM_BOX={'cr_lower':-0.3,'cr_upper':1.3,'ci_lower':1e-4,'ci_upper':0.4}
# Reuse EXACT solver method, fallback NUM_CONFIG, L40 and modal QC of V58.
# Import by absolute verified source path: avoids stdlib "code" module shadowing.
import importlib.util
_spec=importlib.util.spec_from_file_location('c31_v58_frozen_source_for_v59',V58FILE)
if _spec is None or _spec.loader is None:
    raise RuntimeError('STOP: cannot import V58 frozen solver source')
V58=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V58)


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def require(x,msg):
    if not x:raise RuntimeError('STOP: '+msg)


def preflight():
    require(ROOT.name=='Part_III','wrong project')
    require(digest(V58FILE)==V58SHA,'V58 solver/QC code changed; cannot claim matching policy')
    vm=json.loads((V55/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())
    require(vm['n_total']==4000 and vm['final_geometry_sha256']==SOURCE_SHA,'V55 geometry mismatch')
    for name,sh in vm['output_sha256'].items():
        require(digest(V55/name)==sh,'V55 source hash mismatch: '+name)
    with (V55/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv').open(newline='') as f:
        references=list(csv.DictReader(f))
    require(len(references)==4000 and
            [int(r['sample_id']) for r in references]==list(range(4000)),'V55 reference order invalid')
    require([r['branch'] for r in references]==['A']*2000+['B']*2000,'V55 branch order')
    v58sum=V58OUT/'SUMMARY_V58.json';require(v58sum.is_file(),'V58 final report missing')
    prev=json.loads(v58sum.read_text())
    require(prev['reference_geometry_sha256']==SOURCE_SHA and
            prev['num_config']==V58.NUM_CONFIG and prev['solve_policy']==V58.POLICY,
            'V58 reported solver configuration differs')
    return references,vm,prev


def seed_for_id(sid):
    # Seed derived from SHA256 keyed to the ID. No random state shared across points.
    h=hashlib.sha256(f'V59|{MASTER_SEED}|{sid}|one'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(h[:16],'big'))
    return (float(rng.uniform(RANDOM_BOX['cr_lower'],RANDOM_BOX['cr_upper'])),
            float(rng.uniform(RANDOM_BOX['ci_lower'],RANDOM_BOX['ci_upper'])))


def process(ids,save=False,chunk=None):
    refs,man,prev=preflight()
    _,all_modes=V58.reference_modes()
    P=V58.physics()
    records=[];packed=[];packed_ids=[]
    for sid in ids:
        q=refs[sid];br=q['branch'];m=float(q['Mach']);a=float(q['alpha'])
        cr0,ci0=seed_for_id(sid)
        result,mode=V58.shoot(br,m,a,cr0,ci0,P)
        # Timing ends inside shoot(). Only THEN compute errors vs frozen truth.
        truth=complex(float(q['cr_ref']),float(q['ci_ref']))
        result.update(sample_id=sid,branch=br,Mach=m,alpha=a,
                      source_phase=q['source_phase'],
                      reference_status=man['certification_status'],
                      random_seed_master=MASTER_SEED,
                      end_to_end_estimated_ms=result['shooting_root_mode_qc_ms'])
        if result.get('cr') is not None and result.get('ci') is not None:
            c=complex(float(result['cr']),float(result['ci']))
            delta=abs(c-truth)
            result.update(complex_abs_err=delta,
                          cr_abs_err=abs(c.real-truth.real),
                          ci_abs_err=abs(c.imag-truth.imag),
                          complex_rel_err=delta/max(abs(truth),1e-12),
                          spectral_target=delta<1e-5)
        else:
            result['spectral_target']=False
        if result['numeric_qc'] and mode is not None:
            ph,sc,ov=V58.shape_errors(mode,all_modes[sid])
            accepted=bool(result['spectral_target'] and ph<.07)
            result.update(mode_phase_relative_l2=ph,mode_scaled_relative_l2=sc,
                          modal_overlap=ov,accepted_target=accepted)
            packed_ids.append(sid);packed.append(mode)
        records.append(result)
        print(f'V59 ID={sid} {br} {result["status"]} target={result["accepted_target"]} '+
              f't={result["shooting_root_mode_qc_ms"]:.1f} ms',flush=True)
    if not save:
        print('V59_PILOT_DONE',len(records),'root_accepted',sum(r['successful_root'] for r in records),
              'QC',sum(r['numeric_qc'] for r in records),'target',sum(r['accepted_target'] for r in records),
              'NO_FILES_WRITTEN')
        return
    require(chunk is not None,'missing chunk ID')
    RAW.mkdir(parents=True,exist_ok=True)
    jp=RAW/f'chunk_{chunk:03d}.json';zp=RAW/f'chunk_{chunk:03d}.npz'
    require(not jp.exists() and not zp.exists(),'chunk already exists; no overwrites')
    jf=None;zf=None
    try:
        with tempfile.NamedTemporaryFile('wb',dir=RAW,prefix='.v59_',suffix='.npz',delete=False) as f:
            zf=Path(f.name)
            modes=np.asarray(packed,dtype=np.complex128).reshape(len(packed_ids),376)
            np.savez_compressed(f,sample_id=np.asarray(packed_ids,dtype=np.int64),
                                p_real=modes.real,p_imag=modes.imag,y=np.linspace(0,15,376))
        payload=dict(campaign=OUT.name,chunk=chunk,sample_ids=list(ids),
                     n_total=len(records),n_numeric_qc=sum(r['numeric_qc'] for r in records),
                     n_target_match=sum(r['accepted_target'] for r in records),
                     geometry_sha256=SOURCE_SHA,random_master_seed=MASTER_SEED,
                     random_box=RANDOM_BOX,method='SINGLE_RANDOM_SEED_PER_POINT_PLUS_IDENTICAL_V58_FALLBACKS',
                     V58_source_sha256=V58SHA,solver_config=V58.NUM_CONFIG,
                     policy=V58.POLICY,mode_npz_sha256=digest(zf),pointwise=records)
        with tempfile.NamedTemporaryFile('w',dir=RAW,prefix='.v59_',suffix='.json',delete=False) as f:
            jf=Path(f.name);json.dump(payload,f,indent=2,allow_nan=False);f.write('\n')
        os.link(zf,zp);os.link(jf,jp)
    finally:
        if zf:zf.unlink(missing_ok=True)
        if jf:jf.unlink(missing_ok=True)
    print('V59_CHUNK_COMPLETE',chunk,'n',len(records),'QC',payload['n_numeric_qc'],
          'target',payload['n_target_match'])


def status(ret=False):
    ref,man,prev=preflight()
    seen=[];invalid=[];state=Counter();records=[]
    for k in range(NCHUNKS):
        jp=RAW/f'chunk_{k:03d}.json';zp=RAW/f'chunk_{k:03d}.npz'
        if not jp.exists() and not zp.exists():continue
        try:
            require(jp.is_file() and zp.is_file(),f'{k} incomplete file pair')
            d=json.loads(jp.read_text());expect=list(range(k*PERCHUNK,(k+1)*PERCHUNK))
            require(d['chunk']==k and d['sample_ids']==expect and d['n_total']==PERCHUNK,f'{k} IDs')
            require(d['geometry_sha256']==SOURCE_SHA and
                    d['V58_source_sha256']==V58SHA and
                    d['solver_config']==V58.NUM_CONFIG,
                    f'{k} protocol mismatch')
            require(d['mode_npz_sha256']==digest(zp),f'{k} NPZ changed')
            pts=d['pointwise']
            require([int(q['sample_id']) for q in pts]==expect,f'{k} point IDs mismatch')
            require(d['n_numeric_qc']==sum(r['numeric_qc'] for r in pts) and
                    d['n_target_match']==sum(r['accepted_target'] for r in pts),
                    f'{k} metric mismatch')
            with np.load(zp,allow_pickle=False) as z:
                stored=z['sample_id'].tolist()
                require(stored==[r['sample_id'] for r in pts if r['numeric_qc']],
                        f'{k} modes not aligned with QC rows')
                require(z['p_real'].shape==(len(stored),376) and
                        z['p_imag'].shape==(len(stored),376) and z['y'].shape==(376,),
                        f'{k} malformed modes')
            seen.append(k);records.extend(pts);state.update(r['status'] for r in pts)
        except Exception as exc:invalid.append((k,str(exc)))
    print(f'V59_STATUS chunks={len(seen)}/80 points={len(records)}/4000 invalid={invalid[:4]}')
    print('V59_STATES',dict(state))
    if len(seen)==80 and not invalid and len(records)==4000:
        print('V59_INTEGRITY_PASS 4000/4000; scientific rates separate')
    if ret:return seen,invalid,records


def agg(v):
    a=np.asarray([float(x) for x in v if x is not None and math.isfinite(float(x))],float)
    return dict(n=int(a.size),mean=float(a.mean()) if len(a) else None,
                p50=float(np.median(a)) if len(a) else None,
                p95=float(np.quantile(a,.95)) if len(a) else None,
                p99=float(np.quantile(a,.99)) if len(a) else None,
                maximum=float(a.max()) if len(a) else None)


def finalize():
    chunks,bad,records=status(ret=True)
    require(len(chunks)==80 and not bad and len(records)==4000,'All 4000 points required')
    require(not (OUT/'SUMMARY_V59.json').exists() and
            not (OUT/'POINTWISE_V59_4000.csv').exists(), 'final summary exists')
    metrics=['complex_abs_err','complex_rel_err','mode_phase_relative_l2',
             'shooting_root_mode_qc_ms','objective_calls_total','independent_L40_residual']
    bybranch={}
    for br in ('A','B'):
        d=[x for x in records if x['branch']==br]
        require(len(d)==2000,'wrong branch count')
        success=dict(n=2000,n_successful_root=sum(x['successful_root'] for x in d),
                     n_pass_L40=sum(x.get('independent_L40_residual') is not None and
                                   math.isfinite(float(x['independent_L40_residual'])) and
                                   float(x['independent_L40_residual'])<1e-6 for x in d),
                     n_numeric_qc=sum(x['numeric_qc'] for x in d),
                     n_spectral_target=sum(x['spectral_target'] for x in d),
                     n_target_match=sum(x['accepted_target'] for x in d),
                     statuses=dict(Counter(x['status'] for x in d)),
                     metrics={k:agg([x.get(k) for x in d]) for k in metrics})
        bybranch[br]=success
        print(f'V59_{br} root={success["n_successful_root"]}/2000 '+
              f'QC={success["n_numeric_qc"]}/2000 target={success["n_target_match"]}/2000 '+
              f'latency_p50={success["metrics"]["shooting_root_mode_qc_ms"]["p50"]:.2f}ms')
    fields=['sample_id','branch','Mach','alpha','source_phase','status',
            'seed_cr','seed_ci','successful_root','numeric_qc','spectral_target','accepted_target',
            'cr','ci','root_residual','independent_L40_residual','n_fallback_attempts',
            'objective_calls_total','cr_abs_err','ci_abs_err','complex_abs_err',
            'complex_rel_err','mode_phase_relative_l2','mode_scaled_relative_l2','modal_overlap',
            'shooting_root_mode_qc_ms','reason']
    csvp=OUT/'POINTWISE_V59_4000.csv'
    with csvp.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in records:w.writerow({k:r.get(k) for k in fields})
    prior=json.loads((V58OUT/'SUMMARY_V58.json').read_text())
    summary=dict(campaign=OUT.name,benchmark_status='PROVISIONAL_UNTIL_CONTINUITY_REVIEW',
        geometry_sha256=SOURCE_SHA,V58_solver_QC_sha256=V58SHA,
        solver_config=V58.NUM_CONFIG,solver_policy=V58.POLICY,
        seed_policy='one independently SHA256-keyed uniform random (cr,ci) seed per point',
        random_master_seed=MASTER_SEED,random_box=RANDOM_BOX,
        timing_policy='one random start + the same internal V58 solver fallbacks + L40 check + modal QC; no PINN forward',
        V58_reference_rates={br:prior['branches'][br]['n_target_match'] for br in ('A','B')},
        branches=bybranch,pointwise_csv_sha256=digest(csvp))
    (OUT/'SUMMARY_V59.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('V59_FINAL_SUMMARY_WRITTEN',OUT)


def main():
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--pilot',action='store_true')
    g.add_argument('--chunk',type=int)
    g.add_argument('--status',action='store_true')
    g.add_argument('--finalize',action='store_true')
    args=ap.parse_args()
    if args.preflight:
        ref,man,prev=preflight();print('V59_PREFLIGHT_PASS',len(ref),'fixed geometry',SOURCE_SHA)
        for sid in [0,2000,3672,3999]:print('RANDOM_SEED',sid,seed_for_id(sid))
    elif args.pilot:
        preflight();process([0,250,1856,1999,2000,3672,3999],False)
    elif args.chunk is not None:
        require(0<=args.chunk<NCHUNKS,'invalid chunk');process(list(range(args.chunk*PERCHUNK,(args.chunk+1)*PERCHUNK)),True,args.chunk)
    elif args.status:status()
    else:finalize()

if __name__=='__main__':main()
