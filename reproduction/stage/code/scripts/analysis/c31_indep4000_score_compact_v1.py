#!/usr/bin/env python3
"""Offline score, after both timed methods and separate reference oracle.
Scoring writes a new report only; never changes cold-start outcomes/timings.
"""
from __future__ import annotations
import argparse,json,sys,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import numpy as np
import c31_onepoint_run_v2 as core
from c31_onepoint_common_v2 import require
import c31_compact_store_v1 as store
from c31_indep4000_common_v9 import BASE,check_sample


def get_p(relative):
    from pathlib import PurePosixPath
    name=PurePosixPath(relative).name
    import re
    m=re.search(r'(\d{4})_([AB])',name)
    require(m is not None, 'Unrecognized mode provenance '+name)
    sid=int(m.group(1))
    kind='benchmark' if name.endswith('_PINN.npz') else 'oracle'
    with np.load(io.BytesIO(store.get_mode(kind,sid)),allow_pickle=False) as z:
        y=np.asarray(z['y']);p=np.asarray(z['p_real'])+1j*np.asarray(z['p_imag'])
    require(p.shape==(376,) and np.max(abs(y-core.Y))<1e-10,'Unexpected mode grid')
    return p


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sample-id',type=int,required=True)
    args=ap.parse_args();require(0<=args.sample_id<4000,'Invalid id')
    pts,meta=check_sample();row=pts.iloc[args.sample_id]
    br=str(row.branch);M=float(row.Mach);a=float(row.alpha)
    stem=f'{args.sample_id:04d}_{br}'
    path=BASE/'benchmark'/'pointwise'/f'C31V9_{stem}.json'
    refpath=BASE/'oracle'/'pointwise'/f'C31V9_REF_{stem}.json'
    dst=BASE/'scores'/f'C31V9_SCORE_{stem}.json'
    require(not store.has('score',args.sample_id),'Score already exists; refusing overwrite')
    require(store.has('benchmark',args.sample_id) and store.has('oracle',args.sample_id),'Missing benchmark/oracle')
    bench=store.get('benchmark',args.sample_id);reference=store.get('oracle',args.sample_id)
    require(bench['status']=='C31V9_BENCHMARK_UNSCORED','Benchmark not complete')
    require(bench['geometry_sha256']==meta['sample_sha256']==reference['geometry_sha256'],'Wrong geometry')
    require(bench['branch']==reference['branch']==br,'Branch mismatch')
    score={'sample_id':args.sample_id,'branch':br,'Mach':M,'alpha':a,
           'geometry_sha256':meta['sample_sha256'],'oracle_status':reference['status'],
           'benchmark_status':bench['status'],'methods':{}}
    if reference['status']!='REPEATED_NUMERICALLY_VERIFIED':
        score['status']='NOT_SCORED_ORACLE_UNVERIFIED';store.put('score',score)
        print('C31V9_SCORE_UNVERIFIED',args.sample_id,br,reference['status'],flush=True);return
    core.MACH=M;core.ALPHA=a
    ref=reference['selected'];truth={'cr':float(ref['cr']),'ci':float(ref['ci']),
                                     'p':get_p(ref['reference_mode_file'])}
    pv=bench['methods']['PINN'];p=get_p(pv['mode_file'])
    score['methods']['PINN']={'accuracy':core.calc_metrics(float(pv['cr']),float(pv['ci']),p,truth),
                               'timing':{k:v for k,v in pv.items() if 'time_' in k}}
    for name in ('deterministic_multistart','PINN_seeded','random_multistart'):
        x=bench['methods'][name]
        if x['success_numerical_and_parity']:
            try:
                p,_=core.reconstruct(br,float(x['accepted_cr']),float(x['accepted_ci']))
                acc=core.calc_metrics(float(x['accepted_cr']),float(x['accepted_ci']),p,truth)
                matched=bool(abs(complex(x['accepted_cr'],x['accepted_ci'])-complex(truth['cr'],truth['ci']))<1e-5 and acc['modal_phase_rel_l2']<.07)
            except Exception as exc:
                acc=None;matched=False;error=repr(exc)
        else:
            acc=None;matched=False;error='BENCHMARK_DID_NOT_CONVERGE'
        record={'numeric_qc_pass':bool(x['success_numerical_and_parity']),
                'correct_eigenpair':matched,'accuracy':acc,
                'timed_s':float(x['end_to_end_time_s']),
                'objective_calls':int(x['total_objective_calls'])}
        if acc is None:record['error']=error
        score['methods'][name]=record
    contpath=BASE/'continuation'/'pointwise'/f'C31V9_CONT_{stem}.json'
    if store.has('continuation',args.sample_id):
        co=store.get('continuation',args.sample_id)
        require(co['geometry_sha256']==meta['sample_sha256'],'Continuation geometry mismatch')
        if co['numeric_qc_success']:
            try:
                cp,_=core.reconstruct(br,float(co['accepted_cr']),float(co['accepted_ci']))
                ca=core.calc_metrics(float(co['accepted_cr']),float(co['accepted_ci']),cp,truth)
                cm=bool(abs(complex(co['accepted_cr'],co['accepted_ci'])-complex(truth['cr'],truth['ci']))<1e-5 and ca['modal_phase_rel_l2']<.07)
            except Exception as exc:
                ca=None;cm=False;ce=repr(exc)
        else:
            ca=None;cm=False;ce='CONTINUATION_NUMERIC_QC_FAILED'
        crec={'numeric_qc_pass':bool(co['numeric_qc_success']),
              'correct_eigenpair':cm,'accuracy':ca,
              'timed_s':float(co['end_to_end_time_s']),
              'objective_calls':int(co['total_objective_calls']),
              'seed_origin':co['seed_origin']}
        if ca is None:crec['error']=ce
        score['methods']['classical_continuation']=crec
    score['status']='C31V9_OFFLINE_SCORING_COMPLETE' 
    store.put('score',score)
    print('C31V9_SCORED',args.sample_id,br,{k:v.get('correct_eigenpair','INFERENCE') for k,v in score['methods'].items()},flush=True)

if __name__=='__main__':main()
