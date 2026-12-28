#!/usr/bin/env python3
"""Reference-blind cold-start *classical continuation* on fixed V9 routes.

Each route is sequential; each initial root is either a previously computed
accepted root from THIS continuation or an explicit classical deterministic
fallback. No C11 roots, PINN output, or reference data is read.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import torch
import c31_onepoint_run_v2 as core
from c31_onepoint_common_v2 import require
import c31_compact_store_v1 as store
from c31_indep4000_common_v9 import BASE,check_sample,check_routes,deterministic_seeds,run_strategy


def main():
    p=argparse.ArgumentParser();p.add_argument('--route-id',type=int,required=True)
    p.add_argument('--chunk',type=int,required=True);args=p.parse_args()
    require(0<=args.route_id<8 and 0<=args.chunk<20,'Route or chunk invalid')
    pts,meta=check_sample();routes=check_routes(pts,meta)
    route=routes[routes.route_id==args.route_id].sort_values('step').reset_index(drop=True)
    torch.set_num_threads(1)
    begin=args.chunk*25;end=begin+25
    for step in range(begin,end):
        z=route.iloc[step];sid=int(z.sample_id);br=str(z.branch)
        M=float(pts.iloc[sid].Mach);a=float(pts.iloc[sid].alpha)
        out=BASE/'continuation'/'pointwise'/f'C31V9_CONT_{sid:04d}_{br}.json'
        require(not store.has('continuation',sid),'Refusing overwrite: '+str(out))
        # Find the latest accepted root produced by this same route only.
        previous=None;prior_id=None;distance=None
        for back in range(step-1,-1,-1):
            r=route.iloc[back];psid=int(r.sample_id)
            pbr=str(r.branch)
            path=BASE/'continuation'/'pointwise'/f'C31V9_CONT_{psid:04d}_{pbr}.json'
            require(store.has('continuation',psid),f'Cannot continue: earlier report missing {path}')
            old=store.get('continuation',psid)
            require(old['geometry_sha256']==meta['sample_sha256'],'Old continuation geometry changed')
            if old['numeric_qc_success']:
                previous=(float(old['accepted_cr']),float(old['accepted_ci']))
                prior_id=psid
                distance=((M-float(old['Mach']))**2+(a-float(old['alpha']))**2)**.5
                break
        seeds=deterministic_seeds(br,a)
        if previous is not None:
            # First continuation seed, then three fixed cold-start backups.
            seeds=[previous]+seeds[:3]
        core.MACH=M;core.ALPHA=a
        q=run_strategy(br,M,a,seeds)
        store.put('continuation',{'status':'C31V9_CLASSICAL_CONTINUATION_RECORDED',
                      'route_id':args.route_id,'chunk':args.chunk,'step':step,
                      'sample_id':sid,'branch':br,'Mach':M,'alpha':a,
                      'geometry_sha256':meta['sample_sha256'],
                      'route_sha256':meta['route_sha256'],
                      'seed_origin':'OWN_PREVIOUS_CLASSICAL_SOLUTION' if previous else 'NEW_DETERMINISTIC_BASELINE',
                      'previous_successful_sample_id':prior_id,
                      'previous_successful_geom_distance':distance,
                      'reference_values_accessed':False,
                      'numeric_qc_success':bool(q['success_numerical_and_parity']),
                      'accepted_cr':q['accepted_cr'],'accepted_ci':q['accepted_ci'],
                      'end_to_end_time_s':q['end_to_end_time_s'],
                      'n_initializations':q['n_initializations'],
                      'total_objective_calls':q['total_objective_calls'],
                      'trials':q['trials']})
        print('C31V9_CONT',args.route_id,step,sid,br,q['success_numerical_and_parity'],flush=True)

if __name__=='__main__':main()
