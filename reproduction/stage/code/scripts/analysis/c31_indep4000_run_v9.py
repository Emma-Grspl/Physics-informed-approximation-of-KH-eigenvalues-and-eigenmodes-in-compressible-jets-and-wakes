#!/usr/bin/env python3
"""Reference-blind, warm CPU shooting benchmark at an independent V9 coordinate.

Time ends before truth is accessed. Model weights/checkpoints and V8 shooting
remain unchanged. Outputs are unscored until oracle verification in a separate
job. Four strategies: PINN inference, deterministic, PINN-seeded, random starts.
"""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import numpy as np
import torch
import c31_onepoint_run_v2 as core
from c31_onepoint_common_v2 import A_SHA,B_SHA,require,dump_new
from c31_indep4000_common_v9 import BASE,check_sample,check_checkpoints,draw_seeds,run_strategy


def main():
    p=argparse.ArgumentParser();p.add_argument('--sample-id',type=int,required=True)
    p.add_argument('--pinn-reps',type=int,default=12)
    args=p.parse_args();require(0<=args.sample_id<4000,'Bad id')
    require(3<=args.pinn_reps<=100,'Invalid reps')
    pts,meta=check_sample();check_checkpoints();row=pts.iloc[args.sample_id]
    require(int(row.sample_id)==args.sample_id,'Sample order mismatch')
    br=str(row.branch);M=float(row.Mach);a=float(row.alpha)
    dest=BASE/'benchmark'/'pointwise'/f'C31V9_{args.sample_id:04d}_{br}.json'
    pure_path=BASE/'benchmark'/'modes'/f'C31V9_{args.sample_id:04d}_{br}_PINN.npz'
    require(not dest.exists() and not pure_path.exists(),'Existing V9 benchmark data; no overwrite')
    torch.set_num_threads(1);core.MACH=M;core.ALPHA=a
    model=core.load_model(br,12345 if br=='A' else 34567)
    for _ in range(3):core.predict_full(model,br)
    spectral=[];full=[]
    for _ in range(args.pinn_reps):
        t=time.perf_counter_ns();core.predict_spectrum(model,br)
        spectral.append((time.perf_counter_ns()-t)/1e9)
        t=time.perf_counter_ns();fcr,fci,pvec=core.predict_full(model,br)
        full.append((time.perf_counter_ns()-t)/1e9)
    t=time.perf_counter_ns();pred_cr,pred_ci,ci_raw=core.predict_spectrum(model,br,return_raw=True)
    seed_cost_s=(time.perf_counter_ns()-t)/1e9
    policies=draw_seeds(br,a,args.sample_id,(pred_cr,pred_ci))
    order=['deterministic_multistart','PINN_seeded','random_multistart']
    rotated=order[args.sample_id%3:]+order[:args.sample_id%3]
    results={}
    for name in rotated:
        results[name]=run_strategy(br,M,a,policies[name],seed_cost_s if name=='PINN_seeded' else 0.)
    # No reference data has been read; save output for offline scoring.
    # The last full PINN output was measured in the warm inference loop.
    pure_path.parent.mkdir(parents=True,exist_ok=True)
    with pure_path.open('xb') as fh:
        np.savez_compressed(fh,y=core.Y,p_real=np.asarray(pvec).real,p_imag=np.asarray(pvec).imag)
    out={'status':'C31V9_BENCHMARK_UNSCORED','sample_id':int(args.sample_id),'branch':br,
         'region':str(row.region),'Mach':M,'alpha':a,
         'geometry_sha256':meta['sample_sha256'],
         'checkpoint_sha256':A_SHA if br=='A' else B_SHA,
         'source_scope':'NEW_OFFGRID_PRECOMMITTED','reference_read_in_benchmark':False,
         'timing':'warm CPU one torch thread; excludes checkpoint load, training, reference, post-score; root+polish+modal QC+failures included',
         'policy':'C31 V8 new deterministic and random; NOT historical C9 producer',
         'methods':{'PINN':{'spectral_time_p50_s':float(np.median(spectral)),
                    'spectral_time_p95_s':float(np.quantile(spectral,.95)),
                    'full_time_p50_s':float(np.median(full)),
                    'full_time_p95_s':float(np.quantile(full,.95)),
                    'cr':float(fcr),'ci':float(fci),'ci_raw':float(ci_raw),
                    'ci_clipped':bool(br=='B' and ci_raw<0),
                    'mode_file':str(pure_path.relative_to(ROOT))},**results}}
    # v8.run_strategy stores trials and no accuracy/target_match until post-score.
    dump_new(dest,out)
    print('C31V9_BENCH_DONE',args.sample_id,br,[(k,results[k]['success_numerical_and_parity']) for k in order],flush=True)

if __name__=='__main__':main()
