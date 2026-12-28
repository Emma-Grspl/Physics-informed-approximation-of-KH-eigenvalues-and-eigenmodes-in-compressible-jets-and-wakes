#!/usr/bin/env python3
"""Evaluate 3 independent training repeats of B34 seed 34567 with unmodified V20 inference + scoring routines.

For each replicate run reference-blind 50x CPU inference, then V19 offline score.
Only patches in-memory V20 source-specific handlers, never writes original files.
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'code/src'),str(ROOT/'code/scripts/analysis')]
import c31_v29_policy as policy

V20FILE=ROOT/'code/scripts/analysis/c31_pinn_direct_v20.py'

def load_original():
    spec=importlib.util.spec_from_file_location('c31_original_v20_for_v29',V20FILE)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def configure(rep):
    policy.require(rep in policy.REPS,'unexpected repeat index')
    seed=policy.SEED
    policy.verify_snapshot()
    policy.trainer_diff()
    ck=policy.validate_rep(rep)
    digest=policy.sha(ck)
    original=load_original()
    original.OUT=policy.EVAL/f'B_seed{seed}_rep{rep:02d}'
    original.CHECKPOINTS['B']=ck
    original.EXPECTED_SHA['B']=digest

    # Original source() additionally validates the *selected* B34567 freeze
    # manifest; V27 retains that separate check in policy.source_preflight().
    # The candidate B checkpoint has its own status and digest verification.
    def sources(branch):
        policy.require(branch=='B','V29 is B only')
        manifest=policy.jread(policy.V19/'MANIFEST_V19.json')
        test=policy.V19/'TEST_B_2000.csv'
        mode=policy.V19/'MODES_B_2000.npz'
        policy.require(policy.sha(test)==manifest['branch']['B']['test_sha256'], 'TEST B SHA changed')
        policy.require(policy.sha(mode)==manifest['branch']['B']['modes_sha256'], 'MODE B SHA changed')
        policy.require(policy.sha(ck)==digest, 'New B checkpoint changed during inference')
        rows=original.readcsv(test)
        policy.require(len(rows)==2000 and [int(r['sample_id']) for r in rows]==list(range(2000,4000)),
                       'TEST B IDs not 2000..3999')
        policy.require(all(r['branch']=='B' and r['reference_status']=='VALIDEE' for r in rows),
                       'Noncertified B test')
        return rows,manifest,test,mode

    def new_model(branch):
        policy.require(branch=='B','B only')
        import c31_onepoint_run_v2 as core
        from code.models.global_kh_pinn import GlobalKHPINN
        torch.set_num_threads(1)
        try:torch.set_num_interop_threads(1)
        except RuntimeError:pass
        content=torch.load(ck,map_location='cpu',weights_only=False)
        policy.require(content['branch']=='B' and content['seed']==seed and
                       content['budget']==34 and content['steps']==10000,'Checkpoint metadata mismatch')
        model=GlobalKHPINN(branch='B',**content['config']).to(device='cpu',dtype=torch.float64)
        model.load_state_dict(content['model'],strict=True)
        return core,model.eval()

    original.sources=sources
    original.pointwise_prediction=new_model
    return original,ck,digest

def evaluate(rep):
    seed=policy.SEED
    v20,ck,digest=configure(rep)
    out=v20.OUT
    dest=out/'B'
    if not dest.exists():
        v20.run_branch('B')
    else:
        # Completed inference will be verified by V20.score_branch below.
        print('V29 existing inference directory, checking manifest',seed,rep,flush=True)
    score_dir=out/'scores'
    policy.require(not score_dir.exists(),'Already scored; no overwrite: '+str(score_dir))
    rows,run=v20.score_branch('B')
    stats=v20.summary_one('B',rows,run)
    stats['scored_csv_sha256']=None
    stats['seed']=seed
    stats['global_accepted']=bool(stats['n_finite']==2000 and
                 stats['spectral_relative_error']['mean']<.02 and
                 stats['spectral_relative_error']['max']<.05 and
                 stats['modal_phase_relative_l2']['mean']<.05 and
                 stats['modal_phase_relative_l2']['max']<.07)
    score_dir.mkdir(parents=False,exist_ok=False)
    csvout=score_dir/'POINTWISE_PINN_DIRECT_B_2000.csv'
    v20.writecsv_new(csvout,rows)
    stats['scored_csv_sha256']=policy.sha(csvout)
    v20.json_new(score_dir/'SUMMARY_V29.json',{
       'campaign':'C31_V29_B34_REPEATABILITY_V1','branch':'B','seed':seed,
       'replicate':rep,
       'checkpoint':str(ck.relative_to(ROOT)),'checkpoint_sha256':digest,
       'source':'V20 original CPU functions, V19 B2000 references, 50 repeats',
       'metrics':stats,
    })
    print('V29 SCORED',seed,'rep',rep,'global_accept',stats['global_accepted'],
          'spectral_mean',stats['spectral_relative_error']['mean'],
          'spectral_max',stats['spectral_relative_error']['max'],
          'modal_mean',stats['modal_phase_relative_l2']['mean'],
          'modal_max',stats['modal_phase_relative_l2']['max'],flush=True)

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',type=int)
    g.add_argument('--run-and-score',type=int)
    args=p.parse_args()
    s=args.preflight if args.preflight is not None else args.run_and_score
    _,ck,digest=configure(s)
    print('V29 EVAL PREFLIGHT OK rep',s,str(ck),digest,flush=True)
    if args.run_and_score is not None:evaluate(s)

if __name__=='__main__':main()
