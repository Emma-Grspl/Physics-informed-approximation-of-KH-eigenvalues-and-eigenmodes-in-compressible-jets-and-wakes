#!/usr/bin/env python3
"""C31 V25 seed variants, identical V20 CPU prediction/scoring routines.
Reads V19 reference only for preflight and for scoring outside timing.
Never modifies V20/V21, original checkpoints or scripts.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SCRIPTS=ROOT/'code/scripts/analysis'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'code/src'))
sys.path.insert(0,str(SCRIPTS))
import c31_v25_protocol as policy

V20_PATH=SCRIPTS/'c31_pinn_direct_v20.py'
V20_BASE=ROOT/'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1/scores/SUMMARY_V20.json'
EVAL=policy.EVAL
SELECTIONS={'A':(23456,34567),'B':(12345,23456)}

def load_v20():
    spec=importlib.util.spec_from_file_location('c31_v20_original_readonly',V20_PATH)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def output_path(branch,seed):return EVAL/f'{branch}_seed{seed}'

def prepare(branch,seed):
    policy.require(branch in SELECTIONS and seed in SELECTIONS[branch],'Invalid requested seed/branch')
    policy.audit_source()
    ckpath=policy.checkpoint(branch,seed)
    sha=policy.sha(ckpath)
    base=load_v20()
    base.OUT=output_path(branch,seed)
    base.CHECKPOINTS[branch]=ckpath
    base.EXPECTED_SHA[branch]=sha
    # Replace only the ORIGINAL frozen-checkpoint-specific source validator.
    # V19 hashes, project source hashes, projection policy and variant checkpoint
    # lineage are all checked explicitly in policy.audit_source/checkpoint.
    def variant_sources(b):
        policy.require(b==branch,'Only designated branch may be evaluated')
        manifest=policy.js(policy.V19/'MANIFEST_V19.json')
        test=policy.V19/f'TEST_{b}_2000.csv'
        mode=policy.V19/f'MODES_{b}_2000.npz'
        policy.require(policy.sha(test)==manifest['branch'][b]['test_sha256'],'TEST drift')
        policy.require(policy.sha(mode)==manifest['branch'][b]['modes_sha256'],'mode drift')
        policy.require(policy.sha(ckpath)==sha,'checkpoint changed during evaluation')
        rows=base.readcsv(test)
        ids=list(range(0,2000)) if b=='A' else list(range(2000,4000))
        policy.require(len(rows)==2000 and [int(x['sample_id']) for x in rows]==ids,'TEST identities wrong')
        policy.require(all(x['branch']==b and x['reference_status']=='VALIDEE' for x in rows),'TEST certification failed')
        return rows,manifest,test,mode
    base.sources=variant_sources
    def variant_model(b):
        policy.require(b==branch,'branch differs from requested')
        import torch
        import c31_onepoint_run_v2 as core
        torch.set_num_threads(1)
        try:torch.set_num_interop_threads(1)
        except RuntimeError:pass
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        policy.require(ck.get('branch')==b and ck.get('seed')==seed,'checkpoint seed/branch not matching')
        if b=='A':
            from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
            policy.require(ck.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1' and
                           ck.get('budget')==42 and ck.get('steps')==2000,'A42 model metadata wrong')
            model=GlobalKHPINNACoreFactorSpectralV1(
                branch='A',core_scale=1.0,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998)
        else:
            from code.models.global_kh_pinn import GlobalKHPINN
            policy.require(ck.get('budget')==34 and ck.get('steps')==10000,'B34 model metadata wrong')
            model=GlobalKHPINN(branch='B',**ck['config'])
        model=model.to(device='cpu',dtype=torch.float64)
        model.load_state_dict(ck['model'],strict=True)
        policy.require(next(model.parameters()).dtype==torch.float64,'not float64')
        return core,model.eval()
    base.pointwise_prediction=variant_model
    return base,ckpath,sha

def run_and_score(branch,seed):
    base,ckpath,digest=prepare(branch,seed)
    out=base.OUT
    if not (out/branch/f'RUN_MANIFEST_{branch}.json').is_file():
        policy.require(not (out/branch).exists(),'Incomplete inference directory present: '+str(out/branch))
        base.run_branch(branch)
    else:
        print('V25 existing timed inference verified through scoring',branch,seed,flush=True)
    if not (out/'scores').exists():
        rows,run=base.score_branch(branch)
        (out/'scores').mkdir(parents=True,exist_ok=False)
        score_path=out/'scores'/f'POINTWISE_PINN_DIRECT_{branch}_2000.csv'
        base.writecsv_new(score_path,rows)
        summary=base.summary_one(branch,rows,run)
        summary['scored_csv_sha256']=base.filehash(score_path)
        summary['seed']=seed
        summary['global_accepted']=bool(summary['n_finite']==2000 and
                 summary['spectral_relative_error']['mean']<.02 and
                 summary['spectral_relative_error']['max']<.05 and
                 summary['modal_phase_relative_l2']['mean']<.05 and
                 summary['modal_phase_relative_l2']['max']<.07)
        base.json_new(out/'scores'/'SUMMARY_V25.json',{'branch':branch,'seed':seed,
           'campaign':'C31_V25_SEED_ROBUSTNESS_EVAL_V1',
           'reference':'C31 V19 frozen 2000 points; direct PINN V20 routines',
           'checkpoint':str(ckpath.relative_to(ROOT)),'checkpoint_sha256':digest,
           'n_repetitions':50,'metrics':summary})
    report=policy.js(out/'scores/SUMMARY_V25.json')
    policy.require(report['branch']==branch and report['seed']==seed and report['checkpoint_sha256']==digest,'stored score mismatch')
    print(f'V25 SCORE {branch} seed={seed} accepted={report["metrics"]["global_accepted"]} '
          f'spectral_mean={report["metrics"]["spectral_relative_error"]["mean"]:.7f} '
          f'spectral_max={report["metrics"]["spectral_relative_error"]["max"]:.7f} '
          f'modal_mean={report["metrics"]["modal_phase_relative_l2"]["mean"]:.7f} '
          f'modal_max={report["metrics"]["modal_phase_relative_l2"]["max"]:.7f}',flush=True)

def summary():
    policy.audit_source()
    baseline=policy.js(V20_BASE)['branches']
    combined=[]
    for branch in 'AB':
        seed0=12345 if branch=='A' else 34567
        scores0=baseline[branch]
        combined.append({'branch':branch,'seed':seed0,'baseline':True,
              'spectral_mean':scores0['spectral_relative_error']['mean'],
              'spectral_max':scores0['spectral_relative_error']['max'],
              'modal_mean':scores0['modal_phase_relative_l2']['mean'],
              'modal_max':scores0['modal_phase_relative_l2']['max'],
              'spectrum_p50_ms':scores0['per_point_spectrum_p50_ms']['p50'],
              'full_p50_ms':scores0['per_point_full_p50_ms']['p50']})
        for seed in SELECTIONS[branch]:
            d=policy.js(output_path(branch,seed)/'scores/SUMMARY_V25.json')
            policy.require(d['checkpoint_sha256']==policy.sha(policy.checkpoint(branch,seed)),'summary checkpoint changed')
            x=d['metrics']
            combined.append({'branch':branch,'seed':seed,'baseline':False,
               'spectral_mean':x['spectral_relative_error']['mean'],
               'spectral_max':x['spectral_relative_error']['max'],
               'modal_mean':x['modal_phase_relative_l2']['mean'],
               'modal_max':x['modal_phase_relative_l2']['max'],
               'spectrum_p50_ms':x['per_point_spectrum_p50_ms']['p50'],
               'full_p50_ms':x['per_point_full_p50_ms']['p50']})
    for row in combined:
        row['global_accepted']=(row['spectral_mean']<.02 and row['spectral_max']<.05 and
                                row['modal_mean']<.05 and row['modal_max']<.07)
    policy.require(len(combined)==6 and len(set((r['branch'],r['seed']) for r in combined))==6,'six unique configs expected')
    report={'campaign':'C31_V25_SEED_ROBUSTNESS_EVAL_V1',
      'caveat':'A seeds independently initialized through C28S, F0, J42; B original independent C26 seeds.',
      'source_evaluation':'V20 50 repeats per point, V19 classical baseline, original metrics',
      'criteria':{'spectral_mean_max':.02,'spectral_pointwise_max':.05,
                  'modal_mean_max':.05,'modal_pointwise_max':.07},
      'per_seed':combined,'per_branch':{}}
    for b in 'AB':
        group=[r for r in combined if r['branch']==b]
        report['per_branch'][b]={
          'accepted_seeds':sum(r['global_accepted'] for r in group),
          'n_seeds':3,
          'distribution':{k:{'mean':float(np.mean([r[k] for r in group])),
                            'std_sample':float(np.std([r[k] for r in group],ddof=1)),
                            'min':float(min(r[k] for r in group)),
                            'max':float(max(r[k] for r in group))}
             for k in ('spectral_mean','spectral_max','modal_mean','modal_max','spectrum_p50_ms','full_p50_ms')}}
    EVAL.mkdir(parents=True,exist_ok=True)
    report_path=EVAL/'SUMMARY_SIX_SEEDS_V25.json'
    csv_path=EVAL/'SUMMARY_SIX_SEEDS_V25.csv'
    policy.require(not report_path.exists() and not csv_path.exists(),'summary already exists (immutable)')
    with csv_path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(combined[0]));writer.writeheader();writer.writerows(combined)
    with report_path.open('x') as f:json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
    for b in 'AB':
        print('V25 SIX_SEEDS',b,report['per_branch'][b]['accepted_seeds'],'/3 globally accepted',flush=True)
    print('V25 SUMMARY',report_path,flush=True)

def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run-and-score',nargs=2,metavar=('BRANCH','SEED'))
    group.add_argument('--preflight',nargs=2,metavar=('BRANCH','SEED'))
    group.add_argument('--summary',action='store_true')
    args=p.parse_args()
    if args.summary:summary();return
    br,seed=args.run_and_score or args.preflight
    seed=int(seed)
    base,ck,digest=prepare(br,seed)
    print('V25 PREFLIGHT PASS',br,seed,ck,'sha256',digest)
    if args.run_and_score:run_and_score(br,seed)
if __name__=='__main__':main()
