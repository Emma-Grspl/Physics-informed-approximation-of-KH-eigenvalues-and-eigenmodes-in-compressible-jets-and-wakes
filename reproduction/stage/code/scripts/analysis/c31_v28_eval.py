#!/usr/bin/env python3
"""V28 CPU PINN direct eval using immutable V20 functions, 2000 A TEST/50 reps."""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
SCRIPTS=ROOT/'code/scripts/analysis'
sys.path[0:0]=[str(ROOT),str(ROOT/'code/src'),str(SCRIPTS)]
import c31_v28_policy as policy


def base_v20():
    path=SCRIPTS/'c31_pinn_direct_v20.py'
    spec=importlib.util.spec_from_file_location('c31_v20_readonly_for_v28',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(variant,seed):
    policy.require(variant in policy.VARIANTS and seed in policy.SEEDS,'unknown variant/seed')
    policy.check_snapshot(create=False)
    checkpoint=policy.check_joint(variant,seed)
    digest=policy.sha(checkpoint)
    base=base_v20()
    base.OUT=policy.EVAL/f'{variant}/A_seed{seed}'
    base.CHECKPOINTS['A']=checkpoint
    base.EXPECTED_SHA['A']=digest

    def sources(branch):
        policy.require(branch=='A','V28 A only')
        manifest=policy.jload(policy.V19/'MANIFEST_V19.json')
        test=policy.V19/'TEST_A_2000.csv'
        modes=policy.V19/'MODES_A_2000.npz'
        policy.require(policy.sha(test)==manifest['branch']['A']['test_sha256'],'TEST A SHA drift')
        policy.require(policy.sha(modes)==manifest['branch']['A']['modes_sha256'],'Modes A SHA drift')
        policy.require(policy.sha(checkpoint)==digest,'V28 model changed during evaluation')
        rows=base.readcsv(test)
        policy.require(len(rows)==2000 and [int(x['sample_id']) for x in rows]==list(range(2000)),
                'TEST 2000 ids mismatch')
        policy.require(all(x['branch']=='A' and x['reference_status']=='VALIDEE' for x in rows),
                'A TEST reference not certified')
        return rows,manifest,test,modes

    def load_model(branch):
        policy.require(branch=='A','V28 A only')
        import torch
        import c31_onepoint_run_v2 as core
        from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
        torch.set_num_threads(1)
        try:torch.set_num_interop_threads(1)
        except RuntimeError:pass
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        policy.require(ck.get('seed')==seed and ck.get('ablation_variant')==variant and
                 ck.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1','Wrong V28 model')
        model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,
                alpha_min=.001,alpha_max=1.998).to(device='cpu',dtype=torch.float64)
        model.load_state_dict(ck['model'],strict=True)
        return core,model.eval()
    base.sources=sources
    base.pointwise_prediction=load_model
    return base, checkpoint, digest


def run(variant,seed):
    base,checkpoint,digest=prepare(variant,seed)
    out=base.OUT
    manifest=out/'A/RUN_MANIFEST_A.json'
    if manifest.exists():
        print('Existing timed predictions found; validating before scoring',flush=True)
    else:
        policy.require(not (out/'A').exists(),'Incomplete inference directory; do not overwrite')
        base.run_branch('A')
    policy.require(not (out/'scores').exists(),
         'Existing scores; refusing duplicate scoring '+str(out/'scores'))
    rows,run_meta=base.score_branch('A')
    path=out/'scores'
    path.mkdir(parents=True,exist_ok=False)
    scores=path/'POINTWISE_PINN_DIRECT_A_2000.csv'
    base.writecsv_new(scores,rows)
    summary=base.summary_one('A',rows,run_meta)
    summary['seed']=seed
    summary['variant']=variant
    summary['global_accepted']=bool(summary['n_finite']==2000 and
           summary['spectral_relative_error']['mean']<.02 and
           summary['spectral_relative_error']['max']<.05 and
           summary['modal_phase_relative_l2']['mean']<.05 and
           summary['modal_phase_relative_l2']['max']<.07)
    base.json_new(path/'SUMMARY_V28.json',{
      'campaign':'C31_V28_A42_ABLATIONS_EVAL_V1',
      'variant':variant,'seed':seed,'source':'V20 original inference/scoring',
      'test':'V19 independent original; now DIAGNOSTIC for V28 because V28 targets V19-discovered weakness',
      'checkpoint':str(checkpoint.relative_to(ROOT)),'checkpoint_sha256':digest,
      'score_sha256':base.filehash(scores),'metrics':summary})
    print('V28_EVAL_DONE',variant,'seed',seed,'accepted',summary['global_accepted'],
          'spec_mean',summary['spectral_relative_error']['mean'],
          'spec_max',summary['spectral_relative_error']['max'],
          'mode_mean',summary['modal_phase_relative_l2']['mean'],
          'mode_max',summary['modal_phase_relative_l2']['max'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variant',required=True,choices=policy.VARIANTS)
    p.add_argument('--seed',required=True,type=int,choices=policy.SEEDS)
    p.add_argument('--preflight',action='store_true')
    args=p.parse_args()
    prepare(args.variant,args.seed)
    if args.preflight:print('V28 EVAL PREFLIGHT PASS',args.variant,args.seed)
    else:run(args.variant,args.seed)
