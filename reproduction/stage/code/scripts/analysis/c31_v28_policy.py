#!/usr/bin/env python3
"""V28 preflight and lineage verification; never edits frozen project files."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
TRAIN=ROOT/'results/learning/global_pinn/C31_V28_A42_ABLATIONS_V1'
PARENTS=ROOT/'results/learning/global_pinn/C31_V28_A42_PARENTS_V1'
EVAL=ROOT/'results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1'
V19=ROOT/'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1'
V20=ROOT/'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1'
V25=ROOT/'results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1'
SEEDS=(23456,34567)
VARIANTS=('V28_1_COLL','V28_2_ROBIN')
A12345_SHA='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'

def require(ok,msg):
    if not ok:raise RuntimeError('V28 STOP: '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def jload(p):
    p=Path(p);require(p.is_file(),'Missing '+str(p))
    return json.loads(p.read_text())

def c28(seed):
    require(seed in SEEDS,'Invalid seed')
    return PARENTS/f'C28S_relative_v1_train/A_N030_seed{seed}_steps10000_wrel0200'

def f0(seed):
    require(seed in SEEDS,'Invalid seed')
    return PARENTS/f'C30F0_modehead_v1_train/A_N030_seed{seed}_steps2000_wrel0200_f0mode'

def joint(variant,seed,smoke=False):
    require(seed in SEEDS and variant in VARIANTS,'Invalid configuration')
    name=f'{"SMOKE_" if smoke else ""}A_N042_seed{seed}_steps{2 if smoke else 2000}_joint'
    return TRAIN/variant/name

def baseline_paths():
    return {
        12345:ROOT/'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt',
        23456:ROOT/'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/C30J42_joint_v1/A_N042_seed23456_steps2000_joint/checkpoint.pt',
        34567:ROOT/'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/C30J42_joint_v1/A_N042_seed34567_steps2000_joint/checkpoint.pt'
    }

def audit_originals():
    hashes=jload(ROOT/'code/scripts/analysis/c31_v28_historical_source_sha.json')
    kit=jload(ROOT/'code/scripts/analysis/c31_v28_kit_sha.json')
    for rel, expected in kit.items():
        file=ROOT/rel
        require(file.is_file() and sha(file)==expected,'V28 kit source changed: '+rel)
    for rel,expected in hashes.items():
        p=ROOT/rel
        require(p.is_file() and sha(p)==expected,'Historical source changed: '+rel)
    for name in ('c31_v28_c28s_train.py','c31_v28_c30f0_train.py','c31_v28_joint_train.py'):
        require((ROOT/'code/scripts/learning'/name).is_file(),'Missing V28 cloned trainer '+name)
    for name in ('c31_v28_common.py','c31_v28_eval.py','c31_v28_report.py'):
        require((ROOT/'code/scripts/analysis'/name).is_file(),'Missing V28 script '+name)
    manifest=jload(V19/'MANIFEST_V19.json')
    require(manifest.get('n_A')==manifest.get('n_B')==2000,'V19 count mismatch')
    for typ,path in [('test_sha256',V19/'TEST_A_2000.csv'),('modes_sha256',V19/'MODES_A_2000.npz')]:
        require(path.is_file() and sha(path)==manifest['branch']['A'][typ],'V19 A changed: '+path.name)
    frozen=baseline_paths()
    for seed,p in frozen.items():
        require(p.is_file(),'Missing untouched A42 baseline '+str(p))
        digest=sha(p)
        if seed==12345:
            require(digest==A12345_SHA,'Original A42 SHA changed')
        else:
            st=jload(p.parent/'status.json')
            require(st.get('status')=='TRAIN_COMPLETED' and st.get('checkpoint_sha256')==digest,
                    'V25 A42 checkpoint status/SHA mismatch')
    for rel in ('assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv',
                'assets/anchors/C12d/C12D_ANCHORS_A_N030.csv',
                'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json',
                'classical_ref/spectral/C11/reference_jet_all_full.csv'):
        require((ROOT/rel).is_file(),'Missing fixed scientific source '+rel)
    # Record baseline digests only in the NEW V28 analysis folder before jobs;
    # a prior identical snapshot is allowed, changes are refused.
    return {str(seed):sha(p) for seed,p in frozen.items()}

def check_snapshot(create=False):
    digests=audit_originals()
    file=EVAL/'BASELINES_SHA256_V28.json'
    inputs=('assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv',
            'assets/anchors/C12d/C12D_ANCHORS_A_N030.csv',
            'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json',
            'classical_ref/spectral/C11/reference_jet_all_full.csv')
    data={'frozen_A42_checkpoints':digests,
          'fixed_training_inputs_sha256':{r:sha(ROOT/r) for r in inputs},
          'purpose':'V28 locked baselines/inputs, read-only'}
    if file.exists():
        require(jload(file)==data,'A42 baseline snapshot has changed')
    elif create:
        EVAL.mkdir(parents=True,exist_ok=True)
        with file.open('x') as f:json.dump(data,f,indent=2,sort_keys=True);f.write('\n')
    else:
        # Read-only audit allowed before submission.
        print('NOTE: V28 baseline snapshot will be created on submission')
    print('V28 AUDIT ORIGINALS PASS: three immutable A42, V19, historical source hashes')

def check_parent(stage,seed):
    require(stage in ('c28','f0'),'wrong parent stage')
    d=c28(seed) if stage=='c28' else f0(seed)
    ck=d/'checkpoint.pt';require(ck.is_file(),'checkpoint absent '+str(ck))
    st=jload(d/'status.json')
    require(st.get('status')=='PASS' and st.get('branch')=='A' and
        st.get('seed')==seed and st.get('anchor_budget')==30 and
        st.get('numerical_failure') is None and st.get('dtype')=='torch.float64' and
        st.get('requested_steps')==st.get('completed_steps')==(10000 if stage=='c28' else 2000),
        'Invalid '+stage+' status')
    require(float(st.get('c28_relative_weight'))==0.20,'Wrong relative loss weight')
    if stage=='f0':
        require(st.get('parent_checkpoint_sha256')==sha(check_parent('c28',seed)) and
             st.get('trainable_module')=='mode_head' and st.get('trainable_parameters')==93282,
             'F0 wrong parent/modehead')
    import torch
    record=torch.load(ck,map_location='cpu',weights_only=False)
    require(record.get('branch')=='A' and record.get('seed')==seed and
            record.get('budget')==30 and record.get('steps')==(10000 if stage=='c28' else 2000) and
            record.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1',
            'Parent checkpoint metadata mismatch')
    print('VERIFIED',stage,'seed',seed,'sha256',sha(ck),flush=True)
    return ck

def check_joint(variant,seed,smoke=False):
    parent=check_parent('f0',seed)
    d=joint(variant,seed,smoke)
    cp=d/'checkpoint.pt';require(cp.is_file(),'Missing joint checkpoint '+str(cp))
    st=jload(d/'status.json')
    require(st.get('status')=='TRAIN_COMPLETED' and st.get('seed')==seed and
         st.get('variant')==variant and st.get('branch')=='A' and
         st.get('n_anchors')==42 and st.get('all_parameters_trainable') is True and
         st.get('steps')==(2 if smoke else 2000) and
         st.get('checkpoint_sha256')==sha(cp) and
         st.get('parent_sha256')==sha(parent),
         'Joint status or parent inconsistent')
    import torch
    rec=torch.load(cp,map_location='cpu',weights_only=False)
    require(rec.get('seed')==seed and rec.get('branch')=='A' and
            rec.get('budget')==42 and rec.get('steps')==(2 if smoke else 2000) and
            rec.get('parent_sha256')==sha(parent) and rec.get('ablation_variant')==variant,
            'Joint checkpoint metadata inconsistent')
    print('VERIFIED',variant,'seed',seed,'smoke',smoke,'sha256',sha(cp),flush=True)
    return cp

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--audit',action='store_true');ap.add_argument('--freeze',action='store_true')
    ap.add_argument('--parent',choices=('c28','f0'))
    ap.add_argument('--joint',choices=VARIANTS);ap.add_argument('--seed',type=int)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    check_snapshot(create=args.freeze)
    if args.parent:
        require(args.seed in SEEDS,'seed required');check_parent(args.parent,args.seed)
    elif args.joint:
        require(args.seed in SEEDS,'seed required');check_joint(args.joint,args.seed,args.smoke)
    elif not (args.audit or args.freeze):
        ap.error('choose --audit, --freeze, --parent or --joint')
