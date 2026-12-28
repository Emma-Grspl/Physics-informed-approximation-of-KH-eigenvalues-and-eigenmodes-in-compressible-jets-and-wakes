#!/usr/bin/env python3
"""C31 V25 integrity checks for independent A42 chains and historical B34 seeds.
All input files are immutable. Reads status JSON, SHA256, and checkpoint metadata.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT/'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1'
EVAL = ROOT/'results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1'
V19 = ROOT/'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1'
SEEDS_A = (23456,34567)
SEEDS_B = (12345,23456,34567)
B_HASH = {
    12345:'83ec34058b001927920d0b91b28d2c7ddd88dbb9054f371d9f0ba7ad0153c52e',
    23456:'47b90b35f9643cf5d631ce890ad03fd1c59827efbe2a1ed4babda338a8b17e1e',
    34567:'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509',
}
A_BASE='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'

def require(cond, msg):
    if not cond:raise RuntimeError('V25 STOP: '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def js(p):
    p=Path(p);require(p.is_file(),'missing '+str(p))
    return json.loads(p.read_text())

def b_ck(seed):
    require(seed in SEEDS_B, 'wrong B seed')
    return ROOT/f'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed{seed}_steps10000/checkpoint.pt'

def a_dir(stage,seed):
    require(seed in SEEDS_A,'wrong A seed')
    folders={'c28':'C28S_relative_v1_train','f0':'C30F0_modehead_v1_train','j42':'C30J42_joint_v1'}
    names={'c28':f'A_N030_seed{seed}_steps10000_wrel0200',
           'f0':f'A_N030_seed{seed}_steps2000_wrel0200_f0mode',
           'j42':f'A_N042_seed{seed}_steps2000_joint'}
    return RESULT/folders[stage]/names[stage]

def audit_source():
    originals=js(ROOT/'code/scripts/analysis/c31_v25_source_hashes.json')
    for rel,expected in originals.items():
        path=ROOT/rel
        require(path.is_file() and sha(path)==expected,'historical source changed '+rel)
    for stage in ('c28','f0','j42'):
        path={'c28':'c31_v25_c28s_train.py','f0':'c31_v25_c30f0_train.py','j42':'c31_v25_c30j42_train.py'}[stage]
        require((ROOT/'code/scripts/learning'/path).is_file(),'missing V25 trainer '+path)
    # Cloned run paths are versioned, no original frozen output will be touched.
    for old in (ROOT/'results/learning/global_pinn/C28S_relative_v1_train',
                ROOT/'results/learning/global_pinn/C30F0_modehead_v1_train',
                ROOT/'results/learning/global_pinn/C30J42_joint_v1'):
        require(not RESULT==old and not RESULT.is_relative_to(old),'output path collides')
    manifest=js(V19/'MANIFEST_V19.json')
    require(manifest['n_A']==manifest['n_B']==2000 and manifest['total']==4000,'V19 count mismatch')
    for br in 'AB':
        for suffix,key in ((f'TEST_{br}_2000.csv','test_sha256'),(f'MODES_{br}_2000.npz','modes_sha256')):
            p=V19/suffix
            require(p.is_file() and sha(p)==manifest['branch'][br][key], 'V19 changed '+suffix)
    frozen_A=ROOT/'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt'
    require(frozen_A.is_file() and sha(frozen_A)==A_BASE,'A42 baseline changed')
    for seed in SEEDS_B:
        p=b_ck(seed);d=p.parent
        require(p.is_file() and sha(p)==B_HASH[seed],f'B34 checkpoint altered seed {seed}')
        st=js(d/'status.json')
        require(st.get('status')=='PASS' and st.get('branch')=='B' and
                st.get('seed')==seed and st.get('anchor_budget')==34 and
                st.get('requested_steps')==st.get('completed_steps')==10000 and
                st.get('numerical_failure') is None and st.get('dtype')=='torch.float64',
                f'B34 status mismatch seed {seed}')
        require(st.get('weights')=={
          'pde':100.0,'robin':3.0,'cr_anchor':8.0,'ci_anchor':6.0,
          'mode_anchor':0.6,'ci_negative':100.0},f'B34 losses mismatch seed {seed}')
    print('V25 AUDIT PASS: frozen sources SHA, V19, A12345 baseline, three B34 seeds')

def validate_a(stage,seed):
    dest=a_dir(stage,seed);ck=dest/'checkpoint.pt';st=js(dest/'status.json')
    require(ck.is_file(),'missing '+str(ck))
    if stage in ('c28','f0'):
        require(st.get('status')=='PASS' and st.get('branch')=='A' and
                st.get('seed')==seed and st.get('anchor_budget')==30 and
                st.get('completed_steps')==st.get('requested_steps')==
                (10000 if stage=='c28' else 2000) and
                st.get('numerical_failure') is None,'failed training '+stage+' seed '+str(seed))
        if stage=='f0':
            old=a_dir('c28',seed)/'checkpoint.pt'
            require(st.get('parent_checkpoint_sha256')==sha(old), 'C30-F0 wrong C28 parent')
            require(st.get('trainable_module')=='mode_head' and st.get('trainable_parameters')==93282,'F0 trainable error')
    elif stage=='j42':
        require(st.get('status')=='TRAIN_COMPLETED' and st.get('branch')=='A' and
                st.get('steps')==2000 and st.get('n_anchors')==42 and
                st.get('all_parameters_trainable') is True,'J42 status error')
        require(st.get('checkpoint_sha256')==sha(ck),'J42 checkpoint digest mismatch')
        require(st.get('parent_sha256')==sha(a_dir('f0',seed)/'checkpoint.pt'),'J42 wrong parent')
    # Validate metadata WITHOUT importing / altering project code.
    import torch
    record=torch.load(ck,map_location='cpu',weights_only=False)
    require(record.get('branch')=='A' and record.get('seed')==seed and
            record.get('budget')==(42 if stage=='j42' else 30) and
            record.get('steps')==(10000 if stage=='c28' else 2000) and
            record.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1',
            'checkpoint metadata wrong '+stage+' '+str(seed))
    if stage=='j42':
        require(record.get('parent_sha256')==sha(a_dir('f0',seed)/'checkpoint.pt'),'J42 parent mismatch in ckpt')
    print(f'V25 VERIFIED {stage} seed={seed} checkpoint_sha256={sha(ck)}')
    return ck

def checkpoint(branch,seed):
    if branch=='A':
        validate_a('c28',seed);validate_a('f0',seed);return validate_a('j42',seed)
    require(branch=='B' and seed in SEEDS_B,'bad checkpoint selection')
    p=b_ck(seed);require(sha(p)==B_HASH[seed],'B checksum wrong')
    return p

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    p.add_argument('--stage',choices=('c28','f0','j42'))
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    audit_source()
    if a.stage:
        require(a.seed in SEEDS_A,'seed required and must be A multi-seed')
        validate_a(a.stage,a.seed)
    elif not a.audit:raise SystemExit('Use --audit or --stage STAGE --seed SEED')
if __name__=='__main__':main()
