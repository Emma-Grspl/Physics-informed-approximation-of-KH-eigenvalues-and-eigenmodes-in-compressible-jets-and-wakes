#!/usr/bin/env python3
"""C31 V27: immutable B34 7-seed extension. Original C26/V19/V20/V25 stay unchanged."""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
TRAIN=ROOT/'results/learning/global_pinn/C31_V27_B34_7SEEDS_TRAIN_V1'
EVAL=ROOT/'results/analysis/C31_V27_B34_7SEEDS_EVAL_V1'
V19=ROOT/'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1'
V25=ROOT/'results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1'
V20=ROOT/'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1'
SEEDS=(45678,56789,67890,78901,89012,90123,91234)
LEGACY={12345:'83ec34058b001927920d0b91b28d2c7ddd88dbb9054f371d9f0ba7ad0153c52e',
        23456:'47b90b35f9643cf5d631ce890ad03fd1c59827efbe2a1ed4babda338a8b17e1e',
        34567:'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'}
SRC_SHA='c61ff3b51e6168f809c2f196fd8e17da2188e63ce5cd6d3e25fc9a34cb515933'
CLONE_SHA='cfcd622da6742c72c4195bd61f32e4a26b6d65519627101c45e4ada47fc7bfc3'
PROJECTION_SHA='24ae93a5e561e1a03876005189170f07070da27f45481983617c6381f36d338f'
V20_SHA='b9af636c669162d71ec9e6e01e452d1e51e4ea2b351c3761e648d0cf8ace670e'
ONEPOINT_SHA='d1ce4940036e282be8f25deefbf5373ec22a4bbba6209e5547c91db324495df7'
ONEPOINT_COMMON_SHA='4126261b4b10a08dc3bdd3ccb81276f5d2fc5c0aba1243bd6d696e8744461dcf'
EXPECTED_WEIGHTS={'pde':100.0,'robin':3.0,'cr_anchor':8.0,'ci_anchor':6.0,
                  'mode_anchor':0.6,'ci_negative':100.0}
EXPECTED_LR={'1-2000':0.001,'2001-5000':0.0003,'5001-8000':0.0001,'8001-10000':3e-05}

def require(cond,msg):
    if not cond:raise RuntimeError('V27 STOP: '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def jread(p):
    p=Path(p);require(p.is_file(),'Missing '+str(p))
    return json.loads(p.read_text())

def cpath(seed,original=False):
    require(seed in (LEGACY if original else SEEDS),'unexpected seed '+str(seed))
    return ((ROOT/'results/learning/global_pinn/C26_B34_wcr08_v1_train') if original else TRAIN)/f'B_N034_seed{seed}_steps10000/checkpoint.pt'

def validate_status(seed, original=False, check_ckpt=True):
    ck=cpath(seed,original)
    d=ck.parent
    st=jread(d/'status.json')
    require(st.get('stage')=='C26_B34_wcr08_v1_train_anchor_budget_training' and
            st.get('branch')=='B' and st.get('status')=='PASS' and
            st.get('seed')==seed and st.get('anchor_budget')==34 and
            st.get('requested_steps')==st.get('completed_steps')==10000 and
            st.get('dtype')=='torch.float64' and st.get('numerical_failure') is None and
            st.get('weights')==EXPECTED_WEIGHTS and st.get('learning_rate_schedule')==EXPECTED_LR,
            'training protocol/status invalid seed '+str(seed))
    require((d/'history.csv').is_file(), 'Missing history '+str(d))
    if check_ckpt:
        require(ck.is_file(),'Missing '+str(ck))
        if original:require(sha(ck)==LEGACY[seed],'legacy B34 checkpoint changed')
        import torch
        data=torch.load(ck,map_location='cpu',weights_only=False)
        require(data.get('branch')=='B' and data.get('budget')==34 and
                data.get('seed')==seed and data.get('steps')==10000 and
                data.get('weights')==EXPECTED_WEIGHTS and isinstance(data.get('model'),dict),
                'checkpoint metadata incorrect '+str(seed))
    return ck

def source_preflight():
    src=ROOT/'code/scripts/learning/c26_train_v1.py'
    variant=ROOT/'code/scripts/learning/c31_v27_c26_train_v1.py'
    require(src.is_file() and sha(src)==SRC_SHA,'Historical trainer C26 differs from archive')
    require(variant.is_file() and sha(variant)==CLONE_SHA,'V27 clone differs from distributed version')
    # audit exact two-line diff: only output root and budget CLI acceptance
    code=src.read_text().replace('/ "results/learning/global_pinn/C26_B34_wcr08_v1_train"',
                                 '/ "results/learning/global_pinn/C31_V27_B34_7SEEDS_TRAIN_V1"').replace(
                                 'choices=[8, 9, 10, 11, 12, 13, 14, 15, 16]','choices=[34]')
    require(code==variant.read_text(),'V27 clone has additional non-protocol modifications')
    p=ROOT/'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv'
    require(p.is_file(),'Missing original 34 anchors')
    with p.open(newline='') as f:rows=list(csv.DictReader(f))
    require(len(rows)==34 and all(x.get('branch')=='B' for x in rows),'34-anchor set invalid')
    require((ROOT/'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json').is_file(),'Training weights config missing')
    require((ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv').is_file(),'C11 support missing')
    require((ROOT/'classical_ref/modal/C11/slices').is_dir(),'C11 modal source missing')
    m=jread(V19/'MANIFEST_V19.json')
    require(m.get('n_B')==2000 and m.get('total')==4000,'Wrong V19 test')
    for nm,key in [('TEST_B_2000.csv','test_sha256'),('MODES_B_2000.npz','modes_sha256')]:
        p=V19/nm
        require(p.is_file() and sha(p)==m['branch']['B'][key],'V19 B test/reference checksum mismatch')
    p=ROOT/'code/models/kh_growth_output_projection_v1.py'
    require(p.is_file() and sha(p)==PROJECTION_SHA,'B clipping projection changed')
    for rel,expected in [(
            'code/scripts/analysis/c31_pinn_direct_v20.py',V20_SHA),
            ('code/scripts/analysis/c31_onepoint_run_v2.py',ONEPOINT_SHA),
            ('code/scripts/analysis/c31_onepoint_common_v2.py',ONEPOINT_COMMON_SHA)]:
        require(sha(ROOT/rel)==expected, 'Frozen V20 inference source drift: '+rel)
    for seed in LEGACY:validate_status(seed,original=True)
    require(not (set(SEEDS)&set(LEGACY)) and len(set(SEEDS))==7,'Duplicate seeds')
    print('V27 PREFLIGHT PASS: trainer exact two edits, 34 anchors, V19 B SHA, projection and three original checkpoints')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    p.add_argument('--trained',type=int)
    args=p.parse_args()
    source_preflight()
    if args.trained is not None:
        ck=validate_status(args.trained)
        print('V27 TRAIN VALIDATED',args.trained,sha(ck))
