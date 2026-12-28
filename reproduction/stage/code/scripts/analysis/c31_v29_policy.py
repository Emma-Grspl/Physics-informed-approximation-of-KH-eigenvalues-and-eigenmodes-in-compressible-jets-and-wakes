#!/usr/bin/env python3
"""V29: freeze ten B34 training runs+V19/V20/V25/V27, verify, and check three independent seed-34567 replays.
No writes to original code, runs or tests. Freeze is a hash-based snapshot in a NEW directory.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import c31_v27_policy as v27
import c31_v27_report as v27report

SEED=34567
REPS=(1,2,3)
TRAIN=ROOT/'results/learning/global_pinn/C31_V29_B34_REPEAT34567_V1'
EVAL=ROOT/'results/analysis/C31_V29_B34_REPEATABILITY_V1'
V19=v27.V19
V20=v27.V20
V25=v27.V25
FREEZE=EVAL/'FREEZE_B34_TEN_SEEDS_V1.json'
BASE_SHA=v27.LEGACY[SEED]
SNAP_VERSION='C31_V29_B34_FREEZE_REPEAT_V1'


def require(cond,msg):
    if not cond:raise RuntimeError('V29 STOP: '+msg)

def sha(path):return v27.sha(path)

def jread(path):return v27.jread(path)

def seed_ck(seed):return v27.cpath(seed,original=seed in v27.LEGACY)

def rep_dir(rep):
    require(rep in REPS,'replicate must be 1, 2, or 3')
    return TRAIN/f'rep{rep:02d}'/f'B_N034_seed{SEED}_steps10000'

def rep_ck(rep):return rep_dir(rep)/'checkpoint.pt'

def original_score(seed):return v27report.score_path(seed)

def all_source_files():
    """One exact path per B34 dependency, plus all files in ten training/evaluation runs."""
    paths=set()
    for rel in (
      'code/scripts/learning/c26_train_v1.py',
      'code/scripts/learning/c31_v27_c26_train_v1.py',
      'code/models/global_kh_pinn.py',
      'code/models/kh_growth_output_projection_v1.py',
      'code/scripts/analysis/c31_onepoint_common_v2.py',
      'code/scripts/analysis/c31_onepoint_run_v2.py',
      'code/scripts/analysis/c31_pinn_direct_v20.py',
      'code/scripts/analysis/c31_v27_eval.py',
      'code/scripts/analysis/c31_v27_policy.py',
      'code/scripts/analysis/c31_v27_report.py',
      'code/scripts/hpc/C31_V27_B_TRAIN.slurm',
      'code/scripts/hpc/C31_V27_B_EVAL.slurm',
      'code/scripts/hpc/C31_V27_B_REPORT.slurm',
      'submit_c31_v27.sh',
      'results/learning/global_pinn/FINAL_AB_B_PROJECTION_V1/C26B_PROJECTED_OUTPUT_FREEZE_V1.json',
      'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv',
      'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json',
      'classical_ref/spectral/C11/reference_jet_all_full.csv',
      'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1/MANIFEST_V19.json',
      'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1/TEST_B_2000.csv',
      'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1/MODES_B_2000.npz',
      'results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/TEN_SEEDS_SUMMARY_V27.json',
      'results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/TEN_SEEDS_SUMMARY_V27.csv',
      'results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/TEN_SEEDS_WORST_POINTS_V27.csv',
      'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1/scores/SUMMARY_V20.json',
      'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1/scores/POINTWISE_PINN_DIRECT_B_2000.csv',
    ):
        paths.add(ROOT/rel)
    # Modal source files actually used by the B34 34-anchor training, not unrelated C11 files.
    anchors=ROOT/'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv'
    require(anchors.is_file(),'missing B34 anchors')
    with anchors.open(newline='') as f:records=list(csv.DictReader(f))
    require(len(records)==34,'B34 anchor count must be 34')
    for a in records:
        rel=Path(a['modal_slice_file'])
        require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe modal file path')
        paths.add(ROOT/'classical_ref/modal/C11/slices'/rel)
    for seed in sorted(set(v27.LEGACY)|set(v27.SEEDS)):
        d=seed_ck(seed).parent
        require(d.is_dir(),'missing training directory '+str(d))
        paths.update(x for x in d.rglob('*') if x.is_file())
        # Only B-specific evaluation folders, none of the A42 outputs.
        if seed==34567:
            eval_dir=v27.V20/'B'
        elif seed in (12345,23456):
            eval_dir=v27.V25/f'B_seed{seed}'
        else:
            eval_dir=v27.EVAL/f'B_seed{seed}'
        require(eval_dir.is_dir(),'missing B evaluation '+str(eval_dir))
        paths.update(x for x in eval_dir.rglob('*') if x.is_file())
        paths.add(v27report.score_path(seed))
        paths.add(v27report.summary_path(seed))
    return sorted(paths,key=lambda p:str(p.relative_to(ROOT)))

def audit_ten():
    v27.source_preflight()
    for seed in v27.SEEDS: v27.validate_status(seed)
    d=jread(v27.EVAL/'TEN_SEEDS_SUMMARY_V27.json')
    require(d['n_seeds']==10 and d['accepted_seeds']==4 and
            len(d['seeds'])==10 and {r['seed'] for r in d['seeds']}==set(v27.LEGACY)|set(v27.SEEDS),
            'V27 final ten-seed summary inconsistent')
    for row in d['seeds']:
        require(row['checkpoint_sha256']==sha(seed_ck(row['seed'])),
                'V27 checkpoint SHA discrepancy '+str(row['seed']))
    print('V29 TEN-SEED AUDIT PASS: 10 checkpoints, 10 training statuses, B V19, V27 4/10')

def make_snapshot():
    audit_ten()
    require(not FREEZE.exists(),'freeze already exists; use --verify, never overwrite')
    files=all_source_files()
    result={}
    for path in files:
        require(path.is_file(),'missing freeze source '+str(path))
        result[str(path.relative_to(ROOT))]={'sha256':sha(path),'size':path.stat().st_size}
    summary=jread(v27.EVAL/'TEN_SEEDS_SUMMARY_V27.json')
    ckpts={str(seed):sha(seed_ck(seed)) for seed in sorted(set(v27.LEGACY)|set(v27.SEEDS))}
    manifest={
      'campaign':SNAP_VERSION,'snapshot_created_utc':datetime.now(timezone.utc).isoformat(),
      'kind':'cryptographic-frozen-reference-no-source-mutation',
      'selection':'B34 historical selected seed 34567; ten-seed sensitivity campaign',
      'baseline_test':'C31 V19 B2000',
      'n_seeds':10,'accepted_seeds':summary['accepted_seeds'],
      'trained_checkpoints_sha256':ckpts,
      'file_count':len(result),'files':result,
      'note':'Freeze recorded by SHA256, not by filesystem write permissions. Any drift is a fatal error. New replays must be trained from scratch, never from these checkpoints.'
    }
    EVAL.mkdir(parents=True,exist_ok=True)
    with FREEZE.open('x') as f:json.dump(manifest,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print('V29 FREEZE WRITTEN',FREEZE,'files',len(result),'manifest_sha256',sha(FREEZE))
    verify_snapshot()

def verify_snapshot():
    require(FREEZE.is_file(),'freeze does not exist; run --freeze first')
    snap=jread(FREEZE)
    require(snap['campaign']==SNAP_VERSION and snap['n_seeds']==10 and snap['accepted_seeds']==4,'freeze metadata mismatch')
    for rel,meta in snap['files'].items():
        target=ROOT/rel
        require(target.is_file() and sha(target)==meta['sha256'] and target.stat().st_size==meta['size'],
                'frozen source modified or missing: '+rel)
    require(len(snap['files'])==snap['file_count'],'freeze file count inconsistent')
    for seed,expected in snap['trained_checkpoints_sha256'].items():
        require(sha(seed_ck(int(seed)))==expected,'baseline checkpoint changed seed '+seed)
    print('V29 FROZEN TEN-SEED DATA VERIFIED:',snap['file_count'],'files unchanged')

def trainer_diff():
    old=(ROOT/'code/scripts/learning/c31_v27_c26_train_v1.py').read_text()
    expected=old.replace('from pathlib import Path\n','from pathlib import Path\nimport os\n',1)
    a='    / "results/learning/global_pinn/C31_V27_B34_7SEEDS_TRAIN_V1"\n'
    b=('    / "results/learning/global_pinn/C31_V29_B34_REPEAT34567_V1"\n'
       '    / f"rep{int(os.environ[\'C31_V29_REP\']):02d}"\n')
    require(expected.count(a)==1,'source run output pattern changed')
    expected=expected.replace(a,b,1)
    actual=(ROOT/'code/scripts/learning/c31_v29_c26_repeat_train.py').read_text()
    require(actual==expected,'V29 trainer differs beyond os import and destination path')
    print('V29 TRAINER VERIFIED: identical C26 model, weights, data, 10k steps and RNG; new output root only')

def validate_rep(rep):
    require(rep in REPS,'bad replicate index')
    from torch import load
    d=rep_dir(rep);ck=rep_ck(rep)
    require(d.is_dir() and ck.is_file(),'missing replicate training run '+str(d))
    s=jread(d/'status.json')
    require(s.get('status')=='PASS' and s.get('branch')=='B' and
            s.get('seed')==SEED and s.get('anchor_budget')==34 and
            s.get('requested_steps')==s.get('completed_steps')==10000 and
            s.get('dtype')=='torch.float64' and s.get('weights')==v27.EXPECTED_WEIGHTS and
            s.get('learning_rate_schedule')==v27.EXPECTED_LR and s.get('numerical_failure') is None,
            f'replicate {rep} training invalid')
    history=d/'history.csv'
    require(history.is_file(),'missing replicate history')
    content=load(ck,map_location='cpu',weights_only=False)
    require(content.get('seed')==SEED and content.get('branch')=='B' and
            content.get('steps')==10000 and content.get('budget')==34 and
            content.get('weights')==v27.EXPECTED_WEIGHTS and isinstance(content.get('model'),dict),
            'replicate checkpoint metadata invalid')
    print('V29 TRAINED REP',rep,'SHA',sha(ck))
    return ck

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',action='store_true')
    g.add_argument('--verify',action='store_true')
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--trained-rep',type=int)
    args=p.parse_args()
    if args.freeze:make_snapshot();return
    verify_snapshot();trainer_diff()
    if args.trained_rep is not None:validate_rep(args.trained_rep)
    elif args.preflight:
        require(not any(rep_dir(rep).exists() for rep in REPS),'one or more repeat directories already exist')
        require(not any((EVAL/f'B_seed34567_rep{rep:02d}').exists() for rep in REPS),'repeat evaluation directory already exists')
        print('V29 REPEAT PREFLIGHT PASS: three empty replicate destinations')

if __name__=='__main__': main()
