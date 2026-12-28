#!/usr/bin/env python3
"""C31 V30: immutable A42 baseline/sensitivity freeze and 3 cold-start repeats.
No writes to V19, V20, V25, V28 or original learning directories.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
V19=ROOT/'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1'
V20=ROOT/'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1'
V25=ROOT/'results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1'
V28=ROOT/'results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1'
OUT=ROOT/'results/analysis/C31_V30_A42_REPEATABILITY_EVAL_V1'
TRAIN=ROOT/'results/learning/global_pinn/C31_V30_A42_REPEATABILITY_V1'
SNAP=OUT/'FREEZE_A42_THREE_SEEDS_V1.json'
A12345_SHA='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'
REPS=(1,2,3)

def require(ok,msg):
 if not ok:raise RuntimeError('V30 STOP: '+str(msg))
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def jread(path):
 p=Path(path);require(p.is_file(),'missing '+str(p))
 return json.loads(p.read_text())
def cp(seed):
 require(seed in (12345,23456,34567),'invalid frozen seed')
 if seed==12345:return ROOT/'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt'
 return ROOT/f'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/C30J42_joint_v1/A_N042_seed{seed}_steps2000_joint/checkpoint.pt'
def parent(rep,stage):
 require(rep in REPS and stage in ('c28','f0'),'invalid parent stage/rep')
 stage_dir=('C28S_relative_v1_train/A_N030_seed12345_steps10000_wrel0200' if stage=='c28'
            else 'C30F0_modehead_v1_train/A_N030_seed12345_steps2000_wrel0200_f0mode')
 return TRAIN/f'rep{rep:02d}'/stage_dir

def joint(rep,smoke=False):
 require(rep in REPS,'invalid rep')
 run='SMOKE_A_N042_seed12345_steps2_joint' if smoke else 'A_N042_seed12345_steps2000_joint'
 return TRAIN/f'rep{rep:02d}'/'C30J42_joint_v1'/run

def hashlist():
 rows=[]
 mandatory=[
   V19/'MANIFEST_V19.json', V19/'TEST_A_2000.csv',V19/'MODES_A_2000.npz',
   ROOT/'assets/anchors/C12d/C12D_ANCHORS_A_N030.csv',
   ROOT/'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv',
   ROOT/'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json',
   ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv',
   ROOT/'results/learning/global_pinn/C15_B08_15_campaign/C30J42_FINAL_A_ANCHOR_BUDGET.json',
   V20/'scores/SUMMARY_V20.json',V20/'scores/POINTWISE_PINN_DIRECT_A_2000.csv',
   V20/'A/PINN_MODES_A_2000.npz',
   V28/'REPORT_PAIRED_V28.json',
 ]
 for seed in (12345,23456,34567):
  checkpoint=cp(seed)
  mandatory.append(checkpoint)
  # Include corresponding training status/history when available.
  mandatory.extend(p for p in (checkpoint.parent/'status.json',checkpoint.parent/'history.json') if p.is_file())
  if seed in (23456,34567):
   base=V25/f'A_seed{seed}'
   mandatory.extend((base/'scores/POINTWISE_PINN_DIRECT_A_2000.csv',
                     base/'scores/SUMMARY_V25.json',base/'A/PINN_MODES_A_2000.npz'))
 for variant in ('V28_1_COLL','V28_2_ROBIN'):
  for seed in (23456,34567):
   checkpoint=ROOT/f'results/learning/global_pinn/C31_V28_A42_ABLATIONS_V1/{variant}/A_N042_seed{seed}_steps2000_joint/checkpoint.pt'
   summary=V28/f'{variant}/A_seed{seed}/scores/SUMMARY_V28.json'
   mandatory.extend((checkpoint,summary))
 # The original immutable trainer sources and physics/model helpers.
 historical=jread(ROOT/'code/scripts/analysis/c31_v28_historical_source_sha.json')
 for rel,want in historical.items():
  p=ROOT/rel
  require(p.is_file() and sha(p)==want,'historical source drift '+rel)
  mandatory.append(p)
 for rel in (
  'code/scripts/analysis/c31_pinn_direct_v20.py',
  'code/scripts/analysis/c30j42_common_v1.py',
  'code/models/global_kh_pinn_A_corefactor_spectral_v1.py',
  'code/models/global_kh_pinn.py',
  'code/scripts/analysis/c31_v28_historical_source_sha.json',
  'code/scripts/analysis/c31_v28_kit_sha.json'):
  mandatory.append(ROOT/rel)
 # Freeze concrete classical mode slices referenced by the 42 anchors.
 with (ROOT/'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv').open(newline='') as f:
  for row in csv.DictReader(f):
   if row['source']=='C11_historical':
    mandatory.append(ROOT/'classical_ref/modal/C11/slices'/row['modal_slice_file'])
   elif row['source']=='C30J42_new':
    mandatory.append(ROOT/row['modal_slice_file'])
   else:require(False,'unexpected anchor source')
 # Check selected baseline scientific claims on immutable V20 score.
 rows=list(csv.DictReader((V20/'scores/POINTWISE_PINN_DIRECT_A_2000.csv').open(newline='')))
 require(len(rows)==2000,'baseline scoring not 2000 points')
 e=[float(x['spectral_rel_error']) for x in rows]
 m=[float(x['modal_phase_rel_l2']) for x in rows]
 require(sum(e)/2000<.02 and max(e)<.05 and sum(m)/2000<.05 and max(m)<.07,
         'seed12345 no longer satisfies global A42 acceptance')
 manifest=jread(V19/'MANIFEST_V19.json')
 require(sha(V19/'TEST_A_2000.csv')==manifest['branch']['A']['test_sha256'],'V19 TEST A drift')
 require(sha(V19/'MODES_A_2000.npz')==manifest['branch']['A']['modes_sha256'],'V19 MODES A drift')
 require(sha(cp(12345))==A12345_SHA,'selected frozen checkpoint drift')
 for seed in (23456,34567):
  st=jread(cp(seed).parent/'status.json')
  require(st['checkpoint_sha256']==sha(cp(seed)),'V25 frozen checkpoint/status drift '+str(seed))
 paths=sorted({p.resolve() for p in mandatory})
 for path in paths:
  require(path.is_file(),'freeze source missing '+str(path))
  require(ROOT.resolve() in path.parents,'source outside project '+str(path))
 return {str(p.relative_to(ROOT.resolve())):sha(p) for p in paths}

def kitcheck():
 src=jread(ROOT/'code/scripts/analysis/c31_v30_kit_sha.json')
 for rel,want in src.items():
  require(sha(ROOT/rel)==want,'kit modified '+rel)
 # Exact source transformations (only I/O paths, repeat identifiers).
 originals=ROOT/'code/scripts'
 clones=ROOT/'code/scripts'
 base=(originals/'learning/c28s_train_relative_v1.py').read_text()
 expected=base.replace('import json\n','import json\nimport os\n',1).replace(
  '"results/learning/global_pinn/C28S_relative_v1_train"',
  'f"results/learning/global_pinn/C31_V30_A42_REPEATABILITY_V1/rep{int(os.environ[\'C31_V30_REP\']):02d}/C28S_relative_v1_train"')
 require((clones/'learning/c31_v30_c28s_train.py').read_text()==expected,'C28 scientific source differs')
 base=(originals/'learning/c30f0_train_modehead_v1.py').read_text()
 expected=base.replace('import json\n','import json\nimport os\n',1).replace(
  '"results/learning/global_pinn/C30F0_modehead_v1_train"',
  'f"results/learning/global_pinn/C31_V30_A42_REPEATABILITY_V1/rep{int(os.environ[\'C31_V30_REP\']):02d}/C30F0_modehead_v1_train"').replace(
  '"C28S_relative_v1_train"',
  'f"C31_V30_A42_REPEATABILITY_V1/rep{int(os.environ[\'C31_V30_REP\']):02d}/C28S_relative_v1_train"')
 require((clones/'learning/c31_v30_c30f0_train.py').read_text()==expected,'C30-F0 scientific source differs')
 base=(originals/'learning/c30j42_train_joint_v1.py').read_text()
 expected=base.replace('from c30j42_common_v1 import (','from c31_v30_common import (',1)
 require((clones/'learning/c31_v30_joint_train.py').read_text()==expected,'C30J42 scientific source differs')
 print('V30 KIT PASS: original trainers unchanged except output/parent routing',flush=True)

def baseline(create=False):
 kitcheck()
 files=hashlist()
 record={'campaign':'C31_V30_A42_FREEZE_REPEAT_V1','selected_seed':12345,
         'sensitivity_seeds':[23456,34567],
         'purpose':'A42 selected successful checkpoint + 2 fixed sensitivity runs; immutable V28 ablation diagnostics',
         'frozen_source_sha256':files,
         'note':'Integrity manifest only; not a physical backup. No source files altered.'}
 if SNAP.exists():
  require(jread(SNAP)==record,'frozen A42 sources have changed')
 elif create:
  OUT.mkdir(parents=True,exist_ok=True)
  with SNAP.open('x') as f:json.dump(record,f,indent=2,sort_keys=True);f.write('\n')
  print('V30 FROZEN A42 MANIFEST CREATED',SNAP,flush=True)
 else: print('V30 NOTE: manifest will be created on --freeze',flush=True)
 print('V30 A42 SOURCES VERIFIED',len(files),'files; selected 12345, sensitivity 23456/34567',flush=True)

def check_parent(rep,stage):
 import torch
 p=parent(rep,stage)
 ck=p/'checkpoint.pt';st=jread(p/'status.json')
 require(ck.is_file(),'missing new parent '+str(ck))
 require(st.get('status')=='PASS' and st.get('branch')=='A' and st.get('seed')==12345
         and st.get('anchor_budget')==30 and st.get('dtype')=='torch.float64'
         and st.get('numerical_failure') is None
         and st.get('requested_steps')==st.get('completed_steps')==(10000 if stage=='c28' else 2000)
         and abs(float(st.get('c28_relative_weight'))-.2)<1e-12,'bad new parent metadata '+str(p))
 record=torch.load(ck,map_location='cpu',weights_only=False)
 require(record.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1' and record.get('branch')=='A'
         and record.get('budget')==30 and record.get('seed')==12345
         and record.get('steps')==(10000 if stage=='c28' else 2000),'wrong new parent checkpoint')
 if stage=='f0':
  require(st.get('parent_checkpoint_sha256')==sha(check_parent(rep,'c28'))
          and st.get('trainable_module')=='mode_head' and st.get('trainable_parameters')==93282,
          'F0 is not derived from new same-repetition C28')
 print('V30 VERIFIED parent',stage,'rep',rep,'SHA',sha(ck),flush=True)
 return ck

def check_joint(rep,smoke=False):
 import torch
 f0=check_parent(rep,'f0')
 p=joint(rep,smoke);ck=p/'checkpoint.pt';st=jread(p/'status.json')
 require(ck.is_file(),'missing new joint '+str(ck))
 require(st.get('status')=='TRAIN_COMPLETED' and st.get('branch')=='A'
         and st.get('n_anchors')==42 and st.get('all_parameters_trainable') is True
         and st.get('steps')==(2 if smoke else 2000)
         and st.get('parent_sha256')==sha(f0)
         and st.get('checkpoint_sha256')==sha(ck),'new joint status mismatch')
 record=torch.load(ck,map_location='cpu',weights_only=False)
 require(record.get('branch')=='A' and record.get('budget')==42
         and record.get('seed')==12345 and record.get('steps')==(2 if smoke else 2000)
         and record.get('parent_sha256')==sha(f0) and record.get('trainable_groups')=={
          'encoder':67456,'spectral_head':29186,'mode_head':93282},
          'new joint metadata inconsistent')
 print('V30 VERIFIED joint',rep,'smoke',smoke,'SHA',sha(ck),flush=True)
 return ck

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 group=parser.add_mutually_exclusive_group(required=True)
 group.add_argument('--audit',action='store_true');group.add_argument('--freeze',action='store_true')
 group.add_argument('--verify',action='store_true');group.add_argument('--parent',choices=('c28','f0'))
 group.add_argument('--joint',action='store_true')
 parser.add_argument('--rep',type=int);parser.add_argument('--smoke',action='store_true')
 a=parser.parse_args()
 baseline(create=a.freeze)
 if a.verify: require(SNAP.is_file(),'freeze manifest missing')
 if a.parent:require(a.rep in REPS,'--rep required');check_parent(a.rep,a.parent)
 if a.joint:require(a.rep in REPS,'--rep required');check_joint(a.rep,a.smoke)
