#!/usr/bin/env python3
"""V30 A42 same-seed CPU evaluation using frozen V20 inference/scoring semantics."""
from __future__ import annotations
import argparse,importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
SCRIPTS=ROOT/'code/scripts/analysis'
sys.path[:0]=[str(ROOT),str(ROOT/'code/src'),str(SCRIPTS)]
import c31_v30_policy as policy

def load_v20():
 path=SCRIPTS/'c31_pinn_direct_v20.py'
 spec=importlib.util.spec_from_file_location('c31_v20_readonly_for_v30',path)
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 return mod

def prepare(rep):
 policy.baseline()
 cp=policy.check_joint(rep)
 digest=policy.sha(cp)
 base=load_v20()
 base.OUT=policy.OUT/f'rep{rep:02d}'
 base.CHECKPOINTS['A']=cp
 base.EXPECTED_SHA['A']=digest
 def sources(branch):
  policy.require(branch=='A','A-only evaluation')
  manifest=policy.jread(policy.V19/'MANIFEST_V19.json')
  a=policy.V19/'TEST_A_2000.csv'
  m=policy.V19/'MODES_A_2000.npz'
  policy.require(policy.sha(a)==manifest['branch']['A']['test_sha256'],'V19 A TEST changed')
  policy.require(policy.sha(m)==manifest['branch']['A']['modes_sha256'],'V19 A mode changed')
  policy.require(policy.sha(cp)==digest,'repeat checkpoint changed')
  rows=base.readcsv(a)
  policy.require(len(rows)==2000 and [int(r['sample_id']) for r in rows]==list(range(2000)),
                 'V19 geometry or IDs changed')
  policy.require(all(x['branch']=='A' and x['reference_status']=='VALIDEE' for x in rows),
                 'V19 reference not certified')
  return rows,manifest,a,m
 def load_model(branch):
  policy.require(branch=='A','A only')
  import torch
  import c31_onepoint_run_v2 as core
  from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
  torch.set_num_threads(1)
  try:torch.set_num_interop_threads(1)
  except RuntimeError:pass
  ck=torch.load(cp,map_location='cpu',weights_only=False)
  policy.require(ck.get('seed')==12345 and ck.get('branch')=='A' and
          ck.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1',
          'repeat checkpoint model mismatch')
  model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.0,
                  M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).to(device='cpu',dtype=torch.float64)
  model.load_state_dict(ck['model'],strict=True)
  return core,model.eval()
 base.sources=sources
 base.pointwise_prediction=load_model
 return base,cp,digest

def run(rep):
 base,cp,digest=prepare(rep)
 out=base.OUT
 policy.require(not (out/'A').exists() and not (out/'scores').exists(),
                'repeat evaluation already exists or incomplete; refuse overwrite')
 base.run_branch('A')
 scores,runmeta=base.score_branch('A')
 folder=out/'scores';folder.mkdir(exist_ok=False,parents=True)
 path=folder/'POINTWISE_PINN_DIRECT_A_2000.csv'
 base.writecsv_new(path,scores)
 stat=base.summary_one('A',scores,runmeta)
 acc=stat['n_finite']==2000 and stat['spectral_relative_error']['mean']<.02 and stat['spectral_relative_error']['max']<.05 and stat['modal_phase_relative_l2']['mean']<.05 and stat['modal_phase_relative_l2']['max']<.07
 stat['scored_csv_sha256']=base.filehash(path)
 base.json_new(folder/'SUMMARY_V30.json',{
   'campaign':'C31_V30_A42_REPEATABILITY_V1','rep':rep,'seed':12345,
   'source':'V20 immutable inference and scoring',
   'reference':'V19 originally independent; diagnostic for fixed selected seed',
   'checkpoint_sha256':digest,'accepted':bool(acc),'metrics':stat})
 print('V30 EVAL PASS rep',rep,'accepted',acc,
       'spectral mean/max',stat['spectral_relative_error']['mean'],stat['spectral_relative_error']['max'],
       'modal mean/max',stat['modal_phase_relative_l2']['mean'],stat['modal_phase_relative_l2']['max'],flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--rep',type=int,choices=policy.REPS,required=True)
 ap.add_argument('--preflight',action='store_true')
 a=ap.parse_args()
 if a.preflight:prepare(a.rep);print('V30 EVAL PREFLIGHT PASS; no files modified')
 else:run(a.rep)
