#!/usr/bin/env python3
"""C31 V30: tensor and science-grade repeated-seed A42 model comparisons."""
from __future__ import annotations
import argparse,csv,json,math,hashlib
from pathlib import Path
import numpy as np
import c31_v30_policy as p

def state(ck):
 import torch
 c=torch.load(ck,map_location='cpu',weights_only=False)
 return c['model']

def state_compare(a,b):
 import torch
 p.require(set(a)==set(b),'model tensor-key mismatch')
 exact=True;maxabs=0.;maxrelative=0.;n=0
 for key in sorted(a):
  x=a[key].detach().cpu();y=b[key].detach().cpu()
  p.require(x.shape==y.shape and x.dtype==y.dtype,'model param mismatch '+key)
  n+=x.numel()
  equal=torch.equal(x,y)
  exact &= equal
  if x.is_floating_point():
   d=(x-y).abs().to(torch.float64)
   ma=float(d.max()) if d.numel() else 0.
   scale=max(1.,float(x.abs().max()) if x.numel() else 0.)
   maxabs=max(maxabs,ma);maxrelative=max(maxrelative,ma/scale)
  else:p.require(equal,'nonfloating tensor altered '+key)
 return {'bitwise_equal_tensors':bool(exact),'max_abs_tensor_difference':maxabs,
         'max_scaled_tensor_difference':maxrelative,'n_tensor_values':n,'n_tensors':len(a)}

def scores(path):
 p.require(path.is_file(),'missing score '+str(path))
 with path.open(newline='') as f:rows=list(csv.DictReader(f))
 p.require(len(rows)==2000 and [int(r['sample_id']) for r in rows]==list(range(2000)),
           'score samples mismatch')
 return rows

def score_compare(a,b):
 for key in ('sample_id','branch','Mach','alpha','cr_ref','ci_ref'):
  p.require(all(r[key]==q[key] for r,q in zip(a,b)),'TEST mismatch field '+key)
 keys=('cr_pred','ci_pred','spectral_rel_error','modal_phase_rel_l2','modal_shape_rel_l2')
 out={};exact=True
 for key in keys:
  x=np.array([float(r[key]) for r in a],dtype=float)
  y=np.array([float(r[key]) for r in b],dtype=float)
  p.require(np.isfinite(x).all() and np.isfinite(y).all(),'non-finite predictions')
  out['max_abs_delta_'+key]=float(np.max(np.abs(x-y)))
  exact &= np.array_equal(x,y)
 out['bitwise_equal_scored_numeric']=bool(exact)
 return out

def mode_compare(a_path,b_path):
 with np.load(a_path,allow_pickle=False) as f, np.load(b_path,allow_pickle=False) as g:
  p.require(np.array_equal(f['sample_id'],g['sample_id']) and
       np.array_equal(f['y'],g['y']),'prediction mode grids differ')
  diff=max(float(np.max(np.abs(f['p_real']-g['p_real']))),
           float(np.max(np.abs(f['p_imag']-g['p_imag']))))
  exact=np.array_equal(f['p_real'],g['p_real']) and np.array_equal(f['p_imag'],g['p_imag'])
 return {'bitwise_equal_mode_arrays':bool(exact),'max_abs_modal_component_difference':diff}

def compare():
 p.baseline()
 p.require(p.SNAP.exists(),'freeze missing')
 a_ck=p.cp(12345)
 old=state(a_ck)
 original_scores=scores(p.V20/'scores/POINTWISE_PINN_DIRECT_A_2000.csv')
 a_modes=p.V20/'A/PINN_MODES_A_2000.npz'
 result=[]
 for rep in p.REPS:
  ck=p.check_joint(rep)
  folder=p.OUT/f'rep{rep:02d}'
  sc=folder/'scores/POINTWISE_PINN_DIRECT_A_2000.csv'
  stat=p.jread(folder/'scores/SUMMARY_V30.json')
  p.require(stat.get('rep')==rep and stat.get('seed')==12345 and
      stat.get('checkpoint_sha256')==p.sha(ck) and
      stat['metrics']['scored_csv_sha256']==p.sha(sc),'repeat score metadata invalid')
  rec={'rep':rep,'checkpoint_sha256':p.sha(ck),'accepted':stat['accepted'],
       'metrics':{
       'spectral_mean':stat['metrics']['spectral_relative_error']['mean'],
       'spectral_max':stat['metrics']['spectral_relative_error']['max'],
       'modal_mean':stat['metrics']['modal_phase_relative_l2']['mean'],
       'modal_max':stat['metrics']['modal_phase_relative_l2']['max']},
       'tensor':state_compare(old,state(ck)),
       'score':score_compare(original_scores,scores(sc)),
       'mode':mode_compare(a_modes,folder/'A/PINN_MODES_A_2000.npz')}
  result.append(rec)
  print('REPEAT',rep,'PASS',rec['accepted'],'TENSORS_BITWISE',rec['tensor']['bitwise_equal_tensors'],
        'MODES_BITWISE',rec['mode']['bitwise_equal_mode_arrays'],
        'SPECTRAL',rec['metrics']['spectral_mean'],rec['metrics']['spectral_max'],
        'MODAL',rec['metrics']['modal_mean'],rec['metrics']['modal_max'],flush=True)
 import torch
 pairwise=[]
 for i in range(len(result)):
  for j in range(i+1,len(result)):
   cp_i=p.joint(result[i]['rep'])/'checkpoint.pt';cp_j=p.joint(result[j]['rep'])/'checkpoint.pt'
   pairwise.append({'reps':[result[i]['rep'],result[j]['rep']],
                    'tensor':state_compare(state(cp_i),state(cp_j))})
 report={'campaign':'C31_V30_A42_REPEATABILITY_V1','selected_seed':12345,
         'frozen_baseline_checkpoint_sha256':p.sha(a_ck),
         'frozen_manifest_sha256':p.sha(p.SNAP),
         'original_model_global_acceptance':True,'n_repeats':3,
         'n_accepted_repeats':sum(r['accepted'] for r in result),
         'exact_checkpoint_file_sha_is_not_expected_to_match_due_to_metadata_and_paths':True,
         'environment':'same requested Jean-Zay PyTorch module; GPU model and CUDA info in job stdout',
         'fixed_TEST_V19':'REPEATED-EVALUATION diagnostic; not a new blind generalization claim',
         'repeats':result,'pairwise_tensor_comparison':pairwise}
 return report

if __name__=='__main__':
 parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
 group.add_argument('--preflight',action='store_true');group.add_argument('--write',action='store_true')
 args=parser.parse_args()
 report=compare()
 if args.preflight:print('V30 REPORT PREFLIGHT PASS, NO WRITES')
 else:
  output=p.OUT/'A42_SEED12345_REPEATABILITY_V30.json'
  p.require(not output.exists(),'refusing to overwrite '+str(output))
  with output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False,sort_keys=True);f.write('\n')
  print('V30 FINAL REPORT',output,flush=True)
