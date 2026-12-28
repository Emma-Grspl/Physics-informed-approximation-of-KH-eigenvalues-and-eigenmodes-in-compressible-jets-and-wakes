#!/usr/bin/env python3
"""C31 V31: precommitted geometrically new final TEST; classical reference blind to PINN.

This script NEVER modifies original datasets/checkpoints. Only its own new V31 directory.
Canonical source coordinates are sampled from C11 geometry (NO eigenvalues read during prepare).
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/analysis/C31_V31_FINAL_INDEPENDENT_V1'
INDEX=ROOT/'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv'
V19=ROOT/'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1'
CHECKPOINTS={
 'A':ROOT/'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt',
 'B':ROOT/'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt',
}
SHA={'A':'d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa',
     'B':'b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509'}
RNG_SEED=2026111101
REGIONS=('low_alpha','high_alpha','subsonic','supersonic')
N_PER_REGION=500

def require(cond,msg):
 if not bool(cond):raise RuntimeError(msg)
def hashfile(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def jwrite_new(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def readcsv(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def select_region(q):
 m,a=q
 if a<=0.1:return 'low_alpha'
 if a>=0.6:return 'high_alpha'
 if m<1.0:return 'subsonic'
 return 'supersonic'
def preflight():
 for path in [INDEX,V19/'MANIFEST_V19.json',V19/'TEST_A_2000.csv',V19/'TEST_B_2000.csv']:
  require(path.is_file(),f'Missing source: {path}')
 for b,p in CHECKPOINTS.items():
  require(p.is_file() and hashfile(p)==SHA[b],f'Frozen checkpoint changed: {b}')
 for p in [ROOT/'code/scripts/analysis/c31_onepoint_run_v2.py',ROOT/'code/src/classical_solver/riccati_shooting.py', ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv']:
  require(p.is_file(),f'Missing validated source: {p}')
 print('V31 PREFLIGHT PASS: baseline SHA, C11 reference modules, V19, no writes')
def check_geo():
 p=BASE/'GEOMETRY_V31_4000.csv';m=BASE/'PRECOMMIT_V31.json'
 require(p.is_file() and m.is_file(),'Generate geometry first')
 doc=json.loads(m.read_text());require(doc['geometry_sha256']==hashfile(p),'V31 geometry changed')
 require(doc['C11_geometry_index_sha256']==hashfile(INDEX),'C11 source geometry changed')
 require(doc['baseline_checkpoint_sha256']==SHA,'Baseline identity changed')
 x=readcsv(p);require(len(x)==4000,'Expected 4000 points')
 require([int(z['sample_id']) for z in x]==list(range(4000)),'IDs incorrect')
 for b in 'AB':
  q=[z for z in x if z['branch']==b]
  require(len(q)==2000,'Wrong branch count')
  require(all(sum(z['region']==rg for z in q)==500 for rg in REGIONS),'Wrong region counts')
 print('V31 GEOMETRY VERIFIED:',doc['geometry_sha256'][:16],'4000 points, 8 strata')
 return x,doc

def prepare():
 preflight()
 require(not BASE.exists(),'V31 exists: refusing to overwrite/replace existing geometry')
 from scipy.spatial import cKDTree
 index=readcsv(INDEX)
 require({'branch','Mach','alpha'}.issubset(index[0]),'Unknown C11 geometry columns')
 samples={b:np.array([(float(r['Mach']),float(r['alpha'])) for r in index if r['branch']==b],float) for b in 'AB'}
 held={b:np.array([(float(r['Mach']),float(r['alpha'])) for r in readcsv(V19/f'TEST_{b}_2000.csv')],float) for b in 'AB'}
 require(all(len(samples[b])>500 and len(held[b])==2000 for b in 'AB'),'Missing source coverage')
 rng=np.random.default_rng(RNG_SEED)
 output=[];id_=0;bounds={'A':(0.,1.9,0.001,1.998),'B':(0.,1.49,0.001,0.998)}
 for b in 'AB':
  source=samples[b];prior=held[b];tree=cKDTree(source);hold=cKDTree(prior)
  byregion={rg:source[[select_region(z)==rg for z in source]] for rg in REGIONS}
  require(all(len(z)>0 for z in byregion.values()),f'C11 coverage missing region {b}')
  counts={r:0 for r in REGIONS}; used=set(); attempts=0
  while min(counts.values())<N_PER_REGION:
   rg=next(r for r in REGIONS if counts[r]<N_PER_REGION)
   parent=byregion[rg][int(rng.integers(len(byregion[rg])))]
   scale=float(rng.uniform(.0015,.0065))
   direction=rng.uniform(0,2*np.pi)
   x=float(parent[0]+scale*np.cos(direction));a=float(parent[1]+scale*np.sin(direction))
   attempts+=1
   require(attempts<2000000,f'Failed to construct {b} region {rg}')
   lm,hm,la,ha=bounds[b]
   if not(lm<x<hm and la<a<ha):continue
   if select_region((x,a))!=rg:continue
   # Distinct from both historical C11 geometry and V19 TEST, not based on any reference outputs.
   if tree.query((x,a))[0]<0.0003 or hold.query((x,a))[0]<0.0003:continue
   key=(round(x,10),round(a,10))
   if key in used:continue
   used.add(key)
   output.append({'sample_id':id_,'branch':b,'region':rg,'Mach':f'{x:.10f}','alpha':f'{a:.10f}'})
   counts[rg]+=1;id_+=1
 require(id_==4000,'Generated point count mismatch')
 # Sort by branch and region, preserve sample ids assigned during generation.
 BASE.mkdir(parents=True,exist_ok=False)
 f=BASE/'GEOMETRY_V31_4000.csv'
 with f.open('x',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
 jwrite_new(BASE/'PRECOMMIT_V31.json',{
  'campaign':'C31_V31_FINAL_INDEPENDENT_V1','seed':RNG_SEED,'n':4000,
  'per_branch':2000,'per_region_per_branch':500,'geometry_sha256':hashfile(f),
  'C11_geometry_index_sha256':hashfile(INDEX),
  'V19_geometry_inputs_sha256':{b:hashfile(V19/f'TEST_{b}_2000.csv') for b in 'AB'},
  'baseline_checkpoint_sha256':SHA,'method':'C11-coordinate-only stratified offgrid perturbations; all predictions and classical eigenvalues were inaccessible at generation; 0.0003 minimum separation from C11 and V19 geometry',
  'final_test_intent':'NEVER use for training, new model selection, anchor tuning, or tuning thresholds',
  'classical_certification_policy':'Do not substitute points that fail certification; report all 4000',
  'limitations':'Fresh coordinates but region support conditioned on historical classical C11 and V19 geometry; does not establish independence from unenumerated files.'})
 check_geo();print('V31 PRECOMMITTED',BASE)

def infer(branch,reps):
 preflight();rows,manifest=check_geo()
 dest=BASE/f'PINN_BLIND_{branch}'
 require(not dest.exists(),'Output exists: refusing overwrite '+str(dest))
 import torch
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'));sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
 import c31_onepoint_run_v2 as core
 torch.set_num_threads(1)
 model=core.load_model(branch,12345 if branch=='A' else 34567).eval()
 require(next(model.parameters()).dtype==torch.float64,'Expected CPU float64')
 points=[r for r in rows if r['branch']==branch];pr=[];pi=[];out=[]
 for ix,r in enumerate(points):
  core.MACH=float(r['Mach']);core.ALPHA=float(r['alpha'])
  for _ in range(3):core.predict_full(model,branch)
  ts=[];tf=[]
  for _ in range(reps):
   t=time.perf_counter_ns();core.predict_spectrum(model,branch);ts.append((time.perf_counter_ns()-t)/1e6)
   t=time.perf_counter_ns();cr,ci,p=core.predict_full(model,branch);tf.append((time.perf_counter_ns()-t)/1e6)
  cr,ci,ci_raw=core.predict_spectrum(model,branch,return_raw=True)
  z=np.asarray(p,dtype=np.complex128)
  require(z.shape==(376,) and np.isfinite(z).all(),'Bad PINN modes')
  pr.append(z.real);pi.append(z.imag)
  out.append({'sample_id':r['sample_id'],'branch':branch,'Mach':r['Mach'],'alpha':r['alpha'],
              'cr_pred':repr(cr),'ci_pred':repr(ci),'ci_raw':repr(ci_raw),
              'spec_p50_ms':repr(float(np.median(ts))),'spec_p95_ms':repr(float(np.quantile(ts,.95))),
              'full_p50_ms':repr(float(np.median(tf))),'full_p95_ms':repr(float(np.quantile(tf,.95)))})
  if (ix+1)%200==0:print('V31_BLIND',branch,ix+1,'/2000',flush=True)
 dest.mkdir(parents=False,exist_ok=False)
 with (dest/f'PINN_PREDICTIONS_{branch}_2000.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 np.savez_compressed(dest/f'PINN_MODES_{branch}_2000.npz',sample_id=np.array([int(r['sample_id']) for r in points]),y=np.asarray(core.Y),p_real=np.asarray(pr),p_imag=np.asarray(pi))
 jwrite_new(dest/'RUN.json',{'branch':branch,'n':len(out),'reps':reps,
                            'checkpoints':SHA,'geometry_sha256':manifest['geometry_sha256'],
                            'predictions_sha256':hashfile(dest/f'PINN_PREDICTIONS_{branch}_2000.csv'),
                            'modes_sha256':hashfile(dest/f'PINN_MODES_{branch}_2000.npz'),
                            'contains_classical_reference':False})
 print('V31 PINN BLIND COMPLETE',branch,flush=True)

def status():
 preflight();x,m=check_geo()
 for b in 'AB':
  d=BASE/f'PINN_BLIND_{b}'
  print('PINN',b,'COMPLETE' if (d/'RUN.json').is_file() else 'PENDING')
 for s in ['CLASSICAL_REFERENCE','FINAL_SCORE']:
  print(s,'PENDING; new classical QC reference is a separately controlled stage')

if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--preflight',action='store_true');g.add_argument('--prepare',action='store_true')
 g.add_argument('--infer',choices=['A','B']);g.add_argument('--status',action='store_true')
 p.add_argument('--reps',type=int,default=50)
 a=p.parse_args()
 try:
  if a.preflight:preflight()
  elif a.prepare:prepare()
  elif a.infer:require(a.reps==50,'Frozen protocol: 50 repetitions');infer(a.infer,a.reps)
  else:status()
 except Exception as exc:
  print('V31 STOP',repr(exc),file=sys.stderr);raise SystemExit(2)
