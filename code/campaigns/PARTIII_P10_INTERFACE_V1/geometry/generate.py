#!/usr/bin/env python3
"""Geometry-only holdout, no model or classical labels loaded."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import Delaunay,cKDTree
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parent
BOUNDS={'A':((0.,.001),(1.9,1.998),20261216),'B':((0.,.001),(1.493,.999),20261217)}
MIN_DIST=.001
MAX_EDGE=.075
N=1200
POWER=17

def need(ok,msg):
 if not ok: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(newline='') as f:
  a=np.array([(float(r['Mach']),float(r['alpha'])) for r in csv.DictReader(f)],dtype=np.float64)
 need(a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all(),str(p))
 need(len(np.unique(a,axis=0))==len(a),'duplicates '+str(p));return a

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
 need(not out.exists(),'output exists');prov=json.loads((ROOT/'SOURCE_PROVENANCE.json').read_text());ex=read(ROOT/'EXCLUSION.csv');need(len(ex)==23865 and sha(ROOT/'EXCLUSION.csv')==prov['exclusion_sha256'],'exclusion provenance')
 rows=[];stats={};chosen=[]
 for b,(lo,hi,seed) in BOUNDS.items():
  lo=np.array(lo);hi=np.array(hi);scale=hi-lo;support=read(ROOT/f'C11_{b}_COORDINATES.csv');sp=prov['C11'][b];need(len(support)==sp['count'] and sha(ROOT/f'C11_{b}_COORDINATES.csv')==sp['export_sha256'],'support provenance')
  need(set(map(tuple,support))<=set(map(tuple,ex)),'support not excluded')
  su=(support-lo)/scale;mesh=Delaunay(su);tri=su[mesh.simplices];edge=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(axis=1);good=edge<=MAX_EDGE
  tree=cKDTree((ex-lo)/scale);u=qmc.Sobol(d=2,scramble=True,seed=seed).random_base2(POWER);simp=mesh.find_simplex(u);inside=simp>=0;inside[inside]=good[simp[inside]]
  dist=tree.query(u)[0];eligible=inside & (dist>=MIN_DIST);accepted=[]; rejected_mutual=0
  for i in np.flatnonzero(eligible):
   x=lo+scale*u[i]; # verify on serialized physical values, not the preimage
   v=(x-lo)/scale
   if chosen or accepted:
    other=np.array(chosen+[r[1] for r in accepted]);
    if np.min(np.linalg.norm((other-x)/scale,axis=1))<MIN_DIST:
     rejected_mutual+=1;continue
   accepted.append((int(i),x,float(tree.query(v)[0])));
   if len(accepted)==N:break
  need(len(accepted)==N,'not enough eligible Sobol points '+b)
  pts=np.array([r[1] for r in accepted]); vv=(pts-lo)/scale; distances=tree.query(vv)[0]; idx=mesh.find_simplex(vv)
  need(np.all(idx>=0) and np.all(good[idx]) and np.all(distances>=MIN_DIST),'geometry check '+b)
  for j,(i,x,d) in enumerate(accepted):rows.append({'sample_id':10000+(0 if b=='A' else 1200)+j,'branch':b,'role':'PRIMARY' if j<1000 else 'RESERVE','order':j,'sobol_index':i,'Mach':repr(float(x[0])),'alpha':repr(float(x[1])),'min_historical_distance':repr(d)})
  chosen.extend([r[1] for r in accepted]);stats[b]={'primary':1000,'reserve':200,'support_points':len(support),'triangles_retained':int(good.sum()),'triangles_total':len(good),'normalized_support_area':float(np.sum(np.abs(np.linalg.det(tri[good,1:]-tri[good,:1])))/2),'sobol_seed':seed,'sobol_last_index':accepted[-1][0],'rejected_mutual_before_completion':rejected_mutual,'min_historical_distance':float(distances.min()),'primary_mach_1_to_1_4':int(np.sum((pts[:1000,0]>=1)&(pts[:1000,0]<1.4))),'primary_alpha_le_0_1':int(np.sum(pts[:1000,1]<=.1)),'primary_mach_ge_1':int(np.sum(pts[:1000,0]>=1)),'bounds':[lo.tolist(),hi.tolist()]}
 need(len(set((r['Mach'],r['alpha']) for r in rows))==2400,'duplicate new points');out.mkdir(parents=True)
 for name,rr in [('ALL_COORDINATES.csv',rows),('PRIMARY.csv',[r for r in rows if r['role']=='PRIMARY']),('RESERVE.csv',[r for r in rows if r['role']=='RESERVE'])]:
  with (out/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rr)
 manifest={'status':'GEOMETRY_PRECOMMITTED_NO_SOLVE','input_sha256':{n:sha(ROOT/n) for n in ('EXCLUSION.csv','C11_A_COORDINATES.csv','C11_B_COORDINATES.csv','SOURCE_PROVENANCE.json','generate.py')},'artifacts':{n:sha(out/n) for n in ('ALL_COORDINATES.csv','PRIMARY.csv','RESERVE.csv')},'statistics':stats,'n_primary':2000,'n_reserve':400,'historical_min_normalized_distance':MIN_DIST,'new_point_separation':'at least 0.001 in current branch metric at acceptance, exact global uniqueness','support_rule':'Delaunay triangles on C11 coordinate-only branch support, maximum normalized edge 0.075; uniform scrambled Sobol rejection in supported area; not proof of instability','reserve_policy':'Separate fixed reserve cohort; no substitution for numerical failures or poor PINN scores in primary denominator.','numpy':np.__version__,'scipy':scipy.__version__,'python':sys.version,'no_model_or_solver_used':True,'limits':'Independent coordinates, not proof of total historical archive closure; not same sampling density as REF2000.'}
 (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n');print(json.dumps(manifest,indent=2));print('GEOMETRY_PRECOMMIT_PASS 2400')
if __name__=='__main__':main()
