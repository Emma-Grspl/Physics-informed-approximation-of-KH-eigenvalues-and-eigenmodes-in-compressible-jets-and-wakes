#!/usr/bin/env python3
"""Evaluation-only A42 V2: original 76 references plus 4 alpha-continuation references."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from a42test_common_v1 import (RUN,CHECKPOINT,EXPECTED_CK,CLASSICAL,OUT,C11_INDEX,
 table,frozen,disjoint,sha,require,atomic_json_new)
from a42test_rescue_common_v2 import RESCUE_CLASSICAL, RESCUE_OUT, ref_mode_path
CLASSICAL = RESCUE_CLASSICAL
OUT = RESCUE_OUT
from code.scripts.analysis.c30j42_common_v1 import get_model

DTYPE=torch.float64
HISTORICAL=[3489,3511,3532,3533]

def metrics(ref,pred):
 ref=np.asarray(ref,np.complex128);pred=np.asarray(pred,np.complex128)
 nr=np.linalg.norm(ref);npred=np.linalg.norm(pred)
 require(nr>1e-12 and npred>1e-12,'Degenerate pressure mode')
 v=np.vdot(ref,pred)
 phase=np.exp(-1j*np.angle(v))
 coeff=np.vdot(pred,ref)/np.vdot(pred,pred)
 return {'phase_only':float(np.linalg.norm(phase*pred-ref)/nr),
  'optimal_complex_scale':float(np.linalg.norm(coeff*pred-ref)/nr),
  'gauge_direct':float(np.linalg.norm(pred-ref)/nr),
  'overlap':float(abs(v)/(nr*npred)),
  'gauge_abs_error':float(abs(pred[25]-1))} # y>=0 grid .04 => y=1 at index 25

def prediction(model,device,M,a,y):
 with torch.no_grad():
  yy=torch.as_tensor(np.asarray(y)[:,None],dtype=DTYPE,device=device)
  mm=torch.full((len(y),1),float(M),dtype=DTYPE,device=device)
  aa=torch.full((len(y),1),float(a),dtype=DTYPE,device=device)
  out=model(mm,aa,yy)
  pred=out['pr'].reshape(-1).detach().cpu().numpy()+1j*out['pi'].reshape(-1).detach().cpu().numpy()
  cr,ci=model.eigenvalue(mm[:1],aa[:1])
 return float(cr.item()),float(ci.item()),pred

def reference(p,i,M,a):
 with np.load(p,allow_pickle=False) as z:
  require(int(z['test_id'])==i and abs(float(z['Mach'])-M)<1e-10 and abs(float(z['alpha'])-a)<1e-10,'Reference coordinates mismatch')
  y=z['y'].astype(float);P=z['p_real']+1j*z['p_imag'];cr=float(z['cr']);ci=float(z['ci'])
 require(len(y)==751 and len(P)==751 and np.max(abs(y-np.linspace(-15,15,751)))<1e-10,'Bad classical grid')
 require(np.isfinite(P).all() and abs(P[400])>1e-10,'Bad pressure gauge')
 return cr,ci,y[y>=0],P[y>=0]/P[400]

def calibrate(model,device):
 """Use ONLY historical A42 rows; never use held-out test errors to choose metrics."""
 a=pd.read_csv(RUN/'audit/pointwise_full.csv')
 idx=pd.read_csv(C11_INDEX);idx=idx[idx.branch=='A']
 diff={name:[] for name in ('phase_only','optimal_complex_scale','gauge_direct')};records=[]
 for gid in HISTORICAL:
  r=a[a.global_index==gid];q=idx[idx.global_index==gid]
  require(len(r)==1 and len(q)==1,f'Missing history/reference index {gid}')
  r=r.iloc[0];q=q.iloc[0]
  require(abs(r.Mach-q.Mach)<1e-10 and abs(r.alpha-q.alpha)<1e-10,'Historical coordinate mismatch')
  p=ROOT/'classical_ref/modal/C11/slices'/str(q.slice_file)
  require(p.exists(),'Missing C11 calibration mode '+str(p))
  with np.load(p,allow_pickle=False) as z:
   ids=np.atleast_1d(z['global_index']).astype(int)
   where=np.flatnonzero(ids==gid);require(len(where)==1,'Ambiguous original C11 index')
   k=int(where[0]);y=z['y'].astype(float)
   P=np.atleast_2d(z['p_real'])[k]+1j*np.atleast_2d(z['p_imag'])[k]
  require(np.max(abs(y-np.linspace(-15,15,751)))<1e-10 and abs(P[400])>1e-10,'Calibration reference invalid')
  _,_,pred=prediction(model,device,r.Mach,r.alpha,y[y>=0])
  met=metrics(P[y>=0]/P[400],pred)
  for name in diff:diff[name].append(abs(met[name]-float(r.p_rel_l2)))
  records.append({'global_index':gid,'historical_p_rel_l2':float(r.p_rel_l2),**met})
 worst={name:float(max(values)) for name,values in diff.items()}
 selected=min(worst,key=worst.get)
 require(worst[selected]<5e-4,
  'Modal metrics do not reproduce historical C13g A42 within 0.05 percentage points: '+repr(worst))
 return {'status':'CALIBRATED','metric':selected,'max_discrepancy_abs':worst[selected],
  'tested_metric_discrepancies':worst,'historical_points':records,
  'tolerance_abs':5e-4}

def main():
 d=table();f,pre=frozen();disjoint(d)
 audit=json.loads((CLASSICAL/'audit.json').read_text());require(audit['status']=='ALL_80_CLASSICAL_PASS','QC not complete')
 require(len(audit['points'])==80,'QC expected 80')
 require(not (OUT/'pointwise.csv').exists(),'Evaluation already exists; refusing overwrite')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 require(device.type=='cuda','Run A42 evaluation on GPU allocation')
 model,ck=get_model(device,CHECKPOINT);model.eval()
 require(ck.get('branch')=='A' and ck.get('budget')==42 and ck.get('steps')==2000,'Wrong A42 checkpoint')
 cal=calibrate(model,device)  # before seeing new test predictions
 require(sha(CHECKPOINT)==EXPECTED_CK,'Checkpoint changed before evaluation')
 rows=[]
 for row in d.itertuples(index=False):
  i=int(row.test_id);npz=ref_mode_path(i)
  cr_ref,ci_ref,y,ref=reference(npz,i,float(row.Mach),float(row.alpha))
  cr,ci,pred=prediction(model,device,row.Mach,row.alpha,y)
  met=metrics(ref,pred)
  require(np.isfinite([cr,ci,*met.values()]).all(),'Nonfinite model output/metric')
  rel=float(np.hypot(cr-cr_ref,ci-ci_ref)/max(np.hypot(cr_ref,ci_ref),1e-15))
  rows.append({'test_id':i,'cohort':row.cohort,'region':row.region,'Mach':row.Mach,'alpha':row.alpha,
   'cr_ref':cr_ref,'ci_ref':ci_ref,'cr_pred':cr,'ci_pred':ci,'spectral_rel_error':rel,
   'p_rel_l2':met[cal['metric']],'p_phase_only':met['phase_only'],
   'p_optimal_complex_scale':met['optimal_complex_scale'],'p_gauge_rel_l2':met['gauge_direct'],
   'overlap':met['overlap'],'gauge_abs_error':met['gauge_abs_error'],
   'reference_sha256':sha(npz)})
 result=pd.DataFrame(rows);require(len(result)==80 and result.test_id.is_unique,'Output cardinality failure')
 require(sha(CHECKPOINT)==EXPECTED_CK,'Checkpoint changed during evaluation')
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'pointwise.csv').open('x') as f:result.to_csv(f,index=False,float_format='%.15g')
 atomic_json_new(OUT/'evaluation_status.json',{'status':'EVALUATION_COMPLETED','n':80,
  'checkpoint_sha256':sha(CHECKPOINT),'sample_sha256':sha(ROOT/'assets/tests/A42_offgrid_v1/A42_OFFGRID_80_PRECOMMITTED.csv'),
  'classical_audit_sha256':sha(CLASSICAL/'audit.json'),
  'calibration':cal,'metric_definition':{
   'phase_only':'min over unit-complex phases ||phase*p_pred-p_ref||_2 / ||p_ref||_2',
   'optimal_complex_scale':'min over complex scales ||z*p_pred-p_ref||_2 / ||p_ref||_2',
   'gauge_direct':'||p_pred-p_ref||_2 / ||p_ref||_2',
   'overlap':'|<p_ref,p_pred>|/(||p_ref||_2 ||p_pred||_2)',
   'modal_grid':'y=0:0.04:15; C11 canonical ref pressure normalized p_ref(y=1)=1'},
  'pointwise_sha256':sha(OUT/'pointwise.csv')})
 print('A42_OFFGRID_EVALUATION_COMPLETED',len(result),'metric=',cal['metric'],flush=True)
if __name__=='__main__':main()
