#!/usr/bin/env python3
"""Fixed C10 roots; controlled real-axis convergence, no root search or training."""
import argparse, hashlib, importlib.util, json, os, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
PRE=BASE/'C48_REFERENCE_NEUTRAL_CONTOUR_V1'
OUT=BASE/'C48_REFERENCE_REAL_AXIS_V1'
NEUTRAL_SHA='00c7bdd5731349c6ab62fd1da32218f4d28bb6bce977c3b3c3f6a270bdbbe685'
PRE_SHA='b8ff997c400417bd4509d110fe8fc94783debcc67502b626c61feb5d671e5256'
REF=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')
LEVELS=[('D40_BASE',40.,.1,1e-12,1e-14,'DOP853',1.),('R40_BASE',40.,.1,1e-12,1e-14,'RK45',1.),('D40_TIGHT',40.,.1,2.5e-14,1e-16,'DOP853',1.),('R40_TIGHT',40.,.1,2.5e-14,1e-16,'RK45',1.),('D60_TIGHT',60.,.1,2.5e-14,1e-16,'DOP853',1.),('D80_TIGHT',80.,.1,2.5e-14,1e-16,'DOP853',1.)]
TIGHT=[x[0] for x in LEVELS[2:]]

def need(ok,msg):
    if not ok: raise RuntimeError('C48_REAL_STOP: '+str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,s): need(sha(p)==s,'SHA '+str(p))
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def modules():
    p=Path(__file__).resolve().with_name('c48_reference_neutral_contour_v1.py'); verify(p,NEUTRAL_SHA)
    sp=importlib.util.spec_from_file_location('neutral',p); n=importlib.util.module_from_spec(sp); sp.loader.exec_module(n); a,m=n.modules(); return n,a,m

def inputs(n,a):
    verify(PRE/'MANIFEST.json',PRE_SHA); v=read(PRE/'MANIFEST.json'); need(v['n']==50 and v['status']=='DIAGNOSTIC_NOT_BRANCH_CERTIFICATION','neutral status'); verify(PRE/'PLAN.json',v['plan_sha256']); p=n.plan(); verify(PRE/'SUMMARY.csv',v['summary_sha256']); need(len(v['chunks'])==50,'neutral chunks'); rows=[]
    for i,r in enumerate(p['cases']):
        d=PRE/'chunks'/f'{i:03d}'; f=d/'RESULT.json'; verify(f,v['chunks'][str(i)]); x=read(f); verify(d/'MODES.npz',x['mode_sha256']); z=x['row']; need(x['task']==i and x['plan_sha256']==v['plan_sha256'] and all(z[k]==r[k] for k in ('sample_id','Mach','alpha','cr','ci','branch','audit_status')),'neutral provenance'); need(z['branch']=='B' and z['contour_pass'] and not z['errors'],'contour results'); need(all(z[k+'_ci']>0 and z[k+'_det']<=n.TARGET and z[k+'_delta']<.999*n.RAD for k in ('C03','C06','C10')) and z['contour_drift']<=n.DRIFT,'contour limits'); rows.append({k:z[k] for k in ('sample_id','Mach','alpha','cr','ci','branch','audit_status','status','C10_cr','C10_ci','contour_drift')})
    need(len({r['sample_id'] for r in rows})==50 and sum(r['status']=='CONTOUR_ONLY' for r in rows)==42 and sum(r['status']=='CONTOUR_AND_REAL_PASS' for r in rows)==8,'cohort'); sources=a.bank_sources(); f=REF/'MODES_B_2000_QC_PROVISIONAL.npz'; verify(f,sources[str(f)]); return rows,sources[str(f)]

def bank(digest):
    f=REF/'MODES_B_2000_QC_PROVISIONAL.npz'; verify(f,digest)
    with np.load(f,allow_pickle=False) as z: ids=z['sample_id']; y=z['y']; p=z['p_real']+1j*z['p_imag']
    need(ids.shape==(2000,) and np.array_equal(np.sort(ids),np.arange(2000,4000)) and y.shape==(376,) and p.shape==(2000,376),'bank schema'); need(np.isfinite(p).all() and np.allclose(y,np.linspace(0,15,376),rtol=0,atol=1e-12),'native grid'); return ids,y,p

def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard'); n,a,m=modules(); rows,h=inputs(n,a); bank(h); tmp=Path(tempfile.mkdtemp(prefix='.C48_REAL_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',dict(status='FIXED_ROOT_DIAGNOSTIC',script_sha256=sha(__file__),source_sha256=PRE_SHA,bank_sha256=h,levels=LEVELS,limits=m.LIMITS,cases=rows)); tmp.rename(OUT); print('C48_REAL_PREPARE 50 FIXED_C10_ROOTS',sha(OUT/'PLAN.json'))

def plan(m):
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['source_sha256']==PRE_SHA and p['levels']==[list(x) for x in LEVELS] and p['limits']==m.LIMITS and len(p['cases'])==50,'plan'); verify(PRE/'MANIFEST.json',PRE_SHA); return p

def one(r,m,y,oldp):
    # All computations at frozen C10, not the original V55 root.
    c=complex(r['C10_cr'],r['C10_ci']); need(c.imag>0,'positive ci'); need(np.allclose(y[:301],m.Y,rtol=0,atol=1e-12),'diagnostic grid'); m.Y=y.copy(); xs={}; arrays={'y':y}; out=dict(r); errors={}; t=time.perf_counter()
    for lev in LEVELS:
        k=lev[0]
        try:
            x=m.matching(r['Mach'],r['alpha'],c,'B',lev,True); xs[k]=x; arrays[k+'_p']=x['p']; arrays[k+'_q']=x['q']; out.update({k+'_'+i:v for i,v in x.items() if i not in ('p','q')}); out[k+'_old_p_rel_native']=m.old_error(x,oldp); out[k+'_old_p_rel_12']=m.old_error({'p':x['p'][:301]},oldp[:301])
        except Exception as e: errors[k]=repr(e)
    checks={}
    if 'D80_TIGHT' in xs:
        ref=xs['D80_TIGHT']
        for k,x in xs.items():
            v=m.compare(x,ref); w=m.compare({i:x[i][:301] for i in ('p','q')},{i:ref[i][:301] for i in ('p','q')}); out.update({k+'_vs_D80_native_'+i:j for i,j in v.items()}); out.update({k+'_vs_D80_12_'+i:j for i,j in w.items()}); checks[k]=bool(x['match']<=m.LIMITS['match'] and x['center']<=m.LIMITS['center'] and x['robin']<=m.LIMITS['robin'] and out[k+'_old_p_rel_native']<=m.LIMITS['p_rel'] and out[k+'_old_p_rel_12']<=m.LIMITS['p_rel'] and all(z['p_rel']<=m.LIMITS['p_rel'] and z['q_rel']<=m.LIMITS['q_rel'] for z in (v,w)))
    for lev in LEVELS: out[lev[0]+'_pass']=checks.get(lev[0],False)
    ok=all(checks.get(k,False) for k in TIGHT); out.update(status_real='TIGHT_REAL_PASS' if ok else 'REVIEW_REQUIRED',errors=errors,elapsed_s=time.perf_counter()-t); return out,arrays

def chunk(i):
    n,a,m=modules(); p=plan(m); need(0<=i<50,'task'); r=p['cases'][i]; ids,y,ps=bank(p['bank_sha256']); ix=np.flatnonzero(ids==r['sample_id']); need(len(ix)==1,'sample id'); dst=OUT/'chunks'/f'{i:03d}'; need(not dst.exists(),'chunk exists'); row,arr=one(r,m,y,ps[ix[0]]); tmp=Path(tempfile.mkdtemp(prefix=f'.{i:03d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',**arr); write(tmp/'RESULT.json',dict(task=i,plan_sha256=sha(OUT/'PLAN.json'),mode_sha256=sha(tmp/'MODES.npz'),row=row)); tmp.rename(dst); print('C48_REAL_CASE',r['sample_id'],row['status_real'],row['errors'],flush=True)

def status(final=False):
    n,a,m=modules(); p=plan(m); ph=sha(OUT/'PLAN.json'); rows=[]; hashes={}; missing=[]
    for i,r in enumerate(p['cases']):
        d=OUT/'chunks'/f'{i:03d}'; f=d/'RESULT.json'
        if not f.exists(): missing.append(i); continue
        x=read(f); z=x['row']; need(x['task']==i and x['plan_sha256']==ph and all(z[k]==v for k,v in r.items()),'chunk provenance'); verify(d/'MODES.npz',x['mode_sha256']); rows.append(z); hashes[str(i)]=sha(f)
    print('C48_REAL_CHUNKS',len(rows),'EXPECTED 50 MISSING',missing)
    if rows:
        d=pd.DataFrame(rows); print(d.groupby(['status','status_real']).size().to_string()); print(d[[x[0]+'_pass' for x in LEVELS]].sum().to_string())
    if final:
        need(not missing,'incomplete'); rr,h=inputs(n,a); need(rr==p['cases'] and h==p['bank_sha256'],'input changes'); need(not (OUT/'SUMMARY.csv').exists() and not (OUT/'MANIFEST.json').exists(),'summary exists'); d['errors']=d['errors'].map(lambda x:json.dumps(x,sort_keys=True)); d.to_csv(OUT/'SUMMARY.csv',index=False,mode='x'); write(OUT/'MANIFEST.json',dict(status='FIXED_ROOT_REAL_AUDIT_NOT_BRANCH_CERTIFICATION',n=50,plan_sha256=ph,source_sha256=PRE_SHA,chunks=hashes,summary_sha256=sha(OUT/'SUMMARY.csv'),tight_pass=int((d.status_real=='TIGHT_REAL_PASS').sum()),no_new_root_search=True)); print('C48_REAL_COMPLETE 50 NOT_BRANCH_CERTIFICATION')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
