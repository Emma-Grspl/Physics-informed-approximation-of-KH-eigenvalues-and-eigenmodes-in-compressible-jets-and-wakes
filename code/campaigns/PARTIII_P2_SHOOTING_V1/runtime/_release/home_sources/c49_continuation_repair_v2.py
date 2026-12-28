#!/usr/bin/env python3
"""Repair the two A reviews only; frozen V1 plan, same acceptance thresholds."""
import argparse, importlib.util, hashlib, csv, json, math, tempfile
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
V1_SHA='be50dbad1c90611d34e1856ca19b418e8d06cea6268811a3cec73b469b92234e'
MAN_SHA='0b5361865f0ad3fc910c0274d438a66492212b89583208fa0b31087fe1539d21'
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OLD=BASE/'C49_CONTINUATION_PILOT_V1'; OUT=BASE/'C49_CONTINUATION_REPAIR_V2'
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def load(p):
    need(sha(p)==V1_SHA,'V1 hash'); sp=importlib.util.spec_from_file_location('c49v1',p); v=importlib.util.module_from_spec(sp); sp.loader.exec_module(v); return v

def det(M,a,c,b,H=.06,L=40.,h=.1):
    # Match closer to the critical layer for these high-alpha A cases.
    # The independent endpoint uses a second matching location as well as H,L.
    ym=1. if L==40. else 1.2
    need(c.imag>1e-12,'nonpositive ci'); k=a*np.sqrt(complex(1-M*M*c*c)); k=k if k.real>0 else -k; need(k.real>0,'nondecaying')
    def rhs(x,z,curve):
        y=x+1j*H*np.sin(np.pi*x/ym)**2 if curve else x
        dy=1+1j*H*np.pi/ym*np.sin(2*np.pi*x/ym) if curve else 1
        u=1/np.cosh(y)**2; up=-2*u*np.tanh(y); d=u-c
        return dy*np.array([z[1],2*up/d*z[1]+a*a*(1-M*M*d*d)*z[0]],complex)
    def integ(span,z,curve):
        s=solve_ivp(lambda x,z:rhs(x,z,curve),span,np.array(z,complex),method='DOP853',rtol=2.5e-14,atol=1e-16,max_step=h); need(s.success and np.isfinite(s.y).all(),'integration'); return s.y[:,-1]
    def unit(v):
        j=np.argmax(abs(v)); return v/np.linalg.norm(v)*np.conj(v[j])/abs(v[j])
    l=unit(integ((0,ym),[0,1] if b=='A' else [1,0],True)); r=unit(integ((L,ym),[1,-k],False)); return l[0]*r[1]-l[1]*r[0]

def frozen(v):
    need(sha(OLD/'MANIFEST.json')==MAN_SHA,'V1 manifest hash'); m=read(OLD/'MANIFEST.json'); need(m['n']==50 and m['passed']==48,'V1 counts'); need(sha(OLD/'PLAN.json')==m['plan_sha256'],'V1 plan hash'); need(sha(OLD/'SUMMARY.csv')==m['summary_sha256'],'V1 summary hash'); p=v.plan()
    cs=[]
    for i,c in enumerate(p['cases']):
        f=OLD/'chunks'/f'{i:03d}'/'RESULT.json'; need(sha(f)==m['chunks'][str(i)],'V1 chunk hash'); r=read(f); need(sha(f.parent/'MODES.npz')==r['mode_sha256'],'V1 modes hash'); need(r['result']['target']==c['target'],'V1 target')
        if r['result']['status']=='REVIEW_REQUIRED': cs.append(c)
    need([c['target']['sample_id'] for c in cs]==[266,567],'repair cohort'); need(all(c['target']['branch']=='A' for c in cs),'branch'); return cs

def prepare(v):
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'output guard'); cs=frozen(v); v.module(); tmp=Path(tempfile.mkdtemp(prefix='.C49_REPAIR_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',dict(cases=cs,v1_sha256=V1_SHA,v1_manifest_sha256=MAN_SHA,script_sha256=sha(__file__),limits=v.LIM,matching_y=[1.,1.2])); tmp.rename(OUT); print('C49_REPAIR_PREPARED',len(cs),sha(OUT/'PLAN.json'))
def plan(v):
    p=read(OUT/'PLAN.json'); need(p['v1_sha256']==V1_SHA and p['v1_manifest_sha256']==MAN_SHA and p['script_sha256']==sha(__file__) and p['limits']==v.LIM and p['matching_y']==[1.,1.2] and len(p['cases'])==2,'repair plan'); return p

def chunk(v,i):
    p=plan(v); need(i in (0,1),'task'); dst=OUT/'chunks'/f'{i:03d}'; need(not dst.exists(),'chunk exists'); m=v.module(); v.det=det; r,a=v.one(m,p['cases'][i]); tmp=Path(tempfile.mkdtemp(prefix=f'.{i:03d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',y=m.Y,**a); write(tmp/'RESULT.json',dict(task=i,plan_sha256=sha(OUT/'PLAN.json'),mode_sha256=sha(tmp/'MODES.npz'),result=r)); tmp.rename(dst); print('C49_REPAIR_CASE',i,r['target']['sample_id'],r['status'],r['errors'],flush=True)

def status(v,final=False):
    p=plan(v); ph=sha(OUT/'PLAN.json'); rr=[]; hashes={}
    for i,c in enumerate(p['cases']):
        f=OUT/'chunks'/f'{i:03d}'/'RESULT.json'
        if not f.exists(): continue
        r=read(f); need(r['task']==i and r['plan_sha256']==ph and r['result']['target']==c['target'],'chunk provenance'); need(sha(f.parent/'MODES.npz')==r['mode_sha256'],'mode hash'); rr.append(r['result']); hashes[str(i)]=sha(f); print('C49_REPAIR_STATUS',i,c['target']['sample_id'],r['result']['status'],r['result'].get('path_drift'),r['result']['errors'])
    print('C49_REPAIR_CHUNKS',len(rr),'EXPECTED',2)
    if final:
        need(len(rr)==2 and p['cases']==frozen(v),'incomplete or changed plan'); need(not (OUT/'SUMMARY.csv').exists() and not (OUT/'MANIFEST.json').exists(),'final exists'); by,_=v.inputs(); result=[]
        for r in rr:
            t=r['target']; old=by[t['sample_id']]; c=complex(float(old['cr']),float(old['ci'])); prior=complex(float(old['L80_DOP_ref_cr']),float(old['L80_DOP_ref_ci'])); z=complex(*r['paths'][0]['target']) if r['status']=='TWO_PATH_CONDITIONAL_PASS' else None
            result.append(dict(**t,status=r['status'],cr_cont=z.real if z is not None else '',ci_cont=z.imag if z is not None else '',delta_v55=abs(z-c) if z is not None else '',delta_c48=abs(z-prior) if z is not None else '',path_drift=r.get('path_drift',''),errors=json.dumps(r['errors'])))
        with (OUT/'SUMMARY.csv').open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
        write(OUT/'MANIFEST.json',dict(status='CONDITIONAL_REPAIR_NOT_GLOBAL_BRANCH_CERTIFICATION',n=2,passed=sum(r['status']=='TWO_PATH_CONDITIONAL_PASS' for r in rr),v1_manifest_sha256=MAN_SHA,plan_sha256=ph,chunks=hashes,summary_sha256=sha(OUT/'SUMMARY.csv'))); print('C49_REPAIR_COMPLETE',2)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); v=load(Path.home()/'c49_continuation_pilot_v1.py'); {'prepare':lambda:prepare(v),'chunk':lambda:chunk(v,a.task),'status':lambda:status(v),'final':lambda:status(v,True)}[a.mode]()
