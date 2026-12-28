#!/usr/bin/env python3
"""Independent two-sided linear pressure matching diagnostic; no root selection by REF.
Retains all V1 cases, original roots, and results; bounded local refinements are separate.
"""
import argparse, hashlib, importlib.util, json, math, os, platform, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
PRE=BASE/'C48_INDEPENDENT_PRESSURE_PILOT_V1'; OUT=BASE/'C48_PRESSURE_MATCHING_PILOT_V2'
PRE_SHA='5a6bec54055d99f26d27f78ecb26eb04249bba975ffe72d7ebf4a9fb78af15f9'
PRE_PLAN='f2820269a65e61e69b9c1cd57308679d48431700f6c41520fee1682f4ebe5a9c'
OLD_SHA='65ea2a80a476ee329a15e7d158cc58243cec73f685cd78f2f91ebfc20dcef854'
LEVELS=[('L40_DOP',40.,.15,1e-12,1e-14,'DOP853',1.),('L60_DOP',60.,.10,1e-13,1e-15,'DOP853',1.),('L80_DOP',80.,.10,1e-13,1e-15,'DOP853',.5),('L40_RK',40.,.10,1e-12,1e-14,'RK45',1.5)]
LIMITS=dict(match=1e-8,center=1e-8,target=1e-11,drift=1e-7,radius=1e-5,p_rel=1e-3,q_rel=1e-3,robin=1e-5)
GROUP=5
Y=np.linspace(0,12,301)

def need(ok,msg):
    if not ok: raise RuntimeError('C48_MATCH_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def verify(p,s): need(sha(p)==s,'SHA '+str(p))
def old():
    p=Path.home()/'c48_independent_pressure_pilot_v1.py'; verify(p,OLD_SHA)
    sp=importlib.util.spec_from_file_location('c48_v1',p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def kappa(M,a,c):
    k=a*np.sqrt(complex(1-M*M*c*c)); return k if k.real>=0 else -k

def matching(M,a,c,b,lev,full=False):
    nm,L,h,rt,at,method,ym=lev; k=kappa(M,a,c); need(c.imag>0 and k.real>0,'nondecaying')
    def rhs(y,z):
        e=math.exp(-2*abs(y)); u=4*e/(1+e)**2; up=-2*u*math.tanh(y); d=u-c
        return np.array([z[1],2*up/d*z[1]+a*a*(1-M*M*d*d)*z[0]],complex)
    def integrate(span,z,dense=False):
        s=solve_ivp(rhs,span,np.asarray(z,complex),method=method,rtol=rt,atol=at,max_step=h,dense_output=dense)
        need(s.success and np.isfinite(s.y).all(),nm+' '+s.message); return s
    left=integrate((0,ym),[0,1] if b=='A' else [1,0],full)
    right=integrate((L,0 if full else ym),[1,-k],full)
    l=left.y[:,-1]; r=right.sol(ym) if full else right.y[:,-1]
    scale=max(1.,a); lv=np.array([l[0],l[1]/scale]); rv=np.array([r[0],r[1]/scale]); ln=np.linalg.norm(lv); rn=np.linalg.norm(rv)
    need(ln>0 and rn>0 and np.isfinite([ln,rn]).all(),'match scale')
    # Normalized determinant, with phase fixed by the largest component of each vector.
    # No division by pressure alone; no cancellation of the real and imaginary residuals.
    lv=lv/ln; rv=rv/rn
    lv*=np.conj(lv[np.argmax(abs(lv))])/max(abs(lv)); rv*=np.conj(rv[np.argmax(abs(rv))])/max(abs(rv))
    det=lv[0]*rv[1]-lv[1]*rv[0]
    if not full: return det
    # Mode from exterior IVP only. Center condition measured independently, not imposed.
    p0,q0=right.y[:,-1]; den=np.hypot(abs(p0),abs(q0)/scale); need(den>0,'center scale')
    center=abs(p0 if b=='A' else q0/scale)/den
    p1=right.sol(1.)[0]; need(abs(p1)>0,'gauge'); pp,qq=right.sol(Y)/p1
    tailp,tailq=right.sol(np.array([15.,18.]))/p1
    robin=np.max(abs(tailq+k*tailp)/np.maximum(np.maximum(abs(tailq),abs(k*tailp)),1e-12))
    need(np.isfinite(pp).all() and np.isfinite(qq).all() and np.isfinite([center,robin,abs(det)]).all(),'nonfinite mode')
    return dict(match=float(abs(det)),center=float(center),robin=float(robin),kappa_real=float(k.real),boundary_amplitude=float(abs(1/p1)),p=pp,q=qq)

def compare(x,y):
    f=np.vdot(x['p'],y['p'])/np.vdot(x['p'],x['p']); return dict(p_rel=float(np.linalg.norm(f*x['p']-y['p'])/np.linalg.norm(y['p'])),q_rel=float(np.linalg.norm(f*x['q']-y['q'])/max(np.linalg.norm(y['q']),1e-300)))
def old_error(x,p):
    f=np.vdot(x['p'],p)/np.vdot(x['p'],x['p']); return float(np.linalg.norm(f*x['p']-p)/np.linalg.norm(p))

def refine(M,a,c,b,lev):
    # Explicit bounded damped Newton, no optimizer-success shortcut. Solve in c units.
    rad=LIMITS['radius']; z=c; hist=[]
    def valid(v): return v.imag>1e-12 and max(abs((v-c).real),abs((v-c).imag))<rad
    for it in range(16):
        f=matching(M,a,z,b,lev); hist.append(float(abs(f)))
        if abs(f)<=LIMITS['target']: break
        step=min(1e-8,max(1e-10,z.imag*.001)); cols=[]
        for dz in [step,1j*step]:
            v=matching(M,a,z+dz,b,lev); w=matching(M,a,z-dz,b,lev) if (z-dz).imag>1e-12 else f
            d=(v-w)/(2*step if (z-dz).imag>1e-12 else step); cols.append([d.real,d.imag])
        J=np.array(cols).T
        try: d=np.linalg.solve(J,-np.array([f.real,f.imag])); delta=complex(*d)
        except np.linalg.LinAlgError: break
        if not np.isfinite(d).all(): break
        accepted=False
        for h in [1.,.5,.25,.125,.0625,.03125,.015625]:
            w=z+h*delta
            if valid(w) and abs(matching(M,a,w,b,lev))<abs(f): z=w; accepted=True; break
        if not accepted: break
    x=matching(M,a,z,b,lev,True)
    return z,x,hist

def load_plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['prior_sha256']==PRE_SHA and p['levels']==[list(x) for x in LEVELS] and p['limits']==LIMITS,'plan contract'); verify(PRE/'SUMMARY_MANIFEST.json',PRE_SHA); return p

def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard'); m=old(); verify(PRE/'SUMMARY_MANIFEST.json',PRE_SHA); v=read(PRE/'SUMMARY_MANIFEST.json'); verify(PRE/'PLAN.json',PRE_PLAN); verify(PRE/'SUMMARY.csv',v['summary_sha256']); p=m.load_plan(); need(len(p['cases'])==155 and v['n']==155,'prior count')
    for i,h in v['chunks'].items():
        f=PRE/'chunks'/f'{int(i):03d}'/'RESULTS.json'; verify(f,h); verify(f.parent/'MODES.npz',read(f)['mode_sha256'])
    tmp=Path(tempfile.mkdtemp(prefix='.C48_MATCH_V2_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',dict(status='DIAGNOSTIC_NOT_CERTIFICATION',script_sha256=sha(__file__),prior_sha256=PRE_SHA,levels=LEVELS,limits=LIMITS,cases=p['cases'],group_size=GROUP)); tmp.rename(OUT); print('C48_MATCH_PREPARE',len(p['cases']),math.ceil(len(p['cases'])/GROUP),sha(OUT/'PLAN.json'))

def one(r,m):
    M,a,b,c=r['Mach'],r['alpha'],r['branch'],complex(r['cr'],r['ci']); start=time.perf_counter(); oldp=m.old_mode(r); row=dict(r); arrays={}; fixed={}; refined={}; errors={}
    for lev in LEVELS:
        name=lev[0]
        try:
            x=matching(M,a,c,b,lev,True); fixed[name]=x; arrays[name+'_p']=x['p']; arrays[name+'_q']=x['q']; row.update({name+'_'+k:v for k,v in x.items() if k not in ('p','q')}); row[name+'_old_p_rel']=old_error(x,oldp)
        except Exception as e: errors[name]=repr(e)
    # Wrong historical parity is a negative control; do not repair into another branch.
    wrong_parity=r['kind']=='shooting' and r.get('qc_pattern','')[1:2]=='0'
    for lev in LEVELS:
        name=lev[0]
        if wrong_parity: break
        try:
            z,x,hist=refine(M,a,c,b,lev); refined[name]=(z,x); arrays[name+'_ref_p']=x['p']; arrays[name+'_ref_q']=x['q']; row.update({name+'_ref_'+k:v for k,v in x.items() if k not in ('p','q')}); row.update({name+'_ref_cr':z.real,name+'_ref_ci':z.imag,name+'_ref_delta':max(abs((z-c).real),abs((z-c).imag)),name+'_ref_old_p_rel':old_error(x,oldp),name+'_ref_iterations':len(hist)})
        except Exception as e: errors[name+'_ref']=repr(e)
    def stable(xs):
        if len(xs)!=len(LEVELS): return False
        base=xs['L80_DOP']; return all(compare(x,base)['p_rel']<=LIMITS['p_rel'] and compare(x,base)['q_rel']<=LIMITS['q_rel'] for x in xs.values())
    def valid(x): return x['match']<=LIMITS['match'] and x['center']<=LIMITS['center'] and x['robin']<=LIMITS['robin']
    for n,x in fixed.items():
        if 'L80_DOP' in fixed: row.update({n+'_vs_L80_'+k:v for k,v in compare(x,fixed['L80_DOP']).items()})
    original_ok=not wrong_parity and len(fixed)==4 and all(valid(x) and old_error(x,oldp)<=LIMITS['p_rel'] for x in fixed.values()) and stable(fixed)
    refined_ok=False; delta=None; drift=None
    if len(refined)==4:
        zs=[z for z,x in refined.values()]; delta=max(max(abs((z-c).real),abs((z-c).imag)) for z in zs); drift=max(max(abs((z-w).real),abs((z-w).imag)) for z in zs for w in zs)
        refined_ok=all(valid(x) for z,x in refined.values()) and stable({n:x for n,(z,x) in refined.items()}) and drift<=LIMITS['drift'] and delta<.999*LIMITS['radius']
    row.update(original_ok=bool(original_ok),refined_ok=bool(refined_ok),max_correction=delta,refined_drift=drift,wrong_parity_control=bool(wrong_parity),errors=errors,elapsed_s=time.perf_counter()-start)
    row['status']='ORIGINAL_STABLE' if original_ok else 'WRONG_PARITY_CONTROL' if wrong_parity else 'LOCAL_STABLE_SMALL_CORRECTION' if refined_ok and delta<=LIMITS['drift'] else 'LOCAL_STABLE_MATERIAL_CORRECTION' if refined_ok else 'REVIEW_REQUIRED'
    return row,arrays

def chunk(task):
    p=load_plan(); n=math.ceil(len(p['cases'])/GROUP); need(0<=task<n,'task range'); dst=OUT/'chunks'/f'{task:03d}'; need(not dst.exists(),'chunk exists'); tmp=Path(tempfile.mkdtemp(prefix=f'.{task:03d}_',dir=OUT/'chunks')); m=old(); rows=[]; arrays={'y':Y}
    for r in p['cases'][task*GROUP:(task+1)*GROUP]:
        x,v=one(r,m); rows.append(x); arrays.update({f"case{r['case_id']:03d}_{k}":a for k,a in v.items()}); print('C48_MATCH_CASE',r['case_id'],x['status'],x['max_correction'],x['errors'],flush=True)
    np.savez_compressed(tmp/'MODES.npz',**arrays); write(tmp/'RESULTS.json',dict(task=task,plan_sha256=sha(OUT/'PLAN.json'),cases=rows,mode_sha256=sha(tmp/'MODES.npz'),node=platform.node())); tmp.rename(dst)

def status(final=False):
    p=load_plan(); rows=[]; missing=[]; hashes={}; n=math.ceil(len(p['cases'])/GROUP)
    for i in range(n):
        d=OUT/'chunks'/f'{i:03d}'; f=d/'RESULTS.json'
        if not d.exists(): missing.append(i); continue
        x=read(f); need(x['task']==i and x['plan_sha256']==sha(OUT/'PLAN.json'),'chunk provenance'); verify(d/'MODES.npz',x['mode_sha256']); need([r['case_id'] for r in x['cases']]==[r['case_id'] for r in p['cases'][i*GROUP:(i+1)*GROUP]],'case coverage'); rows+=x['cases']; hashes[str(i)]=sha(f)
    print('C48_MATCH_CHUNKS',n-len(missing),'EXPECTED',n,'MISSING',missing)
    if rows:
        d=pd.DataFrame(rows); print(d.groupby(['kind','branch','method','status']).size().to_string())
    if final:
        need(not missing and len(rows)==155,'incomplete'); need(not (OUT/'SUMMARY.csv').exists(),'summary exists'); d.to_csv(OUT/'SUMMARY.csv',index=False,mode='x'); write(OUT/'MANIFEST.json',dict(status='DIAGNOSTIC_COMPLETE_NOT_CERTIFICATION',n=len(rows),plan_sha256=sha(OUT/'PLAN.json'),chunks=hashes,summary_sha256=sha(OUT/'SUMMARY.csv'))); print('C48_MATCH_COMPLETE',len(rows),'NOT_CERTIFICATION')

def selftest():
    # Exact incompressible Bickley neutral solutions not used as unstable roots;
    # algebraic checks plus a real pilot root and wrong-parity control.
    lev=LEVELS[0]; M=.5217379544; a=.0021253641; c=complex(.002145930128980355,.03746945761864953)
    x=matching(M,a,c,'A',lev,True); y=matching(M,a,c,'B',lev,True)
    need(x['match']<1e-8 and x['center']<1e-8 and y['match']>1e-6,'real pilot parity check'); print('C48_MATCH_SELFTEST_PASS',x['match'],y['match'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['selftest','prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'selftest':selftest,'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
