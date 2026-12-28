#!/usr/bin/env python3
"""Blind-target, conditional branch-continuation pilot; no changes to historical bank."""
import argparse, csv, hashlib, importlib.util, json, math, tempfile, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
AUD=BASE/'C48_REFERENCE_MATCHING_AUDIT_V1'
REAL=BASE/'C48_REFERENCE_REAL_AXIS_V1'
OUT=BASE/'C49_CONTINUATION_PILOT_V1'
AUD_SHA='b90404579cfb077edff75d37ccd399cb8006a4774a5c338891b7a94e410e7cba'
REAL_SHA='9dfe8eaf747de25e91e51fccf97eed13dab5f282236c7b1b2cd6d53019952bf8'
MATCH_SHA='3b49c59e4ae196f99564cde8c97813863ac7bef7ed7720816f83b55ae3ee13eb'
LIM=dict(step_max=.04,step_min=1e-5,step_count_max=300,root_jump=.02,trust=.01,mode_step=.1,det=1e-12,endpoint_c=1e-7,endpoint_mode=1e-3,match=1e-8,center=1e-8,robin=1e-5)
LEVELS=[('D40_TIGHT',40.,.1,2.5e-14,1e-16,'DOP853',1.),('D80_TIGHT',80.,.1,2.5e-14,1e-16,'DOP853',1.)]

def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,s): need(sha(p)==s,'SHA '+str(p))
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))
def module():
    p=Path.home()/'c48_pressure_matching_pilot_v2.py'; verify(p,MATCH_SHA)
    sp=importlib.util.spec_from_file_location('matching_v2',p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def inputs():
    verify(AUD/'MANIFEST.json',AUD_SHA); v=read(AUD/'MANIFEST.json'); need(v['n']==4000,'audit size'); verify(AUD/'SUMMARY.csv',v['artifacts_sha256']['SUMMARY.csv'])
    verify(REAL/'MANIFEST.json',REAL_SHA); w=read(REAL/'MANIFEST.json'); need(w['n']==50 and w['tight_pass']==50,'real audit'); verify(REAL/'SUMMARY.csv',w['summary_sha256'])
    r=rows(AUD/'SUMMARY.csv'); by={int(x['sample_id']):x for x in r}; need(len(r)==len(by)==4000 and set(by)==set(range(4000)),'sample ids')
    for i,x in by.items():
        need(x['branch']==('A' if i<2000 else 'B') and float(x['alpha'])>0,'geometry')
    targets=sorted(i for i,x in by.items() if x['audit_status']=='REVIEW_REQUIRED'); need(len(targets)==42 and min(targets)>=2000,'review cohort')
    z=rows(REAL/'SUMMARY.csv'); need({int(x['sample_id']) for x in z if x['status']=='CONTOUR_ONLY'}==set(targets),'cohort match')
    return by,targets

def xy(r): return np.array([float(r['Mach']),math.log(float(r['alpha']))])
def coord(r): return dict(sample_id=int(r['sample_id']),branch=r['branch'],Mach=float(r['Mach']),alpha=float(r['alpha']))
def make_plan():
    by,targets=inputs()
    # Eight A controls selected by geometry only, using deterministic farthest-point sampling.
    pool=sorted(i for i in by if i<2000); X=np.array([xy(by[i]) for i in pool]); lo=X.min(0); hi=X.max(0); X=(X-lo)/(hi-lo)
    chosen=[int(np.argmin(np.sum((X-.5)**2,axis=1)))]; d=np.sum((X-X[chosen[0]])**2,axis=1)
    for _ in range(7):
        j=int(np.argmax(d)); chosen.append(j); d=np.minimum(d,np.sum((X-X[j])**2,axis=1))
    targets=sorted([pool[j] for j in chosen]+targets); cases=[]; excluded=set(targets)
    for i in targets:
        t=by[i]; x=xy(t)
        candidates=[(j,xy(r)-x) for j,r in by.items() if j not in excluded and r['branch']==t['branch'] and r['audit_status']=='ORIGINAL_AND_SMALL_REFINEMENT']
        candidates.sort(key=lambda z:(np.linalg.norm(z[1]),z[0])); j0,d0=candidates[0]; need(np.linalg.norm(d0)>0,'duplicate coordinate')
        # Second source in a different direction, from the twelve closest eligible points.
        j1,d1=min(candidates[1:12],key=lambda z:(float(np.dot(d0,z[1])/(np.linalg.norm(d0)*np.linalg.norm(z[1]))),np.linalg.norm(z[1]),z[0]))
        src=[]
        for j in (j0,j1):
            r=by[j]; q=coord(r); q.update(cr=float(r['L80_DOP_ref_cr']),ci=float(r['L80_DOP_ref_ci']),audit_status=r['audit_status']); need(q['ci']>0,'source ci'); src.append(q)
        cases.append(dict(target=coord(t),sources=src))
    # No target c or target modes in plan. Source labels are conditional, not independently established.
    return dict(status='CONDITIONAL_CONTINUATION_PILOT',script_sha256=sha(__file__),audit_sha256=AUD_SHA,real_sha256=REAL_SHA,matching_sha256=MATCH_SHA,limits=LIM,cases=cases)

def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard'); module(); p=make_plan(); need(len(p['cases'])==50,'cases')
    tmp=Path(tempfile.mkdtemp(prefix='.C49_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',p); tmp.rename(OUT); print('C49_PREPARED',len(p['cases']),sha(OUT/'PLAN.json'))
def plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['audit_sha256']==AUD_SHA and p['real_sha256']==REAL_SHA and p['matching_sha256']==MATCH_SHA and p['limits']==LIM and len(p['cases'])==50,'plan'); return p

def det(M,a,c,b,H=.06,L=40.,h=.1):
    # Generalization of the C48 contour determinant to both parities.
    need(c.imag>1e-12,'nonpositive ci'); k=a*np.sqrt(complex(1-M*M*c*c)); k=k if k.real>0 else -k; need(k.real>0,'nondecaying')
    def rhs(x,z,contour):
        y=x+1j*H*np.sin(np.pi*x/2)**2 if contour else x
        dy=1+1j*H*np.pi/2*np.sin(np.pi*x) if contour else 1
        u=1/np.cosh(y)**2; up=-2*u*np.tanh(y); d=u-c
        return dy*np.array([z[1],2*up/d*z[1]+a*a*(1-M*M*d*d)*z[0]],complex)
    def integ(span,z,curve):
        s=solve_ivp(lambda x,z:rhs(x,z,curve),span,np.array(z,complex),method='DOP853',rtol=2.5e-14,atol=1e-16,max_step=h); need(s.success and np.isfinite(s.y).all(),'integration'); return s.y[:,-1]
    def unit(v):
        j=np.argmax(abs(v)); return v/np.linalg.norm(v)*np.conj(v[j])/abs(v[j])
    l=unit(integ((0,2),[0,1] if b=='A' else [1,0],True)); r=unit(integ((L,2),[1,-k],False)); return l[0]*r[1]-l[1]*r[0]

def correct(x,c,b,H=.06,L=40.,trust=.01):
    M=float(x[0]); a=float(np.exp(x[1])); z=c; calls=0
    def f(w):
        nonlocal calls
        calls+=1; return det(M,a,w,b,H,L)
    def valid(w): return w.imag>1e-12 and abs(w-c)<=trust
    need(valid(z),'predictor invalid')
    for _ in range(14):
        v=f(z); h=min(1e-7,z.imag*.02); need(h>1e-14,'derivative step')
        J=np.array([[d.real,d.imag] for d in [(f(z+h)-f(z-h))/(2*h),(f(z+1j*h)-f(z-1j*h))/(2*h)]]).T
        sv=np.linalg.svd(J,compute_uv=False); need(np.isfinite(sv).all() and sv[-1]>1e-10,'singular Jacobian')
        delta=complex(*np.linalg.solve(J,-np.array([v.real,v.imag])))
        if abs(v)<=LIM['det'] and abs(delta)<=1e-9:
            return z,dict(det=float(abs(v)),sigma_min=float(sv[-1]),condition=float(sv[0]/sv[-1]),newton_correction=float(abs(delta)),calls=calls)
        for scale in (1.,.5,.25,.125,.0625,.03125):
            w=z+scale*delta
            if valid(w) and abs(f(w))<abs(v): z=w; break
        else: raise RuntimeError('Newton line search')
    raise RuntimeError('Newton iteration limit')

def mode(m,x,c,b,lev=LEVELS[0]):
    v=m.matching(float(x[0]),float(np.exp(x[1])),c,b,lev,True)
    need(all(v[k]<=LIM[k] for k in ('match','center','robin')),'real-axis checks')
    return v

def close(m,a,b,tol):
    e=m.compare(a,b); return max(e.values())<=tol,e

class TrackError(RuntimeError):
    def __init__(self,msg,hist,reject):
        super().__init__(msg); self.hist=hist; self.reject=reject

def track(m,x0,x1,c0,b):
    z=c0; pos=x0.copy(); prev=mode(m,pos,z,b); start=prev; length=float(np.linalg.norm(x1-x0)); need(length>0,'zero path'); s=0.; step=min(LIM['step_max'],length); hist=[]; reject=[]; older=None
    while s<length-1e-14:
        if len(hist)+len(reject)>=LIM['step_count_max']: raise TrackError('step budget',hist,reject)
        ds=min(step,length-s); end=s+ds; x=x1.copy() if end>=length-1e-14 else x0+(x1-x0)*(end/length)
        guess=z if older is None else z+(z-older[1])*(ds/(s-older[0]));
        try:
            zn,diag=correct(x,guess,b,trust=LIM['trust']); need(abs(zn-z)<=LIM['root_jump'],'root jump'); v=mode(m,x,zn,b); ok,e=close(m,v,prev,LIM['mode_step']); need(ok,'mode continuity '+str(e))
        except Exception as exc:
            reject.append(dict(s=float(s),ds=float(ds),reason=str(exc))); step=ds/2
            if step<LIM['step_min']: raise TrackError('minimum step: '+str(exc),hist,reject) from exc
            continue
        hist.append(dict(s=float(end),Mach=float(x[0]),alpha=float(np.exp(x[1])),cr=float(zn.real),ci=float(zn.imag),predictor_error=float(abs(zn-guess)),mode_error=e,**diag)); older=(s,z); z=zn; prev=v; s=end; step=min(LIM['step_max'],ds*1.5)
    return z,prev,start,hist,reject

def cd(c): return [float(c.real),float(c.imag)]
def path(m,t,src,b):
    x0=xy(src); x1=xy(t); c0=complex(src['cr'],src['ci']); z0,d0=correct(x0,c0,b,trust=1e-5); need(abs(z0-c0)<=LIM['endpoint_c'],'source correction'); z,v,srcmode,forward,rj=track(m,x0,x1,z0,b)
    # Independently change contour and L at the target, then verify both real domains.
    zz,diag=correct(x1,z,b,H=.10,L=80.,trust=1e-5); need(abs(zz-z)<=LIM['endpoint_c'],'target contour drift'); v2=mode(m,x1,zz,b,LEVELS[1]); ok,e=close(m,v2,v,LIM['endpoint_mode']); need(ok,'target domain modes')
    zr,vr,_,back,rjb=track(m,x1,x0,zz,b); ok,er=close(m,vr,srcmode,LIM['endpoint_mode']); need(ok and abs(zr-z0)<=LIM['endpoint_c'],'round trip')
    return dict(source_id=src['sample_id'],source_refined=cd(z0),source_diagnostic=d0,target=cd(zz),contour_delta=float(abs(zz-z)),target_diagnostic=diag,target_mode_error=e,return_delta=float(abs(zr-z0)),return_mode_error=er,forward=forward,backward=back,reject_forward=rj,reject_backward=rjb),v2

def one(m,case):
    t=case['target']; b=t['branch']; rr=[]; vv=[]; errors=[]; start=time.perf_counter()
    for s in case['sources']:
        try:
            r,v=path(m,t,s,b); rr.append(r); vv.append(v)
        except Exception as e:
            err=dict(source_id=s['sample_id'],error=repr(e))
            if isinstance(e,TrackError): err.update(partial_steps=e.hist,rejected_steps=e.reject)
            errors.append(err)
    out=dict(target=t,paths=rr,errors=errors,status='REVIEW_REQUIRED',elapsed_s=time.perf_counter()-start); arr={}
    for i,v in enumerate(vv): arr.update({f'p{i}':v['p'],f'q{i}':v['q']})
    if len(rr)==2:
        drift=abs(complex(*rr[0]['target'])-complex(*rr[1]['target'])); ok,e=close(m,vv[0],vv[1],LIM['endpoint_mode']); out.update(path_drift=float(drift),path_mode_error=e,status='TWO_PATH_CONDITIONAL_PASS' if ok and drift<=LIM['endpoint_c'] else 'REVIEW_REQUIRED')
    return out,arr

def chunk(i):
    p=plan(); need(0<=i<len(p['cases']),'task'); m=module(); dst=OUT/'chunks'/f'{i:03d}'; need(not dst.exists(),'chunk exists'); r,a=one(m,p['cases'][i]); tmp=Path(tempfile.mkdtemp(prefix=f'.{i:03d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',y=m.Y,**a); write(tmp/'RESULT.json',dict(task=i,plan_sha256=sha(OUT/'PLAN.json'),mode_sha256=sha(tmp/'MODES.npz'),result=r)); tmp.rename(dst); print('C49_CASE',i,r['target']['sample_id'],r['status'],r['errors'],flush=True)

def status(final=False):
    p=plan(); ph=sha(OUT/'PLAN.json'); rr=[]; hashes={}; missing=[]
    for i,c in enumerate(p['cases']):
        f=OUT/'chunks'/f'{i:03d}'/'RESULT.json'
        if not f.exists(): missing.append(i); continue
        r=read(f); need(r['task']==i and r['plan_sha256']==ph and r['result']['target']==c['target'],'provenance'); verify(f.parent/'MODES.npz',r['mode_sha256']); rr.append(r['result']); hashes[str(i)]=sha(f)
    from collections import Counter
    print('C49_CHUNKS',len(rr),'EXPECTED',len(p['cases']),'MISSING',missing); print('C49_COUNTS',dict(Counter((r['target']['branch'],r['status']) for r in rr)))
    if final:
        need(not missing,'incomplete'); need(p==make_plan(),'plan/source changes'); by,_=inputs(); real={int(r['sample_id']):r for r in rows(REAL/'SUMMARY.csv')}; out=[]
        # Only now read target historical eigenvalues for comparison, never root selection.
        for r in rr:
            t=r['target']; old=by[t['sample_id']]; c=complex(float(old['cr']),float(old['ci'])); z=complex(*r['paths'][0]['target']) if r['status']=='TWO_PATH_CONDITIONAL_PASS' else None
            prior=complex(float(real[t['sample_id']]['C10_cr']),float(real[t['sample_id']]['C10_ci'])) if t['sample_id'] in real else complex(float(old['L80_DOP_ref_cr']),float(old['L80_DOP_ref_ci']))
            out.append(dict(**t,status=r['status'],cr_v55=c.real,ci_v55=c.imag,cr_c48=prior.real,ci_c48=prior.imag,cr_cont=z.real if z is not None else '',ci_cont=z.imag if z is not None else '',delta_v55=abs(z-c) if z is not None else '',delta_c48=abs(z-prior) if z is not None else '',path_drift=r.get('path_drift',''),errors=json.dumps(r['errors'])))
        need(not (OUT/'SUMMARY.csv').exists() and not (OUT/'MANIFEST.json').exists(),'final exists')
        with (OUT/'SUMMARY.csv').open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        write(OUT/'MANIFEST.json',dict(status='CONDITIONAL_CONTINUATION_NOT_GLOBAL_BRANCH_CERTIFICATION',n=len(rr),passed=sum(r['status']=='TWO_PATH_CONDITIONAL_PASS' for r in rr),plan_sha256=ph,chunks=hashes,summary_sha256=sha(OUT/'SUMMARY.csv'))); print('C49_PILOT_COMPLETE',len(rr))

def selftest():
    m=module(); x=np.array([.988623,math.log(.001223)]); c=complex(.9839048379947588,.017413677390796)
    # Approximate coordinates only: numerical smoke test, not a reference certification.
    z,d=correct(x,c,'B'); v=mode(m,x,z,'B'); xx=x+np.array([.0001,.0001]); zz,_,_,_,_=track(m,x,xx,z,'B'); zr,vr,_,_,_=track(m,xx,x,zz,'B'); ok,e=close(m,vr,v,LIM['endpoint_mode']); need(ok and abs(zr-z)<LIM['endpoint_c'],'selftest return'); print('C49_SELFTEST_ROUNDTRIP_PASS',cd(z),d,e)
    x=np.array([1.4893935131,math.log(.0364277664)]); z,d=correct(x,complex(.6704182942994006,6.205330042292159e-5),'B'); v=mode(m,x,z,'B'); xx=x+np.array([-.0001,.0001]); zz,_,_,_,_=track(m,x,xx,z,'B'); zr,vr,_,_,_=track(m,xx,x,zz,'B'); ok,e=close(m,vr,v,LIM['endpoint_mode']); need(ok and abs(zr-z)<LIM['endpoint_c'],'neutral selftest return'); print('C49_SELFTEST_NEUTRAL_PASS',cd(z),d,e)
    print('C49_SELFTEST_PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['selftest','prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'selftest':selftest,'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
