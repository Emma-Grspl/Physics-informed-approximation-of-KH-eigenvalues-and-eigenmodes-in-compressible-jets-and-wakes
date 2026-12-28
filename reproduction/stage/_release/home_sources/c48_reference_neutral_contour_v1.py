#!/usr/bin/env python3
"""Targeted near-neutral diagnostic, not branch certification. Immutable input V55/C48.
Upper complex-y contours avoid U(y)=c poles below the real axis for positive ci.
Real-axis mode and central residual verification remains mandatory and separate.
"""
import argparse, importlib.util, math, json, time, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
PRE=BASE/'C48_REFERENCE_MATCHING_AUDIT_V1'; OUT=BASE/'C48_REFERENCE_NEUTRAL_CONTOUR_V1'
PRE_SHA='b90404579cfb077edff75d37ccd399cb8006a4774a5c338891b7a94e410e7cba'
AUDIT_SHA='4ec191827dc00a1035abc58ef5463a0e8ed99937375210fb9240a7a822e86d37'
SCRIPT=Path(__file__).resolve().with_name('c48_reference_matching_audit_v1.py')
import hashlib
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def need(x,s):
    if not x: raise RuntimeError(s)
def verify(p,s): need(sha(p)==s,'SHA '+str(p))
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def modules():
    verify(SCRIPT,AUDIT_SHA); sp=importlib.util.spec_from_file_location('audit',SCRIPT); a=importlib.util.module_from_spec(sp); sp.loader.exec_module(a); return a,a.module()
# same correction radius and acceptance thresholds as V2; tighter root target for diagnosis
LEVELS=[('C03',40.,.03,.08,2.5e-14,1e-16),('C06',60.,.06,.06,2.5e-14,1e-16),('C10',80.,.10,.04,2.5e-14,1e-16)]
RAD=1e-5; TARGET=1e-13; DRIFT=1e-7

def det(M,a,c,lev):
    _,L,H,h,rt,at=lev
    k=a*np.sqrt(complex(1-M*M*c*c)); k=k if k.real>0 else -k
    need(c.imag>0 and k.real>0,'nondecaying')
    # join at real y=2, above the positive-real critical layer on the left.
    def rhs(x,z,contour):
        if contour:
            y=x+1j*H*np.sin(np.pi*x/2)**2
            dy=1+1j*H*np.pi/2*np.sin(np.pi*x)
        else: y=x; dy=1
        u=1/np.cosh(y)**2; up=-2*u*np.tanh(y); d=u-c
        return dy*np.array([z[1],2*up/d*z[1]+a*a*(1-M*M*d*d)*z[0]],complex)
    def integ(span,z,contour):
        s=solve_ivp(lambda x,z:rhs(x,z,contour),span,np.array(z,complex),method='DOP853',rtol=rt,atol=at,max_step=h)
        need(s.success and np.isfinite(s.y).all(),s.message);return s.y[:,-1]
    l=integ((0,2),[1,0],True); r=integ((L,2),[1,-k],False)
    # normalize without dividing by p; remove common phase using fixed dominant component
    def unit(v):
        j=np.argmax(abs(v)); return v/np.linalg.norm(v)*np.conj(v[j])/abs(v[j])
    l=unit(l);r=unit(r);return l[0]*r[1]-l[1]*r[0]

def refine(M,a,c,lev):
    z=c; n=0
    def f(w):
        nonlocal n
        n+=1; return det(M,a,w,lev)
    def valid(w): return w.imag>1e-12 and max(abs((w-c).real),abs((w-c).imag))<.999*RAD
    for _ in range(10):
        v=f(z)
        if abs(v)<=TARGET: break
        h=1e-8; cols=[]
        for dz in [h,1j*h]:
            d=(f(z+dz)-f(z-dz))/(2*h);cols.append([d.real,d.imag])
        delta=complex(*np.linalg.solve(np.array(cols).T,-np.array([v.real,v.imag])))
        for scale in [1.,.5,.25,.125,.0625]:
            w=z+scale*delta
            if valid(w) and abs(f(w))<abs(v): z=w;break
        else: break
    return z,float(abs(f(z))),float(max(abs((z-c).real),abs((z-c).imag))),n

def inputs():
    a,m=modules(); verify(PRE/'MANIFEST.json',PRE_SHA); v=read(PRE/'MANIFEST.json'); need(v['n']==4000 and v['status']=='EXHAUSTIVE_REFERENCE_AUDIT_NOT_BRANCH_CERTIFICATION','manifest');
    for p,h in v['artifacts_sha256'].items(): verify(PRE/p,h)
    d=pd.read_csv(PRE/'SUMMARY.csv',float_precision='round_trip'); need(np.array_equal(d.sample_id,np.arange(4000)),'coverage'); q=d[d.audit_status=='REVIEW_REQUIRED']; need(len(q)==42 and set(q.branch)=={'B'},'42 B')
    # 8 deterministic controls in the same near-neutral band, 4 stable and 4 materially refined if available.
    controls=[]
    for status in ['ORIGINAL_AND_SMALL_REFINEMENT','MATERIAL_REFINEMENT']:
        t=d[(d.branch=='B') & (d.audit_status==status) & (d.Mach>=1.45) & (d.ci<.0005)].sort_values(['ci','sample_id']); need(len(t)>=4,'control coverage'); controls.extend(t.iloc[np.linspace(0,len(t)-1,4,dtype=int)].sample_id.tolist())
    cols=['sample_id','Mach','alpha','cr','ci','branch','audit_status','review_flag','nearest_sample_id']
    rows=d[d.sample_id.isin(q.sample_id.tolist()+controls)][cols].to_dict('records'); need(len(rows)==50,'case count')
    return a,m,rows

def prepare():
    need(not OUT.exists(),'output exists'); a,m,rows=inputs(); tmp=Path(tempfile.mkdtemp(prefix='.NEUTRAL_',dir=BASE));(tmp/'chunks').mkdir();write(tmp/'PLAN.json',dict(script_sha256=sha(__file__),source_sha256=PRE_SHA,levels=LEVELS,cases=rows));tmp.rename(OUT); print('NEUTRAL_PREPARE 42 REVIEW 8 CONTROL 50 TASKS')
def plan():
    p=read(OUT/'PLAN.json');need(p['script_sha256']==sha(__file__) and p['source_sha256']==PRE_SHA and p['levels']==[list(x) for x in LEVELS] and len(p['cases'])==50,'plan');verify(PRE/'MANIFEST.json',PRE_SHA);return p

def one(r,m,oldp):
    c=complex(r['cr'],r['ci']); M=r['Mach'];a=r['alpha']; row=dict(r); arrays={};roots=[]; errors={};t=time.perf_counter()
    for lev in LEVELS:
        name=lev[0]
        try:
            z,res,delta,n=refine(M,a,c,lev);roots.append(z);row.update({name+'_cr':z.real,name+'_ci':z.imag,name+'_det':res,name+'_delta':delta,name+'_nfev':n,name+'_original_det':float(abs(det(M,a,c,lev)))})
        except Exception as e: errors[name]=repr(e)
    ok=len(roots)==3 and all(row[x[0]+'_det']<=TARGET and row[x[0]+'_delta']<.999*RAD for x in LEVELS)
    drift=max((max(abs((x-y).real),abs((x-y).imag)) for x in roots for y in roots),default=None); ok=bool(ok and drift<=DRIFT)
    row.update(contour_pass=ok,contour_drift=drift,real_axis_pass=False)
    if ok:
        z=roots[-1];xs={}
        for lev in m.LEVELS:
            n=lev[0]
            try:
                x=m.matching(M,a,z,'B',lev,True);xs[n]=x; arrays[n+'_p']=x['p'];arrays[n+'_q']=x['q'];row.update({n+'_'+k:v for k,v in x.items() if k not in ('p','q')});row[n+'_old_p_rel']=m.old_error(x,oldp)
            except Exception as e: errors[n]=repr(e)
        if len(xs)==4:
            ref=xs['L80_DOP'];checks=[]
            for n,x in xs.items():
                v=m.compare(x,ref);row.update({n+'_vs_L80_'+k:w for k,w in v.items()}); checks.append(x['match']<=m.LIMITS['match'] and x['center']<=m.LIMITS['center'] and x['robin']<=m.LIMITS['robin'] and row[n+'_old_p_rel']<=m.LIMITS['p_rel'] and v['p_rel']<=m.LIMITS['p_rel'] and v['q_rel']<=m.LIMITS['q_rel'])
            row['real_axis_pass']=bool(all(checks))
    row.update(errors=errors,elapsed_s=time.perf_counter()-t,status='CONTOUR_AND_REAL_PASS' if row['real_axis_pass'] else 'CONTOUR_ONLY' if ok else 'REVIEW_REQUIRED');return row,arrays

def chunk(i):
    p=plan();need(0<=i<50,'task');a,m=modules();r=p['cases'][i];r=dict(r);r.update(case_id=r['sample_id'],kind='reference',method='V55',seed=0);adapter=a.CachedModes(m,a.bank_sources());oldp=adapter.old_mode(r); row,arrays=one(r,m,oldp); dst=OUT/'chunks'/f'{i:03d}';need(not dst.exists(),'chunk exists');tmp=Path(tempfile.mkdtemp(prefix=f'.{i:03d}_',dir=OUT/'chunks'));np.savez_compressed(tmp/'MODES.npz',y=m.Y,**arrays);write(tmp/'RESULT.json',dict(task=i,plan_sha256=sha(OUT/'PLAN.json'),mode_sha256=sha(tmp/'MODES.npz'),row=row));tmp.rename(dst);print('NEUTRAL_CASE',r['sample_id'],row['status'],row['errors'])
def status(final=False):
    p=plan();rows=[];hashes={};missing=[]
    for i,r in enumerate(p['cases']):
        d=OUT/'chunks'/f'{i:03d}';f=d/'RESULT.json'
        if not f.exists():missing.append(i);continue
        x=read(f);need(x['task']==i and x['plan_sha256']==sha(OUT/'PLAN.json') and x['row']['sample_id']==r['sample_id'],'chunk');verify(d/'MODES.npz',x['mode_sha256']);rows.append(x['row']);hashes[str(i)]=sha(f)
    print('NEUTRAL_CHUNKS',len(rows),'EXPECTED 50 MISSING',missing)
    if rows:
        d=pd.DataFrame(rows);print(d.groupby(['audit_status','status']).size().to_string())
    if final:
        need(not missing,'incomplete');d.to_csv(OUT/'SUMMARY.csv',index=False,mode='x');write(OUT/'MANIFEST.json',dict(status='DIAGNOSTIC_NOT_BRANCH_CERTIFICATION',n=50,plan_sha256=sha(OUT/'PLAN.json'),chunks=hashes,summary_sha256=sha(OUT/'SUMMARY.csv')));print('NEUTRAL_COMPLETE 50 NOT_CERTIFICATION')
def selftest():
    M,a,c=1.4542362046,.0250771257,complex(.6871834054498857,.0001775996837807);zz=[]
    for lev in LEVELS:
        z,res,delta,n=refine(M,a,c,lev);print('SELFTEST',lev[0],z,res,delta,n,flush=True);need(res<=TARGET and delta<RAD,'root');zz.append(z)
    need(max(abs(z-w) for z in zz for w in zz)<DRIFT,'contour drift');print('NEUTRAL_SELFTEST_PASS')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final','selftest']);ap.add_argument('--task',type=int);x=ap.parse_args();{'prepare':prepare,'chunk':lambda:chunk(x.task),'status':status,'final':lambda:status(True),'selftest':selftest}[x.mode]()
