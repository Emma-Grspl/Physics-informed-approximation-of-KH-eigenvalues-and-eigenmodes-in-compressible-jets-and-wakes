#!/usr/bin/env python3
"""Diagnostic only: independent linear pressure IVP, no PINN or REF-based shooting selection.
Preserve original c; independent local refinements are separately reported, never substitute outputs.
"""
import argparse, csv, hashlib, json, math, os, platform, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
H=BASE/'C48_HARMONIZATION_V1'; OUT=BASE/'C48_INDEPENDENT_PRESSURE_PILOT_V1'
REF=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')
CONT=Path('results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/CONTINUITY_ALL_4000.csv')
HSH='809a54e3cbfc8dbf918ae756658e8a86393df3089746996c031ade20b1772bab'
SSH='07e2a66ff41e1804cdb604017865edf0184a38c8037b9bba80046541b0b4ad54'
VSH='2653a47ff59a4000a2283e7ba320678ea684bb3eb6e3737a2b29874fc28d43cb'
CSH='e95663eb7ebea632c3a2fa2e9d7f8670c313f11a1d397e0ca8a6558c191aaaae'
# Fixed before execution; diagnostic thresholds, NOT a certification policy change.
LEVELS=[('L20_DOP',20.,.2,1e-11,1e-13,'DOP853'),('L40_DOP',40.,.15,1e-12,1e-14,'DOP853'),('L60_DOP',60.,.1,1e-12,1e-14,'DOP853'),('L40_RK45',40.,.15,1e-11,1e-13,'RK45')]
LIMITS=dict(center_projective=1e-8,component_drift=1e-7,pressure_rel=1e-3,gradient_rel=1e-3,tail_robin_rel=1e-5,local_radius=1e-5)
Y=np.linspace(0,12,301)
GROUP=5

def need(ok,msg):
    if not ok: raise RuntimeError('C48_PRESSURE_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def verify(p,s): need(sha(p)==s,'SHA '+str(p))
def df(p): return pd.read_csv(p,float_precision='round_trip')
def finite(x): return bool(np.all(np.isfinite(x)))
def exact_rows(q): return json.loads(q.to_json(orient='records',double_precision=15))

def kappa(M,a,c):
    z=a*np.sqrt(complex(1-M*M*c*c)); return z if z.real>=0 else -z

def ivp(M,a,c,branch,level,full=True):
    name,L,h,rt,at,method=level
    k=kappa(M,a,c); need(c.imag>0 and k.real>0,'nondecaying candidate')
    # p'=q, q'=2U'/(U-c) q + a^2[1-M^2(U-c)^2] p.
    # Inward propagation removes the need to divide by p at its zeros.
    def rhs(y,z):
        e=math.exp(-2*abs(y)); u=4*e/(1+e)**2; up=-2*u*math.tanh(y); d=u-c
        return np.array([z[1],2*up/d*z[1]+a*a*(1-M*M*d*d)*z[0]],complex)
    sol=solve_ivp(rhs,(L,0.),np.array([1.,-k],complex),method=method,rtol=rt,atol=at,max_step=h,dense_output=full)
    need(sol.success and finite(sol.y[:,-1]),f'{name} IVP: {sol.message}')
    p0,q0=sol.y[:,-1]; scale=max(1.,a); den=np.hypot(abs(p0),abs(q0)/scale); need(np.isfinite(den) and den>0,'center scale')
    # Phase-invariant norm of central boundary residual; complex residual itself for local root correction.
    res=(p0 if branch=='A' else q0/scale)/den
    if not full: return res
    p1=sol.sol(1.)[0]; need(abs(p1)>0 and finite(p1),'gauge p(1)')
    pp,qq=sol.sol(Y)/p1; tail_p,tail_q=sol.sol(np.array([15.,18.]))/p1
    rel=np.abs(tail_q+k*tail_p)/np.maximum(np.maximum(abs(tail_q),abs(k*tail_p)),1e-12)
    need(finite(pp) and finite(qq) and finite(rel),'nonfinite independent mode')
    return dict(center=float(abs(res)),kappa_real=float(k.real),kappa_imag=float(k.imag),tail_robin_rel=float(rel.max()),boundary_amplitude=float(abs(1/p1)),p=pp,q=qq,nfev=int(sol.nfev))

def align(p,q,r):
    den=np.vdot(p,p).real; need(den>0 and np.linalg.norm(r)>0,'zero mode')
    f=np.vdot(p,r)/den; return f,float(np.linalg.norm(f*p-r)/np.linalg.norm(r)),float(abs(np.vdot(p,r))/(np.linalg.norm(p)*np.linalg.norm(r)))
def compare(x,y):
    fac,pe,ov=align(x['p'],x['q'],y['p']); qe=float(np.linalg.norm(fac*x['q']-y['q'])/max(np.linalg.norm(y['q']),1e-300)); return dict(p_rel=pe,p_overlap=ov,q_rel=qe)

def refine(M,a,c,br,lev):
    # Each level starts at the ORIGINAL c. No use of mode or reference agreement in selection.
    # Fixed local radius and positivity. Boundary-constrained solutions are not silently accepted.
    rad=LIMITS['local_radius']; lo=np.array([-1.,max(-1.,(1e-12-c.imag)/rad)]); hi=np.ones(2)
    def f(x):
        z=c+rad*complex(*x); v=ivp(M,a,z,br,lev,False); return np.array([v.real,v.imag])
    def jac(x):
        cols=[]
        for i in range(2):
            v=x.copy(); w=x.copy(); v[i]=min(hi[i],v[i]+.001); w[i]=max(lo[i],w[i]-.001); cols.append((f(v)-f(w))/(v[i]-w[i]))
        return np.stack(cols,axis=1)
    z=least_squares(f,np.zeros(2),jac=jac,bounds=(lo,hi),xtol=1e-11,ftol=1e-11,gtol=1e-13,max_nfev=40)
    cf=c+rad*complex(*z.x); out=ivp(M,a,cf,br,lev); return cf,out,dict(optimizer_success=bool(z.success),active_bound=bool(np.any(z.active_mask) or np.any(abs(z.x)>0.999)),nfev=int(z.nfev),center=out['center'],delta_cr=float(abs(cf.real-c.real)),delta_ci=float(abs(cf.imag-c.imag)),cr=float(cf.real),ci=float(cf.imag))

def load_plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['h_sha256']==HSH and p['levels']==[list(x) for x in LEVELS] and p['limits']==LIMITS,'plan contract'); verify(H/'MANIFEST.json',HSH); return p

def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard')
    verify(H/'MANIFEST.json',HSH); hm=read(H/'MANIFEST.json'); need(hm['status']=='C48_HARMONIZATION_COMPLETE','harmonization status')
    verify(BASE/'FINAL_SCORE_V1/MANIFEST.json',SSH); verify(REF/'MANIFEST_V55_QC_PROVISIONAL.json',VSH); verify(CONT,CSH)
    pilot=H/'QC_DOMAIN_PILOT_CANDIDATES.csv'; verify(pilot,hm['artifacts_sha256'][pilot.name]); q=df(pilot); need(len(q)==55 and not q.duplicated(['branch','method','seed','sample_id']).any(),'shooting pilot IDs')
    cases=[]
    for r in q.to_dict('records'):
        # Only the shooting candidate coordinates and its actual converged eigenvalue.
        cases.append(dict(kind='shooting',branch=r['branch'],method=r['method'],seed=int(r['seed']),sample_id=int(r['sample_id']),Mach=float(r['Mach']),alpha=float(r['alpha']),cr=float(r['cr_pred']),ci=float(r['ci_pred']),qc_pattern=str(r['qc_pattern']).zfill(5),historical_boundary=float(r['boundary_amplitude'])))
    v=read(REF/'MANIFEST_V55_QC_PROVISIONAL.json'); rp=REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; verify(rp,v['output_sha256'][rp.name]); ref=df(rp).sort_values('sample_id'); ct=df(CONT).sort_values('sample_id'); need(np.array_equal(ref.sample_id,np.arange(4000)) and np.array_equal(ct.sample_id,ref.sample_id),'reference IDs'); need(np.allclose(ct[['Mach','alpha','cr_ref','ci_ref']],ref[['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-9) and np.array_equal(ct.branch,ref.branch),'reference alignment')
    need(ct.review_flag.isin([True,False]).all(),'review flags'); need(ct.groupby('branch').review_flag.sum().to_dict()=={'A':32,'B':48},'review counts')
    for b in ['A','B']:
        z=ct[ct.branch==b]; controls=z[~z.review_flag].sort_values(['alpha','sample_id']); controls=controls.iloc[np.linspace(0,len(controls)-1,10,dtype=int)]; sel=pd.concat([z[z.review_flag],controls]);
        for r in sel.to_dict('records'):
            exact=ref.iloc[int(r['sample_id'])]
            cases.append(dict(kind='reference',branch=b,method='V55',seed=0,sample_id=int(r['sample_id']),Mach=float(exact['Mach']),alpha=float(exact['alpha']),cr=float(exact['cr_ref']),ci=float(exact['ci_ref']),review_flag=bool(r['review_flag']),nearest_sample_id=int(r['nearest_sample_id'])))
    need(len(cases)==155,'case count'); need(all(r['branch'] in ('A','B') and r['alpha']>0 and r['ci']>0 and finite([r['Mach'],r['alpha'],r['cr'],r['ci']]) for r in cases),'candidate validity')
    for i,r in enumerate(cases): r['case_id']=i
    tmp=Path(tempfile.mkdtemp(prefix='.C48_INDEPENDENT_PRESSURE_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',dict(status='DIAGNOSTIC_PILOT_NOT_CERTIFICATION',script_sha256=sha(__file__),h_sha256=HSH,score_sha256=SSH,v55_sha256=VSH,continuity_sha256=CSH,levels=LEVELS,limits=LIMITS,group_size=GROUP,n_cases=len(cases),cases=cases,selection='55 C48 frozen shooting pilot; 80 V56 flagged references; 20 deterministic alpha controls; no REF-guided shooting selection'))
    tmp.rename(OUT); print('C48_PRESSURE_PREPARE_PASS',len(cases),'CASES',math.ceil(len(cases)/GROUP),'TASKS',sha(OUT/'PLAN.json'))

def old_mode(r):
    sid=r['sample_id']; b=r['branch']
    if r['kind']=='reference':
        v=read(REF/'MANIFEST_V55_QC_PROVISIONAL.json'); verify(REF/'MANIFEST_V55_QC_PROVISIONAL.json',VSH); f=REF/f'MODES_{b}_2000_QC_PROVISIONAL.npz'; verify(f,v['output_sha256'][f.name])
    else:
        sm=read(BASE/'FINAL_SCORE_V1/MANIFEST.json'); verify(BASE/'FINAL_SCORE_V1/MANIFEST.json',SSH); method=r['method']; sub='RANDOM' if method=='random' else 'PINN_SEEDED'; j=(sid-(2000 if b=='B' else 0))//50; folder=BASE/sub/'chunks'/f'{b}_{method}_{r["seed"]}_{j:03d}'; mf=folder/'MANIFEST.json'; verify(mf,sm['chunk_manifest_sha256'][str(mf)]); m=read(mf); f=folder/'MODES.npz'; verify(f,m['artifacts_sha256'][f.name]); pred=folder/'PREDICTIONS.csv'; verify(pred,m['artifacts_sha256'][pred.name]); d=df(pred); v=d[d.sample_id==sid]; need(len(v)==1,'shooting row'); need(np.allclose(v[['Mach','alpha','cr_pred','ci_pred']].to_numpy(float)[0],[r['Mach'],r['alpha'],r['cr'],r['ci']],atol=1e-12,rtol=0),'shooting original candidate')
    with np.load(f,allow_pickle=False) as z:
        ids=z['sample_id']; i=np.where(ids==sid)[0]; need(len(i)==1,'old mode id'); y=z['y']; p=z['p_real'][i[0]]+1j*z['p_imag'][i[0]]; need(y[0]<=1e-10 and y[-1]>=12-1e-10 and finite(p),'old mode support'); return np.interp(Y,y,p.real)+1j*np.interp(Y,y,p.imag)

def one(r):
    start=time.perf_counter(); M,a,c,br=r['Mach'],r['alpha'],complex(r['cr'],r['ci']),r['branch']; old=old_mode(r); row=dict(r); details={}; arrays={}; fixed={}; refined={}; errors={}
    for lev in LEVELS:
        nm=lev[0]
        try:
            x=ivp(M,a,c,br,lev); fixed[nm]=x; arrays[nm+'_p']=x['p']; arrays[nm+'_q']=x['q']; _,pe,ov=align(x['p'],x['q'],old); details[nm]={k:v for k,v in x.items() if k not in ('p','q')}; details[nm].update(old_p_rel=pe,old_p_overlap=ov); fac=np.vdot(x['p'],old)/np.vdot(x['p'],x['p']); qfd=(old[:-4]-8*old[1:-3]+8*old[3:-1]-old[4:])/(12*(Y[1]-Y[0])); details[nm]['old_fd4_q_rel']=float(np.linalg.norm(fac*x['q'][2:-2]-qfd)/max(np.linalg.norm(qfd),1e-300))
        except Exception as e: errors[nm]=repr(e)
    for lev in LEVELS[1:3]:
        nm=lev[0]+'_LOCAL_REFINE'
        try:
            cf,x,rr=refine(M,a,c,br,lev); refined[nm]=(cf,x,rr); arrays[nm+'_p']=x['p']; arrays[nm+'_q']=x['q']; _,pe,ov=align(x['p'],x['q'],old); details[nm]=dict(rr,old_p_rel=pe,old_p_overlap=ov,tail_robin_rel=x['tail_robin_rel'],boundary_amplitude=x['boundary_amplitude'])
        except Exception as e: errors[nm]=repr(e)
    pair={}; names=[v[0] for v in LEVELS]
    for name in names:
        if name in fixed and 'L60_DOP' in fixed: pair[name+'_vs_L60']=compare(fixed[name],fixed['L60_DOP'])
    fixed_ok=len(fixed)==4 and all(x['center']<=LIMITS['center_projective'] and x['tail_robin_rel']<=LIMITS['tail_robin_rel'] for x in fixed.values()) and all(x['p_rel']<=LIMITS['pressure_rel'] and x['q_rel']<=LIMITS['gradient_rel'] for x in pair.values()) and all(details[n]['old_p_rel']<=LIMITS['pressure_rel'] for n in fixed)
    ref_ok=False; drift=None; shape=None
    if len(refined)==2:
        vals=list(refined.values()); drift=max(abs(vals[0][0].real-vals[1][0].real),abs(vals[0][0].imag-vals[1][0].imag)); shape=compare(vals[0][1],vals[1][1]); ref_ok=drift<=LIMITS['component_drift'] and all(z[2]['center']<=LIMITS['center_projective'] and not z[2]['active_bound'] and max(z[2]['delta_cr'],z[2]['delta_ci'])<=LIMITS['component_drift'] and z[1]['tail_robin_rel']<=LIMITS['tail_robin_rel'] for z in vals) and shape['p_rel']<=LIMITS['pressure_rel'] and shape['q_rel']<=LIMITS['gradient_rel']
    row.update(status='FIXED_AND_LOCAL_STABLE' if fixed_ok and ref_ok else 'REVIEW_REQUIRED',fixed_stable=bool(fixed_ok),local_refinement_stable=bool(ref_ok),fixed_levels=len(fixed),refined_levels=len(refined),refined_component_drift=drift,refined_shape=shape,levels=details,pairwise_fixed=pair,errors=errors,elapsed_s=time.perf_counter()-start)
    return row,arrays

def chunk(task):
    p=load_plan(); n=math.ceil(len(p['cases'])/GROUP); need(0<=task<n,'task range'); dst=OUT/'chunks'/f'{task:03d}'; need(not dst.exists(),'chunk already exists'); tmp=Path(tempfile.mkdtemp(prefix=f'.{task:03d}_',dir=OUT/'chunks')); results=[]; arrays={'y':Y}
    for r in p['cases'][task*GROUP:(task+1)*GROUP]:
        row,arr=one(r); results.append(row); arrays.update({f"case{r['case_id']:03d}_{k}":v for k,v in arr.items()}); print('C48_PRESSURE_CASE',r['case_id'],r['kind'],r['branch'],r['sample_id'],row['status'],row['fixed_levels'],row['refined_levels'],row['errors'],flush=True)
    np.savez_compressed(tmp/'MODES.npz',**arrays); write(tmp/'RESULTS.json',dict(task=task,plan_sha256=sha(OUT/'PLAN.json'),cases=results,mode_sha256=sha(tmp/'MODES.npz'),node=platform.node())); tmp.rename(dst); print('C48_PRESSURE_CHUNK_COMPLETE',task,len(results))

def status(final=False):
    p=load_plan(); ph=sha(OUT/'PLAN.json'); rows=[]; missing=[]; n=math.ceil(len(p['cases'])/GROUP)
    for task in range(n):
        d=OUT/'chunks'/f'{task:03d}'
        if not d.exists(): missing.append(task); continue
        j=read(d/'RESULTS.json'); need(j['task']==task and j['plan_sha256']==ph,'chunk provenance'); verify(d/'MODES.npz',j['mode_sha256']); need([r['case_id'] for r in j['cases']]==[r['case_id'] for r in p['cases'][task*GROUP:(task+1)*GROUP]],'chunk coverage'); rows+=j['cases']
    print('C48_PRESSURE_CHUNKS',n-len(missing),'EXPECTED',n,'MISSING',missing); print('CASES',len(rows))
    if rows:
        flat=[]
        for r in rows:
            z={k:v for k,v in r.items() if k not in ('levels','pairwise_fixed','errors','refined_shape')}
            for k,v in r['levels'].items():
                for name,val in v.items(): z[k+'_'+name]=val
            for k,v in r['pairwise_fixed'].items():
                for name,val in v.items(): z[k+'_'+name]=val
            z['errors']=json.dumps(r['errors']); flat.append(z)
        f=pd.DataFrame(flat); print(f.groupby(['kind','branch','method','status']).size().to_string())
    if final:
        need(not missing and len(rows)==len(p['cases']),'incomplete pilot'); need(not (OUT/'SUMMARY.csv').exists(),'summary already exists'); f.to_csv(OUT/'SUMMARY.csv',index=False,mode='x'); write(OUT/'SUMMARY_MANIFEST.json',dict(status='DIAGNOSTIC_COMPLETE_NOT_CERTIFICATION',plan_sha256=ph,summary_sha256=sha(OUT/'SUMMARY.csv'),chunks={str(i):sha(OUT/'chunks'/f'{i:03d}'/'RESULTS.json') for i in range(n)},n=len(rows))); print('C48_PRESSURE_PILOT_COMPLETE',len(rows),'NOT_CERTIFICATION')

def selftest():
    # Independent equation, exact homogeneous exterior: check Robin sign and gauge.
    c=complex(.3,.1); z=kappa(.7,.5,c); need(z.real>0,'decay branch'); need(abs(z*z-.5**2*(1-.7**2*c*c))<1e-14,'dispersion')
    r=np.exp(-z*Y); x={'p':r,'q':-z*r}; y={'p':(2+3j)*r,'q':(2+3j)*(-z*r)}; m=compare(x,y); need(m['p_rel']<1e-14 and m['q_rel']<1e-14,'gauge invariance')
    print('C48_PRESSURE_SELFTEST_PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['selftest','prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'selftest':selftest,'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
