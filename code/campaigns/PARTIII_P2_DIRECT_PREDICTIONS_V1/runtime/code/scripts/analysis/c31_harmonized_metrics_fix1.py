#!/usr/bin/env python3
"""Post-hoc harmonization of Part III frozen pressure profiles; no model/solver calls."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

AN=Path('results/analysis'); L=Path('results/learning/global_pinn')
AB=AN/'C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json'
BF=AN/'C31_AB_FINAL_BENCHMARK_FREEZE_V1/MANIFEST.json'
B42=AN/'C31_B42_C2_N042_FINAL_3SEEDS_V1/FINAL_BASELINE_MANIFEST.json'
RUN=AN/'C31_AB_FINAL_REF2000_3METHODS_FIX1'; V55=AN/'C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
OUT=AN/'C31_AB_HARMONIZED_METRICS_FIX1'
EXPECTED={42:{34567:1991,12345:2000,54321:1985},41:{34567:1987,12345:None,54321:1970},40:{34567:1983,12345:1858,54321:1978},39:{34567:1975,12345:1955,54321:1974},38:{34567:1980,12345:1955,54321:1991},34:{34567:1975,12345:1972,54321:1991},30:{34567:1924,12345:1913,54321:1849},26:{34567:1939,12345:1896,54321:1981},22:{34567:1938,12345:1886,54321:1927}}
OLD_COUNTS={('A','direct'):1997,('A','pinn_seeded'):2000,('A','random'):144,('B','direct'):1991,('B','pinn_seeded'):1993,('B','random'):106}
METRICS=['ci_abs','ci_reg','omega_i_abs','c_complex_rel','cr_abs','cr_reg','ci_rel_unregularized','p_rel','p_overlap','q_rel_fd4','q_overlap_fd4','q_rel_fd2','q_overlap_fd2','q_rel_fd4_coarse','q_overlap_fd4_coarse']
FLAGS=['ci_abs_pass','ci_reg_pass','omega_i_abs_pass','complex_pass','positive_pass_h','p_rel_pass','p_overlap_pass','q_overlap_pass_fd4']
THRESHOLDS=dict(ci_abs=.01,ci_reg=.10,omega_i_abs=.002,c_complex_rel=.02,p_rel=.35,p_overlap=.90,q_overlap=.80,ci_regularization=.05,cr_regularization=.05,complex_floor=1e-12)

def need(ok,msg):
    if not bool(ok): raise RuntimeError('HARMONIZED_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,d):
    with Path(p).open('x') as f: json.dump(d,f,indent=2,allow_nan=False); f.write('\n')
def flags(q,k):
    v=q[k]; need(v.notna().all() and v.isin([True,False]).all(),'invalid boolean '+k); return v.to_numpy(dtype=bool)
def uniform_grid(y,n,lo,hi):
    y=np.asarray(y)
    need(y.shape==(n,) and np.isfinite(y).all() and np.all(np.diff(y)>0),f'invalid grid shape {y.shape}; expected {n}')
    h=float((y[-1]-y[0])/(n-1))
    need(np.allclose(y,np.linspace(lo,hi,n),rtol=0,atol=1e-10) and np.allclose(np.diff(y),h,rtol=0,atol=1e-10),f'unexpected grid range [{y[0]}, {y[-1]}] or spacing {h}')
    return h

def native_grid(y): return uniform_grid(y,376,0.,15.)
def grid(y): return uniform_grid(y,751,-15.,15.)

def reflect(p,y,branch):
    # V55 stores the positive half-domain. The frozen models and the
    # reconstructed classical profiles impose ordinary (not conjugate) parity.
    native_grid(y)
    need(branch in ('A','B') and p.shape[-1]==len(y),'reflection shape/branch')
    sign=-1 if branch=='A' else 1
    if branch=='A':
        valid=np.isfinite(p).all(axis=-1)
        pv=p[valid] if p.ndim==2 else p[None,:][np.atleast_1d(valid)]
        if len(pv):
            need(np.all(abs(pv[:,0])<=1e-8*np.maximum(1.,np.max(abs(pv),axis=1))), 'odd center inconsistent with reflection')
    yy=np.concatenate((-y[:0:-1],y))
    pp=np.concatenate((sign*p[..., :0:-1],p),axis=-1)
    grid(yy)
    return pp,yy
def deriv(p,h,stride=1,order=4):
    # Differentiate BEFORE masking. No boundary stencil is used inside |y|<=12.
    q=np.full(p.shape,np.nan+1j*np.nan,dtype=np.complex128); s=stride
    if order==2: q[...,s:-s]=(p[...,2*s:]-p[...,:-2*s])/(2*s*h)
    else: q[...,2*s:-2*s]=(p[...,:-4*s]-8*p[...,s:-3*s]+8*p[...,3*s:-s]-p[...,4*s:])/(12*s*h)
    return q

def modal(p,r,y):
    h=grid(y); mask=(abs(y)<=12+1e-12)&(abs(r)>.02*np.max(abs(r)))
    result={k:np.nan for k in METRICS[7:]}; result['mask_n']=int(mask.sum())
    if mask.sum()<2 or not np.isfinite(p).all() or not np.isfinite(r).all(): return result
    u=p[mask]; v=r[mask]; nu=np.linalg.norm(u); nv=np.linalg.norm(v)
    if nu<=0 or nv<=0: return result
    a=np.vdot(u,v)/np.vdot(u,u)
    result.update(p_rel=float(np.linalg.norm(a*u-v)/nv),p_overlap=float(np.clip(abs(np.vdot(u,v))/(nu*nv),0,1)))
    for label,s,order in [('fd4',1,4),('fd2',1,2),('fd4_coarse',2,4)]:
        u=deriv(p,h,s,order)[mask]; v=deriv(r,h,s,order)[mask]; nu=np.linalg.norm(u); nv=np.linalg.norm(v)
        if nu>0 and nv>0 and np.isfinite(u).all() and np.isfinite(v).all():
            result['q_rel_'+label]=float(np.linalg.norm(a*u-v)/nv)
            result['q_overlap_'+label]=float(np.clip(abs(np.vdot(u,v))/(nu*nv),0,1))
    return result

def evaluate(q,p,r,y,ref,method):
    need(len(q)==len(ref)==len(p)==len(r),'length mismatch')
    need(np.array_equal(q.sample_id,ref.sample_id),'CSV ID mismatch')
    need(p.shape==r.shape==(len(q),len(y)),'pressure shape mismatch')
    for k in ('Mach','alpha','cr_ref','ci_ref'): need(np.allclose(q[k],ref[k],atol=1e-12,rtol=0),'reference mismatch '+k)
    c=q.cr_pred.to_numpy()+1j*q.ci_pred.to_numpy(); cr=ref.cr_ref.to_numpy()+1j*ref.ci_ref.to_numpy()
    need(np.isfinite(cr).all() and np.all(cr.imag>0) and np.all(q.alpha>0),'invalid reference')
    valid_c=np.isfinite(c); valid_p=np.isfinite(p).all(axis=1)
    if method!='direct':
        valid_c &= flags(q,'root_accepted'); valid_p &= flags(q,'modal_available') & flags(q,'root_accepted')
    else: need(valid_c.all() and valid_p.all(),'invalid direct output')
    dci=np.where(valid_c,abs(c.imag-cr.imag),np.nan); dcr=np.where(valid_c,abs(c.real-cr.real),np.nan)
    d=pd.DataFrame(dict(ci_abs=dci,ci_reg=dci/np.maximum(abs(cr.imag),.05),omega_i_abs=q.alpha.to_numpy()*dci,c_complex_rel=np.where(valid_c,abs(c-cr)/np.maximum(abs(cr),1e-12),np.nan),cr_abs=dcr,cr_reg=dcr/np.maximum(abs(cr.real),.05),ci_rel_unregularized=dci/abs(cr.imag)))
    mm=[]
    for i in range(len(q)):
        if valid_p[i]: mm.append(modal(p[i],r[i],y))
        else: mm.append(dict({k:np.nan for k in METRICS[7:]},mask_n=0))
    d=pd.concat([d,pd.DataFrame(mm)],axis=1)
    d['ci_abs_pass']=d.ci_abs<=.01; d['ci_reg_pass']=d.ci_reg<=.10; d['omega_i_abs_pass']=d.omega_i_abs<=.002
    d['complex_pass']=d.c_complex_rel<.02; d['positive_pass_h']=valid_c&(c.imag>0)
    d['p_rel_pass']=d.p_rel<=.35; d['p_overlap_pass']=d.p_overlap>=.90
    for suffix in ('fd4','fd2','fd4_coarse'): d['q_overlap_pass_'+suffix]=d['q_overlap_'+suffix]>=.80
    d['part1_spectral_pass']=d[['ci_abs_pass','ci_reg_pass','omega_i_abs_pass']].all(axis=1)
    d['harmonized_spectral_pass']=d[['part1_spectral_pass','complex_pass','positive_pass_h']].all(axis=1)
    for suffix in ('fd4','fd2','fd4_coarse'):
        d['harmonized_modal_pass_'+suffix]=d[['p_rel_pass','p_overlap_pass','q_overlap_pass_'+suffix]].all(axis=1)
        d['harmonized_joint_pass_'+suffix]=d.harmonized_spectral_pass & d['harmonized_modal_pass_'+suffix]
    d['part1_six_criteria_pass']=d.part1_spectral_pass & d.harmonized_modal_pass_fd4
    d['derivative_pass_sensitive']=(d.q_overlap_pass_fd4!=d.q_overlap_pass_fd2)|(d.q_overlap_pass_fd4!=d.q_overlap_pass_fd4_coarse)
    d['joint_pass_sensitive']=(d.harmonized_joint_pass_fd4!=d.harmonized_joint_pass_fd2)|(d.harmonized_joint_pass_fd4!=d.harmonized_joint_pass_fd4_coarse)
    old=flags(q,'joint_positive_pass'); new=d.harmonized_joint_pass_fd4.to_numpy()
    d['old_joint_pass']=old; d['transition']=np.select([old&new,old&~new,~old&new],['BOTH_PASS','OLD_ONLY','HARMONIZED_ONLY'],default='BOTH_FAIL')
    d['valid_spectrum']=valid_c; d['valid_pressure']=valid_p
    d['failed_criteria']=[';'.join(k for k in FLAGS if not row[k]) for _,row in d[FLAGS].iterrows()]
    if method!='direct':
        qc=flags(q,'numeric_qc_pass'); d['harmonized_certified_joint_pass']=new&qc
        need(np.array_equal(old&qc,flags(q,'certified_joint_pass')),'original certified replay')
    else: d['harmonized_certified_joint_pass']=pd.NA
    # Original columns retained, new names do not overwrite any old column.
    need(not set(q)&set(d),'output column conflict')
    return pd.concat([q.reset_index(drop=True),d],axis=1)

def selftest():
    y=np.linspace(-15,15,751); h=grid(y); r=np.exp(-.1*y*y)*np.exp(.2j*y); p=(2-3j)*r
    m=modal(p,r,y); need(m['p_rel']<1e-14 and m['q_rel_fd4']<1e-12 and m['q_overlap_fd4']>1-1e-14,'gauge invariance')
    q=deriv(r,h); exact=(-.2*y+.2j)*r; mask=abs(y)<12
    need(np.linalg.norm((q-exact)[mask])/np.linalg.norm(exact[mask])<1e-6,'FD4 accuracy')
    z=modal(np.zeros_like(r),r,y); need(np.isnan(z['p_rel']),'zero mode')
    ref=pd.DataFrame(dict(sample_id=[0,1],Mach=[.5,.5],alpha=[.5,.5],cr_ref=[.5,.5],ci_ref=[.1,.1]))
    tab=ref.assign(cr_pred=[.5,.5],ci_pred=[.1,.106],joint_positive_pass=[True,True]); out=evaluate(tab,np.stack([p,p]),np.stack([r,r]),y,ref,'direct')
    need(out.harmonized_joint_pass_fd4.tolist()==[True,False],'spectral gate')
    tab=tab.assign(root_accepted=[True,False],modal_available=[True,False],numeric_qc_pass=[False,False],certified_joint_pass=[False,False],joint_positive_pass=[True,False]); out=evaluate(tab,np.stack([p,p]),np.stack([r,r]),y,ref,'pinn_seeded')
    need(out.harmonized_joint_pass_fd4.tolist()==[True,False] and not out.harmonized_certified_joint_pass.any(),'QC/root gate')
    yh=np.linspace(0,15,376)
    for branch,sgn in [('A',-1),('B',1)]:
        full=np.exp(-.1*y*y)*(1+.3j)*(y if branch=='A' else 1.)
        half=np.exp(-.1*yh*yh)*(1+.3j)*(yh if branch=='A' else 1.)
        got,yy=reflect(np.stack([half,half*complex(np.nan,np.nan)]),yh,branch)
        need(np.allclose(yy,y,atol=1e-14,rtol=0) and np.allclose(got[0],full,atol=1e-14,rtol=0),'parity reconstruction')
        need(np.isnan(got[1]).all(),'missing modes preserved')
        need(np.allclose(got[0,:375],sgn*got[0,:375:-1]),'parity reflection')
        m=modal((2-3j)*got[0],full,yy); need(m['p_rel']<1e-13 and m['q_rel_fd4']<1e-12 and m['q_overlap_fd4']>1-1e-14,'reflected gauge invariance')
        exact=(1+.3j)*np.exp(-.1*y*y)*((1-.2*y*y) if branch=='A' else -.2*y)
        q=deriv(got[0],grid(yy)); mask=abs(y)<=12
        need(np.linalg.norm((q-exact)[mask])/np.linalg.norm(exact[mask])<1e-6,'reflected derivative accuracy')
    try: reflect(np.ones(376,dtype=complex),yh,'A')
    except RuntimeError: pass
    else: raise RuntimeError('odd center guard failed')
    print('HARMONIZED_PARITY_SELFTEST_PASS',flush=True)
    print('HARMONIZED_SELFTEST_PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--selftest',action='store_true'); a=ap.parse_args(); selftest()
    if a.selftest: return
    need(Path.cwd().name=='Part_III','run from Part_III'); need(not OUT.exists(),'output already exists')
    hashes={}
    def verify(p,h):
        p=Path(p); need(not p.is_absolute() and '..' not in p.parts,'nonrelative source'); k=str(p)
        if k not in hashes: hashes[k]=sha(p)
        need(hashes[k]==h,'SHA mismatch '+k)
    verify(AB,'11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d'); verify(BF,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8'); verify(B42,'1382d94e6f42c483da2655f907effeedba39de168841ff77582f2011122ad0f3')
    ab=read(AB); bf=read(BF); b42=read(B42); need(ab['status']=='FINAL_AB_BASELINES_FROZEN' and bf['status']=='FINAL_BENCHMARK_FROZEN','freeze status')
    def av(p): verify(p,ab['source_sha256'][str(p)])
    def bv(p): verify(p,bf['source_sha256'][str(p)])
    bm=RUN/'RESULTS/MANIFEST.json'; bv(bm); verify(bm,bf['benchmark_manifest_sha256']); m=read(bm)
    need(m['status']=='FINAL_BENCHMARK_COMPLETE' and m['trainer_updates']==0 and m['n_method_point_evaluations']==12000 and len(m['chunk_manifests_sha256'])==240,'benchmark status')
    vm=V55/'MANIFEST_V55_QC_PROVISIONAL.json'; av(vm); v=read(vm); refp=V55/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; av(refp); verify(refp,v['output_sha256'][refp.name]); full=pd.read_csv(refp)
    need(len(full)==4000 and full.sample_id.is_unique,'REF count'); refs={}; pressures={}; grids={}; refm={}
    for b in ('A','B'):
        ref=full[full.branch==b].sort_values('sample_id').reset_index(drop=True); need(np.array_equal(ref.sample_id,np.arange(0 if b=='A' else 2000,2000 if b=='A' else 4000)),'REF IDs')
        mp=V55/f'MODES_{b}_2000_QC_PROVISIONAL.npz'; av(mp); verify(mp,v['output_sha256'][mp.name]); refm[b]=mp
        with np.load(mp,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ref.sample_id),'REF mode IDs'); y=z['y']; r=z['p_real']+1j*z['p_imag']
        h=native_grid(y); need(r.shape==(2000,len(y)) and np.isfinite(r).all() and np.all(np.linalg.norm(r,axis=1)>0),'REF modes'); refs[b]=ref; pressures[b]=r; grids[b]=y; print('V55_NATIVE_GRID_PASS',b,len(y),float(y[0]),float(y[-1]),h,flush=True)
    # Resolve and certify all extra realization metadata before scoring.
    extra=[]; failed=[]
    for seed in (12345,54321):
        x=b42['realizations'][str(seed)]; extra.append((42,seed,x['checkpoint'],x['checkpoint_sha256'],x['reference_summary'],x['reference_summary_sha256']))
    for camp,n in [('C31_B_C2_N_ABLATION_V1',15),('C31_B_C2_N_ABLATION_FINE_V1',9)]:
        paths=sorted((L/camp).glob('N*/seed*/PIPELINE_MANIFEST.json')); need(len(paths)==n,'ablation manifest count')
        for path in paths:
            av(path); x=read(path); N=int(x['N']); seed=int(x['seed'])
            if x['status']=='FULL_PIPELINE_COMPLETE': extra.append((N,seed,x['selected_checkpoint'],x['selected_checkpoint_sha256'],x['reference_summary'],x['reference_summary_sha256']))
            else:
                need(x['status']=='SCIENTIFIC_GATE_FAILED' and (N,seed)==(41,12345) and x['reference_evaluated'] is False,'unexpected failure'); failed.append(dict(budget=N,seed=seed,status=x['status'],manifest=str(path)))
    need(len(extra)==25 and len(set((x[0],x[1]) for x in extra))==25 and len(failed)==1,'extra scope')
    print('FROZEN_PROVENANCE_PASS',flush=True)
    OUT.mkdir(); (OUT/'BENCHMARK').mkdir(); (OUT/'ABLATIONS').mkdir()
    write(OUT/'PROTOCOL.json',dict(status='POST_HOC_PROTOCOL',thresholds=THRESHOLDS,strict_complex=True,other_thresholds_inclusive=True,pressure_mask='abs(y)<=12 (1e-12 coordinate tolerance); abs(reference pressure)>0.02*full_grid_max',inner_product='unweighted discrete Hermitian; uniform full reflected grid',native_grids={b:dict(n=len(y),lo=float(y[0]),hi=float(y[-1]),h=native_grid(y)) for b,y in grids.items()},full_grid=dict(n=751,lo=-15.,hi=15.,h=0.04),parity_extension='A odd, B even; no conjugation, center counted once; no interpolation; original arrays unchanged',parent_failed_script_sha256='cd7dae40183f3be0612797372c7367faca1d80cda9cb16f2c4a35c45c1f3faca',alignment='single optimal complex factor from pressure; same factor for derivative',derivative_primary='central fourth order h=0.04 before mask',derivative_sensitivity=['central second order h=0.04','central fourth order h=0.08 on same evaluation nodes'],derivative_status='FINITE_DIFFERENCE_APPROXIMATION_NOT_VERIFIED_AGAINST_PART_I_EVALUATOR',shooting_qc='original unchanged; certified=harmonized joint AND original numeric_qc_pass',all_evaluations_denominator=2000,missing_predictions_fail=True,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,selection_unchanged=True,seed_budget_for_shooting='original benchmark primary seeds; random has no model budget/seed',source_manuscript='Part I Evaluation protocol and success criteria, supplied 2026-11-29',script_sha256=sha(Path(__file__))))
    summaries=[]; stats=[]; transitions=[]; failure_rows=[]
    def record(group,b,method,N,seed,q,p):
        ref=refs[b]; y=grids[b]; p_full,y_full=reflect(p,y,b); r_full,yr=reflect(pressures[b],y,b); need(np.array_equal(y_full,yr),'reflected grid mismatch'); d=evaluate(q,p_full,r_full,y_full,ref,method); old=int(d.old_joint_pass.sum()); expected=OLD_COUNTS[b,method] if group=='BENCHMARK' else EXPECTED[N][seed]; need(old==expected,'old joint count replay')
        name=f'{b}_{method}_2000.csv' if group=='BENCHMARK' else f'B_N{N:03d}_seed{seed}.csv'; d.to_csv(OUT/group/name,index=False,mode='x')
        meta=dict(group=group,branch=b,method=method,budget=N,seed=seed,n=2000); row=dict(meta,old_joint=old,old_joint_pct=old/20)
        for k in FLAGS+['part1_spectral_pass','part1_six_criteria_pass','harmonized_spectral_pass','harmonized_modal_pass_fd4','harmonized_joint_pass_fd4','harmonized_joint_pass_fd2','harmonized_joint_pass_fd4_coarse','derivative_pass_sensitive','joint_pass_sensitive','valid_spectrum','valid_pressure']:
            row[k]=int(d[k].sum())
        row['harmonized_joint_pct']=row['harmonized_joint_pass_fd4']/20
        row['certified_joint']=int(d.harmonized_certified_joint_pass.sum()) if method!='direct' else None
        row['original_certified_joint']=int(d.certified_joint_pass.sum()) if method!='direct' else None
        for k in ('BOTH_PASS','OLD_ONLY','HARMONIZED_ONLY','BOTH_FAIL'): row[k]=int((d.transition==k).sum())
        summaries.append(row)
        for k in METRICS:
            vals=d[k].dropna(); stats.append(dict(meta,metric=k,valid_n=len(vals),mean=vals.mean(),median=vals.median(),p95=vals.quantile(.95),max=vals.max(),min=vals.min()))
        for k,vv in d.failed_criteria.value_counts().items(): failure_rows.append(dict(meta,failed_criteria=k or 'NONE',count=int(vv)))
        if row['derivative_pass_sensitive']:
            print('DERIVATIVE_SENSITIVITY_REVIEW',b,method,N,seed,row['derivative_pass_sensitive'],row['joint_pass_sensitive'],flush=True)
        print('HARMONIZED_GROUP_PASS',group,b,method,N,seed,'OLD',old,'NEW',row['harmonized_joint_pass_fd4'],'CERTIFIED',row['certified_joint'],flush=True)
    for b,method in OLD_COUNTS:
        pth=RUN/'RESULTS'/f'{b}_{method}_2000.csv'; bv(pth); verify(pth,m['artifacts_sha256'][pth.name]); q=pd.read_csv(pth); pp=[]
        for k in range(40):
            folder=RUN/'chunks'/f'{b}_{method}_{k:03d}'; cm=folder/'MANIFEST.json'; bv(cm); verify(cm,m['chunk_manifests_sha256'][str(cm)]); zmeta=read(cm); mp=folder/'MODES.npz'; bv(mp); verify(mp,zmeta['artifacts_sha256']['MODES.npz'])
            need(zmeta['status']=='PREDICTION_COMPLETE' and zmeta['branch']==b and zmeta['method']==method and zmeta['protocol_sha256']==m['protocol_sha256'],'chunk metadata')
            ids=refs[b].sample_id.to_numpy()[50*k:50*(k+1)]; need(zmeta['sample_ids']==ids.tolist(),'chunk manifest IDs')
            with np.load(mp,allow_pickle=False) as z:
                need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],grids[b]),'chunk grid/IDs'); pp.append(z['p_real']+1j*z['p_imag'])
        record('BENCHMARK',b,method,42 if method!='random' else None,(12345 if b=='A' else 34567) if method!='random' else None,q,np.concatenate(pp))
    for N,seed,cp,ch,sp,sh in sorted(extra):
        cp=Path(cp); sp=Path(sp); av(cp); verify(cp,ch); av(sp); verify(sp,sh); sm=read(sp)
        need(sm['status']=='DIRECT_EVALUATION_COMPLETE' and sm['checkpoint_sha256']==ch and sm['reference_csv_sha256']==hashes[str(refp)] and sm['reference_modes_sha256']==hashes[str(refm['B'])] and sm['supervision']==dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0),'ablation provenance')
        tab=sp.parent/'POINTWISE_B_2000.csv'; mp=sp.parent/'PREDICTED_MODES_B_2000.npz'
        for p in (tab,mp): av(p); verify(p,sm['artifacts_sha256'][p.name])
        q=pd.read_csv(tab)
        with np.load(mp,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],q.sample_id) and np.array_equal(z['y'],grids['B']),'ablation grid/IDs'); p=z['p_real']+1j*z['p_imag']
            for k,col in [('cr','cr_pred'),('ci','ci_pred'),('Mach','Mach'),('alpha','alpha')]: need(np.allclose(z[k],q[col],rtol=0,atol=1e-12),'ablation NPZ/CSV '+k)
        need(int(q.joint_positive_pass.sum())==sm['overall']['joint_positive_pass'],'original summary replay'); record('ABLATIONS','B','direct',N,seed,q,p)
    s=pd.DataFrame(summaries); need(len(s)==31 and int(s.n.sum())==62000,'evaluation total'); s.to_csv(OUT/'METRIC_COMPARISON.csv',index=False,mode='x'); pd.DataFrame(stats).to_csv(OUT/'ERROR_STATISTICS.csv',index=False,mode='x'); pd.DataFrame(failure_rows).to_csv(OUT/'FAILURE_CLASSIFICATION.csv',index=False,mode='x'); pd.DataFrame(failed).to_csv(OUT/'UNEVALUATED_REALIZATIONS.csv',index=False,mode='x')
    abls=s[((s.group=='ABLATIONS')|((s.group=='BENCHMARK')&(s.branch=='B')&(s.method=='direct')))]
    need(len(abls)==26,'ablation including primary B count'); rows=[]
    for N,g in abls.groupby('budget'):
        need(len(g)==(2 if N==41 else 3),'budget seed count'); x=g.harmonized_joint_pct; old=g.old_joint_pct
        rows.append(dict(budget=int(N),attempted=3,evaluated=len(g),old_mean_evaluated=old.mean(),new_mean_evaluated=x.mean(),new_std_evaluated=x.std(ddof=1),new_min_evaluated=x.min(),all_three_strictly_above_99=bool(len(g)==3 and (x>99).all()),complete_three_seeds=len(g)==3))
    pd.DataFrame(rows).to_csv(OUT/'BUDGET_ROBUSTNESS.csv',index=False,mode='x')
    artifacts={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    write(OUT/'MANIFEST.json',dict(status='HARMONIZED_FD_POSTPROCESS_COMPLETE',n_evaluations=62000,n_groups=31,n_unevaluated=1,derivative_sensitive=int(s.derivative_pass_sensitive.sum()),joint_sensitive=int(s.joint_pass_sensitive.sum()),part1_exact_derivative_equivalence_verified=False,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,baseline_selection_unchanged=True,old_qc_unchanged=True,training_updates=0,new_shooting=0,source_sha256=hashes,artifacts_sha256=artifacts))
    print(s[['group','branch','method','budget','seed','old_joint','harmonized_joint_pass_fd4','certified_joint','joint_pass_sensitive']].to_string(index=False)); print('HARMONIZED_FD_POSTPROCESS_COMPLETE 31 GROUPS 62000 EVALUATIONS'); print('NO_NEW_SHOOTING NO_TRAINING NO_FROZEN_FILES_MODIFIED')
if __name__=='__main__': main()
