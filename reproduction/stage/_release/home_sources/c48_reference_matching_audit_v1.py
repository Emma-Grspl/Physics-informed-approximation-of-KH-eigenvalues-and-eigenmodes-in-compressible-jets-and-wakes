#!/usr/bin/env python3
"""Exhaustive V55 reference matching audit. No replacement, training, or branch certification.
Reuse 100 sealed reference pilot rows; evaluate the remaining 3900 with exactly V2.
"""
import argparse, importlib.util, json, math, os, platform, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
PILOT=BASE/'C48_PRESSURE_MATCHING_PILOT_V2'
OUT=BASE/'C48_REFERENCE_MATCHING_AUDIT_V1'
REF=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')
CONT=Path('results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/CONTINUITY_ALL_4000.csv')
PILOT_SHA='5f1e8f7c4bd2f0a98c6c746ad2222795c0e69cb18618a03c985f760bbc49ba0d'
PILOT_PLAN='d3d5b35e86f9b710eaf2240bdb77c8800f71faaa40ae624c356924f0811640fc'
V55_SHA='2653a47ff59a4000a2283e7ba320678ea684bb3eb6e3737a2b29874fc28d43cb'
CONT_SHA='e95663eb7ebea632c3a2fa2e9d7f8670c313f11a1d397e0ca8a6558c191aaaae'
V2_SHA='3b49c59e4ae196f99564cde8c97813863ac7bef7ed7720816f83b55ae3ee13eb'
V1_SHA='65ea2a80a476ee329a15e7d158cc58243cec73f685cd78f2f91ebfc20dcef854'
GROUP=20

def need(ok,msg):
    if not ok: raise RuntimeError('C48_REF_STOP: '+str(msg))

def sha(p):
    import hashlib
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def verify(p,s): need(sha(p)==s,'SHA '+str(p))
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def df(p): return pd.read_csv(p,float_precision='round_trip')
def module():
    p=Path(__file__).resolve().with_name('c48_pressure_matching_pilot_v2.py'); verify(p,V2_SHA)
    verify(p.with_name('c48_independent_pressure_pilot_v1.py'),V1_SHA)
    sp=importlib.util.spec_from_file_location('c48_matching_v2',p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def bank_sources():
    p=REF/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(p,V55_SHA); v=read(p)
    out={str(p):V55_SHA,str(CONT):CONT_SHA}
    for name in ['CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv','MODES_A_2000_QC_PROVISIONAL.npz','MODES_B_2000_QC_PROVISIONAL.npz']:
        out[str(REF/name)]=v['output_sha256'][name]
    return out

def exact_ref_rows():
    src=bank_sources()
    for p,s in src.items(): verify(p,s)
    a=df(REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv').sort_values('sample_id'); b=df(CONT).sort_values('sample_id')
    need(np.array_equal(a.sample_id,np.arange(4000)) and np.array_equal(a.sample_id,b.sample_id),'reference IDs')
    need(np.array_equal(a.branch,b.branch) and np.allclose(a[['Mach','alpha','cr_ref','ci_ref']],b[['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-9),'continuity alignment')
    need(b.review_flag.isin([True,False]).all() and b.groupby('branch').review_flag.sum().to_dict()=={'A':32,'B':48},'review flags')
    need(a.groupby('branch').size().to_dict()=={'A':2000,'B':2000},'branch counts')
    rows=[]
    for x,y in zip(a.to_dict('records'),b.to_dict('records')):
        sid=int(x['sample_id']); r=dict(case_id=sid,sample_id=sid,kind='reference',method='V55',seed=0,branch=x['branch'],Mach=float(x['Mach']),alpha=float(x['alpha']),cr=float(x['cr_ref']),ci=float(x['ci_ref']),review_flag=bool(y['review_flag']),nearest_sample_id=int(y['nearest_sample_id']))
        need(r['branch']==('A' if sid<2000 else 'B') and np.isfinite([r[k] for k in ('Mach','alpha','cr','ci')]).all() and r['ci']>0 and r['alpha']>0,'reference values')
        rows.append(r)
    return rows,src

class CachedModes:
    def __init__(self,m,source): self.m=m; self.source=source; self.cache={}
    def old_mode(self,r):
        b=r['branch']; sid=r['sample_id']
        if b not in self.cache:
            p=REF/f'MODES_{b}_2000_QC_PROVISIONAL.npz'; verify(p,self.source[str(p)])
            with np.load(p,allow_pickle=False) as z:
                ids=z['sample_id']; y=z['y']; pr=z['p_real']; pi=z['p_imag']
            need(ids.shape==(2000,) and len(set(ids))==2000 and np.array_equal(np.sort(ids),np.arange(0 if b=='A' else 2000,2000 if b=='A' else 4000)),'mode IDs')
            need(y.ndim==1 and np.all(np.diff(y)>0) and y[0]<=1e-10 and y[-1]>=12-1e-10 and pr.shape==pi.shape==(2000,len(y)),'mode grid')
            self.cache[b]=({int(v):i for i,v in enumerate(ids)},y,pr,pi)
        idx,y,pr,pi=self.cache[b]; p=pr[idx[sid]]+1j*pi[idx[sid]]; need(np.isfinite(p).all(),'mode nonfinite')
        return np.interp(self.m.Y,y,p.real)+1j*np.interp(self.m.Y,y,p.imag)

def same_candidate(x,y):
    return all(x.get(k)==y.get(k) for k in ('kind','branch','method','seed','sample_id','review_flag','nearest_sample_id')) and all(float(x[k])==float(y[k]) for k in ('Mach','alpha','cr','ci'))

def classify(r,m):
    # V2 status remains untouched. Additional evidence is reported separately.
    old_errors=[r.get(n[0]+'_ref_old_p_rel') for n in m.LEVELS]
    old_mode_ok=all(x is not None and np.isfinite(x) and x<=m.LIMITS['p_rel'] for x in old_errors)
    delta=r.get('max_correction'); small=delta is not None and np.isfinite(delta) and delta<=m.LIMITS['drift']
    refined=bool(r['refined_ok']) and old_mode_ok and not r['errors']
    original=bool(r['original_ok']) and refined and small
    status='ORIGINAL_AND_SMALL_REFINEMENT' if original else 'SMALL_REFINEMENT_ONLY' if refined and small else 'MATERIAL_REFINEMENT' if refined else 'REVIEW_REQUIRED'
    return dict(audit_status=status,original_plus_refinement_pass=bool(original),refined_old_pressure_pass=bool(old_mode_ok),correction_le_1e7=bool(small),refined_with_old_pressure_pass=bool(refined))

def pilot_rows(m,refs):
    verify(PILOT/'MANIFEST.json',PILOT_SHA); pm=read(PILOT/'MANIFEST.json'); verify(PILOT/'PLAN.json',PILOT_PLAN); pp=read(PILOT/'PLAN.json'); verify(PILOT/'SUMMARY.csv',pm['summary_sha256'])
    need(pm['n']==155 and pm['plan_sha256']==PILOT_PLAN and len(pm['chunks'])==31,'pilot manifest')
    need(pp['script_sha256']==V2_SHA and pp['levels']==[list(x) for x in m.LEVELS] and pp['limits']==m.LIMITS,'pilot solver contract')
    seen=set(); reused={}
    for i in range(31):
        d=PILOT/'chunks'/f'{i:03d}'; f=d/'RESULTS.json'; verify(f,pm['chunks'][str(i)]); x=read(f); verify(d/'MODES.npz',x['mode_sha256'])
        need(x['task']==i and x['plan_sha256']==PILOT_PLAN and [r['case_id'] for r in x['cases']]==[r['case_id'] for r in pp['cases'][i*5:(i+1)*5]],'pilot coverage')
        for r,original in zip(x['cases'],pp['cases'][i*5:(i+1)*5]):
            need(r['case_id'] not in seen,'duplicate pilot case'); seen.add(r['case_id'])
            if r['kind']!='reference': continue
            sid=r['sample_id']; need(sid not in reused and same_candidate(r,refs[sid]) and same_candidate(original,refs[sid]),'pilot reference identity '+str(sid))
            z=dict(r); z.update(classify(z,m)); z.update(case_id=sid,origin='REUSED_V2_PILOT',mode_path=str(d/'MODES.npz'),mode_sha256=x['mode_sha256'],mode_case_id=r['case_id']); reused[sid]=z
    need(len(seen)==155 and len(reused)==100 and sum(r['branch']=='A' for r in reused.values())==42,'pilot reference counts')
    return reused

def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard'); m=module(); refs,src=exact_ref_rows(); reuse=pilot_rows(m,refs)
    todo=[r for r in refs if r['sample_id'] not in reuse]; need(len(todo)==3900,'new reference count')
    tmp=Path(tempfile.mkdtemp(prefix='.C48_REF_MATCH_',dir=BASE)); (tmp/'chunks').mkdir()
    write(tmp/'PLAN.json',dict(status='AUDIT_NOT_CERTIFICATION',script_sha256=sha(__file__),v2_sha256=V2_SHA,pilot_sha256=PILOT_SHA,source_sha256=src,levels=m.LEVELS,limits=m.LIMITS,group_size=GROUP,cases=todo,reused=[reuse[s] for s in sorted(reuse)])); tmp.rename(OUT)
    print('C48_REF_PREPARE',4000,'REUSED',100,'NEW',len(todo),'TASKS',math.ceil(len(todo)/GROUP),sha(OUT/'PLAN.json'))

def load_plan(m):
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['v2_sha256']==V2_SHA and p['pilot_sha256']==PILOT_SHA and p['levels']==[list(x) for x in m.LEVELS] and p['limits']==m.LIMITS and p['group_size']==GROUP,'plan contract')
    need(p['source_sha256']==bank_sources(),'bank contract'); verify(PILOT/'MANIFEST.json',PILOT_SHA)
    ids=[r['sample_id'] for r in p['cases']+p['reused']]; need(len(p['cases'])==3900 and len(p['reused'])==100 and sorted(ids)==list(range(4000)),'plan coverage'); return p

def chunk(task):
    m=module(); p=load_plan(m); need(0<=task<195,'task range'); dst=OUT/'chunks'/f'{task:03d}'; need(not dst.exists(),'chunk exists'); tmp=Path(tempfile.mkdtemp(prefix=f'.{task:03d}_',dir=OUT/'chunks')); adapter=CachedModes(m,p['source_sha256']); rows=[]; arrays={'y':m.Y}
    for r in p['cases'][task*GROUP:(task+1)*GROUP]:
        z,v=m.one(r,adapter); z.update(classify(z,m)); z.update(origin='NEW_V2_AUDIT',mode_path=str(dst/'MODES.npz'),mode_case_id=r['case_id']); rows.append(z)
        arrays.update({f"case{r['case_id']:03d}_{k}":a for k,a in v.items()}); print('C48_REF_CASE',r['sample_id'],r['branch'],z['status'],z['audit_status'],z['max_correction'],z['errors'],flush=True)
    np.savez_compressed(tmp/'MODES.npz',**arrays); h=sha(tmp/'MODES.npz')
    for z in rows: z['mode_sha256']=h
    write(tmp/'RESULTS.json',dict(task=task,plan_sha256=sha(OUT/'PLAN.json'),cases=rows,mode_sha256=h,node=platform.node())); tmp.rename(dst); print('C48_REF_CHUNK_COMPLETE',task,len(rows))

def status(final=False):
    m=module(); p=load_plan(m); ph=sha(OUT/'PLAN.json'); rows=list(p['reused']); missing=[]; hashes={}
    for i in range(195):
        d=OUT/'chunks'/f'{i:03d}'; f=d/'RESULTS.json'
        if not d.exists(): missing.append(i); continue
        x=read(f); need(x['task']==i and x['plan_sha256']==ph,'chunk provenance'); verify(d/'MODES.npz',x['mode_sha256']); expected=p['cases'][i*GROUP:(i+1)*GROUP]
        need(len(x['cases'])==len(expected),'chunk length')
        for r,ex in zip(x['cases'],expected):
            need(r['case_id']==ex['case_id'] and same_candidate(r,ex) and r['mode_sha256']==x['mode_sha256'] and r['mode_path']==str(d/'MODES.npz') and all(r[k]==v for k,v in classify(r,m).items()),'chunk row contract')
        rows+=x['cases']; hashes[str(i)]=sha(f)
    d=pd.DataFrame(rows).sort_values('sample_id'); need(not d.sample_id.duplicated().any(),'duplicate ID'); print('C48_REF_CHUNKS',195-len(missing),'EXPECTED',195,'MISSING',missing); print('C48_REF_CASES',len(d),'REUSED',100)
    print(d.groupby(['branch','audit_status']).size().to_string())
    if final:
        need(not missing and np.array_equal(d.sample_id,np.arange(4000)),'incomplete'); refs,src=exact_ref_rows(); re=pilot_rows(m,refs); need(all(r==re[r['sample_id']] for r in p['reused']),'reused row change')
        need(not (OUT/'MANIFEST.json').exists() and not (OUT/'SUMMARY.csv').exists(),'summary exists'); d['errors']=d['errors'].map(lambda x:json.dumps(x,sort_keys=True)); d.to_csv(OUT/'SUMMARY.csv',index=False,mode='x')
        a=d.groupby(['branch','review_flag','status','audit_status']).size().rename('n').reset_index(); a.to_csv(OUT/'COUNTS.csv',index=False,mode='x')
        cols=['sample_id','branch','Mach','alpha','cr','ci','review_flag','status','audit_status','max_correction','refined_drift','L80_DOP_ref_cr','L80_DOP_ref_ci','origin','mode_path','mode_case_id','mode_sha256']
        d[d.audit_status!='ORIGINAL_AND_SMALL_REFINEMENT'][cols].to_csv(OUT/'REVIEW.csv',index=False,mode='x')
        write(OUT/'MANIFEST.json',dict(status='EXHAUSTIVE_REFERENCE_AUDIT_NOT_BRANCH_CERTIFICATION',n=4000,reused=100,new=3900,plan_sha256=ph,pilot_sha256=PILOT_SHA,chunks=hashes,artifacts_sha256={f:sha(OUT/f) for f in ('SUMMARY.csv','COUNTS.csv','REVIEW.csv')},original_references_modified=False)); print('C48_REF_AUDIT_COMPLETE 4000 REUSED 100 NEW 3900 NOT_BRANCH_CERTIFICATION')

def selftest():
    m=module(); m.selftest(); r=dict(original_ok=True,refined_ok=True,max_correction=2e-7,errors={}); r.update({n[0]+'_ref_old_p_rel':1e-6 for n in m.LEVELS}); need(classify(r,m)['audit_status']=='MATERIAL_REFINEMENT','hidden correction'); r['max_correction']=1e-8; need(classify(r,m)['audit_status']=='ORIGINAL_AND_SMALL_REFINEMENT','original'); r['original_ok']=False; need(classify(r,m)['audit_status']=='SMALL_REFINEMENT_ONLY','small correction'); r['L80_DOP_ref_old_p_rel']=.01; need(classify(r,m)['audit_status']=='REVIEW_REQUIRED','old mode guard'); print('C48_REF_SELFTEST_PASS')

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--mode',required=True,choices=['selftest','prepare','chunk','status','final']); a.add_argument('--task',type=int); x=a.parse_args(); {'selftest':selftest,'prepare':prepare,'chunk':lambda:chunk(x.task),'status':status,'final':lambda:status(True)}[x.mode]()
