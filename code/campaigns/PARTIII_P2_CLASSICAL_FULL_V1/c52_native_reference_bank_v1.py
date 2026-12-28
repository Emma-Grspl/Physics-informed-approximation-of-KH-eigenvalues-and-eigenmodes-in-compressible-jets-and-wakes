#!/usr/bin/env python3
"""Reconstruct fixed C51 roots on native grid. Never refit roots or train."""
import argparse,csv,hashlib,importlib.util,json,math,tempfile,time
from pathlib import Path
from collections import Counter
import numpy as np
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
SRC=BASE/'C51_ROOTED_CONTINUATION_V1'; OUT=BASE/'C52_NATIVE_REFERENCE_BANK_V1'
REF=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
C51_SHA='4a39613307244606fd66745e1b531edeadd65a3b8687fb38ada1cb68c4bbbb75'
MATCH_SHA='3b49c59e4ae196f99564cde8c97813863ac7bef7ed7720816f83b55ae3ee13eb'
LEVELS=[('D80',80.,.1,2.5e-14,1e-16,'DOP853',1.),('D40',40.,.1,2.5e-14,1e-16,'DOP853',1.),('R40',40.,.1,2.5e-14,1e-16,'RK45',1.)]
LIM=dict(match=1e-8,center=1e-8,robin=1e-5,p_rel=1e-3,q_rel=1e-3)
Y=np.linspace(0,15,376); FULL=np.r_[-Y[:0:-1],Y]; BATCH=25
PASS='FIXED_C51_NATIVE_PASS'
def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,sort_keys=True,allow_nan=False); f.write('\n')
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))
def verify(p,h): need(sha(p)==h,'SHA '+str(p))
def module():
    f=Path.home()/'c48_pressure_matching_pilot_v2.py'; verify(f,MATCH_SHA); s=importlib.util.spec_from_file_location('matching_v2',f); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def inputs():
    verify(SRC/'MANIFEST.json',C51_SHA); man=read(SRC/'MANIFEST.json'); verify(SRC/'PLAN.json',man['plan_sha256']); verify(SRC/'SUMMARY.csv',man['summary_sha256']); p=read(SRC/'PLAN.json'); verify(REF,p['ref_csv_sha256']); old={int(r['sample_id']):r for r in rows(REF)}; sm={int(r['sample_id']):r for r in rows(SRC/'SUMMARY.csv') if r['kind']=='reference'}
    need(len(sm)==len(old)==4000 and set(sm)==set(old)==set(range(4000)) and len(man['chunks'])==343,'input count'); targets=[]
    for i,h in man['chunks'].items():
        d=SRC/'chunks'/f'{int(i):04d}'; f=d/'RESULT.json'; verify(f,h); z=read(f); verify(d/'MODES.npz',z['mode_sha256']); need(z['task']==int(i) and z['plan_sha256']==man['plan_sha256'],'chunk provenance')
        for r in z['results']:
            t=r['target']; need(r['status']=='ROOTED_TWO_PATH_PASS','C51 status')
            if t['kind']!='reference': continue
            sid=t['sample_id']; a=sm[sid]; b=old[sid]; need(a['status']==r['status'] and t['branch']==a['branch']==b['branch'] and all(t[k]==float(a[k])==float(b[k]) for k in ('Mach','alpha')) and all(r[k]==float(a[k]) for k in ('cr','ci')),'geometry/root mismatch')
            need(float(a['delta_c48'])<=1e-8 and r['ci']>0,'C51 agreement')
            targets.append(dict(**t,cr=r['cr'],ci=r['ci'],source_task=int(i),source_sha256=h,source_mode_sha256=z['mode_sha256']))
    targets.sort(key=lambda t:t['sample_id']); need([t['sample_id'] for t in targets]==list(range(4000)),'coverage'); return targets

def make_plan():
    t=inputs(); return dict(script_sha256=sha(__file__),c51_sha256=C51_SHA,matching_sha256=MATCH_SHA,levels=[list(x) for x in LEVELS],limits=LIM,batch=BATCH,cases=t,no_root_search=True)
def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'output guard'); module(); p=make_plan(); tmp=Path(tempfile.mkdtemp(prefix='.C52_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',p); tmp.rename(OUT); print('C52_PREPARED',len(p['cases']),'TASKS',math.ceil(len(p['cases'])/BATCH),sha(OUT/'PLAN.json'))
def plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['c51_sha256']==C51_SHA and p['matching_sha256']==MATCH_SHA and p['levels']==[list(x) for x in LEVELS] and p['limits']==LIM and p['batch']==BATCH and len(p['cases'])==4000,'plan'); verify(SRC/'MANIFEST.json',C51_SHA); return p

def reflect(b,p,q):
    # Record raw parity residual before imposing exact reflection at the single center sample.
    p=p.copy(); q=q.copy()
    if b=='A': p[0]=0j; sp,sq=-1,1
    else: q[0]=0j; sp,sq=1,-1
    return np.r_[sp*p[:0:-1],p],np.r_[sq*q[:0:-1],q]
def one(m,t,prior):
    m.Y=Y.copy(); c=complex(t['cr'],t['ci']); b=t['branch']; xs={}; metrics={}; errors={}; start=time.perf_counter()
    for lev in LEVELS:
        k=lev[0]
        try:
            x=m.matching(t['Mach'],t['alpha'],c,b,lev,True); xs[k]=x
            need(all(np.isfinite(x[j]).all() and x[j].shape==Y.shape for j in ('p','q')),'mode shape'); metrics[k]={j:float(x[j]) for j in ('match','center','robin','kappa_real','boundary_amplitude')}
            need(all(metrics[k][j]<=LIM[j] for j in ('match','center','robin')) and metrics[k]['kappa_real']>0,'real checks '+k)
            need(abs(x['p'][25]-1)<=1e-12,'gauge')
        except Exception as e: errors[k]=repr(e)
    comparisons={}; arrays={}
    if len(xs)==3 and not errors:
        base=xs['D80']
        for k in ('D40','R40'):
            comparisons[k+'_vs_D80']=m.compare(xs[k],base)
        for k,w in prior.items():
            comparisons[k+'_vs_D80']=m.compare({j:base[j][:301] for j in ('p','q')},w)
        if any(not all(np.isfinite(v) and v<=LIM[k] for k,v in x.items()) for x in comparisons.values()): errors['comparison']='modal tolerance'
        if not errors:
            pp,qq=reflect(b,base['p'],base['q']); arrays=dict(p=pp,q=qq)
    return dict(target=t,status=PASS if arrays else 'REVIEW_REQUIRED',metrics=metrics,comparisons=comparisons,errors=errors,elapsed_s=time.perf_counter()-start),arrays

def chunk(i):
    p=plan(); ph=sha(OUT/'PLAN.json'); need(0<=i<160,'task'); dst=OUT/'chunks'/f'{i:04d}'; need(not dst.exists(),'chunk exists'); m=module(); rr=[]; arrays={}; cache={}
    for t in p['cases'][i*BATCH:(i+1)*BATCH]:
        j=t['source_task']; d=SRC/'chunks'/f'{j:04d}'
        if j not in cache:
            verify(d/'RESULT.json',t['source_sha256']); verify(d/'MODES.npz',t['source_mode_sha256'])
            with np.load(d/'MODES.npz',allow_pickle=False) as z: cache[j]={k:z[k] for k in z.files}
        z=cache[j]; need(np.allclose(z['y'],Y[:301],rtol=0,atol=1e-12),'source grid'); key=t['key'].replace(':','_'); prior={k:{'p':z[key+'_p'+s],'q':z[key+'_q'+s]} for k,s in [('C51_first',''),('C51_second','_second')]}
        r,a=one(m,t,prior); rr.append(r); arrays.update({key+'_'+k:v for k,v in a.items()}); print('C52_CASE',t['sample_id'],r['status'],r['errors'],flush=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{i:04d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',y=FULL,**arrays); write(tmp/'RESULT.json',dict(task=i,plan_sha256=ph,mode_sha256=sha(tmp/'MODES.npz'),results=rr)); tmp.rename(dst)

def status(final=False):
    p=plan(); ph=sha(OUT/'PLAN.json'); rr=[]; missing=[]; hashes={}; modes={}; counts=Counter()
    for i in range(160):
        d=OUT/'chunks'/f'{i:04d}'; f=d/'RESULT.json'
        if not f.exists(): missing.append(i); continue
        z=read(f); need(z['task']==i and z['plan_sha256']==ph and [r['target'] for r in z['results']]==p['cases'][i*BATCH:(i+1)*BATCH],'chunk identity'); verify(d/'MODES.npz',z['mode_sha256']); hashes[str(i)]=sha(f)
        with np.load(d/'MODES.npz',allow_pickle=False) as a:
            need(np.array_equal(a['y'],FULL),'full grid')
            for r in z['results']:
                t=r['target']; rr.append(r); counts[(t['branch'],r['status'])]+=1
                if r['status']==PASS:
                    key=t['key'].replace(':','_'); pp,qq=(a[key+'_'+k] for k in ('p','q')); need(pp.shape==qq.shape==FULL.shape and np.isfinite(pp).all() and np.isfinite(qq).all(),'mode array'); sp=-1 if t['branch']=='A' else 1; need(np.array_equal(pp,sp*pp[::-1]) and np.array_equal(qq,-sp*qq[::-1]) and abs(pp[400]-1)<=1e-12,'parity/gauge')
                    need(not r['errors'] and set(r['metrics'])=={x[0] for x in LEVELS} and set(r['comparisons'])=={'D40_vs_D80','R40_vs_D80','C51_first_vs_D80','C51_second_vs_D80'},'diagnostics'); need(all(all(0<=v[k]<=LIM[k] for k in ('match','center','robin')) and v['kappa_real']>0 for v in r['metrics'].values()),'real checks'); need(all(all(0<=v[k]<=LIM[k] for k in ('p_rel','q_rel')) for v in r['comparisons'].values()),'modal checks')
                    if final: modes[t['sample_id']]=(pp,qq)
    review=[(r['target']['sample_id'],r['errors']) for r in rr if r['status']!=PASS]; print('C52_CHUNKS',len(hashes),'EXPECTED 160 MISSING',missing); print('C52_COUNTS',dict(counts)); print('C52_REVIEW',review)
    if final:
        need(not missing and not review and len(rr)==len(modes)==4000,'final gate'); need(p==make_plan(),'source changed'); dst=OUT/'BANK'; need(not dst.exists(),'bank exists'); tmp=Path(tempfile.mkdtemp(prefix='.BANK_',dir=OUT)); artifacts={}
        with (tmp/'SPECTRUM.csv').open('x') as f:
            w=csv.DictWriter(f,fieldnames=['sample_id','branch','Mach','alpha','cr','ci']); w.writeheader(); w.writerows({k:r['target'][k] for k in w.fieldnames} for r in rr)
        for b,ids in [('A',np.arange(2000)),('B',np.arange(2000,4000))]:
            pp,qq=(np.stack([modes[int(i)][j] for i in ids]) for j in range(2)); f=tmp/f'MODES_{b}_2000.npz'; np.savez_compressed(f,sample_id=ids,y=FULL,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
        write(tmp/'DIAGNOSTICS.json',rr)
        for f in tmp.iterdir(): artifacts[f.name]=sha(f)
        write(tmp/'MANIFEST.json',dict(status='C51_FIXED_ROOT_NATIVE_BANK',n_reference=4000,c51_sha256=C51_SHA,plan_sha256=ph,chunks=hashes,artifacts_sha256=artifacts,grid_points=751,gauge='p(1)=1',center_projection='only forbidden parity component at y=0 after raw residual validation',no_root_search=True)); tmp.rename(dst); print('C52_COMPLETE 4000',sha(dst/'MANIFEST.json'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
