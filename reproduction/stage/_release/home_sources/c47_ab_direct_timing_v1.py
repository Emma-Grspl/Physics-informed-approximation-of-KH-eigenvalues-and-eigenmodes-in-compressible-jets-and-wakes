#!/usr/bin/env python3
"""C47 direct-only single-point timing with frozen A27/B46, original FIX1 direct kernel."""
import argparse
import importlib.util
import json
import os
import platform
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OUT=BASE/'DIRECT_TIMING_V1'
SCORE=BASE/'FINAL_SCORE_V1'
SCORE_SHA='07e2a66ff41e1804cdb604017865edf0184a38c8037b9bba80046541b0b4ad54'
PINN_SHA='005485d3145443977c99b54096e362fbe1d188ded61875a95beab074af3f58c1'
RANDOM_SHA='9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf'
CPU='Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz'
METRICS=('init_s','mode_s','total_s')

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C47_DIRECT_TIMING_STOP: '+str(msg))

def summarize(d):
    out=[]
    for key,g in d.groupby(['branch','seed'],sort=True):
        need(len(g)==2000 and g.sample_id.is_unique,'group size')
        for metric in METRICS: out.append(dict(branch=key[0],seed=int(key[1]),metric=metric,**stats(g[metric])))
    return pd.DataFrame(out)

def stats(x):
    x=np.asarray(x,float); need(len(x)>0 and np.isfinite(x).all() and (x>0).all(),'invalid timing')
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),min=float(x.min()),max=float(x.max()),sum=float(x.sum()))

def measure(k,b,s,ids,xy,y,e,c,models):
    # Warm each routed expert outside timing. No fitting or reference labels.
    for j in np.unique(e):
        i=int(np.flatnonzero(e==j)[0]); M,a=xy[i]
        k.one(b,'direct',int(ids[i]),M,a,y,models,None)
    rows=[]
    for sid,(M,a),j,ref in zip(ids,xy,e,c):
        row,mode=k.one(b,'direct',int(sid),float(M),float(a),y,models,None)
        z=complex(row['cr_pred'],row['ci_pred'])
        need(row['status']=='INFERENCE' and row['modal_available'] and row['expert']==j,'direct kernel contract')
        need(abs(z-ref)<=1e-12,'sealed spectrum mismatch '+str(sid))
        need(mode.shape==y.shape and np.isfinite(mode).all(),'invalid direct mode')
        need(row['shoot_s']==row['independent_s']==0,'unexpected solver work')
        rows.append(dict(branch=b,seed=s,sample_id=int(sid),Mach=float(M),alpha=float(a),expert=int(j),cr_pred=z.real,ci_pred=z.imag,**{m:row[m] for m in METRICS}))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['run'],required=True); ap.parse_args()
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard')
    import hashlib
    def sha(f):
        h=hashlib.sha256()
        with Path(f).open('rb') as fd:
            for block in iter(lambda:fd.read(1<<20),b''): h.update(block)
        return h.hexdigest()
    home=Path(__file__).resolve().parent
    pfile=home/'c47_ab_pinn_shooting_3seeds_v1.py'; rfile=home/'c47_ab_random_shooting_3seeds_v1.py'
    for f,h in [(pfile,PINN_SHA),(rfile,RANDOM_SHA),(SCORE/'MANIFEST.json',SCORE_SHA)]: need(sha(f)==h,'SHA '+str(f))
    sm=json.loads((SCORE/'MANIFEST.json').read_text()); need(sm['status']=='C47_FINAL_SCORE_COMPLETE','score status')
    for f,h in sm['artifacts_sha256'].items(): need(sha(SCORE/f)==h,'score artifact '+f)
    cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),None)
    need(cpu==CPU,'CPU mismatch: '+str(cpu))
    spec=importlib.util.spec_from_file_location('c47_pinn_locked',pfile); p=importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
    protocol,ph=p.locked(); need(sm['source_sha256'][str(p.RUN/'PROTOCOL.json')]==ph,'scored protocol mismatch')
    k=p.r.load_kernel(); k.torch_setup()
    frames=[]
    for b,s in p.GROUPS:
        ids,xy,y=p.r.geometry(p.RUN/'inputs'/f'{b}.npz',b)
        f=p.RUN/'inputs'/f'{b}_{s}_SPECTRUM.npz'; p.verify(f,protocol['spectrum_sha256'][str(f.relative_to(p.RUN))])
        with np.load(f,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids),'sealed IDs'); e=z['expert']; c=z['cr']+1j*z['ci']
        need(np.array_equal(e,((xy[:,1]>.1)&(b=='B')).astype(int)),'routing')
        models=p.models(b,s); frame=measure(k,b,s,ids,xy,y,e,c,models); frames.append(frame)
        print('C47_DIRECT_TIMING_GROUP',b,s,len(frame),stats(frame.total_s),flush=True)
    d=pd.concat(frames,ignore_index=True); need(len(d)==12000,'total count'); seed=summarize(d); pooled=[]; ratios=[]
    old=pd.read_csv(SCORE/'TIMING_POOLED.csv')
    for b,g in d.groupby('branch'):
        for metric in METRICS: pooled.append(dict(branch=b,metric=metric,**stats(g[metric])))
        dt=stats(g.total_s)
        for method in ('random','pinn_seeded'):
            t=old[(old.branch==b)&(old.method==method)&(old.metric=='total_s')]; need(len(t)==1 and int(t.valid_n.iloc[0])==6000,'shooting timing size')
            ratios.append(dict(branch=b,method=method,ratio_of_means=float(t['mean'].iloc[0]/dt['mean']),ratio_of_medians=float(t['median'].iloc[0]/dt['median'])))
    tmp=Path(tempfile.mkdtemp(prefix='.DIRECT_TIMING_V1_',dir=BASE))
    for name,frame in [('POINTWISE',d),('PER_SEED',seed),('POOLED',pd.DataFrame(pooled)),('SHOOTING_TO_DIRECT_RATIOS',pd.DataFrame(ratios))]: frame.to_csv(tmp/(name+'.csv'),index=False,mode='x')
    manifest=dict(status='C47_DIRECT_TIMING_COMPLETE',n=12000,cpu_model=cpu,node=platform.node(),affinity=sorted(os.sched_getaffinity(0)),torch_threads=p.torch.get_num_threads(),torch_interop_threads=p.torch.get_num_interop_threads(),protocol_sha256=ph,score_manifest_sha256=SCORE_SHA,pinn_worker_sha256=PINN_SHA,random_worker_sha256=RANDOM_SHA,kernel_sha256=p.r.KERNEL_SHA,script_sha256=sha(__file__),grid='same native half grid as shooting scoring, pressure normalized at y=1',timing='single-point spectral and pressure inference, original FIX1 direct path; loading, warmup, validation, disk writes and FD4 scoring excluded',new_shooting=0,training_updates=0,artifacts_sha256={f.name:sha(f) for f in sorted(tmp.iterdir())})
    p.write(tmp/'MANIFEST.json',manifest); need(not OUT.exists(),'output appeared'); tmp.rename(OUT)
    print(pd.DataFrame(pooled).to_string(index=False)); print(pd.DataFrame(ratios).to_string(index=False)); print('C47_DIRECT_TIMING_COMPLETE 12000 NO_SHOOTING NO_TRAINING',flush=True)

if __name__=='__main__': main()
