#!/usr/bin/env python3
"""Part III only. Random shooting, three independent RNG masters, same FIX1 kernel.
No training, no reference labels, no original file modifications, no rescoring here.
Chunk zero is the production pilot; all pilot points count in the final 12000.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.cwd().resolve()
BASE = Path('results/analysis')
OLD = BASE / 'C31_AB_FINAL_REF2000_3METHODS_FIX1'
RUN = BASE / 'C47_AB_A27_B46_SHOOTING_3SEEDS_V1' / 'RANDOM'
KERNEL = Path('code/scripts/analysis/c31_final_ab_benchmark_fix1.py')
FREEZE = BASE / 'C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1' / 'MANIFEST.json'
OLD_PROTOCOL_SHA = '27d7f00e7f1ea734b8880f539ca65fb524fa60b94a68d0f4ae3ea756dc99b2c6'
KERNEL_SHA = '3122d45eb468ab6584a079fd1e0a5eab8000c2f9450240c74fa1a82e7265bdee'
FREEZE_SHA = '11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d'
INPUT_SHA = {'A':'7d25b7ade96c6ed84605030bc0d090548303360a7b805b900e338da945e45fbc',
             'B':'e2b3cafc3b7d566ed84a471f13c222c93338f0b1551d08eefd54a6ba15ba3441'}
MASTERS = (20261126, 20261127, 20261128)
GROUPS = [(b, s) for b in ('A','B') for s in MASTERS]
CHUNK = 50
NCH = 40
PILOT_TASKS = tuple(i*NCH for i in range(len(GROUPS)))
CONFIG = dict(root_tolerance=1e-9,ci_upper=.4,cr_global_lower=-.3,cr_global_upper=1.3,cr_half_width=.075,ci_factor=30,max_nfev=100,method='DOP853')

def need(ok, msg):
    if not bool(ok): raise RuntimeError('C47_RANDOM_STOP: '+str(msg))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())

def write(p, data):
    with Path(p).open('x') as f: json.dump(data,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')

def verify(p, h): need(sha(p)==h,'SHA mismatch '+str(p))

def sources():
    need(REPO.name=='Part_III' and Path.cwd().resolve()==REPO,'run from Part_III')
    verify(OLD/'PROTOCOL.json',OLD_PROTOCOL_SHA); verify(KERNEL,KERNEL_SHA); verify(FREEZE,FREEZE_SHA)
    p=read(OLD/'PROTOCOL.json'); m=read(FREEZE)
    need(p['status']=='BENCHMARK_PROTOCOL_LOCKED' and p['script_sha256']==KERNEL_SHA and p['freeze_sha256']==FREEZE_SHA,'FIX1 provenance')
    need(p['root_config']==CONFIG and p['random_bounds']=={'cr':[-.3,1.3],'ci':[.0001,.4]},'FIX1 search settings')
    need(p['modal_domain']==40. and p['modal_dy']==.04 and p['modal_method']=='DOP853' and p['no_reference_labels_in_workers'] and p['trainer_updates']==0,'FIX1 modal protocol')
    need(p['random_master']==MASTERS[0] and p['chunk_size']==CHUNK and p['n_chunks']==NCH,'FIX1 task settings')
    d=m['runtime_sources_sha256']; need(len(d)==18,'unexpected runtime inventory')
    for k,h in d.items(): verify(k,h)
    for b,h in INPUT_SHA.items(): need(p['inputs_sha256'][str(OLD/'inputs'/f'{b}.npz')]==h,'input protocol')
    return p,d

def load_kernel():
    spec=importlib.util.spec_from_file_location('c47_original_fix1',REPO/KERNEL)
    k=importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
    need(k.NUM_CONFIG==CONFIG and k.RANDOM_MASTER==MASTERS[0],'kernel constants')
    return k

def geometry(path,b):
    verify(path,INPUT_SHA[b])
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)=={'sample_id','xy','y'},'input contains unexpected fields')
        ids=z['sample_id']; xy=z['xy']; y=z['y']
    start=0 if b=='A' else 2000
    need(np.array_equal(ids,np.arange(start,start+2000)) and xy.shape==(2000,2),'input geometry')
    need(np.isfinite(xy).all() and np.isfinite(y).all() and y.ndim==1 and np.all(np.diff(y)>0) and np.max(abs(y))<=40+1e-9 and np.min(abs(y-1))<1e-10,'input grid')
    return ids,xy,y

def plan():
    p,d=sources()
    return dict(status='C47_RANDOM_PROTOCOL_LOCKED',kernel=str(KERNEL),kernel_sha256=KERNEL_SHA,source_protocol_sha256=OLD_PROTOCOL_SHA,baseline_manifest_sha256=FREEZE_SHA,runtime_sources_sha256=d,worker_sha256=sha(__file__),input_sha256=INPUT_SHA,groups=[list(x) for x in GROUPS],random_masters=list(MASTERS),random_seed_scheme='numpy.SeedSequence([master, sample_id]); one initial complex seed per point; unchanged FIX1 solver fallbacks',root_config=CONFIG,random_bounds=p['random_bounds'],modal_qc={key:p[key] for key in ('modal_domain','modal_dy','modal_method','independent_residual_limit','root_residual_limit','matching_limit','raw_center_limit','boundary_amplitude_limit','canonicalization_n_points','canonicalization_extent','boundary_qc_on_native_grid')},chunk_size=CHUNK,n_chunks_per_group=NCH,n_tasks=len(GROUPS)*NCH,n_points=12000,pilot_tasks=list(PILOT_TASKS),hardware='CPU single-thread',reference_labels_read=False,trainer_updates=0,scoring='separate posthoc harmonized FD4 and numerical QC')

def prepare():
    need(not RUN.exists(),'destination exists')
    p=plan()
    for b in ('A','B'): geometry(OLD/'inputs'/f'{b}.npz',b)
    # Run the historical L15/L40 grid self-test; no shooting or reference labels.
    k=load_kernel(); k.torch_setup(); ss=k.settings()
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize
    k.grid_selftest(canonicalize,ss[6])
    RUN.mkdir(parents=True,exist_ok=False)
    (RUN/'inputs').mkdir(); (RUN/'chunks').mkdir()
    for b in ('A','B'):
        src=OLD/'inputs'/f'{b}.npz'; dst=RUN/'inputs'/f'{b}.npz'
        with dst.open('xb') as f: f.write(src.read_bytes())
        geometry(dst,b)
    write(RUN/'PROTOCOL.json',p)
    print('C47_RANDOM_PREPARED',sha(RUN/'PROTOCOL.json'),flush=True)
    print('PILOT_TASKS',','.join(map(str,PILOT_TASKS)),flush=True)
    print('NO_SHOOTING NO_REFERENCE_LABELS NO_TRAINING',flush=True)

def locked():
    p=read(RUN/'PROTOCOL.json'); need(p==plan(),'locked protocol changed')
    return sha(RUN/'PROTOCOL.json')

def decode(task):
    need(0<=task<len(GROUPS)*NCH,'task range')
    b,s=GROUPS[task//NCH]; j=task%NCH
    return b,s,j,RUN/'chunks'/f'{b}_random_{s}_{j:03d}'

def seed_values(master,ids):
    out=[]
    for sid in ids:
        rng=np.random.default_rng(np.random.SeedSequence([master,int(sid)]))
        out.append(complex(rng.uniform(-.3,1.3),rng.uniform(1e-4,.4)))
    return np.asarray(out)

def validate_chunk(task,protocol_sha):
    b,s,j,d=decode(task); m=read(d/'MANIFEST.json')
    ids,xy,y=geometry(RUN/'inputs'/f'{b}.npz',b); sl=slice(j*CHUNK,(j+1)*CHUNK); ids=ids[sl]; xy=xy[sl]
    need(m['status']=='C47_RANDOM_CHUNK_COMPLETE' and m['task']==task and m['branch']==b and m['random_master']==s and m['chunk']==j and m['sample_ids']==ids.tolist() and m['protocol_sha256']==protocol_sha and m['cpu_threads']==1 and m['source_input_sha256']==INPUT_SHA[b],'chunk provenance '+str(d))
    need(set(m['artifacts_sha256'])=={'PREDICTIONS.csv','MODES.npz'},'artifact inventory')
    for n,h in m['artifacts_sha256'].items(): verify(d/n,h)
    q=pd.read_csv(d/'PREDICTIONS.csv',float_precision='round_trip')
    need(len(q)==CHUNK and np.array_equal(q.sample_id,ids) and np.allclose(q[['Mach','alpha']],xy,rtol=0,atol=1e-12),'prediction pairing')
    need((q.branch==b).all() and (q.method=='random').all() and (q.expert==-1).all() and (q.random_master==s).all(),'random metadata')
    need(np.array_equal(q.seed_cr.to_numpy()+1j*q.seed_ci.to_numpy(),seed_values(s,ids)),'random seed replay')
    for name in ('root_accepted','independent_pass','modal_available','numeric_qc_pass','raw_parity_pass','matching_pass','boundary_pass'):
        need(q[name].isin([True,False]).all(),'invalid flag '+name)
    with np.load(d/'MODES.npz',allow_pickle=False) as z:
        need(set(z.files)=={'sample_id','y','p_real','p_imag'},'mode keys')
        need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'mode grid')
        p=z['p_real']+1j*z['p_imag']
    need(p.shape==(CHUNK,len(y)),'mode shape'); need(np.array_equal(np.isfinite(p).all(axis=1),q.modal_available.to_numpy(bool)),'availability mismatch')
    need(not (q.numeric_qc_pass & ~(q.root_accepted & q.modal_available & q.independent_pass & q.raw_parity_pass & q.matching_pass & q.boundary_pass)).any(),'QC inconsistent')
    need(np.isfinite(q.total_s).all() and (q.total_s>=0).all(),'timing')
    return q,m

def run_task(task):
    ph=locked(); b,s,j,d=decode(task)
    if j:
        gate=read(RUN/'PILOT_GATE.json'); need(gate['status']=='C47_RANDOM_PILOT_PASS' and gate['protocol_sha256']==ph,'production requires validated pilot')
        for k,h in gate['pilot_manifest_sha256'].items(): verify(RUN/k,h)
    need(not d.exists(),'chunk exists '+str(d))
    k=load_kernel(); k.torch_setup(); ss=k.settings(); k.RANDOM_MASTER=s
    ids,xy,y=geometry(RUN/'inputs'/f'{b}.npz',b); idx=range(j*CHUNK,(j+1)*CHUNK)
    rows=[]; pp=[]
    for i in idx:
        r,p=k.one(b,'random',ids[i],*xy[i],y,None,ss)
        r['random_master']=s; rows.append(r); pp.append(p)
        print('POINT',b,s,int(ids[i]),r['status'],r['total_s'],flush=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.task{task}_',dir=RUN/'chunks'))
    df=pd.DataFrame(rows); df.to_csv(tmp/'PREDICTIONS.csv',index=False,mode='x'); pp=np.asarray(pp); indices=list(idx)
    with (tmp/'MODES.npz').open('xb') as f: np.savez_compressed(f,sample_id=ids[indices],y=y,p_real=pp.real,p_imag=pp.imag)
    cpu=platform.processor()
    try:
        cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu)
    except OSError: pass
    write(tmp/'MANIFEST.json',dict(status='C47_RANDOM_CHUNK_COMPLETE',task=task,branch=b,method='random',random_master=s,chunk=j,n=CHUNK,sample_ids=ids[indices].tolist(),protocol_sha256=ph,source_input_sha256=INPUT_SHA[b],cpu_threads=1,node=platform.node(),cpu_model=cpu,slurm_job_id=os.environ.get('SLURM_JOB_ID'),artifacts_sha256={n:sha(tmp/n) for n in ('PREDICTIONS.csv','MODES.npz')}))
    need(not d.exists(),'duplicate chunk'); tmp.rename(d)
    q,_=validate_chunk(task,ph)
    print('C47_RANDOM_CHUNK_COMPLETE',task,b,s,j,'ROOTS',int(q.root_accepted.sum()),'MODES',int(q.modal_available.sum()),'QC',int(q.numeric_qc_pass.sum()),flush=True)

def pilot_check():
    ph=locked(); hashes={}
    for task in PILOT_TASKS:
        q,m=validate_chunk(task,ph); _,_,_,d=decode(task)
        hashes[str((d/'MANIFEST.json').relative_to(RUN))]=sha(d/'MANIFEST.json')
        print('PILOT',task,m['branch'],m['random_master'],'ROOTS',int(q.root_accepted.sum()),'MODES',int(q.modal_available.sum()),'QC',int(q.numeric_qc_pass.sum()),'EXCEPTIONS',q.loc[q.status=='NUMERICAL_EXCEPTION','exception'].value_counts().to_dict(),flush=True)
    write(RUN/'PILOT_GATE.json',dict(status='C47_RANDOM_PILOT_PASS',protocol_sha256=ph,pilot_manifest_sha256=hashes,criterion='structural and deterministic RNG validation; no minimum success rate'))
    print('C47_RANDOM_PILOT_PASS 6 CHUNKS 300 POINTS_INCLUDED_IN_FULL',flush=True)

def status():
    ph=locked(); total=0
    for b,s in GROUPS:
        group=GROUPS.index((b,s)); completed=[]; frames=[]
        for j in range(NCH):
            task=group*NCH+j; *_,d=decode(task)
            if not d.exists(): continue
            q,m=validate_chunk(task,ph); completed.append(j); frames.append(q)
        q=pd.concat(frames,ignore_index=True) if frames else None
        total+=len(completed)
        print(b,s,'CHUNKS',len(completed),'/',NCH,'POINTS',len(q) if q is not None else 0,'ROOTS',int(q.root_accepted.sum()) if q is not None else 0,'MODES',int(q.modal_available.sum()) if q is not None else 0,'QC',int(q.numeric_qc_pass.sum()) if q is not None else 0,'MISSING',','.join(str(group*NCH+j) for j in range(NCH) if j not in completed),flush=True)
    print('C47_RANDOM_CHUNKS',total,'EXPECTED',len(GROUPS)*NCH,flush=True)
    print('NUMERICAL_QC_ONLY PHYSICAL_REFERENCE_SCORING_NOT_PERFORMED',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('prepare','chunk','pilot-check','status'),required=True); ap.add_argument('--task',type=int); a=ap.parse_args()
    if a.mode=='chunk': need(a.task is not None,'task required'); run_task(a.task)
    else: {'prepare':prepare,'pilot-check':pilot_check,'status':status}[a.mode]()
if __name__=='__main__': main()
