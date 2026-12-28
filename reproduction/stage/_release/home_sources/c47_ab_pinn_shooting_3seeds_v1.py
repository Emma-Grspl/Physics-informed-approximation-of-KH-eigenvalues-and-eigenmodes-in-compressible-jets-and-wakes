#!/usr/bin/env python3
"""Part III C47 PINN-seeded shooting using exact A27/B46 model classes and FIX1 kernel.
Preflight compares all spectra to frozen direct predictions; workers consume only geometry,
checkpoints, and sealed predicted spectra (never reference labels).
"""
import argparse, importlib.util, json, os, platform, tempfile, time, sys
import code as stdlib_code
from pathlib import Path
import numpy as np
import pandas as pd
import torch
# Invoke with python -I: retain stdlib code for torch/pdb, expose repository subpackages.
stdlib_code.__path__=[str(Path.cwd()/"code")]
sys.path.insert(0,str(Path.cwd()/"code/src"))
sys.path.insert(0,str(Path.cwd()))

def imp(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RPATH=Path(__file__).resolve().with_name('c47_ab_random_shooting_3seeds_v1.py')
R_SHA='9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf'
r=imp(RPATH,'c47_random_contract')
need,sha,read,write,verify=r.need,r.sha,r.read,r.write,r.verify
REPO=r.REPO
RUN=r.RUN.parent/'PINN_SEEDED'
GROUPS=[('A',12345),('A',23456),('A',34567),('B',12345),('B',34567),('B',54321)]
PILOT_TASKS=r.PILOT_TASKS
CHUNK,NCH=r.CHUNK,r.NCH
C41=Path('code/scripts/learning/c41_b0_spatial_adapter_v1.py')
LOCAL=Path('code/scripts/learning/c41_b1_local_ci_v1.py')
EXTRA={str(C41):'cee044e279480c9e22745f0fa13b6f900b7ee314d90d743ab768a479c9c9160f',str(LOCAL):'69887368c222318c904c3920bf8b62b823ce297714a17670d9af242d0f794244'}
RECORDS={'A': {12345: {'cp': 'results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed12345/CANDIDATE.pt', 'cp_sha': '6e62ab18ff1d1ab6b46ee235c903b47e11bb0303860ffb03b75945b710ef6b4a', 'joint': 1997, 'em': 'results/analysis/C33_A_STRICT_CURRICULUM_V2/N027_seed12345/MANIFEST.json', 'em_sha': '86fac78577f154b7167a34e6db11b72ba8689bdca176bd92b70ef2d5055725ff'}, 23456: {'cp': 'results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed23456/CANDIDATE.pt', 'cp_sha': 'f53d7db57b87f57048fd2763632404fe766e5692f6d1118fc218786866663c31', 'joint': 2000, 'em': 'results/analysis/C33_A_STRICT_CURRICULUM_V2/N027_seed23456/MANIFEST.json', 'em_sha': '61bc66f44dd7aad6cce8a13d150e7c94b7166a1b9c3620123ef224856f8f5239'}, 34567: {'cp': 'results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed34567/CANDIDATE.pt', 'cp_sha': '46c9bcd47e7cd60f2369ed4e045d407043b1a38cccc61643b3fff16f47b4c7db', 'joint': 1998, 'em': 'results/analysis/C33_A_STRICT_CURRICULUM_V2/N027_seed34567/MANIFEST.json', 'em_sha': '43bdae15e98c4c0ea6e43db8cd76804ef0c6035fb803970db9417fa79a3a3ac5'}}, 'B': {12345: {'cp': 'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed12345/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed12345/CANDIDATE.pt', 'cp_sha': '6b36d7d19c9542fefbbccb734e74f916a6119a943798ae218f13a941400a2f8d', 'joint': 1981, 'em': 'results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed12345/MANIFEST.json', 'em_sha': '82bf01add407d154aab612250f21e5288bf6487f47dd46ebe9dcb09289dd05b4', 'lock': 'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed12345/03_N46_ISOLATED/Part_III/STAGE03_MANIFEST.json', 'lock_sha': '633fb961a4919e4cb864ebb4582bccc1e3d08184c38bdac3bf5da85b55eb9107'}, 34567: {'cp': 'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed34567/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed34567/CANDIDATE.pt', 'cp_sha': 'b51801389b5d38e7fcc2b67f2b25a99db92b75132009f27bc801d7c7b105cbda', 'joint': 1988, 'em': 'results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed34567/MANIFEST.json', 'em_sha': 'e69fb56343b14b37145cb009b0e3f6dbd82b35b9016c43c5620aeea261bb58c4', 'lock': 'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed34567/03_N46_ISOLATED/Part_III/STAGE03_MANIFEST.json', 'lock_sha': '2a8b1681081643842bd09d389e696d1c21f9928ee10c1ccde76c581325eb9ffd'}, 54321: {'cp': 'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed54321/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed54321/CANDIDATE.pt', 'cp_sha': '062ed86f968273ad752f0912d8515ccd99e7dce629b62d678ccab7b6515965ff', 'joint': 1996, 'em': 'results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed54321/MANIFEST.json', 'em_sha': 'e1bc46942a2e5d8613bbf357d7eb57f3f13b6fea844060624b7c4b096c61e6fd', 'lock': 'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed54321/03_N46_ISOLATED/Part_III/STAGE03_MANIFEST.json', 'lock_sha': '73d3d78638dfcc3544d9216dba3f76eb5725b57b16057e6a680940acf0cb1f95'}}}


def contract():
    verify(RPATH,R_SHA); p,d=r.sources()
    for k,h in EXTRA.items(): verify(k,h)
    for b,s in GROUPS:
        x=RECORDS[b][s]; verify(x['cp'],x['cp_sha'])
        if b=='B': verify(x['lock'],x['lock_sha'])
    return dict(status='C47_PINN_PROTOCOL_LOCKED',worker_sha256=sha(__file__),random_worker_sha256=R_SHA,kernel_sha256=r.KERNEL_SHA,source_protocol_sha256=r.OLD_PROTOCOL_SHA,runtime_sources_sha256=d,extra_sources_sha256=EXTRA,groups=[list(x) for x in GROUPS],models={b:{str(s):x for s,x in v.items()} for b,v in RECORDS.items()},input_sha256=r.INPUT_SHA,root_config=r.CONFIG,modal_qc=r.plan()['modal_qc'],chunk_size=CHUNK,n_chunks_per_group=NCH,n_tasks=240,n_points=12000,pilot_tasks=list(PILOT_TASKS),routing='A expert 0; B alpha > 0.1 expert 1 else 0',reference_labels_used_for_initialization=False,trainer_updates=0,timing='live model spectrum inside FIX1 one; model loading and warmup excluded')

def models(b,s):
    x=RECORDS[b][s]; verify(x['cp'],x['cp_sha']); ck=torch.load(x['cp'],map_location='cpu',weights_only=False)
    if b=='A':
        from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
        need(ck['seed']==s and ck['N']==27 and ck['initialization']=='FROM_SCRATCH','A checkpoint contract')
        vv=[GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).double()]; vv[0].load_state_dict(ck['model'],strict=True)
    else:
        from code.models.global_kh_pinn import GlobalKHPINN
        q=imp(C41,'c47_b0'); local=imp(LOCAL,'c47_local_ci')
        need(ck['seed']==s and ck['branch']=='B' and ck['atlas']=='C2' and ck['b0_kind']=='LINEAR' and ck['arm']=='LINEAR' and ck['budget']==dict(spectral=46,modal=46,unique_coordinates=46,spectral_only=0),'B checkpoint contract')
        vv=[q.new_model('LINEAR'),GlobalKHPINN(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999).double()]
        for e,v in enumerate(vv): v.load_state_dict(ck['models'][f'expert_{e}'],strict=True)
        local.attach_local_ci(vv[1],ck['local_ci'])
    for v in vv: v.eval().requires_grad_(False)
    return vv

def expected(b,s):
    x=RECORDS[b][s]; em=Path(x['em']); verify(em,x['em_sha']); m=read(em)
    need(m['summary']['joint']==x['joint'] and m['budget']==dict(spectral=27 if b=='A' else 46,modal=27 if b=='A' else 46,unique_coordinates=27 if b=='A' else 46,spectral_only=0),'direct manifest budget/result')
    if b=='A':
        need(m['status']=='C33_A_STRICT_EVAL_COMPLETE' and m['source_sha256'][x['cp']]==x['cp_sha'],'A eval provenance')
    else:
        lm=read(x['lock']); need(lm['checkpoint']==x['cp'] and lm['checkpoint_sha256']==x['cp_sha'] and lm['local_guard'],'B final lock')
    f=em.parent/'POINTWISE.csv'; verify(f,m['artifacts_sha256']['POINTWISE.csv'])
    cols=['sample_id','Mach','alpha','cr_pred','ci_pred']+(['expert'] if b=='B' else [])
    d=pd.read_csv(f,usecols=cols,float_precision='round_trip').sort_values('sample_id').reset_index(drop=True)
    ids,xy,y=r.geometry(r.OLD/'inputs'/f'{b}.npz',b)
    need(np.array_equal(d.sample_id,ids) and np.allclose(d[['Mach','alpha']],xy,rtol=0,atol=1e-12),'prediction pairing')
    e=(xy[:,1]>.1).astype(int) if b=='B' else np.zeros(len(ids),int)
    if b=='B': need(np.array_equal(d.expert,e),'expert pairing')
    c=d.cr_pred.to_numpy()+1j*d.ci_pred.to_numpy(); need(np.isfinite(c).all(),'finite sealed spectrum')
    return ids,xy,e,c

def prepare():
    need(not RUN.exists(),'destination exists'); p=contract(); k=r.load_kernel(); k.torch_setup(); ss=k.settings()
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize
    k.grid_selftest(canonicalize,ss[6]); payload={}; checks={}
    for b,s in GROUPS:
        ids,xy,e,ref=expected(b,s); vv=models(b,s)
        z=np.array([k.spec_pred(vv[j],float(M),float(a)) for (M,a),j in zip(xy,e)])
        need(np.allclose(z,ref,rtol=0,atol=1e-12),'full spectrum replay '+str((b,s)))
        payload[(b,s)]=(ids,e,z); checks[f'{b}_{s}']=dict(max_abs_delta=float(np.max(abs(z-ref))),n=2000)
        print('C47_PINN_SPECTRUM_REPLAY_PASS',b,s,checks[f'{b}_{s}'],flush=True)
    RUN.mkdir(parents=True,exist_ok=False); (RUN/'inputs').mkdir(); (RUN/'chunks').mkdir(); artifacts={}
    for b in ('A','B'):
        f=RUN/'inputs'/f'{b}.npz'; f.write_bytes((r.OLD/'inputs'/f'{b}.npz').read_bytes()); r.geometry(f,b)
    for (b,s),(ids,e,z) in payload.items():
        f=RUN/'inputs'/f'{b}_{s}_SPECTRUM.npz'
        with f.open('xb') as fd: np.savez_compressed(fd,sample_id=ids,expert=e,cr=z.real,ci=z.imag)
        artifacts[str(f.relative_to(RUN))]=sha(f)
    p.update(spectrum_sha256=artifacts,spectrum_replay=checks); write(RUN/'PROTOCOL.json',p)
    print('C47_PINN_PREPARED 6 MODELS 12000 SPECTRA',sha(RUN/'PROTOCOL.json'),flush=True)

def locked():
    p=read(RUN/'PROTOCOL.json'); base=contract(); need({k:v for k,v in p.items() if k not in ('spectrum_sha256','spectrum_replay')}==base,'protocol changed'); need(len(p['spectrum_sha256'])==len(p['spectrum_replay'])==6,'spectrum inventory')
    for f,h in p['spectrum_sha256'].items(): verify(RUN/f,h)
    return p,sha(RUN/'PROTOCOL.json')

def decode(task):
    need(0<=task<240,'task range'); b,s=GROUPS[task//NCH]; j=task%NCH; return b,s,j,RUN/'chunks'/f'{b}_pinn_seeded_{s}_{j:03d}'

def inputs(b,s,j):
    ids,xy,y=r.geometry(RUN/'inputs'/f'{b}.npz',b); f=RUN/'inputs'/f'{b}_{s}_SPECTRUM.npz'; verify(f,read(RUN/'PROTOCOL.json')['spectrum_sha256'][str(f.relative_to(RUN))])
    with np.load(f,allow_pickle=False) as z:
        need(set(z.files)=={'sample_id','expert','cr','ci'} and np.array_equal(z['sample_id'],ids),'sealed spectrum IDs'); e=z['expert']; c=z['cr']+1j*z['ci']
    sl=slice(j*CHUNK,(j+1)*CHUNK); return ids[sl],xy[sl],y,e[sl],c[sl]

def validate(task,ph):
    b,s,j,d=decode(task); m=read(d/'MANIFEST.json'); ids,xy,y,e,c=inputs(b,s,j)
    need(m['status']=='C47_PINN_CHUNK_COMPLETE' and m['task']==task and m['branch']==b and m['model_seed']==s and m['chunk']==j and m['protocol_sha256']==ph and m['checkpoint_sha256']==RECORDS[b][s]['cp_sha'] and m['sample_ids']==ids.tolist() and m['cpu_threads']==1,'chunk metadata')
    need(set(m['artifacts_sha256'])=={'PREDICTIONS.csv','MODES.npz'},'artifact inventory')
    for f,h in m['artifacts_sha256'].items(): verify(d/f,h)
    q=pd.read_csv(d/'PREDICTIONS.csv',float_precision='round_trip'); need(len(q)==CHUNK and np.array_equal(q.sample_id,ids) and np.allclose(q[['Mach','alpha']],xy,rtol=0,atol=1e-12) and np.array_equal(q.expert,e) and (q.branch==b).all() and (q.method=='pinn_seeded').all() and (q.model_seed==s).all(),'row pairing')
    need(np.allclose(q.seed_cr.to_numpy()+1j*q.seed_ci.to_numpy(),c,rtol=0,atol=1e-12),'live PINN seed replay')
    for name in ('root_accepted','independent_pass','modal_available','numeric_qc_pass','raw_parity_pass','matching_pass','boundary_pass'): need(q[name].isin([True,False]).all(),'invalid flag '+name)
    with np.load(d/'MODES.npz',allow_pickle=False) as z:
        need(set(z.files)=={'sample_id','y','p_real','p_imag'} and np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'mode grid'); p=z['p_real']+1j*z['p_imag']
    need(p.shape==(CHUNK,len(y)) and np.array_equal(np.isfinite(p).all(axis=1),q.modal_available.to_numpy(bool)),'availability')
    need(not (q.numeric_qc_pass & ~(q.root_accepted & q.modal_available & q.independent_pass & q.raw_parity_pass & q.matching_pass & q.boundary_pass)).any(),'QC inconsistent')
    need(np.isfinite(q.total_s).all() and (q.total_s>=0).all(),'timing'); return q

def run_task(task):
    p,ph=locked(); b,s,j,d=decode(task)
    if j:
        g=read(RUN/'PILOT_GATE.json'); need(g['status']=='C47_PINN_PILOT_PASS' and g['protocol_sha256']==ph,'pilot gate')
        for f,h in g['pilot_manifest_sha256'].items(): verify(RUN/f,h)
    need(not d.exists(),'chunk exists'); k=r.load_kernel(); k.torch_setup(); ss=k.settings(); vv=models(b,s); ids,xy,y,e,c=inputs(b,s,j)
    for v in vv: k.spec_pred(v,float(xy[0,0]),float(xy[0,1]))
    rows=[]; pp=[]
    for sid,(M,a),ee,cc in zip(ids,xy,e,c):
        row,mode=k.one(b,'pinn_seeded',sid,M,a,y,vv,ss); need(row['expert']==ee and abs(complex(row['seed_cr'],row['seed_ci'])-cc)<=1e-12,'live seed mismatch'); row['model_seed']=s; rows.append(row); pp.append(mode); print('POINT',b,s,int(sid),row['status'],row['total_s'],flush=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.task{task}_',dir=RUN/'chunks')); pd.DataFrame(rows).to_csv(tmp/'PREDICTIONS.csv',index=False,mode='x'); pp=np.asarray(pp)
    with (tmp/'MODES.npz').open('xb') as f: np.savez_compressed(f,sample_id=ids,y=y,p_real=pp.real,p_imag=pp.imag)
    cpu=platform.processor()
    try: cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu)
    except OSError: pass
    write(tmp/'MANIFEST.json',dict(status='C47_PINN_CHUNK_COMPLETE',task=task,branch=b,method='pinn_seeded',model_seed=s,chunk=j,n=CHUNK,sample_ids=ids.tolist(),protocol_sha256=ph,checkpoint_sha256=RECORDS[b][s]['cp_sha'],cpu_threads=1,node=platform.node(),cpu_model=cpu,slurm_job_id=os.environ.get('SLURM_JOB_ID'),artifacts_sha256={f:sha(tmp/f) for f in ('PREDICTIONS.csv','MODES.npz')}))
    need(not d.exists(),'duplicate chunk'); tmp.rename(d); q=validate(task,ph); print('C47_PINN_CHUNK_COMPLETE',task,b,s,j,'ROOTS',int(q.root_accepted.sum()),'MODES',int(q.modal_available.sum()),'QC',int(q.numeric_qc_pass.sum()),flush=True)

def pilot_check():
    _,ph=locked(); hashes={}
    for task in PILOT_TASKS:
        q=validate(task,ph); *_,d=decode(task); f=d/'MANIFEST.json'; hashes[str(f.relative_to(RUN))]=sha(f); print('PILOT',task,'ROOTS',int(q.root_accepted.sum()),'MODES',int(q.modal_available.sum()),'QC',int(q.numeric_qc_pass.sum()),flush=True)
    write(RUN/'PILOT_GATE.json',dict(status='C47_PINN_PILOT_PASS',protocol_sha256=ph,pilot_manifest_sha256=hashes,criterion='structural and exact seed replay; no minimum success rate')); print('C47_PINN_PILOT_PASS 6 CHUNKS 300 POINTS_INCLUDED_IN_FULL')

def status():
    _,ph=locked(); total=0
    for i,(b,s) in enumerate(GROUPS):
        frames=[]; missing=[]
        for j in range(NCH):
            task=i*NCH+j; *_,d=decode(task)
            if d.exists(): frames.append(validate(task,ph))
            else: missing.append(task)
        q=pd.concat(frames) if frames else None; total+=len(frames); print(b,s,'CHUNKS',len(frames),'/40','POINTS',len(q) if q is not None else 0,'ROOTS',int(q.root_accepted.sum()) if q is not None else 0,'MODES',int(q.modal_available.sum()) if q is not None else 0,'QC',int(q.numeric_qc_pass.sum()) if q is not None else 0,'MISSING',','.join(map(str,missing)))
    print('C47_PINN_CHUNKS',total,'EXPECTED 240'); print('NUMERICAL_QC_ONLY PHYSICAL_REFERENCE_SCORING_NOT_PERFORMED')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=('prepare','chunk','pilot-check','status'),required=True); p.add_argument('--task',type=int); a=p.parse_args()
    if a.mode=='chunk': need(a.task is not None,'task required'); run_task(a.task)
    else: {'prepare':prepare,'pilot-check':pilot_check,'status':status}[a.mode]()
if __name__=='__main__': main()
