#!/usr/bin/env python3
"""Part III final A42 / B42-C2: freeze, label-free timed benchmark, posthoc scoring.
Run from $WORK/Part_III. No training, no overwrites. CPU single thread.
The numerical kernels are the existing C30J42 Riccati and C11 modal routines.
"""
from pathlib import Path
import argparse, hashlib, inspect, json, os, platform, subprocess, sys, time
import numpy as np
import pandas as pd
ROOT=Path.cwd().resolve()
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'code/src'))
AN=ROOT/'results/analysis'; BASE=ROOT/'results/learning/global_pinn'
BF=AN/'C31_B42_C2_N042_FINAL_3SEEDS_V1'; COARSE=AN/'C31_B_C2_N_ABLATION_SWEEP_FREEZE_V1'
FINE=BASE/'C31_B_C2_N_ABLATION_FINE_V1'; REC=BASE/'C31_B41_SEED12345_LOCAL_RECOVERY_V1'
FREEZE=AN/'C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1'; RUN=AN/'C31_AB_FINAL_REF2000_3METHODS_V1'
V55=AN/'C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'; VM=V55/'MANIFEST_V55_QC_PROVISIONAL.json'; REF=V55/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
A_CP=BASE/'C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt'
A_AN=ROOT/'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv'
B_AN=ROOT/'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1'
A_SHA='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'
B_SHA='1382d94e6f42c483da2655f907effeedba39de168841ff77582f2011122ad0f3'
REF_SHA='1e4f23404ce26acf5a96c13254151d2c8d3b98033f3064eb462539a9c42380ee'
GEO_SHA='2b4ec3f3fa2810b63ec45a414927b773c9113f2a7f055bd60173827c86f93d57'
SEEDS=(34567,12345,54321)
EXPECTED={42:(1991,2000,1985),41:(1987,None,1970),40:(1983,1858,1978),39:(1975,1955,1974),38:(1980,1955,1991),34:(1975,1972,1991),30:(1924,1913,1849),26:(1939,1896,1981),22:(1938,1886,1927)}
BUDGET=dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0)
METHODS=('direct','pinn_seeded','random'); GROUPS=[(b,m) for b in ('A','B') for m in METHODS]
CHUNK=50; NCH=40; RANDOM_MASTER=20261126
NUM_CONFIG=dict(root_tolerance=1e-9,ci_upper=.4,cr_global_lower=-.3,cr_global_upper=1.3,cr_half_width=.075,ci_factor=30,max_nfev=100,method='DOP853')

def need(ok,msg):
    if not bool(ok): raise RuntimeError('FINAL_AB_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''): h.update(x)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def rel(p): return str(Path(p).resolve().relative_to(ROOT))
def write(p,obj):
    with Path(p).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')
def npwrite(p,**kw):
    with Path(p).open('xb') as f: np.savez_compressed(f,**kw)
def verify(p,h):
    need(sha(p)==h,'SHA mismatch '+str(p))
def source_register(dst,p,h=None):
    p=Path(p); name=rel(p)
    if name in dst:
        if h is not None: need(dst[name]==h,'conflicting digests '+name)
        return dst[name]
    actual=sha(p)
    if h is not None: need(actual==h,'SHA mismatch '+name)
    dst[name]=actual; return actual
def source_sums(dst,p):
    source_register(dst,p)
    for line in Path(p).read_text().splitlines():
        if line.strip():
            h,name=line.split(maxsplit=1); source_register(dst,ROOT/name,h)
def inventory(dst,d):
    for p in sorted(d.rglob('*')):
        if p.is_file(): source_register(dst,p)
def runtime_sources():
    files=[Path(__file__),ROOT/'code/scripts/classical/c11a_produce_pressure_modes.py']
    for d in (ROOT/'code/src',ROOT/'code/models'):
        files.extend(p for p in d.rglob('*.py') if p.is_file())
    return {rel(p):sha(p) for p in sorted(set(files))}
def reference_files():
    verify(REF,REF_SHA); v=read(VM); need(v['final_geometry_sha256']==GEO_SHA,'V55 geometry changed')
    modes={b:V55/f'MODES_{b}_2000_QC_PROVISIONAL.npz' for b in ('A','B')}
    for p in (REF,*modes.values()): verify(p,v['output_sha256'][p.name])
    return modes

def freeze():
    import torch
    need(not FREEZE.exists(),'freeze already exists')
    sources={}; bm=BF/'FINAL_BASELINE_MANIFEST.json'; source_register(sources,bm,B_SHA)
    b=read(bm); need(b['predictive_robustness_pass'] and b['n_experts']==2 and b['unique_paired_anchors']==42 and b['spectral_only_anchors']==0,'B freeze invalid')
    for p in (BF/'SOURCES.sha256',COARSE/'SOURCES.sha256',FINE/'logs/SOURCES.sha256',ROOT/'assets/anchors/C31_B42/C31_B42_C2_N_ABLATION_FINE_V1/SOURCES.sha256',BASE/'C31_B_C2_N_ABLATION_FINE_PREPARATION_V1/SOURCES.sha256',REC/'logs/SOURCES.sha256'):
        print('VERIFY_INVENTORY',rel(p),flush=True); source_sums(sources,p)
    for d in (BF,COARSE,FINE,REC,ROOT/'assets/anchors/C31_B42/C31_B42_C2_N_ABLATION_FINE_V1',BASE/'C31_B_C2_N_ABLATION_FINE_PREPARATION_V1'):
        print('INVENTORY',rel(d),flush=True); inventory(sources,d)
    source_register(sources,A_CP,A_SHA); source_register(sources,A_AN,'ccc9308b657930329466cc4f5b13c0eac5838c1280a3f261bf40ca7de05d3ef7')
    a=torch.load(A_CP,map_location='cpu',weights_only=False)
    need(a['branch']=='A' and a['budget']==42 and a['seed']==12345 and a['model_class']=='GlobalKHPINNACoreFactorSpectralV1','wrong A checkpoint')
    need(a['anchors']==rel(A_AN),'wrong A anchor manifest')
    source_register(sources,ROOT/a['parent_checkpoint'],a['parent_sha256'])
    aa=pd.read_csv(A_AN); need(len(aa)==42 and len(aa[['Mach','alpha']].drop_duplicates())==42,'A paired coordinates')
    for r in aa.itertuples(index=False):
        p=(ROOT/'classical_ref/modal/C11/slices'/r.modal_slice_file if r.source=='C11_historical' else ROOT/r.modal_slice_file)
        source_register(sources,p)
    for p in (B_AN/'MANIFEST.json',B_AN/'TRAIN_B_42.csv',B_AN/'TRAIN_B_42_MODES.npz'):
        source_register(sources,p)
    ba=pd.read_csv(B_AN/'TRAIN_B_42.csv'); need(len(ba)==42 and len(ba[['Mach','alpha']].drop_duplicates())==42,'B paired coordinates')
    models={'A':{'12345':{'checkpoint':rel(A_CP),'checkpoint_sha256':A_SHA}},'B':{}}
    for seed,count in zip(SEEDS,EXPECTED[42]):
        r=b['realizations'][str(seed)]; cp=ROOT/r['checkpoint']; sp=ROOT/r['reference_summary']
        source_register(sources,cp,r['checkpoint_sha256']); source_register(sources,sp,r['reference_summary_sha256'])
        s=read(sp); need(s['supervision']==BUDGET and s['overall']['joint_positive_pass']==count,'B REF replay count')
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        need(ck['branch']=='B' and ck['budget']==42 and ck['n_experts']==2 and ck['spectral_anchors']==ck['modal_anchors']==42 and ck['spectral_only_anchors']==0,'B model metadata')
        need(set(ck['models'])=={'expert_0','expert_1'},'B experts')
        models['B'][str(seed)]={'checkpoint':rel(cp),'checkpoint_sha256':r['checkpoint_sha256'],'reference_summary':rel(sp),'reference_summary_sha256':r['reference_summary_sha256']}
    old=pd.read_csv(COARSE/'REALIZATIONS.csv'); need(len(old)==18 and not old.duplicated(['N','seed']).any(),'coarse realization count')
    old['reference_evaluated']=True; old['status']='FULL_PIPELINE_COMPLETE'; old.loc[old.N==42,'status']='FROZEN'; old['failure_reason']=''
    for N in (42,38,34,30,26,22):
        for seed,count in zip(SEEDS,EXPECTED[N]):
            q=old[(old.N==N)&(old.seed==seed)]; need(len(q)==1 and int(q.iloc[0].joint)==count,'coarse replay')
    rows=[]; failure_rows=[pd.read_csv(COARSE/'REF2000_FAILURES.csv')]
    for N in (41,40,39):
        for seed,count in zip(SEEDS,EXPECTED[N]):
            mp=FINE/f'N{N:03d}'/f'seed{seed}'/'PIPELINE_MANIFEST.json'; m=read(mp)
            need(m['N']==N and m['seed']==seed and m['budget']==dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0),'fine metadata')
            base=dict(N=N,seed=seed,status=m['status'],reference_evaluated=count is not None,strict99=False,failure_reason='')
            if count is None:
                need(m['status']=='SCIENTIFIC_GATE_FAILED' and m['reason']=='LOCAL_MARGIN_GATE_FAILED' and m['reference_evaluated'] is False,'N41 failure changed'); base['failure_reason']=m['reason']; rows.append(base); continue
            need(m['status']=='FULL_PIPELINE_COMPLETE' and m['historical_weights_used_for_training'] is False and m['reference_labels_used_for_training'] is False and m['frozen_tensors_independently_verified'],'fine provenance')
            for p,h in m['adapted_sources_sha256'].items(): source_register(sources,ROOT/p,h)
            source_register(sources,ROOT/m['pretrain_checkpoint'],m['pretrain_sha256']); source_register(sources,ROOT/m['selected_checkpoint'],m['selected_checkpoint_sha256'])
            sp=ROOT/m['reference_summary']; source_register(sources,sp,m['reference_summary_sha256']); s=read(sp)
            need(s['supervision']==m['budget'] and s['checkpoint_sha256']==m['selected_checkpoint_sha256'] and s['trainer_updates']==0 and s['new_classical_calculations']==0,'fine summary provenance')
            for p,h in s['artifacts_sha256'].items(): source_register(sources,sp.parent/p,h)
            p=pd.read_csv(sp.parent/'POINTWISE_B_2000.csv'); need(np.array_equal(p.sample_id,np.arange(2000,4000)),'fine IDs')
            spec=p.spectral_error<.02; mode=p.modal_error<.05; pos=p.ci_pred>0; joint=spec&mode&pos
            need(int(joint.sum())==count==m['joint_positive_count'],'fine joint count')
            for k,v in (('spectral_pass',spec),('modal_pass',mode),('positive_pass',pos),('joint_positive_pass',joint)):
                need(np.array_equal(p[k],v) and int(v.sum())==s['overall'][k],'fine metric replay '+k)
            base.update(spectral=int(spec.sum()),modal=int(mode.sum()),positive=int(pos.sum()),joint=count,joint_pct=count/20,strict99=count>=1981,physics_gate=m['physics_gate_pass']); rows.append(base)
            f=p.loc[~joint].copy(); f.insert(0,'seed',seed); f.insert(0,'N',N); failure_rows.append(f)
    rp=REC/'N041/seed12345/PIPELINE_MANIFEST.json'; r=read(rp)
    need(r['status']=='SCIENTIFIC_GATE_FAILED' and r['reason']=='LOCAL_MARGIN_GATE_FAILED' and r['reference_evaluated'] is False and r['post_ablation_recovery'] is True,'recovery state changed')
    source_register(sources,ROOT/r['original_failed_manifest'],r['original_failed_manifest_sha256'])
    for e,rr in enumerate(r['local_best']):
        d=REC/'N041/seed12345/C31_B42_ATLAS_C2_V1'/f'EXPERT_{e}'
        source_register(sources,d/rr['checkpoint'],rr['checkpoint_sha256']); source_register(sources,d/rr['pointwise_csv'],rr['pointwise_sha256'])
    df=pd.concat([old,pd.DataFrame(rows)],ignore_index=True); need(len(df)==27 and df.reference_evaluated.sum()==26 and not df.duplicated(['N','seed']).any(),'study count')
    stats=[]
    for N in EXPECTED:
        q=df[df.N==N]; x=q.joint_pct.dropna().to_numpy(); complete=len(x)==3
        stats.append(dict(N=N,attempted=3,evaluated=len(x),strict_pass=int(q.strict99.sum()),mean_pct=float(x.mean()) if complete else None,std_pct=float(x.std(ddof=1)) if complete else None,min_pct=float(x.min()) if complete else None,verdict='PASS' if complete and (x>99).all() else 'FAIL'))
    need([r['N'] for r in stats if r['verdict']=='PASS']==[42],'budget conclusion changed')
    ff=pd.concat(failure_rows,ignore_index=True); need(len(ff)==52000-int(df.joint.sum()),'failure inventory')
    for p in (VM,REF,*reference_files().values()): source_register(sources,p)
    # Include all actual Python runtime dependencies and provenance sources; no model edits.
    runtime=runtime_sources()
    for p,h in runtime.items(): source_register(sources,ROOT/p,h)
    for p in (ROOT/'code/scripts/learning/c30j42_train_joint_v1.py',ROOT/'code/scripts/analysis/c30j42_common_v1.py'):
        source_register(sources,p)
    FREEZE.mkdir(parents=True,exist_ok=False)
    for n,t in [('REALIZATIONS_27.csv',df),('BUDGET_ROBUSTNESS.csv',pd.DataFrame(stats)),('REF2000_FAILURES.csv',ff)]:
        p=FREEZE/n; t.to_csv(p,index=False,mode='x'); source_register(sources,p)
    mp=FREEZE/'MANIFEST.json'; write(mp,dict(status='FINAL_AB_BASELINES_FROZEN',models=models,primary_seeds={'A':12345,'B':34567},architecture={'A':'C1_N042','B':'C2_N042'},routing_cut=.1,budget=BUDGET,minimum_tested_N_B=42,statistics=stats,attempted=27,evaluated=26,reference_predictions=52000,recovery_manifest=rel(rp),recovery_sha256=sha(rp),A_ancestry_caveat='Final 42 paired training coordinates audited; older A ancestor history not fully certified.',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,training_closed=True,runtime_sources_sha256=runtime,source_sha256=sources))
    source_register(sources,mp)
    with (FREEZE/'SOURCES.sha256').open('x') as f:
        for p,h in sorted(sources.items()): f.write(f'{h}  {p}\n')
    with (FREEZE/'FILES.txt').open('x') as f:
        for p in sorted(sources): f.write(p+'\n')
        for p in (FREEZE/'SOURCES.sha256',FREEZE/'FILES.txt'): f.write(rel(p)+'\n')
    print(pd.DataFrame(stats).to_string(index=False)); print('FINAL_AB_FREEZE_PASS',sha(mp),len(sources),flush=True)

def settings():
    from classical_solver.riccati_shooting import solve_with_fallbacks,matching_residual,SolverSettings
    from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
    from classical_solver.mode_symmetry import classify_pressure_parity_from_center,symmetrize_mode_from_positive_half
    from base_flows.profiles import BickleyJet
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,OUTPUT_DY,METHOD
    flow=BickleyJet(); verify_settings=SolverSettings('FINAL_AB_L40',40.,1.,.2,1e-11,1e-13)
    # Match the historical API; the same settings apply to both shooting methods.
    inspect.signature(solve_with_fallbacks).bind(Mach=.6,alpha=.65,seed_cr=.5,seed_ci=.1,config=NUM_CONFIG,base_flow=flow)
    inspect.signature(matching_residual).bind(Mach=.6,alpha=.65,c=.5+.1j,base_flow=flow,settings=verify_settings)
    inspect.signature(integrate_branch).bind(side='left',Mach=.6,alpha=.65,c=.5+.1j,base_flow=flow,settings=verify_settings,output_dy=OUTPUT_DY,method=METHOD)
    return solve_with_fallbacks,matching_residual,integrate_branch,reconstruct_mode,classify_pressure_parity_from_center,symmetrize_mode_from_positive_half,canonicalize,flow,verify_settings,float(OUTPUT_DY),METHOD

def load_models(branch,manifest):
    import torch
    seed=str(manifest['primary_seeds'][branch]); rec=manifest['models'][branch][seed]; cp=ROOT/rec['checkpoint']; verify(cp,rec['checkpoint_sha256']); ck=torch.load(cp,map_location='cpu',weights_only=False)
    if branch=='A':
        from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
        need(ck['model_class']=='GlobalKHPINNACoreFactorSpectralV1' and ck['budget']==42,'A ck metadata')
        models=[GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).to(device='cpu',dtype=torch.float64)]; models[0].load_state_dict(ck['model'],strict=True)
    else:
        from code.models.global_kh_pinn import GlobalKHPINN
        need(ck['budget']==42 and ck['n_experts']==2,'B ck metadata')
        need(ck['config']==dict(M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999),'B normalization changed')
        models=[GlobalKHPINN(branch='B',**ck['config']).to(device='cpu',dtype=torch.float64) for _ in range(2)]
        for e,m in enumerate(models): m.load_state_dict(ck['models'][f'expert_{e}'],strict=True)
    for m in models:
        need(sum(p.numel() for p in m.parameters())==189924,'model size')
        m.eval(); m.requires_grad_(False)
    return models

def torch_setup():
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)

def prepare():
    torch_setup(); m=read(FREEZE/'MANIFEST.json'); need(m['status']=='FINAL_AB_BASELINES_FROZEN','freeze incomplete'); need(not RUN.exists(),'run already exists')
    for p,h in m['runtime_sources_sha256'].items(): verify(ROOT/p,h)
    modes=reference_files(); df=pd.read_csv(REF,usecols=['sample_id','branch','Mach','alpha']); need(len(df)==4000,'REF count')
    data={}
    for b in ('A','B'):
        q=df[df.branch==b].sort_values('sample_id'); ids=q.sample_id.to_numpy(int); need(np.array_equal(ids,np.arange(0 if b=='A' else 2000,2000 if b=='A' else 4000)),'REF IDs')
        with np.load(modes[b],allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids),'REF modal order'); y=z['y'].copy()
        need(y.ndim==1 and np.isfinite(y).all() and np.all(np.diff(y)>0) and np.max(np.abs(y))<=40+1e-9 and np.min(np.abs(y-1))<1e-10,'unsupported reference grid')
        xy=q[['Mach','alpha']].to_numpy(float); need(np.isfinite(xy).all() and len(np.unique(xy,axis=0))==2000,'REF xy'); data[b]=(ids,xy,y)
        # Load exact frozen model without reading classical labels; exercise both B experts when possible.
        mods=load_models(b,m)
        for model in mods:
            import torch
            with torch.inference_mode():
                c=model.eigenvalue(torch.tensor([[.6]],dtype=torch.float64),torch.tensor([[.65]],dtype=torch.float64))
                p=model(torch.tensor([[.6]],dtype=torch.float64),torch.tensor([[.65]],dtype=torch.float64),torch.tensor([[1.]],dtype=torch.float64))
            need(all(torch.isfinite(t).all().item() for t in c) and all(torch.isfinite(p[k]).all().item() for k in ('pr','pi')),'model smoke')
    ss=settings(); RUN.mkdir(parents=True,exist_ok=False); (RUN/'inputs').mkdir(); (RUN/'pilot').mkdir(); (RUN/'chunks').mkdir()
    hashes={}
    for b,(ids,xy,y) in data.items():
        p=RUN/'inputs'/f'{b}.npz'; npwrite(p,sample_id=ids,xy=xy,y=y); hashes[rel(p)]=sha(p)
    protocol=dict(status='BENCHMARK_PROTOCOL_LOCKED',freeze_sha256=sha(FREEZE/'MANIFEST.json'),script_sha256=sha(__file__),inputs_sha256=hashes,primary_seeds=m['primary_seeds'],groups=GROUPS,chunk_size=CHUNK,n_chunks=NCH,random_master=RANDOM_MASTER,random_bounds={'cr':[-.3,1.3],'ci':[1e-4,.4]},root_config=NUM_CONFIG,modal_domain=40.,modal_dy=ss[-2],modal_method=ss[-1],independent_residual_limit=1e-6,root_residual_limit=1e-8,matching_limit=1e-7,raw_center_limit=.02,boundary_amplitude_limit=.01,hardware='CPU single-thread',no_reference_labels_in_workers=True,trainer_updates=0)
    write(RUN/'PROTOCOL.json',protocol); print('BENCHMARK_PREFLIGHT_PASS',sha(RUN/'PROTOCOL.json'),flush=True)

def locked():
    p=read(RUN/'PROTOCOL.json'); need(p['status']=='BENCHMARK_PROTOCOL_LOCKED','protocol state'); verify(FREEZE/'MANIFEST.json',p['freeze_sha256']); verify(Path(__file__),p['script_sha256']); m=read(FREEZE/'MANIFEST.json')
    for name,h in m['runtime_sources_sha256'].items(): verify(ROOT/name,h)
    return p,m

def tensors(M,a,y=None):
    import torch
    if y is None: return torch.tensor([[M]],dtype=torch.float64),torch.tensor([[a]],dtype=torch.float64)
    return torch.full((len(y),1),M,dtype=torch.float64),torch.full((len(y),1),a,dtype=torch.float64),torch.tensor(y[:,None],dtype=torch.float64)
def spec_pred(model,M,a):
    import torch
    with torch.inference_mode(): cr,ci=model.eigenvalue(*tensors(M,a)); return complex(cr.item(),ci.item())
def mode_pred(model,M,a,y):
    import torch
    with torch.inference_mode(): out=model(*tensors(M,a,y)); return out['pr'].numpy().reshape(-1)+1j*out['pi'].numpy().reshape(-1)
def finitec(c): return np.isfinite(c.real) and np.isfinite(c.imag)
def normalize(p,y):
    j=int(np.argmin(abs(y-1))); need(abs(y[j]-1)<1e-10,'gauge point missing')
    if not np.isfinite(p).all() or abs(p[j])<1e-12: raise FloatingPointError('nonfinite/zero modal gauge')
    return p/p[j]
def one(b,method,sid,M,a,y,models,ss):
    nan=float('nan'); p=np.full(len(y),complex(nan,nan)); c=complex(nan,nan); seed=c; expert=-1
    row=dict(sample_id=int(sid),branch=b,Mach=float(M),alpha=float(a),method=method,status='NOT_STARTED',root_accepted=False,independent_pass=False,modal_available=False,raw_parity_pass=False,matching_pass=False,boundary_pass=False,numeric_qc_pass=False,root_residual=nan,independent_residual=nan,matching_error=nan,boundary_amplitude=nan,raw_center_error=nan,init_s=0.,shoot_s=0.,independent_s=0.,mode_s=0.,total_s=0.,n_attempt_records=0,exception='')
    t0=time.perf_counter()
    try:
        t=time.perf_counter()
        if method=='random':
            rng=np.random.default_rng(np.random.SeedSequence([RANDOM_MASTER,int(sid)])); seed=complex(rng.uniform(-.3,1.3),rng.uniform(1e-4,.4))
        else:
            expert=int(b=='B' and a>.1); model=models[expert]; seed=spec_pred(model,M,a)
        row['init_s']=time.perf_counter()-t
        if not finitec(seed): raise FloatingPointError('invalid initial spectrum')
        if method=='direct':
            c=seed; t=time.perf_counter(); p=normalize(mode_pred(model,M,a,y),y); row['mode_s']=time.perf_counter()-t; row.update(status='INFERENCE',modal_available=True)
        else:
            solve,independent,integrate,reconstruct,classify,symmetrize,canonicalize,flow,st,dy,ivp=ss
            t=time.perf_counter()
            try: root,attempts=solve(Mach=M,alpha=a,seed_cr=seed.real,seed_ci=seed.imag,config=dict(NUM_CONFIG),base_flow=flow)
            finally: row['shoot_s']=time.perf_counter()-t
            row['n_attempt_records']=len(attempts)
            if root is None: row['status']='NO_ROOT'
            else:
                c=complex(root['cr'],root['ci']); row['root_residual']=float(root['residual_norm']); row['root_accepted']=bool(root['accepted'] and finitec(c) and row['root_residual']<1e-8 and c.imag>0)
                row['status']='ROOT_NOT_ACCEPTED'
                if row['root_accepted']:
                    t=time.perf_counter()
                    try: ind=independent(Mach=M,alpha=a,c=c,base_flow=flow,settings=st)
                    finally: row['independent_s']=time.perf_counter()-t
                    row['independent_residual']=float(ind['residual_norm']); row['independent_pass']=bool(row['independent_residual']<1e-6)
                    # Reconstruct the accepted candidate even if independent QC fails; retain QC separately.
                    t=time.perf_counter()
                    try:
                        kw=dict(Mach=M,alpha=a,c=c,settings=st,output_dy=dy,method=ivp,base_flow=flow)
                        left=integrate(side='left',**kw); right=integrate(side='right',**kw); raw,match=reconstruct(left,right)
                        parity='odd' if b=='A' else 'even'; rawpar=classify(raw); canon=canonicalize(symmetrize(raw,parity=parity),parity)
                        yy=np.asarray(canon['y']); pp=np.asarray(canon['p']); need(yy.ndim==1 and pp.shape==yy.shape and np.all(np.diff(yy)>0),'modal reconstruction shape')
                        need(y.min()>=yy.min()-1e-8 and y.max()<=yy.max()+1e-8,'modal grid would require extrapolation')
                        p=normalize(np.interp(y,yy,pp.real)+1j*np.interp(y,yy,pp.imag),y)
                        row['matching_error']=float(match['complex_gamma_mismatch_at_match']); row['boundary_amplitude']=float(canon['boundary_amplitude']); row['raw_center_error']=float(rawpar[f'{parity}_center_error'])
                        row['raw_parity_pass']=bool(rawpar['preferred_parity']==parity and row['raw_center_error']<.02); row['matching_pass']=bool(row['matching_error']<1e-7); row['boundary_pass']=bool(row['boundary_amplitude']<.01)
                        canon_ok=bool(canon['parity_error']<1e-8 and canon['center_condition_error']<1e-8 and canon['phase_anchor_imag_abs']<1e-9 and canon['phase_anchor_real']>0)
                        row['modal_available']=True; row['numeric_qc_pass']=bool(row['independent_pass'] and row['raw_parity_pass'] and row['matching_pass'] and row['boundary_pass'] and canon_ok); row['status']='RECONSTRUCTED'
                    finally: row['mode_s']=time.perf_counter()-t
    except (FloatingPointError,OverflowError,np.linalg.LinAlgError,RuntimeError,ValueError) as exc:
        if method=='direct' or str(exc).startswith('FINAL_AB_STOP:'): raise
        row['status']='NUMERICAL_EXCEPTION'; row['exception']=repr(exc); row['modal_available']=False; p[:]=complex(nan,nan)
    row.update(expert=expert,seed_cr=seed.real,seed_ci=seed.imag,cr_pred=c.real,ci_pred=c.imag,total_s=time.perf_counter()-t0)
    row['total_without_independent_s']=max(0.,row['total_s']-row['independent_s'])
    return row,p

def run_task(task,pilot):
    torch_setup(); protocol,m=locked();
    if not pilot: need(read(RUN/'PILOT_GATE.json')['status']=='PILOT_PASS','production requires pilot gate')
    n_groups=len(GROUPS); need(0<=task<(n_groups if pilot else n_groups*NCH),'task ID')
    b,method=GROUPS[task if pilot else task//NCH]; chunk=0 if pilot else task%NCH
    inp=RUN/'inputs'/f'{b}.npz'; verify(inp,protocol['inputs_sha256'][rel(inp)])
    with np.load(inp,allow_pickle=False) as z: ids=z['sample_id']; xy=z['xy']; y=z['y']
    idx=np.array([0,499,999,1499,1999]) if pilot else np.arange(chunk*CHUNK,(chunk+1)*CHUNK)
    dest=RUN/('pilot' if pilot else 'chunks')/f'{b}_{method}_{chunk:03d}'; need(not dest.exists(),'output exists '+str(dest))
    models=None if method=='random' else load_models(b,m); ss=None if method=='direct' else settings()
    # Warm-up outside timed inference: no classical labels or shooting roots used.
    if models is not None:
        for model in models: spec_pred(model,float(xy[idx[0],0]),float(xy[idx[0],1])); mode_pred(model,float(xy[idx[0],0]),float(xy[idx[0],1]),y)
    rows=[]; pp=[]
    for i in idx:
        r,p=one(b,method,ids[i],*xy[i],y,models,ss); rows.append(r); pp.append(p); print('POINT',b,method,int(ids[i]),r['status'],r['total_s'],flush=True)
    dest.mkdir(); df=pd.DataFrame(rows); df.to_csv(dest/'PREDICTIONS.csv',index=False,mode='x'); pp=np.asarray(pp); npwrite(dest/'MODES.npz',sample_id=ids[idx],y=y,p_real=pp.real,p_imag=pp.imag)
    write(dest/'MANIFEST.json',dict(status='PREDICTION_COMPLETE',branch=b,method=method,chunk=chunk,n=len(idx),sample_ids=ids[idx].tolist(),protocol_sha256=sha(RUN/'PROTOCOL.json'),source_input_sha256=sha(inp),hardware=platform.processor(),node=platform.node(),cpu_threads=1,artifacts_sha256={k:sha(dest/k) for k in ('PREDICTIONS.csv','MODES.npz')}))
    print('CHUNK_COMPLETE',b,method,chunk,flush=True)

def load_chunk(d,b,method,expected):
    m=read(d/'MANIFEST.json'); need(m['status']=='PREDICTION_COMPLETE' and m['branch']==b and m['method']==method and m['sample_ids']==expected.tolist() and m['protocol_sha256']==sha(RUN/'PROTOCOL.json'),'chunk provenance '+str(d))
    for p,h in m['artifacts_sha256'].items(): verify(d/p,h)
    df=pd.read_csv(d/'PREDICTIONS.csv'); need(np.array_equal(df.sample_id,expected),'chunk CSV IDs')
    with np.load(d/'MODES.npz',allow_pickle=False) as z:
        need(np.array_equal(z['sample_id'],expected),'chunk modal IDs'); p=z['p_real']+1j*z['p_imag']; y=z['y']
    need(p.shape==(len(expected),len(y)),'chunk mode shape'); return df,p,y

def pilot_check():
    locked(); report=[]
    for b,method in GROUPS:
        ids=np.array([0,499,999,1499,1999])+(0 if b=='A' else 2000); q,p,y=load_chunk(RUN/'pilot'/f'{b}_{method}_000',b,method,ids)
        available=int(q.modal_available.sum()); report.append(dict(branch=b,method=method,available=available,root_accepted=int(q.root_accepted.sum()),numeric_qc=int(q.numeric_qc_pass.sum())))
        if method=='direct': need(available==5 and np.isfinite(p).all(),'direct pilot unavailable')
        if method=='pinn_seeded': need(available>0,'pilot did not exercise modal reconstruction on '+b)
    write(RUN/'PILOT_GATE.json',dict(status='PILOT_PASS',report=report,protocol_sha256=sha(RUN/'PROTOCOL.json'))); print(pd.DataFrame(report).to_string(index=False)); print('BENCHMARK_PILOT_PASS',flush=True)

def score():
    locked(); need(read(RUN/'PILOT_GATE.json')['status']=='PILOT_PASS','pilot gate'); modes=reference_files(); full=pd.read_csv(REF); out=RUN/'RESULTS'; need(not out.exists(),'results exist'); out.mkdir(); reports=[]; files={}; chunks={}; direct_replay=True
    for b,method in GROUPS:
        ref=full[full.branch==b].sort_values('sample_id'); ids=ref.sample_id.to_numpy(int); qlist=[]; ps=[]; y=None
        for k in range(NCH):
            d=RUN/'chunks'/f'{b}_{method}_{k:03d}'; q,p,yy=load_chunk(d,b,method,ids[k*CHUNK:(k+1)*CHUNK]); qlist.append(q); ps.append(p); chunks[rel(d/'MANIFEST.json')]=sha(d/'MANIFEST.json')
            if y is None: y=yy
            else: need(np.array_equal(y,yy),'mode grid changed')
        q=pd.concat(qlist,ignore_index=True); p=np.concatenate(ps); need(np.array_equal(q.sample_id,ids) and np.allclose(q[['Mach','alpha']],ref[['Mach','alpha']],rtol=0,atol=1e-12),'REF geometry mismatch')
        with np.load(modes[b],allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'REF mode order/grid'); pref=z['p_real']+1j*z['p_imag']
        j=int(np.argmin(abs(y-1))); need(np.all(abs(pref[:,j])>1e-12),'REF gauge'); pref=pref/pref[:,j,None]
        c=q.cr_pred.to_numpy()+1j*q.ci_pred.to_numpy(); cref=ref.cr_ref.to_numpy()+1j*ref.ci_ref.to_numpy(); valid_c=np.isfinite(c) & (q.root_accepted.to_numpy() if method!='direct' else True); valid_p=q.modal_available.to_numpy() & np.isfinite(p).all(axis=1)
        ec=np.full(2000,np.nan); ep=ec.copy(); ec[valid_c]=abs(c[valid_c]-cref[valid_c])/np.maximum(abs(cref[valid_c]),1e-12)
        pp=p[valid_p]; rr=pref[valid_p]; phase=np.angle(np.sum(np.conj(rr)*pp,axis=1)); ep[valid_p]=np.linalg.norm(pp*np.exp(-1j*phase[:,None])-rr,axis=1)/np.linalg.norm(rr,axis=1)
        spec=valid_c&(ec<.02); modal=valid_p&(ep<.05); pos=valid_c&(c.imag>0); joint=spec&modal&pos
        q['cr_ref']=cref.real; q['ci_ref']=cref.imag; q['spectral_error']=ec; q['modal_error']=ep; q['spectral_pass']=spec; q['modal_pass']=modal; q['positive_pass']=pos; q['joint_positive_pass']=joint; q['certified_joint_pass']=joint&q.numeric_qc_pass if method!='direct' else pd.NA
        if method=='direct':
            expected=1997 if b=='A' else 1991; match=int(joint.sum())==expected; direct_replay=direct_replay and match; print('DIRECT_REPLAY',b,int(joint.sum()),expected,match,flush=True)
        dest=out/f'{b}_{method}_2000.csv'; q.to_csv(dest,index=False,mode='x'); files[dest.name]=sha(dest)
        report=dict(branch=b,method=method,n=2000,spectral_pass=int(spec.sum()),modal_pass=int(modal.sum()),positive_pass=int(pos.sum()),joint_positive_pass=int(joint.sum()),joint_pct=float(joint.mean()*100),root_accepted=int(q.root_accepted.sum()) if method!='direct' else None,independent_pass=int(q.independent_pass.sum()) if method!='direct' else None,numeric_qc_pass=int(q.numeric_qc_pass.sum()) if method!='direct' else None,certified_joint_pass=int((joint&q.numeric_qc_pass).sum()) if method!='direct' else None)
        for k in ('init_s','shoot_s','independent_s','mode_s','total_s','total_without_independent_s'):
            x=q[k].to_numpy(float); report[k+'_sum']=float(x.sum()); report[k+'_median']=float(np.median(x)); report[k+'_p95']=float(np.quantile(x,.95))
        for k,x in [('spectral_error',ec),('modal_error',ep)]:
            xx=x[np.isfinite(x)]; report[k+'_n']=len(xx); report[k+'_mean']=float(xx.mean()) if len(xx) else None; report[k+'_max']=float(xx.max()) if len(xx) else None
        reports.append(report)
    table=pd.DataFrame(reports); path=out/'SUMMARY.csv'; table.to_csv(path,index=False,mode='x'); files[path.name]=sha(path)
    write(out/'MANIFEST.json',dict(status='FINAL_BENCHMARK_COMPLETE' if direct_replay else 'COMPLETE_DIRECT_REPLAY_MISMATCH_REVIEW_REQUIRED',direct_replay_counts_pass=direct_replay,chunk_manifests_sha256=chunks,n_method_point_evaluations=12000,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,protocol_sha256=sha(RUN/'PROTOCOL.json'),artifacts_sha256=files,records=reports,trainer_updates=0)); print(table[['branch','method','joint_positive_pass','joint_pct','root_accepted','numeric_qc_pass','certified_joint_pass','total_s_median','total_s_sum']].to_string(index=False)); print('FINAL_AB_BENCHMARK_COMPLETE' if direct_replay else 'FINAL_AB_DIRECT_REPLAY_REVIEW_REQUIRED',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['freeze','prepare','pilot','pilot_check','chunk','score']); ap.add_argument('--task',type=int); a=ap.parse_args()
    if a.action in ('pilot','chunk'): need(a.task is not None,'task required'); run_task(a.task,a.action=='pilot')
    else: globals()[a.action]()
if __name__=='__main__': main()
