#!/usr/bin/env python3
"""Part III final A42 / B42-C2: freeze, label-free timed benchmark, posthoc scoring.
Run from $WORK/Part_III. No training, no overwrites. CPU single thread.
The numerical kernels are the existing C30J42 Riccati and C11 modal routines.
"""
from pathlib import Path
import argparse, ast, hashlib, inspect, json, os, platform, subprocess, sys, time, textwrap
import numpy as np
import pandas as pd
ROOT=Path.cwd().resolve()
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'code/src'))
AN=ROOT/'results/analysis'; BASE=ROOT/'results/learning/global_pinn'
BF=AN/'C31_B42_C2_N042_FINAL_3SEEDS_V1'; COARSE=AN/'C31_B_C2_N_ABLATION_SWEEP_FREEZE_V1'
FINE=BASE/'C31_B_C2_N_ABLATION_FINE_V1'; REC=BASE/'C31_B41_SEED12345_LOCAL_RECOVERY_V1'
FREEZE=AN/'C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1'; OLD_RUN=AN/'C31_AB_FINAL_REF2000_3METHODS_V1'; RUN=AN/'C31_AB_FINAL_REF2000_3METHODS_FIX1'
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

def canonicalize_l40_adapter(original):
    # Adapt only the historical length guard and expected grid in a private namespace.
    # Do not mutate the original module or its global EXPECTED_Y.
    src=Path(inspect.getfile(original)); verify(src,'309003189410bc370c64f5b7156045d569bd6c75701360bbdcb1520fa9d5a706')
    ns=dict(original.__globals__)
    need(np.array_equal(ns['EXPECTED_Y'],np.linspace(-15.,15.,751)), 'historical canonicalization grid changed')
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    need(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef) and tree.body[0].name=='canonicalize','unexpected canonicalization source')
    hits=[n for n in ast.walk(tree) if isinstance(n,ast.Compare) and ast.dump(n)==ast.dump(ast.parse('len(y) != 751',mode='eval').body)]
    need(len(hits)==1,'historical length guard not unique')
    hits[0].comparators[0]=ast.Constant(value=2001)
    messages=[n for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str) and 'Expected 751 y points' in n.value]
    need(len(messages)==1,'historical grid error not unique')
    messages[0].value=messages[0].value.replace('751','2001')
    ns['EXPECTED_Y']=np.linspace(-40.,40.,2001)
    exec(compile(ast.fix_missing_locations(tree),str(src)+'::L40_FIX1','exec'),ns)
    return ns['canonicalize']

def grid_selftest(original,adapted):
    for extent,n,fn in [(15.,751,original),(40.,2001,adapted)]:
        y=np.linspace(-extent,extent,n)
        for parity in ('odd','even'):
            # Analytic profiles, no labels or physical solver calls.
            e=np.exp(-y*y/10.)*np.exp(.37j)
            p=y*e if parity=='odd' else e
            dp=(1-y*y/5.)*e if parity=='odd' else -y/5.*e
            frame=pd.DataFrame(dict(y=y,p_real=p.real,p_imag=p.imag,pprime_real=dp.real,pprime_imag=dp.imag))
            c=fn(frame,parity)
            need(len(c['y'])==n and np.array_equal(c['y'],y),'selftest grid')
            need(c['parity_error']<1e-8 and c['center_condition_error']<1e-8 and c['phase_anchor_imag_abs']<1e-9 and c['phase_anchor_real']>0,'selftest canonical QC')
            need(abs(c['boundary_amplitude']-max(abs(c['p'][0]),abs(c['p'][-1])))<1e-15,'selftest boundary extent')
            # Ensure historical and corrected routines still reject the wrong length.
            try: (adapted if n==751 else original)(frame,parity)
            except RuntimeError: pass
            else: raise RuntimeError('FINAL_AB_STOP: wrong grid accepted')
    print('L15_L40_CANONICALIZATION_SELFTEST_PASS',flush=True)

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
    fixed=canonicalize_l40_adapter(canonicalize)
    return solve_with_fallbacks,matching_residual,integrate_branch,reconstruct_mode,classify_pressure_parity_from_center,symmetrize_mode_from_positive_half,fixed,flow,verify_settings,float(OUTPUT_DY),METHOD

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
    # Reuse the exact frozen V1 coordinates and grids, not the reference labels.
    torch_setup(); need(not RUN.exists(),'FIX1 run already exists')
    old_protocol=OLD_RUN/'PROTOCOL.json'; p=read(old_protocol)
    need(p['status']=='BENCHMARK_PROTOCOL_LOCKED' and p['script_sha256']=='a07eb74c2c457df63b530523de5408913c06126dd9e732e74dc279538aee6265','wrong V1 protocol')
    need(p['freeze_sha256']=='11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d','wrong frozen baseline')
    verify(FREEZE/'MANIFEST.json',p['freeze_sha256']); m=read(FREEZE/'MANIFEST.json'); need(m['status']=='FINAL_AB_BASELINES_FROZEN','freeze incomplete')
    for name,h in m['runtime_sources_sha256'].items(): verify(ROOT/name,h)
    need(p['root_config']==NUM_CONFIG and p['modal_domain']==40. and p['modal_dy']==.04 and p['modal_method']=='DOP853','numerical protocol changed')
    need(p['random_master']==RANDOM_MASTER and p['groups']==[list(g) for g in GROUPS] and p['chunk_size']==CHUNK and p['n_chunks']==NCH,'task protocol changed')
    need(p['primary_seeds']==m['primary_seeds'] and p['no_reference_labels_in_workers'] and p['trainer_updates']==0,'protocol provenance')
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize
    ss=settings(); grid_selftest(canonicalize,ss[6]); data={}
    for b in ('A','B'):
        inp=OLD_RUN/'inputs'/f'{b}.npz'; verify(inp,p['inputs_sha256'][rel(inp)])
        with np.load(inp,allow_pickle=False) as z:
            need(set(z.files)=={'sample_id','xy','y'},'unexpected input keys'); ids=z['sample_id']; xy=z['xy']; y=z['y']
        need(np.array_equal(ids,np.arange(0 if b=='A' else 2000,2000 if b=='A' else 4000)) and xy.shape==(2000,2),'input geometry')
        need(np.isfinite(xy).all() and y.ndim==1 and np.isfinite(y).all() and np.all(np.diff(y)>0) and np.max(abs(y))<=40+1e-9 and np.min(abs(y-1))<1e-10,'input grid')
        models=load_models(b,m)
        for model in models: need(finitec(spec_pred(model,float(xy[0,0]),float(xy[0,1]))) and np.isfinite(mode_pred(model,float(xy[0,0]),float(xy[0,1]),y)).all(),'frozen model smoke')
        data[b]=inp
    RUN.mkdir(parents=True,exist_ok=False)
    for sub in ('inputs','pilot','chunks'): (RUN/sub).mkdir()
    hashes={}
    for b,inp in data.items():
        dest=RUN/'inputs'/f'{b}.npz'
        with dest.open('xb') as f: f.write(inp.read_bytes())
        verify(dest,p['inputs_sha256'][rel(inp)]); hashes[rel(dest)]=sha(dest)
    protocol=dict(p); protocol.update(script_sha256=sha(__file__),inputs_sha256=hashes,fix='L40_CANONICALIZATION_GRID_ONLY',original_protocol=rel(old_protocol),original_protocol_sha256=sha(old_protocol),original_script_sha256=p['script_sha256'],canonicalization_source_sha256='309003189410bc370c64f5b7156045d569bd6c75701360bbdcb1520fa9d5a706',canonicalization_n_points=2001,canonicalization_extent=40.,boundary_qc_on_native_grid=True)
    write(RUN/'PROTOCOL.json',protocol); print('BENCHMARK_FIX1_PREFLIGHT_PASS',sha(RUN/'PROTOCOL.json'),flush=True)

def locked():
    p=read(RUN/'PROTOCOL.json'); need(p['status']=='BENCHMARK_PROTOCOL_LOCKED','protocol state'); verify(FREEZE/'MANIFEST.json',p['freeze_sha256']); verify(Path(__file__),p['script_sha256']); m=read(FREEZE/'MANIFEST.json')
    verify(ROOT/p['original_protocol'],p['original_protocol_sha256'])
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
                        parity='odd' if b=='A' else 'even'; rawpar=classify(raw); sym=symmetrize(raw,parity=parity)
                        native=sym['y'].to_numpy(float); need(native.shape==(2001,) and np.allclose(native,np.linspace(-40.,40.,2001),rtol=0,atol=1e-10),'unexpected native L40 grid')
                        canon=canonicalize(sym,parity)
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
        if method=='pinn_seeded': need(available==5 and int(q.root_accepted.sum())==5 and np.isfinite(p).all(),'FIX1 did not reconstruct all five previously accepted seeded roots on '+b)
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
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['prepare','pilot','pilot_check','chunk','score']); ap.add_argument('--task',type=int); a=ap.parse_args()
    if a.action in ('pilot','chunk'): need(a.task is not None,'task required'); run_task(a.task,a.action=='pilot')
    else: globals()[a.action]()
if __name__=='__main__': main()
