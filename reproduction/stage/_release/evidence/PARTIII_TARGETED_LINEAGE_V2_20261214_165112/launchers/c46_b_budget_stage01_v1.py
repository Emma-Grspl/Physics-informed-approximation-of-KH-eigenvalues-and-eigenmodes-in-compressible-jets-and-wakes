#!/usr/bin/env python3
"""C46 strict B budget ablation, stage 01 only: budget-capped C26 pretraining.
Original C26 training math unchanged. No historical checkpoint loaded, no off-anchor
spectral diagnostics. Preparation extracts the 34 allowed pairs and coordinate-only
support; worker runs from a private snapshot with a Python file-open audit hook.
This is not a full pipeline or an OS-level sandbox. No existing results overwritten.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

SEEDS=(12345,34567,54321)
BASE=Path('results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1')
CANONICAL=Path('results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/prepared_C26')
BUDGETS=(22,26,30,34,38,42,46,50)
FINAL_N=None
N1=None
RUN=None
def configure(n):
    global FINAL_N,N1,RUN
    need(n in BUDGETS,'unsupported final budget')
    FINAL_N=n; N1=min(34,n); RUN=BASE/f'N{n:03d}'
def anchor_path(): return ANCHORS.with_name(f'C12D_ANCHORS_B_N{N1:03d}.csv')
def worker_source():
    return WORKER.replace('B_N034_seed',f'B_N{N1:03d}_seed').replace("'--budget','34'",f"'--budget','{N1}'")
C26=Path('code/scripts/learning/c26_train_v1.py')
ANCHORS=Path('assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv')
SPECTRUM=Path('classical_ref/spectral/C11/reference_jet_all_full.csv')
MODAL=Path('classical_ref/modal/C11/slices')
WEIGHTS=Path('assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json')
EXPECTED={'assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv': '9a62744095dc9adafbc31315568e4192db0d4321bb434cd89f16c023eacbb449',
 'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json': '59d6be16dfa11462d2a31c0cea27b49215cc5f78580d1d47ce8872d4b1427fcd',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0039.npz': '31bdcf2e342432b6b0f2477cb2d0611114bfe59225cf7cf7e0731ad42589f8c5',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0044.npz': 'a49776250d5affb3cac8c1dbaa0b244df4e04cd56a497642e22738d42e43e703',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0045.npz': 'a7961055466add59b190d52c611409f9f2256837faab7ebad42cb4346c4758b0',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0046.npz': '222c3cb67c84446dfc5ef22e54d3eeb4bc7b2d437cdd4d0777e7de52946646f3',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0047.npz': 'bfe3ce5659eee513f287ca34ce769eface71503a041c17f8fd8fd2cd75802b1f',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0048.npz': 'b44494d1b16908f6a86c112f9560a239c3af2949e1b0b1c3ae686f57c6036246',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0049.npz': 'baa74a002fad238479663f7904782db9bacdbe9d7a6ba34c1b268a7a79f25cd9',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0050.npz': '757236fd75694e37248d8ddc9fa7c9ab3c6c3b15f3453ac3e6db9d6668cc7c3b',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0054.npz': '71674d88e43721e798f0aacd4c0b3303a4380285984fab7b861813e2369b02c1',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0055.npz': '6cd284f5d024212ae5ba7ad8145452081f2483b80f7e24cda793b7ffaa14652c',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0057.npz': '2b4f7a99f26551dbf10d83cf08a59b66e3309b882ffa38115c30da0f86640ba8',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0059.npz': '46b4611c998ac8d4307ef6249545bce531ca9b051ff2be9aba052f7a58974954',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0065.npz': 'e6c7bc9d95ff3e5d46d2d50da28a98aa5b86f5e9f89b84841f5e7104187fe011',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0066.npz': '6c0f303afd5d8b9c4d196a402bdbe36775146714848e7793b9498f2282678f56',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0095.npz': 'cfe3056cb60e999a9ec1b74f955f75be2607d0c7bb85ece92fff21a86b6d5bec',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0108.npz': '4f1e36c61c7364db5de8583adbd636f03e31433a130fbf74552e58a2dfa86c48',
 'classical_ref/modal/C11/slices/mode_pressure_B_slice_0111.npz': '3696ff0cf508e32239ecf6bfbafbcbb4561d63b7106311e97c0218245bfd8f1c',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0021.npz': '7db135ba4d1d7d276975c0a30bce434fd5ed86c66352f60707dc63f8284a928f',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0024.npz': '86905273b864a06a2cf5e98d4c0a5235e91413445d1183c75e109cca075a9180',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0028.npz': 'a89ef05e5931575ba41fb66b2259cbd5f992fc296fdd43240f29c402c4536f82',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0030.npz': 'b645fc720fb16035ea6c760c62fcd001b4471598561a87be373b32382d75187d',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0034.npz': 'fa9ba233df7082aa92f9cd5a59dd180977713368326058f8986e0e02f7cc8815',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0036.npz': '9364284ede82d21b31da7c587ad4bcd9e01099426a3aea92991b689f54e8acb9',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0037.npz': 'f1cc7bb38193e67a6cd081a6c1bb85cd0ed062e06a5a682458b5b3bc5a154d99',
 'classical_ref/modal/C11/slices/mode_pressure_recovered_B_slice_0041.npz': 'ce75896c4ce9d27a6883fd7956f672dee9e13cbaf7b8e75ae7a2383a85a3ef64',
 'classical_ref/spectral/C11/reference_jet_all_full.csv': '48b23a7dcefc7b2374cdacba4764d5823f915e9eb845169fb9924180899d8871',
 'code/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'code/models/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'code/models/global_kh_pinn.py': 'd0fba3e49b1eea5ca3277c6cf05bfaf5f6c97421d0da83c099db3987e1ed7765',
 'code/scripts/learning/c26_train_v1.py': 'c61ff3b51e6168f809c2f196fd8e17da2188e63ce5cd6d3e25fc9a34cb515933'}


def sha(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def write(p,obj):
    with Path(p).open('x') as f: json.dump(obj,f,indent=2,sort_keys=True); f.write('\n')

def verify_original(repo):
    for p,d in EXPECTED.items(): need(sha(repo/p)==d,f'original dependency changed: {p}')

def patch_source(s):
    def rep(old,new):
        nonlocal s
        need(s.count(old)==1,f'expected one source fragment: {old[:100]!r}')
        s=s.replace(old,new)
    rep('SPECTRUM = (\n    ROOT\n    / "classical_ref/spectral/C11/"\n    / "reference_jet_all_full.csv"\n)',
        'SPECTRUM = ROOT / "inputs/PHYS_SUPPORT.npy"')
    rep('OUTROOT = (\n    ROOT\n    / "results/learning/global_pinn/C26_B34_wcr08_v1_train"\n)', 'OUTROOT = ROOT')
    rep('choices=[8, 9, 10, 11, 12, 13, 14, 15, 16]', f'choices=[{N1}]')
    rep('choices=[\n            "A",\n            "B",\n        ]', 'choices=["B"]')
    rep('spectrum = pd.read_csv(\n        SPECTRUM,\n        low_memory=False,\n    )',
        'spectrum = pd.DataFrame(np.load(SPECTRUM, allow_pickle=False), columns=["Mach", "alpha"]).assign(branch="B")')
    start=s.index('    # =====================================================\n    # Spectral holdout metrics over ALL non-anchor C11 pts')
    end=s.index('    status = {',start)
    need('eval_df = pd.read_csv(' in s[start:end] and 'C12D_EVAL_' in s[start:end], 'unexpected holdout block')
    s=s[:start]+'    # Out-of-budget spectral diagnostics excluded from this training process.\n    holdout_spectral = {"status": "NOT_READ_DURING_TRAINING"}\n\n'+s[end:]
    need('C12D_EVAL_' not in s and 'cr_true' not in s and 'ci_true' not in s,'holdout code remains')
    # Only training data ingress and output location have changed.
    compile(s,'c26_train_canonical','exec')
    return s

WORKER = r"""#!/usr/bin/env python3
import code, json, os, runpy, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=Path(sys.argv[1]).resolve(); seed=int(sys.argv[2])
sys.path.insert(0,str(ROOT))
# Preserve stdlib code (used by pdb/torch), expose audited project submodules.
code.__path__=[str(ROOT/"code")]
manifest=json.loads((ROOT/'PREPARED.json').read_text())
allowed={str((ROOT/p).resolve()) for p in manifest['snapshot_sha256']}
allowed.add(str(ROOT/'PREPARED.json'))
seen=set(); denied=[]
output=ROOT/f'B_N034_seed{seed}_steps10000'
# Python-level guard; not an OS-level confinement claim.
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
    p=Path(os.fsdecode(args[0])).resolve()
    name=str(p)
    if p.is_relative_to(ROOT):
        seen.add(name)
        if p.suffix=='.pyc' and not p.exists(): return
        if name not in allowed and not p.is_relative_to(output):
            denied.append(name); raise PermissionError('unapproved stage file: '+name)
    elif p.is_relative_to(REPO) or p.suffix.lower() in {'.pt','.pth','.npz','.npy','.csv','.parquet','.h5','.hdf5'}:
        denied.append(name); raise PermissionError('out-of-stage repo/data access: '+name)
sys.addaudithook(audit)
import torch
if not torch.cuda.is_available(): raise RuntimeError('CUDA required for canonical B34 replay')
torch.set_num_threads(1)
script=ROOT/'code/scripts/learning/c26_train_v1.py'
sys.argv=[str(script),'--branch','B','--budget','34','--seed',str(seed),'--steps','10000']
# audit report is written in the approved output scope, even on failure.
try:
    runpy.run_path(str(script),run_name='__main__')
finally:
    output.mkdir(exist_ok=True)
    with (output/'PYTHON_FILE_ACCESS.json').open('x') as f:
        json.dump({'scope':'PYTHON_OPEN_EVENTS_NOT_OS_SANDBOX','stage_files':sorted(seen),'denied':denied},f,indent=2)
"""

def prepare(repo):
    import numpy as np
    import pandas as pd
    verify_original(repo)
    root=repo/RUN
    need(not root.exists(),f'campaign exists: {root}')
    root.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.B_CANONICAL_PREP_',dir=root.parent))
    p=tmp/'prepared_C26'; p.mkdir()
    def dest(rel):
        q=p/rel; q.parent.mkdir(parents=True,exist_ok=True); return q
    try:
        # Copy only the historical prefix, preserving original CSV decimal strings.
        raw=(repo/ANCHORS).read_bytes()
        lines=raw.splitlines(keepends=True)
        need(len(lines)==35,'unexpected original CSV record layout')
        packed=raw if N1==34 else b''.join(lines[:N1+1])
        dest(anchor_path()).write_bytes(packed)
        a=pd.read_csv(p/anchor_path(),low_memory=False)
        need(len(a)==a.global_index.nunique()==N1 and (a.branch=='B').all(),'prefix identity')
        need(a.anchor_order.tolist()==list(range(1,N1+1)),'historical ordering')
        need(not a[['Mach','alpha']].duplicated().any(),'duplicate anchors')
        need(np.isfinite(a[['Mach','alpha','cr_ref','ci_ref']].to_numpy()).all(),'nonfinite labels')
        need((a.ci_ref>0).all(),'nonpositive reference')
        # The isolated snapshot contains only the N1 prefix.
        # Pack only the approved rows of each mode slice, preserving raw y and values.
        mode_ids=[]; y0=None
        for name,g in a.groupby('modal_slice_file',sort=False):
            need(Path(name).name==name,'invalid modal slice path')
            f=MODAL/name; need(str(f) in EXPECTED,'unverified slice')
            with np.load(repo/f,allow_pickle=False) as z:
                y=np.asarray(z['y']); ids=np.atleast_1d(z['global_index']).reshape(-1)
                pr=np.atleast_2d(z['p_real']); pi=np.atleast_2d(z['p_imag'])
                need(pr.shape==pi.shape==(len(ids),len(y)),f'modal shape {name}')
                keep=np.isin(ids,g.global_index.to_numpy())
                need(int(keep.sum())==len(g) and set(ids[keep])==set(g.global_index),f'modal IDs {name}')
                need(np.isfinite(pr[keep]).all() and np.isfinite(pi[keep]).all(),f'nonfinite mode {name}')
                if y0 is None: y0=y.copy()
                need(np.array_equal(y,y0),f'different grid {name}')
                gauge=int(np.argmin(abs(y-1.)))
                need(np.all(abs(pr[keep,gauge]+1j*pi[keep,gauge])>0),'zero gauge')
                np.savez(dest(f),y=y,global_index=ids[keep],p_real=pr[keep],p_imag=pi[keep])
                mode_ids.extend(ids[keep].astype(int).tolist())
        need(len(mode_ids)==N1 and set(mode_ids)==set(a.global_index),'modal union mismatch')
        # Read only coordinate columns, retain original floating point bit patterns and row order.
        s=pd.read_csv(repo/SPECTRUM,usecols=['branch','Mach','alpha'],low_memory=False)
        xy=s.loc[s.branch=='B',['Mach','alpha']].to_numpy(dtype=np.float64)
        need(xy.shape==(5403,2) and np.isfinite(xy).all(),'historical coordinate support changed')
        np.save(dest('inputs/PHYS_SUPPORT.npy'),xy,allow_pickle=False)
        need(np.array_equal(np.load(p/'inputs/PHYS_SUPPORT.npy',allow_pickle=False),xy),'coordinate packing changed')
        for rel in (WEIGHTS,Path('code/__init__.py'),Path('code/models/__init__.py'),Path('code/models/global_kh_pinn.py')):
            shutil.copy2(repo/rel,dest(rel))
        w=json.loads((p/WEIGHTS).read_text())['B']; w.update(cr_anchor=8.,ci_negative=100.)
        need(w==dict(pde=100.,robin=3.,cr_anchor=8.,ci_anchor=6.,mode_anchor=.6,ci_negative=100.),'effective historical weights changed')
        dest(C26).write_text(patch_source((repo/C26).read_text()))
        worker=worker_source(); dest('worker.py').write_text(worker); compile(worker,'worker.py','exec')
        snapshot={str(f.relative_to(p)):sha(f) for f in p.rglob('*') if f.is_file()}
        write(p/'PREPARED.json',dict(status='C46_STAGE01_SNAPSHOT_PREPARED',final_budget=FINAL_N,budget=dict(spectral=N1,modal=N1,unique_coordinates=N1,spectral_only=0),anchor_ids=sorted(map(int,a.global_index)),support_n=len(xy),effective_weights=w,original_sha256=EXPECTED,snapshot_sha256=snapshot,optimizer_math_changed=False,off_anchor_spectral_diagnostics_removed=True,launcher_sha256=sha(__file__)))
        verify_original(repo)
        audit_prepared(repo,p)
        tmp.rename(root)
    except BaseException:
        print('PREPARATION_INCOMPLETE_PRESERVED',tmp,flush=True)
        raise
    print('C46_STAGE01_PREPARED',root,'N1_PAIRED',len(a),'SUPPORT_COORDINATES',len(xy),flush=True)

def train(repo,seed):
    root=repo/RUN; prepared=root/'prepared_C26'
    m=audit_prepared(repo,prepared)
    for f,h in m['snapshot_sha256'].items(): need(sha(prepared/f)==h,f'prepared file changed {f}')
    stage=root/f'seed{seed}'/'01_PRETRAIN'
    need(not stage.parent.exists(),'seed directory already exists; no overwrite')
    stage.parent.mkdir()
    shutil.copytree(prepared,stage)
    # Freeze input hashes, execute in fresh interpreter and private working directory.
    env=os.environ.copy(); env.pop('PYTHONPATH',None); env['PYTHONDONTWRITEBYTECODE']='1'
    subprocess.run([sys.executable,'-I','-B',str(stage/'worker.py'),str(repo),str(seed)],cwd=stage,env=env,check=True)
    out=stage/f'B_N{N1:03d}_seed{seed}_steps10000'
    status=json.loads((out/'status.json').read_text())
    need(status['status']=='PASS' and status['completed_steps']==10000 and status['numerical_failure'] is None,'C26 training failed')
    need(status['weights']==m['effective_weights'],'weights changed')
    need(status['holdout_spectral_metrics']=={'status':'NOT_READ_DURING_TRAINING'},'unexpected holdout')
    log=json.loads((out/'PYTHON_FILE_ACCESS.json').read_text()); need(not log['denied'],'forbidden read attempted')
    # No pretrained checkpoint was an input to the worker. Validate terminal weights afterwards.
    import torch
    cp=out/'checkpoint.pt'; ck=torch.load(cp,map_location='cpu',weights_only=False)
    need(ck['seed']==seed and ck['branch']=='B' and ck['budget']==N1 and ck['steps']==10000,'checkpoint metadata')
    need(all(torch.isfinite(v).all().item() for v in ck['model'].values()),'nonfinite checkpoint')
    for f,h in m['snapshot_sha256'].items(): need(sha(stage/f)==h,f'worker modified input {f}')
    write(out/'PRETRAIN_MANIFEST.json',dict(status='C46_STAGE01_COMPLETE',seed=seed,final_budget=FINAL_N,initialization='FROM_SCRATCH',parent_checkpoint=None,budget=N1,spectral_only_anchors=0,checkpoint_sha256=sha(cp),anchor_ids=m['anchor_ids'],source_sha256=m['snapshot_sha256'],prepared_manifest_sha256=sha(stage/'PREPARED.json'),artifacts_sha256={f:sha(out/f) for f in ['checkpoint.pt','status.json','history.csv','PYTHON_FILE_ACCESS.json']},off_anchor_spectral_labels_read=False,python_open_audit_pass=True,os_level_sandbox=False))
    print('C46_STAGE01_COMPLETE',FINAL_N,N1,seed,sha(cp),flush=True)

def audit_prepared(repo,p):
    import numpy as np
    import pandas as pd
    m=json.loads((p/'PREPARED.json').read_text())
    need(m['launcher_sha256']==sha(__file__) and m['final_budget']==FINAL_N,'launcher or final budget changed')
    need(m['budget']==dict(spectral=N1,modal=N1,unique_coordinates=N1,spectral_only=0),'budget mismatch')
    snap=m['snapshot_sha256']
    actual={str(f.relative_to(p)) for f in p.rglob('*') if f.is_file()}
    need(actual==set(snap)|{'PREPARED.json'},'snapshot inventory mismatch')
    for f,h in snap.items(): need(sha(p/f)==h,'prepared hash '+f)
    need(not any(f.is_symlink() for f in p.rglob('*')),'symlink in snapshot')
    need(not any(Path(f).suffix in {'.pt','.pth','.ckpt'} for f in snap),'unexpected pretrained weights')
    a=pd.read_csv(p/anchor_path(),low_memory=False)
    orig=pd.read_csv(repo/ANCHORS,nrows=N1,low_memory=False)
    need(a.equals(orig) and len(a)==N1,'not exact historical prefix')
    need(sorted(map(int,a.global_index))==m['anchor_ids'],'anchor identity')
    union=[]
    for rel in sorted(snap):
        if Path(rel).is_relative_to(MODAL):
            with np.load(p/rel,allow_pickle=False) as z:
                ids=z['global_index']; pr=z['p_real']; pi=z['p_imag']; y=z['y']
                need(set(z.files)=={'global_index','p_real','p_imag','y'},'unexpected modal fields')
                need(pr.shape==pi.shape==(len(ids),len(y)) and np.isfinite(pr).all() and np.isfinite(pi).all(),'invalid modal array')
                expected=a.loc[a.modal_slice_file==Path(rel).name,'global_index']
                need(set(ids.tolist())==set(expected.tolist()) and len(ids)==len(expected),'out of budget modal row')
                union.extend(map(int,ids))
    need(len(union)==N1 and sorted(union)==m['anchor_ids'],'paired union')
    x=np.load(p/'inputs/PHYS_SUPPORT.npy',allow_pickle=False)
    need(x.shape==(5403,2) and np.isfinite(x).all(),'coordinate-only support')
    # Compare data arrays and file contents to the already executed canonical N34 preparation.
    # NPZ serialization may have different container metadata, so compare every array directly.
    old=repo/CANONICAL
    cm=json.loads((old/'PREPARED.json').read_text())
    need(cm['budget']==dict(spectral=34,modal=34,unique_coordinates=34,spectral_only=0),'canonical N34 budget')
    for f,h in cm['snapshot_sha256'].items(): need(sha(old/f)==h,'canonical reference hash '+f)
    need(np.array_equal(x,np.load(old/'inputs/PHYS_SUPPORT.npy',allow_pickle=False)),'physics changed')
    for rel in sorted(snap):
        if Path(rel).is_relative_to(MODAL):
            with np.load(p/rel,allow_pickle=False) as z,np.load(old/rel,allow_pickle=False) as o:
                keep=np.isin(o['global_index'],z['global_index'])
                need(np.array_equal(z['y'],o['y']),'canonical grid changed')
                for key in ('global_index','p_real','p_imag'):
                    need(np.array_equal(z[key],o[key][keep]),'canonical modal subset changed '+rel+' '+key)
    if N1==34:
        need(set(snap)==set(cm['snapshot_sha256']),'canonical file set changed')
        for rel,h in snap.items():
            if not Path(rel).is_relative_to(MODAL): need(h==cm['snapshot_sha256'][rel],'canonical N34 bytes changed '+rel)
        print('N34_INPUT_AND_TRAINER_NONREGRESSION_PASS',FINAL_N,flush=True)
    print('C46_STAGE01_PREFLIGHT_PASS',FINAL_N,N1,'PAIRED',len(union),'PHYSICS',len(x),'NO_PRETRAINED_WEIGHTS',flush=True)
    return m

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['prepare','preflight','train'],required=True); ap.add_argument('--budget',type=int,choices=BUDGETS,required=True); ap.add_argument('--seed',type=int,choices=SEEDS); args=ap.parse_args(); configure(args.budget)
    repo=Path.cwd().resolve(); need((repo/C26).is_file(),'run from Part_III')
    if args.mode=='prepare': prepare(repo)
    elif args.mode=='preflight': audit_prepared(repo,repo/RUN/'prepared_C26')
    else:
        need(args.seed in SEEDS,'seed required'); train(repo,args.seed)
if __name__=='__main__': main()
