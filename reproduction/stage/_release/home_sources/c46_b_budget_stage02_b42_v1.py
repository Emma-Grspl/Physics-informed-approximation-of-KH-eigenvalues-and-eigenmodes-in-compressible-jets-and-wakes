#!/usr/bin/env python3
"""C46 stage II, unchanged B34 -> B42 curriculum for final budgets 42,46,50.
New Stage01 parent only; no reference evaluation. Lower budgets deliberately rejected.
Derived from SHA-verified canonical stage02; no internal trainer math changes.
"""
import argparse, ast, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
SEEDS=(12345,34567,54321)
BASE_CAMPAIGN=Path('results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1')
CAMPAIGN=None
FINAL_N=None
STAGE01_SHA='58b9012a8863e20205a2d92e1d27603cf78321f8f28c47a827c0b34faafedf7e'
LE=Path('code/scripts/learning')
DRIVER=LE/'c31_b42_c2_full_seed_pipeline_v1.py'
MODAL=LE/'c31_b42_c2_modal_refinement_v1.py'
PARENT_HASHES={}
EXPECTED={'code/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'code/models/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'code/models/global_kh_pinn.py': 'd0fba3e49b1eea5ca3277c6cf05bfaf5f6c97421d0da83c099db3987e1ed7765', 'code/scripts/learning/c31_b42_strict_joint_v1.py': 'fe29f7d0db1b7b090938b6d9962c9d2e6a9dab087de9cc7fe446ec0fc3dc61da', 'code/scripts/learning/c31_b42_supervised_curriculum_v1.py': '5ae3138ae27c7cc494b472f79f22c4836969c5a04ad3ab10926d5674273e437b', 'code/scripts/learning/c31_b42_lbfgs_capacity_v1.py': '3f38025c7b8ca4a74c9f93b9c8883b9c8c611893fd1cc87d154b7f7cc1b7bac5', 'code/scripts/learning/c31_b42_feasibility_v1.py': 'aff5bbc67334d8a214d847b33d12d716865bbb29ddece6dffe396552ff763d24', 'code/scripts/learning/c31_b42_atlas_c2_local_v1.py': '038f8cd19ee78081b3be78b9ff1c22be603ee8c9619f81ce5244f6b38e8d25af', 'code/scripts/learning/c31_b42_atlas_c2_physics_v1.py': '345e0fb82d658f1d3ed7fe2404c667446a0a1b1b7c0b28d41f76948e6d19b555', 'code/scripts/learning/c31_b42_c2_full_seed_pipeline_v1.py': 'b9c801000f0d0e4d828a2b80041eacb0a4f323b6a4a23c3aa9678a054b3f3206', 'code/scripts/learning/c31_b42_c2_modal_refinement_v1.py': '970d38549b24db99621aded137b8eba89199d23ca601ee982a28febc7872c561', 'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1/MANIFEST.json': '41f89fa0014e00a88a2bfb8e3cf5779ea3de969a8b4e2d4feec5b5ca824fc8d6', 'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1/TRAIN_B_42.csv': 'd560ed5e43add05d8f8843c17c5fc5cc4e2f3f6d83bb56da96f0aae7b68cacdc', 'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1/TRAIN_B_42_MODES.npz': 'f75141340001507bc10ee9c564e827cce20cdcc11295dcfe2812f7b7b73ad147', 'results/learning/global_pinn/C31_B42_STRICT_JOINT_V1/inputs/PHYS_MANIFEST.json': '00996b07cee602729e535091e44bc17108523815393678ed14dfeafc02d1aae1', 'results/learning/global_pinn/C31_B42_STRICT_JOINT_V1/inputs/PHYS_COORDS.csv': '4ae83977a6da48987500a22f47fed2a9785b69f152e10cfbc2fa3c3513c7d2b5', 'results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs/ATLAS_MANIFEST.json': '6c437ea3844de41b31da724926775c562fcadd783bb3c4306c94b07343318c74', 'results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs/ATLAS_PARTITION.npz': '2c98fe1d9858dec627fb4b4f19dcd8b8bb5685375eb5f7b2067d5e440101d1f7', 'results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs/ANCHOR_ASSIGNMENT.csv': '76ea9d5b5c12076a7aaee89da07d6da3908ca3363ee3d191d1e5799f41aff239'}


def need(ok,msg):
    if not bool(ok): raise RuntimeError('CANONICAL_B42_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,d):
    with Path(p).open('x') as f: json.dump(d,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def put(p,s):
    compile(s,str(p),'exec')
    with Path(p).open('x') as f: f.write(s)
def checked_copy(src,dst,h):
    need(sha(src)==h,'input hash mismatch '+str(src))
    dst.parent.mkdir(parents=True,exist_ok=True)
    need(not dst.exists(),'destination exists '+str(dst))
    shutil.copy2(src,dst); need(sha(dst)==h,'copy mismatch '+str(dst))
def replace(s,old,new):
    need(s.count(old)==1,'source fragment not unique '+old[:100]); return s.replace(old,new)

def make_driver(s):
    # Reuse actual historical AST adapter and stage body verbatim (except entry,
    # subprocess audit, and stopping at lock before any REF2000 evaluation).
    start=s.index('    # Independent replay of the new parent.')
    end=s.index('    # STAGE 9: REF2000 inference',start)
    end=s.rfind('    # -------------------------------',start,end)
    block=s[start:end]
    need('STAGE_08_CANDIDATE_LOCKED' in block,'missing pre-reference lock')
    tree=ast.parse(s)
    omit={'main','verify_freeze','select_historical','validate_inputs','pretrain','execute'}
    tree.body=[n for n in tree.body if not (isinstance(n,ast.FunctionDef) and n.name in omit) and not (isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")]
    prefix=ast.unparse(tree)+'\n'
    prefix=prefix.replace('SEEDS = (12345, 54321)','SEEDS = (12345, 34567, 54321)')
    # Preserve the old trainer's command sequence, use guard worker per process.
    entry="""
def execute(script,*args):
    print('EXECUTE',script.name,*map(str,args),flush=True)
    subprocess.run([sys.executable,'-I','-B',str(ROOT/'guard_worker.py'),str(script),*map(str,args)],cwd=ROOT,check=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,choices=SEEDS,required=True); ap.add_argument('--preflight',action='store_true'); args=ap.parse_args()
    seed=args.seed; torch.set_num_threads(1)
    prepared=read(ROOT/'PREPARED.json'); need(prepared['seed']==seed,'wrong seed snapshot')
    parent34=ROOT/'inputs/B34/checkpoint.pt'; parent34_sha=sha(parent34)
    need(parent34_sha==prepared['parent34_sha256'],'B34 changed')
    ck=torch.load(parent34,map_location='cpu',weights_only=False)
    need(ck['seed']==seed and ck['branch']=='B' and ck['budget']==34 and ck['steps']==10000,'B34 checkpoint metadata')
    need(all(torch.isfinite(v).all().item() for v in ck['model'].values()),'nonfinite B34'); del ck
    # Bootstrap loader is original strict source with its parent path/hash rebound.
    J=load(ROOT/'code/scripts/learning/bootstrap_strict.py','canonical_bootstrap')
    A,C,P,y,gids,X,parent=J.load_inputs()
    need(parent==parent34,'incorrect bootstrap parent')
    need(len(A)==len(C)==len(P)==42 and len(X)==4201,'data dimensions')
    work=RUN/f'seed{seed}'
    if args.preflight:
        dummy=dict(work=work,seed=seed,parent34=parent34,parent34_sha=parent34_sha,replay34={k:0 for k in COUNT_KEYS})
        adapt('strict',**dummy,dry=True); adapt('sup',**dummy,dry=True); adapt('lbfgs',**dummy,dry=True)
        adapt('feas',**dummy,parents_feas=historical_feas_parents(),dry=True)
        replay=[dict(train_joint_positive=n,train_modal=n,train_positive=n) for n in (21,27)]
        adapt('local',**dummy,geometry_sha='0'*64,global_parent_sha='0'*64,local_replay=replay,dry=True)
        adapt('physics',**dummy,local_parents=[dict(checkpoint='checkpoint_outer000.pt',checkpoint_sha256='0'*64)]*2,physics_replay=dict(routed_negative=0,overlap_sign_disagreement=0),dry=True)
        print('B42_CANONICAL_PREFLIGHT_PASS',seed,flush=True); return
    need(torch.cuda.is_available(),'CUDA unavailable'); device=torch.device('cuda')
    work.mkdir(parents=True,exist_ok=False); (work/'scripts').mkdir()
"""
    tail="""
    record=dict(status='B42_PHYSICS_LOCKED_NO_REF',seed=seed,initialization='FROM_SCRATCH_STAGE01',pretrain_checkpoint=rel(parent34),pretrain_sha256=parent34_sha,selected_checkpoint=rel(cp),selected_checkpoint_sha256=sha(cp),selected_block=selected['block'],budget=BUDGET,physics_gate_pass=physics_gate_pass,adapted_sources_sha256={rel(p):sha(p) for p in sorted((work/'scripts').glob('*.py'))},historical_weights_used_for_training=False,reference_labels_used_for_training=False,ref2000_evaluated=False)
    write(work/'PIPELINE_MANIFEST.json',record)
    print('B42_PHYSICS_LOCKED_NO_REF',seed,selected['block'],sha(cp),flush=True)

if __name__=='__main__': main()
"""
    src=prefix+entry+block+tail; compile(src,'canonical_driver','exec'); return src

def make_modal(s):
    # Generic seed-specific parent lock; no historical special-case 34567.
    start=s.index('def paths(seed):'); stop=s.index('\ndef make_evaluator(',start)
    new="""def paths(seed):
    base=ROB/f'seed{seed}'; source=base/'scripts'; ref=base/'09_REF2000'
    m=read(base/'PIPELINE_MANIFEST.json')
    need(m['status']=='B42_PHYSICS_LOCKED_NO_REF' and m['budget']==BUDGET,'invalid canonical parent lock')
    need(m['historical_weights_used_for_training'] is False and m['reference_labels_used_for_training'] is False,'invalid parent provenance')
    for p,digest in m['adapted_sources_sha256'].items(): need(sha(ROOT/p)==digest,'adapted source changed')
    selection_path=ref/'CANDIDATE_SELECTION.json'; s=read(selection_path); cp=ROOT/s['checkpoint']
    need(s['seed']==seed and s['selection_uses_reference_test_labels'] is False,'selection provenance')
    need(sha(cp)==s['checkpoint_sha256']==m['selected_checkpoint_sha256'],'wrong modal parent')
    mp=ROOT/s['physics_manifest']; need(sha(mp)==s['physics_manifest_sha256'],'physics manifest changed')
    pm=read(mp); need(pm['supervision']==BUDGET and pm['validation_labels_used'] is False and pm['reference_test_labels_used'] is False,'wrong supervision')
    for p,digest in pm['source_sha256'].items(): need(sha(ROOT/p)==digest,'physics source changed')
    return base,source,None,selection_path,s,cp,mp

"""
    s=s[:start]+new+s[stop:]
    # Remove evaluator generation and execution entirely, preserve pre-REF lock.
    start=s.index('    dest = out / "evaluate_ref2000.py"'); end=s.index('\nif __name__',start)
    s=s[:start]+"""    write(out/'FINAL_MANIFEST.json',dict(status='CANONICAL_B42_MODAL_LOCKED_NO_REF',seed=seed,supervision=BUDGET,selected_checkpoint=rel(cp),selected_checkpoint_sha256=sha(cp),selected_block=selected['block'],physics_gate_pass=selected['physics_gate_pass'],spectral_weights_frozen=True,reference_labels_used_for_training=False,ref2000_evaluated=False,run_manifest_sha256=sha(mp)))
    print('CANONICAL_B42_MODAL_LOCKED_NO_REF',seed,selected['block'],sha(cp),flush=True)

"""+s[end:]
    compile(s,'canonical_modal','exec'); return s

GUARD=r"""import code,json,os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'PREPARED.json').read_text()); REPO=Path(m['original_repo']).resolve()
sys.path.insert(0,str(ROOT)); code.__path__=[str(ROOT/'code')]
script=Path(sys.argv[1]).resolve(); args=sys.argv[2:]
if not script.is_relative_to(ROOT): raise RuntimeError('script outside snapshot')
seen=set(); denied=[]
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
    p=Path(os.fsdecode(args[0])).resolve(); name=str(p)
    if p.is_relative_to(ROOT): seen.add(str(p.relative_to(ROOT))); return
    if p.is_relative_to(REPO) or p.suffix.lower() in {'.pt','.pth','.npz','.npy','.csv','.parquet','.h5','.hdf5'}:
        denied.append(name); raise PermissionError('out-of-stage access: '+name)
sys.addaudithook(audit)
sys.argv=[str(script),*args]
try: runpy.run_path(str(script),run_name='__main__')
finally:
    with (ROOT/'audit'/f'{os.getpid()}.json').open('x') as f:
        json.dump(dict(script=str(script.relative_to(ROOT)),args=args,stage_files=sorted(seen),denied=denied,scope='PYTHON_OPEN_EVENTS_NOT_OS_SANDBOX'),f,indent=2)
"""

def snapshot_path(repo,seed): return repo/CAMPAIGN/f'seed{seed}'/'02_B42_ISOLATED'

def prepare_one(repo,seed):
    import numpy as np
    import pandas as pd
    stage=repo/CAMPAIGN/f'seed{seed}'/'01_PRETRAIN'; old=stage/f'B_N034_seed{seed}_steps10000'; p=old/'checkpoint.pt'
    m=read(old/'PRETRAIN_MANIFEST.json'); status=read(old/'status.json'); pa=read(stage/'PREPARED.json')
    need(m['status']=='C46_STAGE01_COMPLETE' and m['final_budget']==FINAL_N and m['seed']==seed and m['budget']==34 and m['spectral_only_anchors']==0 and m['parent_checkpoint'] is None and m['initialization']=='FROM_SCRATCH','wrong stage-I provenance')
    need(m['python_open_audit_pass'] and not m['off_anchor_spectral_labels_read'],'stage-I data audit failure')
    need(m['prepared_manifest_sha256']==sha(stage/'PREPARED.json'),'stage-I prepared manifest changed')
    need(m['source_sha256']==pa['snapshot_sha256'],'stage-I source mapping changed')
    for f,h in m['source_sha256'].items(): need(sha(stage/f)==h,'stage-I source changed '+f)
    for f,h in m['artifacts_sha256'].items(): need(sha(old/f)==h,'stage-I artifact changed '+f)
    need(not read(old/'PYTHON_FILE_ACCESS.json')['denied'],'stage-I denied access')
    need(status['completed_steps']==10000 and status['status']=='PASS' and status['numerical_failure'] is None,'stage-I numerical failure')
    need(sha(p)==m['checkpoint_sha256']==PARENT_HASHES[seed],'new B34 hash changed')
    root=snapshot_path(repo,seed); need(not root.exists(),'workspace exists '+str(root)); root.mkdir(); (root/'audit').mkdir()
    for f,h in EXPECTED.items(): checked_copy(repo/f,root/f,h)
    checked_copy(p,root/'inputs/B34/checkpoint.pt',PARENT_HASHES[seed]); checked_copy(old/'PRETRAIN_MANIFEST.json',root/'inputs/B34/PRETRAIN_MANIFEST.json',sha(old/'PRETRAIN_MANIFEST.json'))
    data=root/'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1'; tab=pd.read_csv(data/'TRAIN_B_42.csv')
    with np.load(data/'TRAIN_B_42_MODES.npz',allow_pickle=False) as z:
        ids=z['global_index']; A=np.column_stack([z['Mach'],z['alpha']]); C=z['cr']+1j*z['ci']; P=z['p_real']+1j*z['p_imag']; y=z['y']
        need(len(ids)==len(set(ids.tolist()))==42 and A.shape==(42,2) and P.shape==(42,751) and y.shape==(751,) and np.isfinite(P).all() and np.isfinite(C).all() and (C.imag>0).all(),'invalid paired data')
        need(set(m['anchor_ids'])<=set(map(int,ids)) and len(m['anchor_ids'])==34,'B34 not subset')
        need(np.array_equal(tab['global_index'].to_numpy(),ids),'CSV/NPZ identities')
        need(np.allclose(tab[['Mach','alpha']],A,atol=1e-12,rtol=0) and np.allclose(tab['cr_ref']+1j*tab['ci_ref'],C,atol=1e-12,rtol=0),'CSV/NPZ spectrum')
    geom=root/'results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs'; pool=root/'results/learning/global_pinn/C31_B42_STRICT_JOINT_V1/inputs'; x=pd.read_csv(pool/'PHYS_COORDS.csv'); need(list(x.columns)==['Mach','alpha'] and x.shape==(4201,2) and np.isfinite(x.to_numpy()).all(),'physics pool not coordinate-only')
    with np.load(geom/'ATLAS_PARTITION.npz',allow_pickle=False) as z:
        need(np.array_equal(z['anchor_xy'],A) and np.array_equal(z['global_index'],ids) and np.array_equal(z['physics_xy'],x.to_numpy()),'geometry mismatch')
        need([int(z[f'anchor_mask_{e}'].sum()) for e in (0,1)]==[21,27],'local anchor counts')
    strict=root/LE/'c31_b42_strict_joint_v1.py'; s=strict.read_text(); tree=ast.parse(s)
    # Patch original strict loader parent assignment, leaving data release untouched.
    top=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PARENT_SHA' for t in n.targets)]
    need(len(top)==1,'PARENT_SHA assignment'); top[0].value=ast.Constant(PARENT_HASHES[seed])
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_inputs')
    hits=[n for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='parent' for t in n.targets)]
    need(len(hits)==1,'parent assignment'); hits[0].value=ast.parse("ROOT/'inputs/B34/checkpoint.pt'",mode='eval').body
    ast.fix_missing_locations(tree); put(root/LE/'bootstrap_strict.py',ast.unparse(tree)+'\n')
    put(root/LE/'canonical_b42_driver.py',make_driver((root/DRIVER).read_text())); put(root/LE/'canonical_b42_modal.py',make_modal((root/MODAL).read_text())); put(root/'guard_worker.py',GUARD)
    snapshot={str(f.relative_to(root)):sha(f) for f in root.rglob('*') if f.is_file()}
    write(root/'PREPARED.json',dict(status='CANONICAL_B42_SNAPSHOT_PREPARED',final_budget=FINAL_N,seed=seed,original_repo=str(repo),parent34_sha256=PARENT_HASHES[seed],budget=dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0),anchor_ids=sorted(map(int,ids)),physics_n=4201,source_sha256=EXPECTED,snapshot_sha256=snapshot,launcher_sha256=sha(__file__),no_historical_weights_copied=True,ref2000_present=False,os_level_sandbox=False))
    print('B42_SNAPSHOT_PREPARED',seed,root,flush=True)

def validate_snapshot(root,seed):
    m=read(root/'PREPARED.json'); need(m['seed']==seed and m['final_budget']==FINAL_N and m['parent34_sha256']==PARENT_HASHES[seed] and m['launcher_sha256']==sha(__file__) and m['source_sha256']==EXPECTED,'snapshot provenance')
    for f,h in m['snapshot_sha256'].items(): need(sha(root/f)==h,'snapshot changed '+f)
    need(sha(root/'inputs/B34/checkpoint.pt')==PARENT_HASHES[seed],'snapshot parent changed')
    need(read(root/'inputs/B34/PRETRAIN_MANIFEST.json')['final_budget']==FINAL_N,'snapshot parent budget changed')
    return m

def run_guard(root,script,*args):
    env=os.environ.copy(); env.pop('PYTHONPATH',None); env['PYTHONDONTWRITEBYTECODE']='1'
    subprocess.run([sys.executable,'-I','-B',str(root/'guard_worker.py'),str(root/LE/script),*map(str,args)],cwd=root,env=env,check=True)

def run(repo,seed,mode):
    root=snapshot_path(repo,seed); m=validate_snapshot(root,seed)
    if mode=='preflight': run_guard(root,'canonical_b42_driver.py','--seed',seed,'--preflight'); return
    base=root/'results/learning/global_pinn'; work=base/'C31_B42_C2_FULL_SEED_ROBUSTNESS_V1'/f'seed{seed}'; out=base/'C31_B42_C2_MODAL_REFINEMENT_V1'/f'seed{seed}'
    need(not work.exists() and not out.exists(),'already started; preserve partial outputs')
    run_guard(root,'canonical_b42_driver.py','--seed',seed)
    run_guard(root,'canonical_b42_modal.py','--seed',seed)
    validate_snapshot(root,seed)
    fm=read(out/'FINAL_MANIFEST.json'); mm=read(out/'RUN_MANIFEST.json'); sel=read(out/'REF2000/CANDIDATE_SELECTION.json'); pm=read(work/'PIPELINE_MANIFEST.json')
    need(fm['status']=='CANONICAL_B42_MODAL_LOCKED_NO_REF' and fm['seed']==seed and fm['supervision']==m['budget'],'modal output provenance')
    cp=root/fm['selected_checkpoint']; need(sha(cp)==fm['selected_checkpoint_sha256']==sel['checkpoint_sha256']==mm['selected']['checkpoint_sha256'],'modal checkpoint mismatch')
    need(mm['parent_checkpoint_sha256']==pm['selected_checkpoint_sha256'] and pm['pretrain_sha256']==PARENT_HASHES[seed],'broken new chain')
    need(mm['spectral_parameters_frozen'] and mm['spectral_predictions_replayed'] and not mm['validation_labels_used'] and not mm['reference_test_labels_used'],'modal guard')
    logs={str(p.relative_to(root)):sha(p) for p in sorted((root/'audit').glob('*.json'))}
    from collections import Counter
    calls=Counter()
    for p in logs:
        event=read(root/p); need(not event['denied'],'forbidden access '+p)
        if '--preflight' not in event['args']: calls[(Path(event['script']).name,tuple(event['args']))]+=1
    expected_calls=[('canonical_b42_driver.py',('--seed',str(seed))),('canonical_b42_modal.py',('--seed',str(seed))),('c31_b42_atlas_c2_physics_v1.py',())]
    expected_calls += [('c31_b42_strict_joint_v1.py',('--variant',v,'--steps','2000')) for v in ('W_B34','W_A42')]
    expected_calls += [('c31_b42_supervised_curriculum_v1.py',('--variant',v,'--steps','4000')) for v in ('SUP_STANDARD','SUP_BALANCED_CI')]
    expected_calls += [('c31_b42_lbfgs_capacity_v1.py',('--variant',v)) for v in ('LBFGS_STANDARD','LBFGS_THRESHOLD')]
    expected_calls += [('c31_b42_feasibility_v1.py',('--variant',v)) for v in ('FROM_STANDARD','FROM_THRESHOLD')]
    expected_calls += [('c31_b42_atlas_c2_local_v1.py',('--expert',str(e))) for e in (0,1)]
    need(calls==Counter(expected_calls),'unexpected or missing audited trainer invocation')
    # Verify frozen spectrum/encoder directly, in the final parent transition.
    import torch
    parent=torch.load(root/pm['selected_checkpoint'],map_location='cpu',weights_only=False); child=torch.load(cp,map_location='cpu',weights_only=False)
    for e in ('expert_0','expert_1'):
        a=parent['models'][e]; b=child['models'][e]; need(a.keys()==b.keys(),'model keys changed')
        for k in a:
            if not k.startswith('mode_head.'): need(torch.equal(a[k],b[k]),'frozen tensor changed '+e+':'+k)
    record=dict(status='CANONICAL_B42_STAGE02_COMPLETE',final_budget=FINAL_N,seed=seed,budget=m['budget'],parent34_sha256=PARENT_HASHES[seed],checkpoint=str(cp.relative_to(repo)),checkpoint_sha256=sha(cp),joint_physics_selected_block=pm['selected_block'],modal_selected_block=fm['selected_block'],historical_physics_gate_pass=fm['physics_gate_pass'],stage02_manifest_sha256=sha(out/'FINAL_MANIFEST.json'),prepared_sha256=sha(root/'PREPARED.json'),audit_sha256=logs,python_open_audit_pass=True,os_level_sandbox=False,ref2000_evaluated=False,historical_weights_used_for_training=False,new_shooting=0)
    write(root/'STAGE02_MANIFEST.json',record); print(json.dumps(record,indent=2),flush=True); print('CANONICAL_B42_STAGE02_COMPLETE',seed,sha(cp),flush=True)

def configure(repo, budget, seed, stage01):
    global CAMPAIGN, FINAL_N
    import importlib.util
    FINAL_N=budget; CAMPAIGN=BASE_CAMPAIGN/f'N{budget:03d}'
    # Audit preparation outside the isolated worker. The worker receives only the
    # 42 paired anchors, fixed coordinate-only pool and newly trained B34 weights.
    stage01=Path(stage01).resolve()
    need(sha(stage01)==STAGE01_SHA,'unrecognized Stage01 launcher')
    spec=importlib.util.spec_from_file_location('c46_stage01_audit',stage01)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.configure(budget)
    prepared=repo/CAMPAIGN/'prepared_C26'
    shared=mod.audit_prepared(repo,prepared)
    stage=repo/CAMPAIGN/f'seed{seed}'/'01_PRETRAIN'
    need(sha(stage/'PREPARED.json')==sha(prepared/'PREPARED.json'),'Stage01 copy differs from prepared lock')
    out=stage/f'B_N034_seed{seed}_steps10000'; m=read(out/'PRETRAIN_MANIFEST.json')
    need(m['status']=='C46_STAGE01_COMPLETE' and m['final_budget']==budget and m['seed']==seed and m['budget']==34,'Stage01 provenance')
    need(m['initialization']=='FROM_SCRATCH' and m['parent_checkpoint'] is None and m['spectral_only_anchors']==0,'Stage01 supervision')
    need(m['python_open_audit_pass'] is True and m['off_anchor_spectral_labels_read'] is False,'Stage01 audit')
    need(m['anchor_ids']==shared['anchor_ids'] and m['source_sha256']==shared['snapshot_sha256'],'Stage01 anchor or source mismatch')
    need(m['prepared_manifest_sha256']==sha(stage/'PREPARED.json'),'Stage01 lock changed')
    for f,h in shared['snapshot_sha256'].items(): need(sha(stage/f)==h,'Stage01 input changed '+f)
    need(set(m['artifacts_sha256'])=={'checkpoint.pt','status.json','history.csv','PYTHON_FILE_ACCESS.json'},'Stage01 artifacts missing')
    for f,h in m['artifacts_sha256'].items(): need(sha(out/f)==h,'Stage01 output changed '+f)
    need(not read(out/'PYTHON_FILE_ACCESS.json')['denied'],'Stage01 denied reads')
    status=read(out/'status.json')
    need(status['status']=='PASS' and status['completed_steps']==10000 and status['numerical_failure'] is None,'Stage01 numerical failure')
    need(status['weights']==shared['effective_weights'] and status['holdout_spectral_metrics']=={'status':'NOT_READ_DURING_TRAINING'},'Stage01 settings changed')
    h=sha(out/'checkpoint.pt'); need(h==m['checkpoint_sha256'],'Stage01 checkpoint changed')
    PARENT_HASHES[seed]=h
    print('C46_STAGE02_NEW_PARENT_PASS',budget,seed,h,flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['prepare','preflight','train'],required=True); ap.add_argument('--budget',type=int,choices=[42,46,50],required=True); ap.add_argument('--seed',type=int,choices=SEEDS,required=True); ap.add_argument('--stage01',default=str(Path.home()/'c46_b_budget_stage01_v1.py')); args=ap.parse_args()
    repo=Path.cwd().resolve(); need((repo/DRIVER).is_file(),'run from Part_III')
    configure(repo,args.budget,args.seed,args.stage01)
    if args.mode=='prepare':
        for p,h in EXPECTED.items(): need(sha(repo/p)==h,'sealed source/input changed '+p)
        prepare_one(repo,args.seed)
    else:
        run(repo,args.seed,args.mode)
    print('C46_STAGE02_'+args.mode.upper()+'_PASS',args.budget,args.seed,flush=True)
if __name__=='__main__': main()
