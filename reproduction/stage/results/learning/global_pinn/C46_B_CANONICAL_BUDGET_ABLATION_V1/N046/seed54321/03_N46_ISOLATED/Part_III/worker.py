#!/usr/bin/env python3
"""C46 N46 robustness extension, seeds 34567 and 54321 only. C35/C36, C37/C39/C41, OVERLAP_CI, LOCAL_CI.
No reference evaluation before the final composite lock. Python open audit, not OS isolation.
Source patches include the sealed N46 release, budget-dependent counts and isolated provenance.
"""
import argparse, copy, hashlib, importlib.util, json, os, shutil, subprocess, sys, types
from pathlib import Path
SEEDS=(12345,34567,54321)
CAMPAIGN=Path('results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046')
NEW_SEEDS=(34567,54321)
STAGE02_SHA='516a0f10573092b798b8172386b162c6e1c701ef78b31c135a201b72b359e76b'
LE=Path('code/scripts/learning')
BUDGET=dict(spectral=46,modal=46,unique_coordinates=46,spectral_only=0)
B42=dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0)
PARENTS={34567:('b787a0432b9f60e9be547433d2cf2c1d28e1d57e7778a65f2c708fb09dc0046f',12,'cb38d2f9882d8397b625e572b08b71cedef5c6545d9e8566916c71b667efed8a'),54321:('3aac4491fdb0ce98df8ef15969517cddf98995bad8843a89d809d79036b1c05a',20,'ffe483696c751a4ee210a908d4c417f631e0ac3d94cd9ae2c8d21c72b2fe1657')}
PARENT_LOCKS={34567:('d6d15e4821646a0d976b2800feb416619c2bcd93c13ac7fb483661afc6d4cc83','ce175a842503cba58aa07a6b9117d97e13e4ffd117c574143fb6b369376c1a23',17,True),54321:('cf8b2255adb1864ab64ef65beba0ccc057e3736e135478c8a0e80e8fa686c859','e1d84815fbd8322a45f17b62a590e2ccd58fafc25d60237dcc88010d8f2d3825',7,False)}
RELEASE=Path('assets/anchors/C34_B_PAIRED_RELEASE_V1/N046')
B42DATA=Path('assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1')
SP=Path('classical_ref/spectral/C11/reference_jet_all_full.csv')
PART=Path('results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs/ATLAS_PARTITION.npz')
SPLIT=Path('results/learning/global_pinn/C33_B_ENRICHED_ATLAS_V1/C2/PHYSICS_SPLIT.csv')
REFXY=Path('results/analysis/C31_AB_FINAL_REF2000_3METHODS_FIX1/inputs/B.npz')
REPLAY=LE/'c41_b50_robustness_replay_v1.py'
OVER=LE/'c41_b1_overlap_ci_v1.py'
LOCAL=LE/'c41_b1_local_ci_v1.py'
# Values below come from the audited evidence bundle, not from newly calculated weights.
SOURCES={'code/scripts/learning/c32_svd_direct_and_b0_basis_v1.py': '35a9897529e97a00c58b32a235ac6a23fc3f2868f397d470b385642826972e3d', 'code/scripts/learning/c32_head_capacity_pilot_v1.py': 'db6fa14751471fddcf599079b248c12ea7d9fcdce66a659d18b868e90a3105de', 'code/scripts/learning/c32_svd_guarded_pilot_v1.py': '1e461c8c005cb2ba6d59cfb12af7c527a1b5828c708292fbf519d978e29b0054', 'code/scripts/learning/c32_b_physics_pilot_v1.py': 'b4e45101f821d1f212c270bcaf13a8a93697c45eae7d3b1eab9872cf68621056', 'code/scripts/learning/c34_b_densified_atlas_v1.py': 'b9d157d2cda412cd278b7cf41efcdf8d883b2f7e0e29ada548ead2fa06825f8c', 'code/scripts/learning/c35_b1_constrained_head_v1.py': 'd3e4ca73f15920d8c0091c679b0c2bdf691b9916443e7fa13912d0d39e819580', 'code/scripts/learning/c36_b1_hard_trust_v1.py': 'e14671b8565c9dbfab275cce0ab485ec088b571a0d1eb704a8297218016f7950', 'code/scripts/learning/c37_b0_scratch_curriculum_v1.py': 'd5b3c532516944e6d0264905a053fb7fa79456182a983c7eccf046377f326a93', 'code/scripts/learning/c39_b0_residual_tail_v1.py': 'b69cf9f489b5a9690d72c7e3b43d5063c3b482e4cc98b25cee2b6d7df4048583', 'code/scripts/learning/c41_b0_spatial_adapter_v1.py': 'cee044e279480c9e22745f0fa13b6f900b7ee314d90d743ab768a479c9c9160f', 'code/scripts/learning/c41_b50_robustness_replay_v1.py': 'fb748a9ba5092a2ee8567f5db28f782ba8a38840eb43a5000e1910d7e994297c', 'code/scripts/learning/c41_b1_overlap_ci_v1.py': 'b2430b3724761fde7be67b9afa037a357f4157bc3b920cd3d662facebf65edc5', 'code/scripts/learning/c41_b1_local_ci_v1.py': '69887368c222318c904c3920bf8b62b823ce297714a17670d9af242d0f794244', 'code/scripts/analysis/c32_anchor_audit_v1.py': '22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820', 'code/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'code/models/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'code/models/global_kh_pinn.py': 'd0fba3e49b1eea5ca3277c6cf05bfaf5f6c97421d0da83c099db3987e1ed7765', 'code/models/global_kh_pinn_A_corefactor.py': '5dbb73df95d875c45859cc51ff09cbc7ea0b04de6d7553a1e8860e51aa8976ce', 'code/models/global_kh_pinn_A_corefactor_spectral_v1.py': 'd897d791c47e44f4076970d1be7847d11f69cb365c37528b9aea1b163c9e610b'}
INPUTS={'assets/anchors/C34_B_PAIRED_RELEASE_V1/N046/MANIFEST.json': '37818ab85804795f9808e58b5a49dbf01f62e7c84775b353d1141d2ad7680d3f', 'assets/anchors/C34_B_PAIRED_RELEASE_V1/N046/TRAIN_B_46.csv': '258d992182978520141919f348e9235b3a2c185a1b74a491fed7798781b9be64', 'assets/anchors/C34_B_PAIRED_RELEASE_V1/N046/TRAIN_B_46_MODES.npz': 'd2c30bbb0067b219b90895e01231f15d42b9a05bd4c9da6ad3907895b011f573', 'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1/TRAIN_B_42_MODES.npz': 'f75141340001507bc10ee9c564e827cce20cdcc11295dcfe2812f7b7b73ad147', 'classical_ref/spectral/C11/reference_jet_all_full.csv': '48b23a7dcefc7b2374cdacba4764d5823f915e9eb845169fb9924180899d8871', 'results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs/ATLAS_PARTITION.npz': '2c98fe1d9858dec627fb4b4f19dcd8b8bb5685375eb5f7b2067d5e440101d1f7', 'results/learning/global_pinn/C33_B_ENRICHED_ATLAS_V1/C2/PHYSICS_SPLIT.csv': '4d39cf25d75ceac2e54dc1b062bf9c574be9ca0a798bab785294c81bfa5a646e', 'results/analysis/C31_AB_FINAL_REF2000_3METHODS_FIX1/inputs/B.npz': 'e2b3cafc3b7d566ed84a471f13c222c93338f0b1551d08eefd54a6ba15ba3441'}

def need(ok,msg):
    if not bool(ok): raise RuntimeError('CANONICAL_N46_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,obj):
    with Path(p).open('x') as f: json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def verify(p,h): need(sha(p)==h,'SHA '+str(p))
def transfer(p,q,h):
    verify(p,h); q.parent.mkdir(parents=True,exist_ok=True); need(not q.exists(),q); shutil.copy2(p,q); verify(q,h)
def one(s,old,new):
    need(s.count(old)==1,'source patch not unique '+old[:100]); return s.replace(old,new,1)
def keys(x):
    import numpy as np
    return set(map(tuple,np.round(x,12)))
def mask(x): return [x[:,1]<=.15+1e-12,x[:,1]>=.1/1.5-1e-12]
def snapshot(repo,seed): return repo/CAMPAIGN/f'seed{seed}'/'03_N46_ISOLATED'/'Part_III'

def audit_parent(repo,seed):
    need(seed in NEW_SEEDS,'N46 robustness seeds only')
    # Recheck the C46 stage01 provenance outside the audited worker.
    launcher=Path.home()/'c46_b_budget_stage02_b42_v1.py'; verify(launcher,STAGE02_SHA)
    spec=importlib.util.spec_from_file_location('c46_stage02_parent_audit',launcher)
    stage02=importlib.util.module_from_spec(spec); spec.loader.exec_module(stage02)
    stage02.configure(repo,46,seed,Path.home()/'c46_b_budget_stage01_v1.py')
    need(stage02.PARENT_HASHES[seed]==PARENTS[seed][2],'Stage01 provenance')
    p=repo/CAMPAIGN/f'seed{seed}'/'02_B42_ISOLATED'; m=read(p/'STAGE02_MANIFEST.json'); prep=read(p/'PREPARED.json'); h,block,h34=PARENTS[seed]
    need(m['final_budget']==prep['final_budget']==46 and prep['launcher_sha256']==STAGE02_SHA and len(m['audit_sha256'])==14,'C46 stage02 smoke provenance')
    need(m['status']=='CANONICAL_B42_STAGE02_COMPLETE' and m['seed']==seed and m['budget']==B42 and m['modal_selected_block']==block,'B42 contract')
    need(m['checkpoint_sha256']==h and m['parent34_sha256']==h34 and m['python_open_audit_pass'] and not m['ref2000_evaluated'] and not m['historical_weights_used_for_training'] and m['new_shooting']==0,'B42 provenance')
    need((m['prepared_sha256'],m['stage02_manifest_sha256'],m['joint_physics_selected_block'],m['historical_physics_gate_pass'])==PARENT_LOCKS[seed],'B42 measured parent lock')
    verify(p/'PREPARED.json',m['prepared_sha256']); need(prep['parent34_sha256']==h34 and prep['budget']==B42 and prep['seed']==seed,'B42 snapshot')
    for name,digest in prep['snapshot_sha256'].items(): verify(p/name,digest)
    for name,digest in m['audit_sha256'].items(): verify(p/name,digest); need(not read(p/name)['denied'],'B42 denied access')
    cp=(repo/m['checkpoint']).resolve(); need(cp.is_relative_to(p.resolve()) and cp.name==f'checkpoint_block{block:03d}.pt','B42 checkpoint path'); verify(cp,h)
    final=cp.parent/'FINAL_MANIFEST.json'; verify(final,m['stage02_manifest_sha256']); f=read(final)
    need(f['selected_checkpoint_sha256']==h and f['seed']==seed and f['supervision']==B42 and not f['ref2000_evaluated'],'B42 final lock')
    return p,m,cp

def geometry_input(repo):
    import numpy as np,pandas as pd
    for name,h in INPUTS.items(): verify(repo/name,h)
    # Read only coordinate columns; never copy the full classical CSV to the training snapshot.
    z=pd.read_csv(repo/SP,usecols=['branch','Mach','alpha']); X=z.loc[z.branch=='B',['Mach','alpha']].drop_duplicates().to_numpy(); X=X[np.lexsort((X[:,1],X[:,0]))]
    with np.load(repo/PART,allow_pickle=False) as z:
        old=z['physics_xy'].copy(); oldm=[z[f'physics_mask_{e}'].copy() for e in (0,1)]
    need(X.shape==(5403,2) and len(keys(X))==5403 and old.shape==(4201,2) and keys(old)<=keys(X),'physical pool')
    need(all(np.array_equal(a,b) for a,b in zip(oldm,mask(old))),'old masks')
    split=pd.read_csv(repo/SPLIT); held=split.holdout.to_numpy(); need(held.dtype==bool and held.sum()==1067 and np.allclose(split[['Mach','alpha']],X,rtol=0,atol=1e-12),'split geometry')
    # Coordinates from label-free benchmark input are checked only in preparation; not copied.
    with np.load(repo/REFXY,allow_pickle=False) as z: ref=z['xy'].copy()
    with np.load(repo/RELEASE/'TRAIN_B_46_MODES.npz',allow_pickle=False) as z:
        ax=np.column_stack([z['Mach'],z['alpha']]); ids=z['global_index']; c=z['cr']+1j*z['ci']; raw=z['p_real']+1j*z['p_imag']; y=z['y']
    with np.load(repo/B42DATA/'TRAIN_B_42_MODES.npz',allow_pickle=False) as z:
        need(np.array_equal(ids[:42],z['global_index']) and np.array_equal(ax[:42],np.column_stack([z['Mach'],z['alpha']])) and np.array_equal(c[:42],z['cr']+1j*z['ci']) and np.array_equal(raw[:42],z['p_real']+1j*z['p_imag']) and np.array_equal(y,z['y']),'B42 paired prefix')
    need(len(ids)==len(set(ids.tolist()))==46 and np.isfinite(raw).all() and np.isfinite(c).all() and (c.imag>0).all(),'paired data')
    need(ids.tolist()==[3578,3635,7909,4477,9154,4475,9209,4370,8981,4406,4298,8990,9083,4540,3960,9160,3974,9066,3604,9017,3946,4049,4089,4181,3893,3989,4139,4097,9124,9157,4530,4537,8716,8747,4445,4375,4407,5001,4551,6511,8503,4535,3584,3952,4738,4480],'historical prefix order')
    need(ref.shape==(2000,2) and not keys(X)&keys(ref) and not keys(ax)&keys(X[held]),'coordinate disjointness')
    need(np.max(abs(ax[:,None,:]-ref[None,:,:]),axis=2).min()>1e-10 and np.max(abs(ax[:,None,:]-X[held][None,:,:]),axis=2).min()>1e-10,'near overlaps')
    xm=mask(X); am=mask(ax)
    need([int(v.sum()) for v in am]==[25,28] and [int((v&~held).sum()) for v in xm]==[3504,2860] and [int((v&held).sum()) for v in xm]==[865,695],'local counts')
    need(int((xm[0]&xm[1]&~held).sum())==2028 and int((xm[0]&xm[1]&held).sum())==493,'shared counts')
    need(np.bincount(np.where(X[:,1]>.1,2,(X[:,0]>1.30).astype(int)),minlength=3).tolist()==[327,2815,2261],'C3 support')
    return X,old,held,ids

GUARD=r'''import code,json,os,runpy,sys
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
'''

def prepare(repo,seed):
    import numpy as np
    need(seed in NEW_SEEDS and not snapshot(repo,seed).exists(),'snapshot exists or invalid seed '+str(seed))
    for name,h in SOURCES.items(): verify(repo/name,h)
    X,old,held,ids=geometry_input(repo)
    for seed in (seed,):
        p,m,cp=audit_parent(repo,seed)
        root=snapshot(repo,seed); root.mkdir(parents=True); (root/'audit').mkdir()
        for name,h in SOURCES.items(): transfer(repo/name,root/name,h)
        for name,h in INPUTS.items():
            if Path(name).is_relative_to(RELEASE) or Path(name).is_relative_to(B42DATA): transfer(repo/name,root/name,h)
        (root/'inputs').mkdir(); transfer(cp,root/'inputs/B42.pt',m['checkpoint_sha256']); transfer(p/'STAGE02_MANIFEST.json',root/'inputs/B42_STAGE02.json',sha(p/'STAGE02_MANIFEST.json'))
        np.savez(root/'inputs/PHYSICS.npz',X=X,old=old,held=held)
        transfer(Path(__file__).resolve(),root/'worker.py',sha(__file__))
        (root/'guard_worker.py').write_text(GUARD)
        snap={str(f.relative_to(root)):sha(f) for f in root.rglob('*') if f.is_file()}
        write(root/'PREPARED.json',dict(status='CANONICAL_N46_PREPARED',final_budget=46,seed=seed,original_repo=str(repo),parent42_sha256=m['checkpoint_sha256'],parent42_original_path=str(cp.relative_to(repo)),parent34_sha256=m['parent34_sha256'],budget=BUDGET,anchor_ids=list(map(int,ids)),physics_n=5403,physics_holdout=1067,source_sha256=SOURCES,preparation_input_sha256=INPUTS,snapshot_sha256=snap,launcher_sha256=sha(__file__),no_historical_weights_copied=True,ref2000_labels_present=False,os_level_sandbox=False))
        print('CANONICAL_N46_SNAPSHOT_PREPARED',seed,root,flush=True)

def validate(root,seed):
    m=read(root/'PREPARED.json'); need(m['final_budget']==46 and seed in NEW_SEEDS and m['seed']==seed and m['launcher_sha256']==sha(__file__) and m['source_sha256']==SOURCES and m['preparation_input_sha256']==INPUTS and m['parent42_sha256']==PARENTS[seed][0],'prepared provenance')
    for name,h in m['snapshot_sha256'].items(): verify(root/name,h)
    return m

def module(path,src,**kw):
    mod=types.ModuleType('canonical_'+path.stem); mod.__file__=str(path.resolve()); mod.__dict__.update(kw); exec(compile(src,str(path),'exec'),mod.__dict__); return mod

def make_replay(seed):
    import numpy as np,torch
    prep=validate(Path.cwd(),seed)
    source=REPLAY.read_text()
    # Use the already-tested seed-generalized C41 wrapper. Only change the release provenance
    # check to the sealed paired manifest; the original external files are not in the snapshot.
    line='    patch("b.initialize(\'B\',\'basis\')","replay_initialize(b, REPLAY_SEED)")'
    old="    for path,digest in rm['source_sha256'].items(): b.verify(path,digest,checked)"
    new="    b.need(b.sha(mp)==CANONICAL_RELEASE_SHA,'sealed paired release manifest')"
    source=one(source,line,line+'\n    patch('+repr(old)+','+repr(new)+')')
    # stage_module executes the checked historical source with injected globals.
    source=one(source,'replay_initialize=initialize,REPLAY_SEED=seed)','replay_initialize=initialize,REPLAY_SEED=seed,CANONICAL_RELEASE_SHA=CANONICAL_RELEASE_SHA)')
    source=one(source,"initialization='OWN_C31_B42_HISTORICAL_B1'","initialization='OWN_CANONICAL_B42_B1'")
    # Change only the budget-dependent assertions and data selection in the verified wrapper.
    source=one(source,'BUDGET=dict(spectral=50,modal=50,unique_coordinates=50,spectral_only=0)', 'BUDGET=dict(spectral=46,modal=46,unique_coordinates=46,spectral_only=0)')
    source=one(source,"[29,30],'local anchors'", "[25,28],'local anchors'")
    source=one(source, "history[0]['n']==29", "history[0]['n']==25")
    line2='    patch("b.initialize(\'B\',\'basis\')","replay_initialize(b, REPLAY_SEED)")'
    edits=[('N=50','N=46')]
    extra='\n    patch('+repr(edits[0][0])+','+repr(edits[0][1])+')'
    extra+='\n    if stage in (37,39,41):\n        need(src.count("[29,30]")==2,"local count patch multiplicity")\n        src=src.replace("[29,30]","[25,28]",2); patches.append(dict(old="[29,30]",new="[25,28]",count=2))\n        patch("len(routed)==50 and routed.anchor_id.nunique()==50","len(routed)==46 and routed.anchor_id.nunique()==46")'
    extra+='\n    if stage in (39,41):\n        patch("row[\'joint\']==row[\'joint_ad\']==29","row[\'joint\']==row[\'joint_ad\']==25")'
    source=one(source,line2,line2+extra)
    source=source.replace('C41_B50_ROBUSTNESS_REPLAY_V1','C41_B46_ROBUSTNESS_REPLAY_V1').replace('N050_seed','N046_seed')
    r=module(REPLAY,source,CANONICAL_RELEASE_SHA=INPUTS[str(RELEASE/'MANIFEST.json')]); r.SEEDS=SEEDS
    def initialize(b,ss):
        need(ss==seed,'seed mismatch'); checked={}
        for name,h in prep['snapshot_sha256'].items(): r.verify(name,h,checked)
        r.register('PREPARED.json',checked)
        a=b.load(b.AUD,'canonical_audit'); p=b.load(b.PIL,'canonical_head'); s=b.load(b.SVD,'canonical_svd'); a.selftest()
        m=dict(budget=B42,routing_cut=.1,models={'B':{str(ss):dict(checkpoint='inputs/B42.pt',checkpoint_sha256=prep['parent42_sha256'])}},source_sha256={str(B42DATA/'TRAIN_B_42_MODES.npz'):INPUTS[str(B42DATA/'TRAIN_B_42_MODES.npz')]})
        original=p.setup(m,'B',ss)
        for v in original: v.eval().requires_grad_(False)
        return a,p,s,m,ss,original,copy.deepcopy(original),checked,Path('inputs')
    r.initialize=initialize
    orig_stage=r.stage_module
    def stage(n,ss,root):
        mod=orig_stage(n,ss,root)
        def coordinates():
            with np.load('inputs/PHYSICS.npz',allow_pickle=False) as z: X=z['X'].copy(); old=z['old'].copy()
            return X,keys(old)
        def split(X,ax):
            with np.load('inputs/PHYSICS.npz',allow_pickle=False) as z: held=z['held'].copy(); need(np.array_equal(X,z['X']),'geometry replay')
            need(not keys(ax)&keys(X[held]),'holdout anchor overlap'); return held
        mod.coordinates=coordinates; mod.split=split
        return mod
    r.stage_module=stage
    return r

def build_overlap(seed):
    src=one(OVER.read_text(),'SEED = 12345',f'SEED = {seed}')
    src=one(src,"oldrow['guard'] and oldrow['joint'] == 28 and oldrow['owned_joint'] == 24 and .99 <= oldrow['relative_weight_update'] <= 1.","oldrow['guard'] and 0. <= oldrow['relative_weight_update'] <= 1.")
    src=one(src,"routed.anchor_id.nunique() == 50", "routed.anchor_id.nunique() == 46")
    src=src.replace('N050_seed','N046_seed').replace('C41_B50_','C41_B46_')
    return module(OVER,src)

def build_local(seed,r):
    src=one(LOCAL.read_text(),'SEED=12345',f'SEED={seed}')
    src=one(src,"mo['selected_from']=='OVERLAP_CI'","mo['selected_from'] in ('OVERLAP_CI','R1')")
    src=one(src,"'c4dbf8dfc60bc406b0ea967d6b9fdf3a538276a130985b1fe004bfdabd808484'","mo['artifacts_sha256']['CANDIDATE.pt']")
    src=one(src,"    spec=importlib.util.spec_from_file_location('replay_local',R);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)","    r=CANONICAL_REPLAY")
    start=src.index('    patched_eval(q)(RES,'); end=src.index("\nif __name__",start)
    src=src[:start]+"    print('CANONICAL_LOCAL_CI_LOCKED_NO_REF',SEED,r.sha(OUT/'CANDIDATE.pt'),flush=True)\n"+src[end:]
    src=one(src,"routed.anchor_id.nunique()==50", "routed.anchor_id.nunique()==46")
    src=src.replace('N050_seed','N046_seed').replace('C41_B50_','C41_B46_')
    return module(LOCAL,src,CANONICAL_REPLAY=r)

def worker(seed,phase):
    import torch
    need(Path.cwd().name=='Part_III','snapshot cwd')
    r=make_replay(seed); root=r.ROOT/f'N046_seed{seed}'
    if phase=='local': build_local(seed,r).main(); return
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(seed)
    if phase=='preflight':
        for n in (35,36,37,39,41):
            q=r.stage_module(n,seed,root); d,m,ax,X,old,held,am,xm=r.geometry(q)
            need(len(d)==46 and m.shape==(46,751) and list(d.anchor_id)==read('PREPARED.json')['anchor_ids'],'paired data replay')
        build_overlap(seed); build_local(seed,r)
        print('CANONICAL_N46_PREFLIGHT_PASS',seed,flush=True)
    elif phase=='b1': r.fit_b1(seed,root)
    elif phase=='b0': r.fit_b0(seed,root)
    elif phase=='overlap': build_overlap(seed).train(r)
    else: raise RuntimeError(phase)

def execute(repo,seed,mode):
    root=snapshot(repo,seed); prep=validate(root,seed)
    env=os.environ.copy(); env.pop('PYTHONPATH',None); env['PYTHONDONTWRITEBYTECODE']='1'
    def run(phase):
        subprocess.run([sys.executable,'-I','-B',str(root/'guard_worker.py'),str(root/'worker.py'),'--mode','worker','--seed',str(seed),'--phase',phase],cwd=root,env=env,check=True)
    if mode=='preflight': run('preflight'); return
    need(not (root/'results').exists(),'stage already started, preserve partial outputs')
    for phase in ('b1','b0','overlap','local'): run(phase)
    validate(root,seed); logs={str(p.relative_to(root)):sha(p) for p in sorted((root/'audit').glob('*.json'))}
    from collections import Counter
    calls=Counter()
    for p in logs:
        x=read(root/p); need(not x['denied'],'denied file access '+p)
        phase=x['args'][-1]
        if phase!='preflight': calls[phase]+=1
    need(calls==Counter({'b1':1,'b0':1,'overlap':1,'local':1}),'audited phases')
    base=root/'results/learning/global_pinn'; tag=f'N046_seed{seed}'; r1=base/'C41_B46_ROBUSTNESS_REPLAY_V1'/tag; ov=base/'C41_B46_B1_OVERLAP_CI_V1'/tag; final=base/'C41_B46_B1_LOCAL_CI_V1'/tag
    stages={}
    for label,p in [('B1',r1/'B1'),('C37',r1/'C37/LINEAR'),('C39',r1/'C39/LINEAR'),('C41',r1/'C41/LINEAR'),('OVERLAP',ov),('LOCAL',final)]:
        m=read(p/'MANIFEST.json'); need(m['seed']==seed and m['budget']==BUDGET and not m['reference_test_labels_read'] and m['new_shooting']==0,'stage contract '+label)
        for name,h in m['source_sha256'].items(): verify(root/name,h)
        for name,h in m['artifacts_sha256'].items(): verify(p/name,h)
        stages[label]=dict(manifest=str((p/'MANIFEST.json').relative_to(root)),sha256=sha(p/'MANIFEST.json'),checkpoint_sha256=sha(p/'CANDIDATE.pt'),b0_kind=m.get('b0_kind'),stages=m['stages'])
    m=read(final/'MANIFEST.json'); import pandas as pd,torch,numpy as np
    ph=pd.read_csv(final/'B1_PHYSICS.csv'); need(set(ph.scope)=={'ANCHOR','TRAIN','HOLDOUT'},'physics scopes')
    cp=torch.load(final/'CANDIDATE.pt',map_location='cpu',weights_only=False); old=torch.load(r1/'C41/LINEAR/CANDIDATE.pt',map_location='cpu',weights_only=False); alt=torch.load(ov/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    for e in ('expert_0','expert_1'):
        need(cp['models'][e].keys()==old['models'][e].keys() and all(torch.equal(v,old['models'][e][k]) for k,v in cp['models'][e].items()),'LOCAL base state '+e)
    v=alt['models']['expert_1']; w=cp['local_ci']; last=[k for k in v if k.startswith('spectral_head.net.') and k.endswith('.weight')][-1]; bias=last[:-6]+'bias'
    base1=old['models']['expert_1']; b1=torch.load(r1/'B1/CANDIDATE.pt',map_location='cpu',weights_only=False)['models']['expert_1']
    p42=torch.load(root/'inputs/B42.pt',map_location='cpu',weights_only=False)['models']['expert_1']; c35=torch.load(r1/'B1/C35_SELECTED.pt',map_location='cpu',weights_only=False)['model']
    for a,b,label in ((p42,c35,'B42->C35'),(c35,b1,'C35->C36'),(base1,v,'C41->OVERLAP')):
        need(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a if k not in (last,bias)),'frozen B1 '+label)
    for stage in (37,39,41):
        sd=torch.load(r1/f'C{stage}/LINEAR/CANDIDATE.pt',map_location='cpu',weights_only=False)['models']['expert_1']
        need(sd.keys()==b1.keys() and all(torch.equal(sd[k],b1[k]) for k in sd),'B1 changed C'+str(stage))
    t37=torch.load(r1/'C37/LINEAR/LAST_SCRATCH.pt',map_location='cpu',weights_only=False)['model']; t39=torch.load(r1/'C39/LINEAR/LAST_SCRATCH.pt',map_location='cpu',weights_only=False)['model']
    need(t37.keys()==t39.keys() and all(torch.equal(t37[k],t39[k]) for k in t37 if not k.startswith('mode_head.')),'C37 LAST->C39 LAST frozen encoder/spectrum')
    need(all(torch.equal(t39[k],old['models']['expert_0'][k]) for k in t39) and set(old['models']['expert_0'])-set(t39)=={k for k in old['models']['expert_0'] if k.startswith('spatial_adapter.')},'C39 LAST->C41 frozen base')
    need(all(torch.equal(old['models']['expert_0'][k],alt['models']['expert_0'][k]) for k in old['models']['expert_0']),'OVERLAP B0 changed')
    need(torch.equal(v[last][0],base1[last][0]) and torch.equal(v[bias][0],base1[bias][0]),'OVERLAP real spectrum changed')
    need(torch.equal(v[last],w['weight']) and torch.equal(v[bias],w['bias']),'LOCAL extra head')
    print('CANONICAL_N46_TENSOR_LINEAGE_PASS',seed,flush=True)
    rule=dict(kind='MACH_SMOOTHSTEP_CI_ONLY',lo=1.,hi=1.25,development_ref_informed=True); need(w['rule']==m['local_ci_rule']==rule,'local rule')
    q=pd.read_csv(final/'ROUTED_FINAL.csv'); need(len(q)==q.anchor_id.nunique()==46 and set(q.anchor_id)==set(prep['anchor_ids']),'final paired anchors')
    guard=bool(m['all_physics_guards'] and m['anchor_nonregression'] and ph.physics_guard.all() and ph.positivity_guard.all())
    rec=dict(status='CANONICAL_N46_LOCKED_NO_REF',final_budget=46,seed=seed,budget=BUDGET,parent42_sha256=prep['parent42_sha256'],parent34_sha256=prep['parent34_sha256'],checkpoint=str((final/'CANDIDATE.pt').relative_to(repo)),checkpoint_sha256=sha(final/'CANDIDATE.pt'),manifest_sha256=sha(final/'MANIFEST.json'),prepared_sha256=sha(root/'PREPARED.json'),audit_sha256=logs,stages=stages,local_guard=guard,rule=rule,tensor_lineage_pass=True,python_open_audit_pass=True,os_level_sandbox=False,ref2000_evaluated=False,historical_weights_used_for_training=False,new_shooting=0)
    write(root/'STAGE03_MANIFEST.json',rec); print('CANONICAL_N46_LOCKED_NO_REF',seed,rec['checkpoint_sha256'],'LOCAL_GUARD',guard,flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('prepare','preflight','train','worker'),required=True); ap.add_argument('--seed',type=int,choices=NEW_SEEDS,required=True); ap.add_argument('--phase',choices=('preflight','b1','b0','overlap','local')); ap.add_argument('--budget',type=int,choices=(46,),default=46); args=ap.parse_args()
    if args.mode=='worker': need(args.seed is not None and args.phase is not None,'worker args'); worker(args.seed,args.phase); return
    repo=Path.cwd().resolve(); need((repo/REPLAY).is_file(),'run from repository')
    if args.mode=='prepare': prepare(repo,args.seed)
    else: audit_parent(repo,args.seed); execute(repo,args.seed,args.mode)
if __name__=='__main__': main()
