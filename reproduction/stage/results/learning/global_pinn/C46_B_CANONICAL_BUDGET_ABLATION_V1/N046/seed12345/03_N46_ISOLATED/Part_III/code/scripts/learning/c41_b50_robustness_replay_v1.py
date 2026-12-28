#!/usr/bin/env python3
"""Replay the selected C41 N50 lineage for the two historical B42 seeds.
Original C35/C36 optimizers and C37/C39/C41 training/evaluation functions reused.
C32-C34 rejected/non-ancestral weights are not rerun. No reference labels in training.
Historical B0 in the bridge is bookkeeping only, never a successful C41 candidate.
"""
import argparse, copy, hashlib, importlib.util, json, sys, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch

LE=Path('code/scripts/learning')
ROOT=Path('results/learning/global_pinn/C41_B50_ROBUSTNESS_REPLAY_V1')
RES=Path('results/analysis/C41_B50_ROBUSTNESS_REPLAY_V1')
FREEZE=Path('results/analysis/C41_B50_DIRECT_DEVELOPMENT_FREEZE_V1')
AB=Path('results/analysis/C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json')
BUDGET=dict(spectral=50,modal=50,unique_coordinates=50,spectral_only=0)
B42=dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0)
SEEDS=(12345,54321)
SOURCES={
  35:('c35_b1_constrained_head_v1.py','d3e4ca73f15920d8c0091c679b0c2bdf691b9916443e7fa13912d0d39e819580'),
  36:('c36_b1_hard_trust_v1.py','e14671b8565c9dbfab275cce0ab485ec088b571a0d1eb704a8297218016f7950'),
  37:('c37_b0_scratch_curriculum_v1.py','d5b3c532516944e6d0264905a053fb7fa79456182a983c7eccf046377f326a93'),
  39:('c39_b0_residual_tail_v1.py','b69cf9f489b5a9690d72c7e3b43d5063c3b482e4cc98b25cee2b6d7df4048583'),
  41:('c41_b0_spatial_adapter_v1.py','cee044e279480c9e22745f0fa13b6f900b7ee314d90d743ab768a479c9c9160f'),
}
BASE=LE/'c32_svd_direct_and_b0_basis_v1.py'
BASE_SHA='35a9897529e97a00c58b32a235ac6a23fc3f2868f397d470b385642826972e3d'
C34=LE/'c34_b_densified_atlas_v1.py'
C34_SHA='b9d157d2cda412cd278b7cf41efcdf8d883b2f7e0e29ada548ead2fa06825f8c'

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C41_REPLAY_STOP: '+str(msg))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def save(path,df):df.to_csv(path,index=False,mode='x')
def verify(path,digest,checked):
    path=Path(path);need(path.is_file(),'missing '+str(path));need(sha(path)==digest,'hash mismatch '+str(path));checked[str(path)]=digest

def register(path,checked):
    verify(path,sha(path),checked)
def audit(path,checked):
    path=Path(path);mp=path/'MANIFEST.json';register(mp,checked);m=read(mp)
    for k,h in m['source_sha256'].items():verify(k,h,checked)
    for k,h in m['artifacts_sha256'].items():verify(path/k,h,checked)
    return m

def common_sources(checked):
    verify(BASE,BASE_SHA,checked);verify(C34,C34_SHA,checked)
    for fn,digest in SOURCES.values():verify(LE/fn,digest,checked)
    register(Path(__file__).resolve().relative_to(Path.cwd()),checked)

def historical_ancestry(b,m,seed,checked):
    """Frozen C31 parent and two independently initialized B34->B42 pipelines.
    Verify metadata links and the B34 paired subset; do not assert a complete audit
    of every historical optimizer call. No new classical supervision.
    """
    rec=m['models']['B'][str(seed)]
    verify(rec['checkpoint'],rec['checkpoint_sha256'],checked)
    root=Path(rec['checkpoint']).parent
    rel=Path('assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1')
    for k in ('MANIFEST.json','TRAIN_B_42.csv','TRAIN_B_42_MODES.npz'):
        path=rel/k;verify(path,m['source_sha256'][str(path)],checked)
    for path in (root/'REF2000/CANDIDATE_SELECTION.json',root/'RUN_MANIFEST.json',root/'FINAL_MANIFEST.json'):
        verify(path,m['source_sha256'][str(path)],checked)
    sel=read(root/'REF2000/CANDIDATE_SELECTION.json');run=read(root/'RUN_MANIFEST.json');fin=read(root/'FINAL_MANIFEST.json')
    need(sel['status']=='CANDIDATE_LOCKED_BEFORE_REF2000' and sel['seed']==seed and sel['budget']==42 and sel['spectral_only_anchors']==0 and sel['selection_uses_reference_test_labels'] is False,'historical selection')
    need(sel['checkpoint_sha256']==fin['selected_checkpoint_sha256']==rec['checkpoint_sha256'],'historical selected checkpoint')
    need(sel['physics_manifest_sha256']==checked[str(root/'RUN_MANIFEST.json')] and sel['paired_release_sha256']==checked[str(rel/'MANIFEST.json')],'historical selection sources')
    need(run['seed']==seed and run['supervision']==B42 and run['validation_labels_used'] is False and run['reference_test_labels_used'] is False,'historical supervision')
    if seed in SEEDS:
        parent=Path('results/learning/global_pinn/C31_B42_C2_FULL_SEED_ROBUSTNESS_V1')/f'seed{seed}'
        pm=parent/'PIPELINE_MANIFEST.json';ps=parent/'09_REF2000/CANDIDATE_SELECTION.json'
        for path in (pm,ps):verify(path,m['source_sha256'][str(path)],checked)
        pipe=read(pm); selection=read(ps)
        need(pipe['initialization']=='FROM_SCRATCH' and pipe['budget']==B42 and pipe['seed']==seed,'B42 pipeline provenance')
        need(selection['selection_uses_reference_test_labels'] is False and selection['checkpoint_sha256']==pipe['selected_checkpoint_sha256']==run['parent_checkpoint_sha256'],'B42 parent link')
        need(selection['budget']==42 and selection['spectral_only_anchors']==0 and selection['paired_release_sha256']==checked[str(rel/'MANIFEST.json')],'B42 source budget')
        pm0=Path(pipe['pretrain_checkpoint']).parent/'PRETRAIN_MANIFEST.json';verify(pm0,m['source_sha256'][str(pm0)],checked);pre=read(pm0)
        need(pre['seed']==seed and pre['initialization']=='FROM_SCRATCH' and pre['parent_checkpoint'] is None and pre['budget']==34 and pre['spectral_only_anchors']==0 and pre['checkpoint_sha256']==pipe['pretrain_sha256'],'B34 initialization')
        # B34 labels are a subset of the paired B42 release, not extra spectral data.
        ac=Path('assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv');verify(ac,pipe['original_sources_sha256'][str(ac)],checked)
        old=pd.read_csv(ac,float_precision='round_trip')
        need(len(old)==old.global_index.nunique()==34,'B34 rows')
        with np.load(rel/'TRAIN_B_42_MODES.npz',allow_pickle=False) as z:
            index={int(g):i for i,g in enumerate(z['global_index'])}
            need(set(map(int,old.global_index))<=set(index),'B34 subset')
            ii=[index[int(g)] for g in old.global_index]
            for k,l in [('Mach','Mach'),('alpha','alpha'),('cr_ref','cr'),('ci_ref','ci')]:need(np.allclose(old[k],z[l][ii],rtol=0,atol=1e-10),'B34 paired '+k)
            # Reproduce C26 modal loader (same GID in original slice, gauge at y=1).
            y=np.asarray(z['y']);need(y.shape==(751,) and np.allclose(y,np.linspace(-15,15,751),rtol=0,atol=1e-10),'B42 modal grid')
            target=z['p_real']+1j*z['p_imag'];maxerr=0.
            for row,i in zip(old.itertuples(index=False),ii):
                f=Path('classical_ref/modal/C11/slices')/str(row.modal_slice_file)
                verify(f,pipe['original_sources_sha256'][str(f)],checked)
                with np.load(f,allow_pickle=False) as zz:
                    need(np.allclose(zz['y'],y,rtol=0,atol=1e-10),'B34 mode grid')
                    ix=np.flatnonzero(np.asarray(zz['global_index']).reshape(-1)==int(row.global_index));need(len(ix)==1,'B34 mode gid')
                    pp=np.atleast_2d(zz['p_real'])[int(ix[0])]+1j*np.atleast_2d(zz['p_imag'])[int(ix[0])]
                    qq=target[i];need(abs(pp[400])>1e-12 and abs(qq[400])>1e-12,'B34 modal gauge')
                    pp=pp/pp[400];qq=qq/qq[400]
                    # Even reflection is the canonical B representation in C32.
                    pp=np.r_[pp[750:375:-1],pp[375:]];qq=np.r_[qq[750:375:-1],qq[375:]]
                    err=float(np.linalg.norm(pp-qq)/np.linalg.norm(qq));need(err<1e-8,'B34 mode differs from B42 '+str(row.global_index));maxerr=max(maxerr,err)
        verify(LE/'c26_train_v1.py',pipe['original_sources_sha256'][str(LE/'c26_train_v1.py')],checked)
        print('B34_B42_PAIRED_SUBSET_PASS',seed,'max_modal_relative',maxerr,flush=True)
    print('HISTORICAL_PARENT_PASS',seed,rec['checkpoint_sha256'],'old_physics_gate',fin['physics_gate_pass'],flush=True)
    return rec

def initialize(b,seed):
    need(Path.cwd().name=='Part_III','repo cwd')
    checked={};common_sources(checked)
    for path,h in b.HASHES.items():verify(path,h,checked)
    a=b.load(b.AUD,'c41replay_audit');p=b.load(b.PIL,'c41replay_head');s=b.load(b.SVD,'c41replay_svd');a.selftest();m=read(AB)
    need(m['budget']==B42 and m['routing_cut']==.1,'B42 contract')
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']:verify(k,m['runtime_sources_sha256'][k],checked)
        else:need(k=='code/__init__.py' and Path(k).stat().st_size==0,'runtime package');register(k,checked)
    import code as package
    package.__path__=[str(Path.cwd()/'code')];sys.path.insert(0,str(Path.cwd()))
    rec=historical_ancestry(b,m,seed,checked)
    original=p.setup(m,'B',seed)
    for v in original:v.eval().requires_grad_(False)
    # The C32 SVD object in setup is unused by C35/C36/C37/C39/C41.
    # Return copies solely to satisfy the shared original setup signature.
    return a,p,s,m,seed,original,copy.deepcopy(original),checked,Path(rec['checkpoint']).parent

def replace_once(src,old,new):
    need(src.count(old)==1,'source patch mismatch '+old);return src.replace(old,new,1)

def stage_module(stage,seed,root):
    name,digest=SOURCES[stage];path=LE/name;need(sha(path)==digest,'stage source '+str(path))
    src=path.read_text();patches=[]
    def patch(old,new):
        nonlocal src
        src=replace_once(src,old,new);patches.append(dict(old=old,new=new))
    patch("b.initialize('B','basis')","replay_initialize(b, REPLAY_SEED)")
    if stage in (37,39,41):
        # Only the constructors use this seed during direct function invocation.
        patch('    torch.manual_seed(34567)\n','    torch.manual_seed(REPLAY_SEED)\n')
        if stage==37:patch('34567+len(phaseids)','REPLAY_SEED+len(phaseids)')
        # Intermediate scratch checkpoints are always consumed, just as on the selected C41 path.
        if stage==39:
            patch("mt['b0_kind']=='C36_FALLBACK' and mt['initialization']", "mt['b0_kind'] in ('C36_FALLBACK',arm) and mt['initialization']")
        if stage==41:
            patch("mt['b0_kind']=='C36_FALLBACK' and mt['stages'][0]", "mt['b0_kind'] in ('C36_FALLBACK',arm) and mt['stages'][0]")
        if stage in (39,41):
            # Original numeric assertions describe ONLY seed34567. Replace them by exact file/state
            # audits in scratch_parent, and a finite initial metric check (no new success gate).
            label='C37' if stage==39 else 'C39'
            patch(f"    b.need(abs(history[0]['anchor_ratio_max']-target)<1e-5,'{label} replay mismatch')", "    b.need(np.isfinite(history[0]['anchor_ratio_max']),'finite seed-specific initial physics')")
            patch(f"    b.need(history[0]['joint']==29 and history[0]['joint_ad']==29,'{label} anchor replay')", "    b.need(history[0]['n']==29,'seed-specific anchor count')")
    mod=types.ModuleType(f'c41_replay_{stage}_{seed}');mod.__file__=str(path);mod.__dict__.update(replay_initialize=initialize,REPLAY_SEED=seed)
    exec(compile(src,str(path),'exec'),mod.__dict__)
    mod.REPLAY_PATCHES=patches
    if stage in (37,39,41):
        mod.PARENT_C36=root/'B1';mod.ARM='LINEAR'
        def load_parent():
            t=mod.PARENT_C36;mt=audit(t,mod.checked)
            need(mt['status']=='C41_REPLAY_B1_COMPLETE' and mt['seed']==seed and mt['budget']==BUDGET and mt['stages'][1]['selected']['guard'],'B1 replay parent')
            cp=torch.load(t/'CANDIDATE.pt',map_location='cpu',weights_only=False)
            need(cp['seed']==seed and cp['budget']==BUDGET and cp['atlas']=='C2' and cp['branch']=='B','B1 checkpoint metadata')
            models=copy.deepcopy(mod.original)
            for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True);v.requires_grad_(False).eval()
            return models,mt,cp
        mod.load_parent=load_parent
        if stage==39:mod.C37_ROOT=root/'C37'
        if stage==41:mod.C39_ROOT=root/'C39'
    return mod

def geometry(mod):
    d,r,ax=mod.setup('C2');X,old=mod.coordinates();held=mod.split(X,ax);am=mod.masks(ax,'C2');xm=mod.masks(X,'C2')
    need([int(v.sum()) for v in am]==[29,30],'local anchors')
    need([int((v&~held).sum()) for v in xm]==[3504,2860] and [int((v&held).sum()) for v in xm]==[865,695],'physical split')
    return d,r,ax,X,old,held,am,xm

def preflight(seed,root):
    mod=stage_module(35,seed,root);d,r,ax,X,old,held,am,xm=geometry(mod)
    f=read(FREEZE/'MANIFEST.json');need(f['status']=='C41_B50_DIRECT_DEVELOPMENT_FREEZE_COMPLETE' and f['ref2000_joint']==1994,'original C41 freeze')
    need(sha(f['checkpoint'])==f['checkpoint_sha256'],'original C41 checkpoint')
    # Load other parents only in this read-only preflight to confirm distinct weights.
    states={}
    for ss in (34567,*SEEDS):
        rec=mod.m['models']['B'][str(ss)];need(sha(rec['checkpoint'])==rec['checkpoint_sha256'],'parent hash '+str(ss))
        v=mod.p.setup(mod.m,'B',ss)[1]
        state=mod.p.clone(v);h=hashlib.sha256()
        for k,t in sorted(state.items()):h.update(k.encode());h.update(t.contiguous().numpy().tobytes())
        states[ss]=h.hexdigest()
    need(len(set(states.values()))==3,'historical B1 tensors not distinct')
    print('DISTINCT_HISTORICAL_B1_STATES',states,flush=True)
    for n in (35,36,37,39,41):
        q=stage_module(n,seed,root);print('VERIFIED_STAGE_SOURCE',n,q.REPLAY_PATCHES,flush=True)
    print('C41_ROBUSTNESS_PREFLIGHT_PASS',seed,flush=True)

def fit_b1(seed,root):
    q=stage_module(35,seed,root);d,r,ax,X,old,held,am,xm=geometry(q)
    need(not root.exists(),'seed output exists');root.mkdir(parents=True,exist_ok=False)
    out=root/'B1';out.mkdir();history35=[];history36=[]
    models=copy.deepcopy(q.original);old_state=q.p.clone(models[1]);train=q.a.T(X[xm[1]&~held]);hold=q.a.T(X[xm[1]&held])
    st35=q.fit_B1(models[1],d,r,am[1],train,hold,history35)
    save(out/'C35_HISTORY.csv',pd.DataFrame(history35));write(out/'C35_STAGE.json',st35)
    with (out/'C35_SELECTED.pt').open('xb') as f:torch.save(dict(seed=seed,model=q.p.clone(models[1])),f)
    if not st35['selected']['guard']:
        write(root/'REJECTION.json',dict(seed=seed,stage='C35',status='NO_ADMISSIBLE_B1',accepted_development=False))
        raise RuntimeError('C35 no admissible candidate; robustness failure, no fallback to other seed')
    z=stage_module(36,seed,root);d2,r2,ax2,X2,old2,held2,am2,xm2=geometry(z)
    need(np.array_equal(ax,ax2) and np.array_equal(X,X2) and np.array_equal(held,held2) and np.array_equal(r,r2),'stage data replay')
    need(all(torch.equal(t,z.original[1].state_dict()[k]) for k,t in old_state.items()),'B1 historical replay')
    try:
        st36=z.fit_B1(models[1],d2,r2,am2[1],train,hold,history36)
    except RuntimeError as exc:
        if 'C35 incumbent guard replay' in str(exc) or 'incumbent outside historical trust region' in str(exc):
            write(root/'REJECTION.json',dict(seed=seed,stage='C36',status='C35_INCUMBENT_REJECTED_BY_C36',accepted_development=False,reason=str(exc)))
        raise
    save(out/'C36_HISTORY.csv',pd.DataFrame(history36));write(out/'C36_STAGE.json',st36)
    need(st36['selected']['guard'],'C36 no admissible candidate')
    prefix='spectral_head.net.'+str(len(models[1].spectral_head.net)-1)+'.'
    need(all(torch.equal(t,old_state[k]) for k,t in models[1].state_dict().items() if not k.startswith(prefix)),'B1 frozen weights changed')
    # Geometry is copied from the exact selected C41 experiment, after replaying it.
    ao=q.owner(ax,'C2');xo=q.owner(X,'C2')
    save(out/'PHYSICS_SPLIT.csv',pd.DataFrame(dict(Mach=X[:,0],alpha=X[:,1],holdout=held,previous=[k in old for k in map(tuple,np.round(X,12))])))
    save(out/'ANCHOR_ASSIGNMENT.csv',pd.DataFrame(dict(anchor_id=d.anchor_id,Mach=ax[:,0],alpha=ax[:,1],owner=ao,**{f'local_{e}':v for e,v in enumerate(am)})))
    save(out/'PHYSICS_ASSIGNMENT.csv',pd.DataFrame(dict(Mach=X[:,0],alpha=X[:,1],owner=xo,**{f'local_{e}':v for e,v in enumerate(xm)})))
    # Placeholder B0 is only used by original functions for intermediate fallback bookkeeping.
    # It is NEVER eligible for the final accepted robustness result.
    b0=q.local_eval(models[0],d,r,am[0],'C2',0);pa=q.p.physics_diagnostic(q.a,models[0],d,am[0]);ph=q.hphys.diagnose(models[0],q.a.T(X[xm[0]&held]))
    placeholder=dict(expert=0,phase='HISTORICAL_PLACEHOLDER_NOT_ELIGIBLE',step=0,joint=int(b0.joint_pass_fd4.sum()),owned_joint=int(b0.loc[b0.routed,'joint_pass_fd4'].sum()),guard=False,anchor_ratio_max=1.,holdout_ratio_max=1.,holdout_positive_count=ph['positive_count'],holdout_n=ph['n'])
    with (out/'CANDIDATE.pt').open('xb') as f:torch.save(dict(atlas='C2',branch='B',seed=seed,budget=BUDGET,models={f'expert_{e}':q.p.clone(v) for e,v in enumerate(models)}),f)
    checked=dict(q.checked);checked.update(z.checked)
    for path,h in checked.items():need(sha(path)==h,'changed source '+path)
    write(out/'MANIFEST.json',dict(status='C41_REPLAY_B1_COMPLETE',seed=seed,budget=BUDGET,atlas='C2',stages=[dict(expert=0,selected=placeholder),st36],c35_selected=st35,initialization='OWN_C31_B42_HISTORICAL_B1',B0_placeholder_only=True,reference_test_labels_read=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:sha(v) for v in sorted(out.iterdir())}))
    print('C41_REPLAY_B1_COMPLETE',seed,flush=True)

def fit_b0(seed,root):
    need(torch.cuda.is_available(),'GPU required');need((root/'B1/MANIFEST.json').is_file(),'B1 missing')
    for stage in (37,39,41):
        target=root/f'C{stage}'/'LINEAR';need(not target.exists(),'stage exists '+str(target))
        mod=stage_module(stage,seed,root);mod.train(target,'C2',False)
        m=read(target/'MANIFEST.json');need(m['seed']==seed and m['budget']==BUDGET and m['reference_test_labels_read'] is False,'stage manifest')
        print('C41_REPLAY_STAGE_COMPLETE',seed,stage,m['b0_kind'],flush=True)
    print('C41_REPLAY_B0_COMPLETE',seed,flush=True)

def evaluate(seed,root):
    target=root/'C41/LINEAR';checked={};mt=audit(target,checked);need(mt['status']=='C41_B0_COMPLETE' and mt['seed']==seed,'C41 stage')
    for stage in (37,39):audit(root/f'C{stage}'/'LINEAR',checked)
    mb=audit(root/'B1',checked)
    need(mb['stages'][1]['selected']['guard'],'B1 guard')
    diagnostic=mt['b0_kind']!='LINEAR'
    out=RES/f'N050_seed{seed}';need(not out.exists(),'eval exists')
    mod=stage_module(41,seed,root);mod.direct_eval(out,'C2',target,diagnostic)
    me=audit(out,checked);s=me['summary'];p=pd.read_csv(out/'PHYSICS_SAMPLE.csv')
    cp=torch.load(target/'CANDIDATE.pt',map_location='cpu',weights_only=False);b1=torch.load(root/'B1/CANDIDATE.pt',map_location='cpu',weights_only=False)
    need(all(torch.equal(v,b1['models']['expert_1'][k]) for k,v in cp['models']['expert_1'].items()),'B1 exact replay')
    need(s['seed']==seed and s['n']==2000,'evaluation metadata')
    accepted=bool(not diagnostic and mt['new_refinement_guard'] and mb['stages'][1]['selected']['guard'] and s['joint']>=1981 and p.exploratory_guard.all())
    # Keep wrapper result outside the original stage manifest/artifact set.
    report=out.parent/(out.name+'_ROBUSTNESS.json')
    write(report,dict(status='C41_REPLAY_EVAL_COMPLETE',seed=seed,budget=BUDGET,accepted_development=accepted,diagnostic_only=diagnostic,selected_kind=mt['b0_kind'],joint=s['joint'],spectral=s['spectral'],modal=s['modal'],n=s['n'],B0_guard=bool(mt['new_refinement_guard']),B1_guard=bool(mb['stages'][1]['selected']['guard']),off_anchor_guard=bool(p.exploratory_guard.all()),historical_ancestry='C31_RECORDED_PAIRED_BUDGET_AND_PARENT_LINKS',full_ancestry_optimizer_audit=False,reference_scope='DEVELOPMENT_NOT_BLIND',checkpoint=str(target/'CANDIDATE.pt'),checkpoint_sha256=sha(target/'CANDIDATE.pt'),eval_manifest_sha256=sha(out/'MANIFEST.json'),train_manifest_sha256=sha(target/'MANIFEST.json')))
    print('C41_REPLAY_RESULT',read(report),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['preflight','b1','b0','eval'],required=True);ap.add_argument('--seed',type=int,choices=SEEDS,required=True);args=ap.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(args.seed)
    need(Path.cwd().name=='Part_III','repo cwd');root=ROOT/f'N050_seed{args.seed}'
    {'preflight':preflight,'b1':fit_b1,'b0':fit_b0,'eval':evaluate}[args.mode](args.seed,root)
if __name__=='__main__':main()
