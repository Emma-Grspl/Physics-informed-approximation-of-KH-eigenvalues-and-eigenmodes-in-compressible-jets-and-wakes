#!/usr/bin/env python3
"""C37: independent B0 scratch pilots, local linear versus log alpha; C36 B1 immutable; N50."""
import argparse, copy, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

BASE=Path('code/scripts/learning/c32_svd_direct_and_b0_basis_v1.py')
PHYS=Path('code/scripts/learning/c32_b_physics_pilot_v1.py')
BASE_SHA='35a9897529e97a00c58b32a235ac6a23fc3f2868f397d470b385642826972e3d'
PHYS_SHA='b4e45101f821d1f212c270bcaf13a8a93697c45eae7d3b1eab9872cf68621056'
SP=Path('classical_ref/spectral/C11/reference_jet_all_full.csv')
N=50
BUDGET=dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0)
RELEASE=Path('assets/anchors/C34_B_PAIRED_RELEASE_V1')
C33=Path('results/learning/global_pinn/C33_B_ENRICHED_ATLAS_V1/C2')
KEYS=('pde_mean','pde_max','robin_mean','robin_max')

def imp(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def owner(x,atlas):
    return (x[:,1]>.1).astype(int) if atlas=='C2' else np.where(x[:,1]>.1,2,(x[:,0]>1.30).astype(int))

def masks(x,atlas):
    # Original C2 overlap: [cut/1.5,cut*1.5]. C3 splits only low-alpha expert.
    low=x[:,1]<=.15+1e-12; high=x[:,1]>=.1/1.5-1e-12
    if atlas=='C2': return [low,high]
    return [low&(x[:,0]<=1.35+1e-12), low&(x[:,0]>=1.25-1e-12),high]

def keys(x):return set(map(tuple,np.round(x,12)))

def setup(atlas):
    global b,a,p,s,m,seed,original,svd,checked,parent,hphys
    b=imp(BASE,'c33_base'); b.need(b.sha(BASE)==BASE_SHA and b.sha(PHYS)==PHYS_SHA,'dependency SHA')
    hphys=imp(PHYS,'c33_phys')
    a,p,s,m,seed,orig,svd0,checked,parent=b.initialize('B','basis')
    checked[str(BASE)]=BASE_SHA; checked[str(PHYS)]=PHYS_SHA
    checked[str(Path(__file__).resolve().relative_to(Path.cwd()))]=b.sha(__file__)
    mapping=[0,1] if atlas=='C2' else [0,0,1]
    original=[copy.deepcopy(orig[e]) for e in mapping]; svd=[copy.deepcopy(svd0[e]) for e in mapping]
    release=RELEASE/f'N{N:03d}'; mp=release/'MANIFEST.json'; rm=b.read(mp)
    checked[str(mp)]=b.sha(mp)
    b.need(rm['status']=='C34_B_PAIRED_RELEASE_COMPLETE' and rm['branch']=='B' and all(rm[k]==N for k in ('n_unique_anchors','n_spectral_anchors','n_modal_anchors')) and rm['n_spectral_only_anchors']==0 and rm['ref_overlap']==rm['holdout_overlap']==0 and rm['reference_test_labels_read'] is False,'paired release')
    for path,digest in rm['source_sha256'].items(): b.verify(path,digest,checked)
    for name,digest in rm['artifact_sha256'].items(): b.verify(release/name,digest,checked)
    d=pd.read_csv(release/f'TRAIN_B_{N}.csv',float_precision='round_trip')
    with np.load(release/f'TRAIN_B_{N}_MODES.npz',allow_pickle=False) as z:
        a.grid(z['y']); b.need(str(z['branch'])=='B','release branch'); ax=np.column_stack([z['Mach'],z['alpha']]); raw=z['p_real']+1j*z['p_imag']; c=z['cr']+1j*z['ci']; gids=z['global_index']
    b.need(len(d)==N and ax.shape==(N,2) and raw.shape==(N,751) and len(set(gids))==N and np.array_equal(d.global_index,gids),'release shape')
    b.need(np.allclose(d[['Mach','alpha']],ax,rtol=0,atol=1e-12) and np.allclose(d.cr_ref,c.real,rtol=0,atol=1e-12) and np.allclose(d.ci_ref,c.imag,rtol=0,atol=1e-12) and np.isfinite(c).all() and (c.imag>0).all(),'paired data')
    b.need(d.candidate_id.tolist()==[0]*42+list(range(1,N-41)),'nested order')
    # Verify original B42 prefix without loading any other budget's labels.
    old=a.B_DATA/'TRAIN_B_42_MODES.npz'; b.verify(old,m['source_sha256'][str(old)],checked)
    with np.load(old,allow_pickle=False) as z:
        b.need(np.array_equal(gids[:42],z['global_index']) and np.array_equal(ax[:42],np.column_stack([z['Mach'],z['alpha']])) and np.array_equal(c[:42],z['cr']+1j*z['ci']) and np.array_equal(raw[:42],z['p_real']+1j*z['p_imag']),'B42 prefix changed')
    r,err=zip(*(a.canonical(q,'B') for q in raw)); d=d.rename(columns={'global_index':'anchor_id'});d['raw_reference_parity_delta']=err
    return d,np.asarray(r),ax

def coordinates():
    b.verify(SP,m['source_sha256'][str(SP)],checked)
    z=pd.read_csv(SP,usecols=['branch','Mach','alpha']); X=z.loc[z.branch=='B',['Mach','alpha']].drop_duplicates().to_numpy()
    ap=a.ATLAS/'ATLAS_PARTITION.npz'; b.verify(ap,m['source_sha256'][str(ap)],checked)
    with np.load(ap,allow_pickle=False) as z:
        old=z['physics_xy'].copy(); oldm=[z[f'physics_mask_{e}'].copy() for e in (0,1)]
    b.need(old.shape==(4201,2) and X.shape==(5403,2) and len(keys(X))==5403 and keys(old)<=keys(X),'coordinate counts')
    b.need(all(np.array_equal(u,v) for u,v in zip(oldm,masks(old,'C2'))),'original physics masks')
    b.verify(b.BF,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8',checked)
    protocol=b.FIX/'PROTOCOL.json'; b.verify(protocol,b.read(b.BF)['source_sha256'][str(protocol)],checked)
    inp=b.FIX/'inputs/B.npz'; b.verify(inp,b.read(protocol)['inputs_sha256'][str(inp)],checked)
    with np.load(inp,allow_pickle=False) as z: R=z['xy'].copy()
    b.need(R.shape==(2000,2) and not keys(X)&keys(R),'REF coordinate exclusion')
    b.need(np.isfinite(X).all() and (X[:,1]>0).all(),'invalid coordinates')
    b.need(np.bincount(owner(X,'C3'),minlength=3).tolist()==[327,2815,2261],'C3 support counts')
    # Deterministic canonical order independent of input CSV order.
    X=X[np.lexsort((X[:,1],X[:,0]))]; return X,keys(old)

def split(X,ax):
    mp=C33/'MANIFEST.json'; cm=b.read(mp); checked[str(mp)]=b.sha(mp)
    b.need(cm['status']=='C33_B_ENRICHED_ATLAS_COMPLETE' and cm['reference_test_labels_read'] is False,'C33 split source')
    ps=C33/'PHYSICS_SPLIT.csv'; b.verify(ps,cm['artifacts_sha256']['PHYSICS_SPLIT.csv'],checked)
    d=pd.read_csv(ps); held=d.holdout.to_numpy(); b.need(held.dtype==bool and held.sum()==1067 and np.allclose(d[['Mach','alpha']],X,rtol=0,atol=1e-12),'frozen split geometry')
    b.need(not keys(X[held])&keys(ax),'anchor holdout overlap')
    D=np.max(abs(ax[:,None,:]-X[held][None,:,:]),axis=2); b.need(D.min()>1e-10,'near holdout overlap')
    inp=b.FIX/'inputs/B.npz'
    with np.load(inp,allow_pickle=False) as z: ref=z['xy'].copy()
    D=np.max(abs(ax[:,None,:]-ref[None,:,:]),axis=2); b.need(D.min()>1e-10,'near REF overlap')
    return held

def local_eval(model,d,r,mask,atlas,e):
    df=pd.DataFrame(a.evaluate(model,d,r,mask,'B',seed,e)); df['routed']=owner(df[['Mach','alpha']].to_numpy(),atlas)==e; return df

PARENT_C36=Path('results/learning/global_pinn/C36_B1_HARD_TRUST_V1/C2_N050_seed34567')
C36_SCRIPT=Path('code/scripts/learning/c36_b1_hard_trust_v1.py')
C34_SCRIPT=Path('code/scripts/learning/c34_b_densified_atlas_v1.py')
C36_SHA='e14671b8565c9dbfab275cce0ab485ec088b571a0d1eb704a8297218016f7950'
C34_SHA='b9d157d2cda412cd278b7cf41efcdf8d883b2f7e0e29ada548ead2fa06825f8c'
ARM='LINEAR'

def new_model(arm,device='cpu'):
    from code.models.global_kh_pinn import GlobalKHPINN
    class LocalB0(GlobalKHPINN):
        def normalize_parameters(self,M,alpha):
            import math
            mn=2*M/1.493-1
            an=2*(alpha-.001)/(.15-.001)-1 if arm=='LINEAR' else 2*torch.log(alpha/.001)/math.log(.15/.001)-1
            return torch.cat((mn,an),dim=-1)
        def eigenvalue(self,M,alpha):
            out=self.spectral_head(self.encode(M,alpha))
            return 1.+.3*out[...,0:1], .05*torch.nn.functional.softplus(out[...,1:2])+1e-10
    torch.manual_seed(34567)
    model=LocalB0(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999).to(device=device,dtype=torch.float64)
    assert sum(v.numel() for v in model.parameters())==189924
    return model

def load_parent():
    b.verify(C36_SCRIPT,C36_SHA,checked);b.verify(C34_SCRIPT,C34_SHA,checked)
    mp=PARENT_C36/'MANIFEST.json';mt=b.read(mp);checked[str(mp)]=b.sha(mp)
    b.need(mt['status']=='C36_B1_TRUST_COMPLETE' and mt['budget']==BUDGET and mt['atlas']=='C2' and mt['reference_test_labels_read'] is False and mt['all_physics_guards'],'C36 parent manifest')
    for path,digest in mt['source_sha256'].items():b.verify(path,digest,checked)
    for name,digest in mt['artifacts_sha256'].items():b.verify(PARENT_C36/name,digest,checked)
    cp=torch.load(PARENT_C36/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    b.need(cp['budget']==BUDGET and cp['seed']==seed and cp['atlas']=='C2' and cp['branch']=='B','parent metadata')
    models=copy.deepcopy(original)
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True);v.requires_grad_(False).eval()
    return models,mt,cp

def train_stage(model,d,r,train,device,steps,phase,measure,history,seed_stage):
    c34=imp(C34_SCRIPT,'c34_training_helpers')
    def T(x):return torch.as_tensor(x,dtype=torch.float64,device=device)
    ma,aa,cr,ci=[T(d[k].to_numpy()[:,None]) for k in ('Mach','alpha','cr_ref','ci_ref')]
    js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2]
    yy=T(a.Y[js][None,:,None]).expand(len(d),-1,-1).clone()
    rr=r[:,js]; qq=a.fd(r)[:,js]
    w=T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*(abs(rr)>.02*np.max(abs(r),axis=1)[:,None]))
    rr=torch.as_tensor(rr,device=device);qq=torch.as_tensor(qq,device=device)
    x=train.detach().cpu().numpy(); low=(x[:,0]<=1.)&(x[:,1]<=.01)
    pools=[np.flatnonzero(low),np.flatnonzero(~low)]; assert all(len(q)>0 for q in pools)
    rng=np.random.default_rng(seed_stage);orders=[rng.permutation(q) for q in pools];cursors=[0,0];visited=set()
    model.requires_grad_(True);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for step in range(1,steps+1):
        lr=(1e-3 if step<=steps//2 else 3e-4) if phase=='PRE' else (1e-4 if step<=steps//2 else 3e-5) if phase=='JOINT' else (1e-5 if step<=steps//2 else 3e-6)
        for g in opt.param_groups:g['lr']=lr
        ix=[]
        for k in range(2):
            if cursors[k]>=len(orders[k]):orders[k]=rng.permutation(pools[k]);cursors[k]=0
            ix.extend(orders[k][cursors[k]:cursors[k]+32].tolist());cursors[k]+=32
        visited.update(ix)
        z=hphys.supervised(model,ma,aa,cr,ci,yy,rr,qq,w)
        pp,rb,cip=c34.train_phys(model,T(x[ix]),rng)
        terms=dict(spectral=z['spectral']+z['positive_anchor'],modal=z['pressure']+z['derivative']+z['overlap'],pde=hphys.aggregate(pp),robin=hphys.aggregate(rb))
        wf={'PRE':.1,'JOINT':.5,'POLISH':1.}[phase]
        norms=c34.normalized_step(model,opt,terms,dict(spectral=1.,modal=1.,pde=wf,robin=wf))
        if step==1 or step%250==0 or step==steps:
            row=dict(phase=phase,step=step,lr=lr,**{k:float(v.detach()) for k,v in terms.items()},**{'grad_'+k:v for k,v in norms.items()});history.append(row);print('C37_STAGE',ARM,row,flush=True)
        if step%1000==0 or step==steps:measure(phase,step)
    return len(visited)

def train(out,atlas,smoke=False):
    d,r,ax=setup(atlas);X,old=coordinates();held=split(X,ax);am=masks(ax,atlas);xm=masks(X,atlas)
    models,mt,cp=load_parent();assert [int(q.sum()) for q in am]==[29,30]
    b.need(not out.exists(),'output exists');out.mkdir(parents=True,exist_ok=False)
    incumbent=models[0]; train=a.T(X[xm[0]&~held]); hold=a.T(X[xm[0]&held]);basea=p.physics_diagnostic(a,original[0],d,am[0]);baseh=hphys.diagnose(original[0],hold)
    device='cpu' if smoke else 'cuda';b.need(smoke or torch.cuda.is_available(),'GPU required')
    model=new_model(ARM,device);init=p.clone(model);history=[];loss_history=[];best=None;beststate=None
    def measure(phase,step):
        nonlocal best,beststate
        # Never move live optimizer parameters between devices. Evaluate a detached CPU copy.
        probe=copy.deepcopy(model).cpu().eval().requires_grad_(False)
        active=pre if phase=='PRE' else am[0]
        df=local_eval(probe,d,r,active,atlas,0);routed=df[df.routed];da=p.physics_diagnostic(a,probe,d,active);dh=hphys.diagnose(probe,hold)
        denom=basepre if phase=='PRE' else basea
        ar,ag=b.guard(da,denom);hr,hg=b.guard(dh,baseh)
        row=dict(phase=phase,step=step,n=len(df),owned_n=len(routed),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_fd4.sum()),joint=int(df.joint_pass_fd4.sum()),joint_ad=int(df.joint_pass_ad.sum()),owned_joint=int(routed.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),complex_max=float(df.c_complex_rel.max()),anchor_ratio_max=ar,holdout_ratio_max=hr,holdout_positive_count=dh['positive_count'],holdout_n=dh['n'],guard=bool(ag and hg and dh['positive_count']==dh['n']))
        def rank(v):return (v['owned_joint'],min(v['joint'],v['joint_ad']),v['spectral'],v['modal'],-max(v['ci_ratio_max'],v['complex_max']/.02),-v['holdout_ratio_max'])
        if phase!='PRE' and row['guard'] and (best is None or rank(row)>rank(best)):best=row;beststate=p.clone(probe)
        history.append(row);print('C37_B0_CANDIDATE',ARM,row,flush=True)
    pre=am[0]&(d.candidate_id.to_numpy()==0);assert int(pre.sum())==21
    basepre=p.physics_diagnostic(a,original[0],d,pre)
    phaseids={};visits={}
    for phase,mask,steps in [('PRE',pre,2000),('JOINT',am[0],4000),('POLISH',am[0],2000)]:
        phaseids[phase]=d.loc[mask,'anchor_id'].astype(int).tolist()
        visits[phase]=train_stage(model,d.loc[mask].reset_index(drop=True),r[mask],train,device,2 if smoke else steps,phase,measure,loss_history,34567+len(phaseids))
        if not smoke:assert visits[phase]==len(train)
    assert set().union(*(set(v) for v in phaseids.values()))==set(d.loc[am[0],'anchor_id'])
    model.cpu().eval().requires_grad_(False)
    # Save the final scratch checkpoint even if no candidate is admissible, but never silently promote it.
    with (out/'LAST_SCRATCH.pt').open('xb') as f:torch.save(dict(arm=ARM,model=p.clone(model)),f)
    if beststate is not None:
        model.load_state_dict(beststate,strict=True);models[0]=model;kind=ARM
    else:
        kind='C36_FALLBACK';best=dict(mt['stages'][0]['selected']);print('C37_NO_ADMISSIBLE_SCRATCH_CANDIDATE',ARM,flush=True)
    assert all(torch.equal(v,cp['models']['expert_1'][k]) for k,v in models[1].state_dict().items())
    df=pd.concat([local_eval(v,d,r,am[e],atlas,e) for e,v in enumerate(models)],ignore_index=True);routed=df[df.routed];assert len(routed)==50 and routed.anchor_id.nunique()==50
    for path,digest in checked.items():b.need(b.sha(path)==digest,'input modified '+path)
    a.save(out/'HISTORY.csv',pd.DataFrame(history));a.save(out/'LOSS_HISTORY.csv',pd.DataFrame(loss_history));a.save(out/'LOCAL_FINAL.csv',df);a.save(out/'ROUTED_FINAL.csv',routed)
    for name in ('PHYSICS_SPLIT.csv','ANCHOR_ASSIGNMENT.csv','PHYSICS_ASSIGNMENT.csv'):
        with (out/name).open('xb') as f:f.write((PARENT_C36/name).read_bytes())
    with (out/'CANDIDATE.pt').open('xb') as f:torch.save(dict(atlas=atlas,branch='B',seed=seed,budget=BUDGET,b0_kind=kind,arm=ARM,models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),f)
    result=dict(status='C37_B0_SMOKE_COMPLETE' if smoke else 'C37_B0_COMPLETE',arm=ARM,b0_kind=kind,atlas=atlas,seed=seed,budget=BUDGET,n_experts=2,n_unique_physics=len(X),n_physics_holdout=int(held.sum()),initialization='B0_FROM_SCRATCH_B1_C36_FROZEN',phase_anchor_ids=phaseids,phase_visited=visits,stages=[dict(expert=0,selected=best,scratch_admissible=kind!='C36_FALLBACK'),dict(expert=1,selected=mt['stages'][1]['selected'],preserved_exactly=True)],routed_joint_fd4=int(routed.joint_pass_fd4.sum()),routed_joint_ad=int(routed.joint_pass_ad.sum()),all_physics_guards=True,reference_test_labels_read=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:b.sha(v) for v in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result);print(result['status'],ARM,kind,result['routed_joint_fd4'],flush=True)

def direct_eval(out,atlas,train_dir):
    d0,r0,ax=setup(atlas); mt=b.read(train_dir/'MANIFEST.json')
    b.need(mt['status']=='C37_B0_COMPLETE' and mt['atlas']==atlas and mt['budget']==BUDGET and mt['reference_test_labels_read'] is False and mt['new_shooting']==0,'training manifest')
    checked[str(train_dir/'MANIFEST.json')]=b.sha(train_dir/'MANIFEST.json')
    for path,digest in mt['source_sha256'].items(): b.verify(path,digest,checked)
    for name,digest in mt['artifacts_sha256'].items(): b.verify(train_dir/name,digest,checked)
    cp=torch.load(train_dir/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    b.need(cp['atlas']==atlas and cp['branch']=='B' and cp['budget']==BUDGET and cp['seed']==seed,'checkpoint metadata')
    models=copy.deepcopy(original)
    need_kind=cp['b0_kind']; b.need(cp['arm']==ARM and mt['arm']==ARM and need_kind==mt['b0_kind'] and need_kind in (ARM,'C36_FALLBACK'),'B0 kind')
    if need_kind!='C36_FALLBACK':models[0]=new_model(ARM)
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True);v.eval().requires_grad_(False)
    local=pd.concat([local_eval(v,d0,r0,am,atlas,e) for e,(v,am) in enumerate(zip(models,masks(ax,atlas)))],ignore_index=True)
    b.need(int(local[local.routed].joint_pass_fd4.sum())==mt['routed_joint_fd4'],'anchor replay')
    need,verify,read,sha,save,write,guard=b.need,b.verify,b.read,b.sha,b.save,b.write,b.guard
    HAR,BF,FIX,REF,HIST=b.HAR,b.BF,b.FIX,b.REF,b.HIST
    h=imp(HAR,'harm'); branch='B' 
    # Use the original label-free FIX1 inputs; score only after predictions are fixed.
    verify(BF,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8',checked)
    bf=read(BF); protocol=FIX/'PROTOCOL.json'; verify(protocol,bf['source_sha256'][str(protocol)],checked)
    prot=read(protocol); inp=FIX/'inputs'/f'{branch}.npz'; verify(inp,prot['inputs_sha256'][str(inp)],checked)
    with np.load(inp,allow_pickle=False) as z: ids=z['sample_id']; xy=z['xy']; y=z['y']
    need(np.array_equal(ids,np.arange(0 if branch=='A' else 2000,2000 if branch=='A' else 4000)) and xy.shape==(2000,2),'FIX1 coordinates')
    h.native_grid(y)
    c=[]; pp=[]; qq=[]; expert=[]
    for i,(M,alpha) in enumerate(xy):
        e=int(owner(np.array([[M,alpha]]),atlas)[0]); v,pr,q=a.predict(models[e],float(M),float(alpha)); c.append(v); pp.append(pr); qq.append(q); expert.append(e)
        if (i+1)%500==0: print('C32_DIRECT_PREDICTED',branch,i+1,flush=True)
    c=np.asarray(c); pp=np.asarray(pp); qq=np.asarray(qq)
    need(np.isfinite(c).all() and np.isfinite(pp).all() and np.isfinite(qq).all(),'finite predictions')
    # No ref data were accessed by this evaluation until this point.
    vm=REF/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(vm,m['source_sha256'][str(vm)],checked); v=read(vm)
    rp=REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; mp=REF/f'MODES_{branch}_2000_QC_PROVISIONAL.npz'
    for path in (rp,mp): verify(path,m['source_sha256'][str(path)],checked); need(checked[str(path)]==v['output_sha256'][path.name],'V55 output provenance')
    ref=pd.read_csv(rp); ref=ref[ref.branch==branch].sort_values('sample_id').reset_index(drop=True)
    need(np.array_equal(ref.sample_id,ids) and np.allclose(ref[['Mach','alpha']],xy,rtol=0,atol=1e-12),'V55 pairing')
    with np.load(mp,allow_pickle=False) as z:
        need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'V55 mode alignment'); rr=z['p_real']+1j*z['p_imag']
    r,yfull=h.reflect(rr,y,branch); need(np.allclose(yfull,a.Y,rtol=0,atol=1e-12),'full grid')
    hm=read(HIST/'MANIFEST.json'); need(hm['status']=='HARMONIZED_FD_POSTPROCESS_COMPLETE','harmonized provenance')
    checked[str(HIST/'MANIFEST.json')]=sha(HIST/'MANIFEST.json')
    oldname=f'BENCHMARK/{branch}_direct_2000.csv'; verify(HIST/oldname,hm['artifacts_sha256'][oldname],checked)
    old=pd.read_csv(HIST/oldname); need(np.array_equal(old.sample_id,ids) and np.allclose(old[['Mach','alpha']],xy,rtol=0,atol=1e-12),'historical geometry')
    oldflag=old.harmonized_joint_pass_fd4.to_numpy(dtype=bool); need(old.harmonized_joint_pass_fd4.isin([True,False]).all() and oldflag.sum()=={'A':1685,'B':1160}[branch],'historical harmonized count')
    rows=[]
    for i in range(len(ids)):
        M,alpha=map(float,xy[i]); cr=complex(ref.cr_ref[i],ref.ci_ref[i]); sp=a.spectral(c[i],cr,alpha); mod=h.modal(pp[i],r[i],yfull); ad=a.modal(pp[i],r[i],qq[i],a.fd(r[i]))
        def accept(qov):return bool(mod['p_rel']<=.35 and mod['p_overlap']>=.90 and qov>=.80)
        mf=accept(mod['q_overlap_fd4']); ma=accept(ad['q_overlap']); m2=accept(mod['q_overlap_fd2']); mc=accept(mod['q_overlap_fd4_coarse']); j=sp['spectral_pass'] and mf
        rows.append(dict(sample_id=int(ids[i]),Mach=M,alpha=alpha,expert=expert[i],cr_ref=cr.real,ci_ref=cr.imag,**sp,**mod,q_overlap_ad=ad['q_overlap'],q_rel_ad=ad['q_rel'],modal_pass_fd4=mf,modal_pass_ad=ma,joint_pass_fd4=j,joint_pass_ad=sp['spectral_pass'] and ma,joint_pass_fd2=sp['spectral_pass'] and m2,joint_pass_fd4_coarse=sp['spectral_pass'] and mc,previous_joint=bool(oldflag[i]),transition='BOTH_PASS' if oldflag[i] and j else 'RECOVERED' if j else 'LOST' if oldflag[i] else 'BOTH_FAIL'))
    d=pd.DataFrame(rows)
    # Compare physical residuals on identical deterministic, label-free coordinates.
    phys=[]; geo=pd.DataFrame(xy,columns=['Mach','alpha']); select=np.arange(0,2000,10)
    for e in range(len(models)):
        mask=np.zeros(2000,dtype=bool); mask[select]=True; mask &= np.asarray(expert)==e
        need(mask.any(),'off-anchor sample empty')
        base=p.physics_diagnostic(a,original[e],geo,mask); curr=p.physics_diagnostic(a,models[e],geo,mask); ratio,ok=guard(curr,base)
        phys.append(dict(expert=e,n=int(mask.sum()),**{'original_'+k:v for k,v in base.items()},**{'candidate_'+k:v for k,v in curr.items()},physics_ratio_max=ratio,exploratory_guard=ok))
    summary=dict(branch=branch,seed=seed,n=2000,old_joint=int(oldflag.sum()),spectral=int(d.spectral_pass.sum()),modal=int(d.modal_pass_fd4.sum()),joint=int(d.joint_pass_fd4.sum()),joint_ad=int(d.joint_pass_ad.sum()),joint_fd2=int(d.joint_pass_fd2.sum()),joint_fd4_coarse=int(d.joint_pass_fd4_coarse.sum()),recovered=int((d.transition=='RECOVERED').sum()),lost=int((d.transition=='LOST').sum()),passes_strict_99=bool(d.joint_pass_fd4.sum()>=1981))
    for path,x in checked.items(): need(sha(path)==x,'source changed '+path)
    out.mkdir(parents=True,exist_ok=False); save(out/'POINTWISE.csv',d); save(out/'SUMMARY.csv',pd.DataFrame([summary])); save(out/'PHYSICS_SAMPLE.csv',pd.DataFrame(phys))
    with (out/'PREDICTIONS.npz').open('xb') as f: np.savez_compressed(f,sample_id=ids,y=a.Y,cr=c.real,ci=c.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
    manifest=dict(status='C37_B0_EVAL_COMPLETE',arm=ARM,b0_kind=need_kind,atlas=atlas,candidate=str(train_dir),training_guard=mt['all_physics_guards'],budget=BUDGET,summary=summary,physics_scope='every tenth FIX1 coordinate, routed expert, historical relative diagnostics; not certification',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,reference_labels_for_training=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print(pd.DataFrame([summary]).to_string(index=False),flush=True); print(pd.DataFrame(phys).to_string(index=False),flush=True); print('C37_B0_EVAL_COMPLETE',atlas,summary['joint'],flush=True)


def main():
    global ARM
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['train','eval','preflight'],required=True);ap.add_argument('--arm',choices=['LINEAR','LOG'],required=True);ap.add_argument('--out',type=Path);ap.add_argument('--train-dir',type=Path);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();ARM=args.arm
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(34567)
    if args.mode=='preflight':
        d,r,ax=setup('C2'); X,old=coordinates();held=split(X,ax);am=masks(ax,'C2');xm=masks(X,'C2');models,mt,cp=load_parent();v=new_model(ARM)
        assert [int(q.sum()) for q in am]==[29,30];assert int((am[0]&(d.candidate_id.to_numpy()==0)).sum())==21
        print('C37_PREFLIGHT_PASS',ARM,'B0_TRAIN',int((xm[0]&~held).sum()),'B0_HOLDOUT',int((xm[0]&held).sum()),flush=True)
    elif args.mode=='train':train(args.out,'C2',args.smoke)
    else:
        assert not args.smoke and args.train_dir is not None;direct_eval(args.out,'C2',args.train_dir)
if __name__=='__main__':main()
