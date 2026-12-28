#!/usr/bin/env python3
"""C36: B1 hard trust-region spectral pilot initialized from C35; B0 unchanged; N50."""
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

PARENT_C34=Path('results/learning/global_pinn/C35_B1_CONSTRAINED_HEAD_V1/C2_N050_seed34567')
C34_SCRIPT=Path('code/scripts/learning/c35_b1_constrained_head_v1.py')
C34_SHA='d3e4ca73f15920d8c0091c679b0c2bdf691b9916443e7fa13912d0d39e819580'

def cache_fixed_mode(model,xy,ny=64):
    from code.models.global_kh_pinn import derivatives,jet_U,jet_dU
    result=[]
    model.eval().requires_grad_(False)
    for x in xy.split(32):
        ma,aa=x[:,0:1],x[:,1:2]
        y=torch.linspace(0,15,ny,dtype=x.dtype).view(1,-1,1).expand(len(x),-1,-1).clone().requires_grad_(True)
        mm=ma[:,None,:].expand_as(y); al=aa[:,None,:].expand_as(y)
        pr,pi=model.mode(mm,al,y)
        dr,ddr=derivatives(pr,y); di,ddi=derivatives(pi,y)
        with torch.no_grad():
            H=model.spectral_head.net[:-1](model.encode(ma,aa));H=torch.cat([H,torch.ones_like(H[:,:1])],1)
            result.append(tuple(v.detach().squeeze(-1) for v in (torch.complex(pr,pi),torch.complex(dr,di),torch.complex(ddr,ddi),jet_U(y),jet_dU(y)))+(H.detach(),))
    return tuple(torch.cat([v[k] for v in result],dim=0) for k in range(6))

def cached_residual(c,xy,cache):
    pr,q,qq,U,Up,H=cache
    ma=xy[:,0:1];al=xy[:,1:2];z=c[:,None];d=U-z
    f=d*qq-2*Up*q-al.square()*d*(1-ma.square()*d.square())*pr
    # Principal square root: same decaying branch as the historical Robin operator.
    # The spectral-only pilot intentionally differentiates through kappa away from its singularity.
    rb=q[:,-1]+al[:,0]*torch.sqrt(1-ma[:,0].square()*c.square())*pr[:,-1]
    return f.abs().square().mean(1),rb.abs().square()

def last_matrix(model):
    v=model.spectral_head.net[-1]
    return torch.cat([v.weight,v.bias[:,None]],1).detach().clone()

def put_matrix(model,W):
    with torch.no_grad():
        model.spectral_head.net[-1].weight.copy_(W[:,:-1]);model.spectral_head.net[-1].bias.copy_(W[:,-1])

def fit_B1(model,d,r,mask,train,hold,history):
    from scipy.optimize import minimize,LinearConstraint
    model.eval().requires_grad_(False)
    e=1;atlas='C2';ds=d.loc[mask];ax=a.T(ds[['Mach','alpha']].to_numpy());target=a.T(ds[['cr_ref','ci_ref']].to_numpy())
    W0=last_matrix(model);Wref=last_matrix(original[1]);fixed=p.clone(model)
    normref=Wref.square().sum().clamp_min(1e-15)
    b.need(float((W0-Wref).square().sum()/normref)<=1.,'incumbent outside historical trust region')
    Ht=cache_fixed_mode(model,train);Ha=cache_fixed_mode(model,ax)
    basea=p.physics_diagnostic(a,original[1],d,mask);baseh=hphys.diagnose(original[1],hold)
    incumbent_a=p.physics_diagnostic(a,model,d,mask)
    # Check that the cached complex equations reproduce the original diagnostics.
    with torch.no_grad():
        base_pred=Ht[-1]@W0.T; ca=torch.complex(base_pred[:,0],base_pred[:,1]);f0,r0=cached_residual(ca,train,Ht)
        c0=Ha[-1]@W0.T;fa,ra=cached_residual(torch.complex(c0[:,0],c0[:,1]),ax,Ha)
    for k,v in dict(pde_mean=fa.mean(),pde_max=fa.max(),robin_mean=ra.mean(),robin_max=ra.max()).items():
        b.need(np.isclose(float(v),incumbent_a[k],rtol=1e-6,atol=1e-12),'cached physics replay '+k)
    print('C36_CACHED_PHYSICS_REPLAY_PASS',flush=True)
    tau=torch.minimum(torch.minimum(torch.full_like(target[:,1],.01),.1*target[:,1].abs().clamp_min(.05)),.002/ax[:,1]);sc=.02*torch.linalg.vector_norm(target,dim=1)
    H=torch.cat([Ha[-1],Ht[-1]],0); _,sing,Vh=torch.linalg.svd(H,full_matrices=False)
    history_local=[];best=None;beststate=None
    def measure(phase,rank,weight,fraction,solver_ok=True):
        nonlocal best,beststate
        df=local_eval(model,d,r,mask,atlas,e); da=p.physics_diagnostic(a,model,d,mask);dh=hphys.diagnose(model,hold)
        ar,ag=b.guard(da,basea);hr,hg=b.guard(dh,baseh);rr=df[df.routed]
        with torch.no_grad():
            train_min=float((Ht[-1]@last_matrix(model).T)[:,1].min()); anchor_min=float((Ha[-1]@last_matrix(model).T)[:,1].min())
        update=float(torch.linalg.vector_norm(last_matrix(model)-Wref)/torch.linalg.vector_norm(Wref).clamp_min(1e-15))
        row=dict(expert=1,phase=phase,rank=rank,physics_weight=weight,fraction=fraction,solver_ok=bool(solver_ok),n=len(df),owned_n=len(rr),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_fd4.sum()),joint=int(df.joint_pass_fd4.sum()),joint_ad=int(df.joint_pass_ad.sum()),owned_joint=int(rr.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),complex_max=float(df.c_complex_rel.max()),q_overlap_min=float(df.q_overlap_ad.min()),anchor_ratio_max=ar,holdout_ratio_max=hr,holdout_positive_count=dh['positive_count'],holdout_n=dh['n'],train_ci_min=train_min,anchor_ci_min=anchor_min,relative_weight_update=update,guard=bool(solver_ok and ag and hg and dh['positive_count']==dh['n'] and train_min>=1e-9-1e-12 and anchor_min>=1e-9-1e-12 and update<=1.0))
        history.append(row);history_local.append(row)
        print('C36_B1_CANDIDATE',row,flush=True)
        def key(v):return (v['owned_joint'],min(v['joint'],v['joint_ad']),v['spectral'],-max(v['ci_ratio_max'],v['complex_max']/.02),-v['holdout_ratio_max'])
        if row['guard'] and (best is None or key(row)>key(best)):best=row;beststate=p.clone(model)
    measure('incumbent_C35',0,0.,0.)
    b.need(history_local[0]['guard'],'C35 incumbent guard replay')
    # Both paired anchors and *training-only* physical coordinates enforce positivity.
    # No heldout coordinates enter the objective or its constraints.
    for rank in (12,16,20,24):
        k=min(rank,int((sing>sing[0]*1e-7).sum()))
        if k<2:continue
        V=Vh[:k].T*(np.sqrt(len(H))/sing[:k])[None,:]
        T=Ht[-1]@V;A=Ha[-1]@V;P=H@V
        # Unknowns scaled so O(1) variable corresponds to O(0.01) eigenvalue update.
        C=np.zeros((len(H),2*k));C[:,k:]=.01*P.numpy();lower=1e-9-(H@W0.T)[:,1].numpy()
        constraint=LinearConstraint(C,lower,np.full(len(H),np.inf))
        # Enforce the total update relative to historical weights, not the C35 incumbent.
        def trust(v):
            x=a.T(np.asarray(v).reshape(2,k));D=W0-Wref+.01*x@V.T
            return float(.999-D.square().sum()/normref)
        def trust_jac(v):
            x=a.T(np.asarray(v).reshape(2,k));D=W0-Wref+.01*x@V.T
            return (-.02*(D@V)/normref).numpy().ravel()
        trust_constraint=dict(type='ineq',fun=trust,jac=trust_jac)
        for weight in (.1,.3,1.):
            def objective(v):
                x=torch.tensor(v,dtype=torch.float64,requires_grad=True).reshape(2,k)
                delta=.01*x@V.T
                pred=c0+.01*A@x.T;err=pred-target
                z=(err[:,1]/tau).square()+err.square().sum(1)/sc.square()
                sp=z.mean()+.5*torch.logsumexp(8*z,0)/8
                predt=base_pred+.01*T@x.T;f,rb=cached_residual(torch.complex(predt[:,0],predt[:,1]),train,Ht)
                loss=sp+weight*(f.mean()/f0.mean().clamp_min(1e-14)+rb.mean()/r0.mean().clamp_min(1e-14)+.25*f.max()/f0.max().clamp_min(1e-14)+.25*rb.max()/r0.max().clamp_min(1e-14))+.01*(W0-Wref+delta).square().sum()/normref
                grad=torch.autograd.grad(loss,x)[0]
                if not torch.isfinite(loss) or not torch.isfinite(grad).all():raise RuntimeError('nonfinite objective')
                return float(loss.detach()),grad.detach().numpy().ravel()
            try:
                res=minimize(objective,np.zeros(2*k),jac=True,method='SLSQP',constraints=[constraint,trust_constraint],options=dict(maxiter=150,ftol=1e-10))
            except (RuntimeError,ValueError) as exc:
                print('C36_OPTIMIZER_REJECT',k,weight,repr(exc),flush=True);continue
            print('C36_OPTIMIZER',k,weight,res.success,res.status,res.nit,float(res.fun),str(res.message),flush=True)
            if not res.success or not np.isfinite(res.x).all() or trust(res.x)<-1e-7:continue
            delta=.01*a.T(res.x.reshape(2,k))@V.T
            for fraction in (1.,.5,.25):
                put_matrix(model,W0+fraction*delta)
                measure('constrained_head',k,weight,fraction,res.success)
            put_matrix(model,W0)
    if beststate is None:
        print('C36_NO_ADMISSIBLE_B1_CANDIDATE',flush=True);best=history_local[0];beststate=fixed
    model.load_state_dict(beststate,strict=True)
    b.need(all(torch.equal(v,fixed[k]) for k,v in model.state_dict().items() if not k.startswith('spectral_head.net.'+str(len(model.spectral_head.net)-1)+'.')),'nonlast layer changed')
    return dict(expert=1,selected=best,training_coordinates=len(train),visited_coordinates=len(train),heldout_coordinates=len(hold),baseline_anchor=basea,baseline_holdout=baseh,mode_frozen=True,encoder_frozen=True,trust_reference="HISTORICAL_B1",hard_trust_radius=1.0,positivity_floor_training=1e-9)

def train(out,atlas):
    d,r,ax=setup(atlas);X,old=coordinates();held=split(X,ax);am=masks(ax,atlas);xm=masks(X,atlas);ao=owner(ax,atlas)
    b.verify(C34_SCRIPT,C34_SHA,checked)
    mp=PARENT_C34/'MANIFEST.json';mt=b.read(mp);checked[str(mp)]=b.sha(mp)
    b.need(mt['status']=='C35_B1_CONSTRAINED_COMPLETE' and mt['budget']==BUDGET and mt['atlas']=='C2' and mt['reference_test_labels_read'] is False and mt['all_physics_guards'],'C35 parent manifest')
    for path,digest in mt['source_sha256'].items():b.verify(path,digest,checked)
    for name,digest in mt['artifacts_sha256'].items():b.verify(PARENT_C34/name,digest,checked)
    cp=torch.load(PARENT_C34/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    b.need(cp['budget']==BUDGET and cp['seed']==seed and cp['atlas']=='C2' and cp['branch']=='B','parent metadata')
    models=copy.deepcopy(original)
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True);v.requires_grad_(False).eval()
    b.need(all(torch.equal(v,original[1].state_dict()[k]) for k,v in models[1].state_dict().items() if not k.startswith('spectral_head.net.'+str(len(models[1].spectral_head.net)-1)+'.')),'B1 nonlast layer changed')
    before=pd.concat([local_eval(v,d,r,am[e],atlas,e) for e,v in enumerate(models)],ignore_index=True)
    b.need(int(before[before.routed].joint_pass_fd4.sum())==mt['routed_joint_fd4']==36,'parent replay')
    b.need(not out.exists(),'output exists');out.mkdir(parents=True,exist_ok=False)
    history=[];stages=[dict(expert=0,selected=mt['stages'][0]['selected'],preserved_exactly=True)]
    stages.append(fit_B1(models[1],d,r,am[1],a.T(X[xm[1]&~held]),a.T(X[xm[1]&held]),history))
    b.need(all(torch.equal(v,cp['models']['expert_0'][k]) for k,v in models[0].state_dict().items()),'B0 changed')
    df=pd.concat([local_eval(v,d,r,am[e],atlas,e) for e,v in enumerate(models)],ignore_index=True);routed=df[df.routed]
    b.need(len(routed)==N and routed.anchor_id.nunique()==N,'routed budget')
    b.need(np.array_equal(before[before.expert==1].modal_pass_fd4.to_numpy(),df[df.expert==1].modal_pass_fd4.to_numpy()),'B1 modal changed')
    for path,digest in checked.items():b.need(b.sha(path)==digest,'input modified '+path)
    a.save(out/'HISTORY.csv',pd.DataFrame(history));a.save(out/'LOCAL_FINAL.csv',df);a.save(out/'ROUTED_FINAL.csv',routed)
    for name in ('PHYSICS_SPLIT.csv','ANCHOR_ASSIGNMENT.csv','PHYSICS_ASSIGNMENT.csv'):
        with (out/name).open('xb') as f:f.write((PARENT_C34/name).read_bytes())
    with (out/'CANDIDATE.pt').open('xb') as f:torch.save(dict(atlas=atlas,branch='B',seed=seed,budget=BUDGET,models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),f)
    result=dict(status='C36_B1_TRUST_COMPLETE',atlas=atlas,seed=seed,budget=BUDGET,n_experts=2,n_unique_physics=len(X),n_physics_holdout=int(held.sum()),initialization='C35_N50_SELECTED',stages=stages,routed_joint_fd4=int(routed.joint_pass_fd4.sum()),routed_joint_ad=int(routed.joint_pass_ad.sum()),all_physics_guards=all(z['selected']['guard'] for z in stages),reference_test_labels_read=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:b.sha(v) for v in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result);print('C36_B1_TRUST_COMPLETE',result['routed_joint_fd4'],result['all_physics_guards'],flush=True)

def direct_eval(out,atlas,train_dir):
    d0,r0,ax=setup(atlas); mt=b.read(train_dir/'MANIFEST.json')
    b.need(mt['status']=='C36_B1_TRUST_COMPLETE' and mt['atlas']==atlas and mt['budget']==BUDGET and mt['reference_test_labels_read'] is False and mt['new_shooting']==0,'training manifest')
    checked[str(train_dir/'MANIFEST.json')]=b.sha(train_dir/'MANIFEST.json')
    for path,digest in mt['source_sha256'].items(): b.verify(path,digest,checked)
    for name,digest in mt['artifacts_sha256'].items(): b.verify(train_dir/name,digest,checked)
    cp=torch.load(train_dir/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    b.need(cp['atlas']==atlas and cp['branch']=='B' and cp['budget']==BUDGET and cp['seed']==seed,'checkpoint metadata')
    models=copy.deepcopy(original)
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
    manifest=dict(status='C36_B1_TRUST_EVAL_COMPLETE',atlas=atlas,candidate=str(train_dir),training_guard=mt['all_physics_guards'],budget=BUDGET,summary=summary,physics_scope='every tenth FIX1 coordinate, routed expert, historical relative diagnostics; not certification',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,reference_labels_for_training=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print(pd.DataFrame([summary]).to_string(index=False),flush=True); print(pd.DataFrame(phys).to_string(index=False),flush=True); print('C36_B1_TRUST_EVAL_COMPLETE',atlas,summary['joint'],flush=True)


def main():
    global N,BUDGET
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['train','eval','preflight'],required=True);ap.add_argument('--atlas',choices=['C2'],required=True);ap.add_argument('--out',type=Path);ap.add_argument('--train-dir',type=Path);ap.add_argument('--N',type=int,choices=[50],required=True);args=ap.parse_args()
    N=args.N; BUDGET=dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(34567)
    if args.mode=='preflight':
        d,r,ax=setup(args.atlas);X,old=coordinates();held=split(X,ax);am=masks(ax,args.atlas);xm=masks(X,args.atlas)
        for e in range(len(am)):
            print('C33_PREFLIGHT',args.atlas,e,'ANCHORS',int(am[e].sum()),'TRAIN',int((xm[e]&~held).sum()),'HOLD',int((xm[e]&held).sum()),flush=True)
        print('C36_B1_PREFLIGHT_PASS',args.atlas,N,flush=True)
    else:
        assert args.out is not None and not args.out.exists()
        if args.mode=='train':train(args.out,args.atlas)
        else:
            assert args.train_dir is not None
            direct_eval(args.out,args.atlas,args.train_dir)

if __name__=='__main__':main()
