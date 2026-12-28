#!/usr/bin/env python3
"""C42 strict paired B ablation. Train from random weights, no historical model or REF labels in optimizer or selection. Historical physics comparison is evaluation only."""
import argparse, copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

LE=Path('code/scripts/learning'); AN=Path('code/scripts/analysis')
BASE=LE/'c32_svd_direct_and_b0_basis_v1.py'; PHYS=LE/'c32_b_physics_pilot_v1.py'; C34=LE/'c34_b_densified_atlas_v1.py'; C41=LE/'c41_b0_spatial_adapter_v1.py'
F=AN/'C41_B50_DIRECT_DEVELOPMENT_FREEZE_V1'; T41=Path('results/learning/global_pinn/C41_B0_SPATIAL_ADAPTER_V1/LINEAR'); E41=AN/'C41_B0_SPATIAL_ADAPTER_V1/LINEAR'; D41=E41.parent/'LINEAR_LAST_DIAGNOSTIC'
R=Path('assets/anchors/C34_B_PAIRED_RELEASE_V1/N050'); RELEASE=Path('assets/anchors/C42_B_STRICT_PAIRED_RELEASE_V1'); C33=Path('results/learning/global_pinn/C33_B_ENRICHED_ATLAS_V1/C2')
BUDGETS=(22,26,30,34,38,42,46,50); SEEDS=(12345,23456,34567)
KEYS=('pde_mean','pde_max','robin_mean','robin_max')
def imp(path,name):
    s=importlib.util.spec_from_file_location(name,path);v=importlib.util.module_from_spec(s);s.loader.exec_module(v);return v

def init():
    global b,a,p,hp,c34,c41,m,checked
    b=imp(BASE,'c42base');checked={}
    for path,digest in {str(BASE):'35a9897529e97a00c58b32a235ac6a23fc3f2868f397d470b385642826972e3d',str(PHYS):'b4e45101f821d1f212c270bcaf13a8a93697c45eae7d3b1eab9872cf68621056',str(C34):'b9d157d2cda412cd278b7cf41efcdf8d883b2f7e0e29ada548ead2fa06825f8c',str(C41):'cee044e279480c9e22745f0fa13b6f900b7ee314d90d743ab768a479c9c9160f',**b.HASHES}.items():b.verify(path,digest,checked)
    m=b.read(b.AB)
    for k in ('code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):b.verify(k,m['runtime_sources_sha256'][k],checked)
    assert Path('code/__init__.py').stat().st_size==0;checked['code/__init__.py']=b.sha('code/__init__.py')
    import code as pkg
    pkg.__path__=[str(Path.cwd()/'code')];sys.path.insert(0,str(Path.cwd()))
    a=imp(b.AUD,'c42audit');p=imp(b.PIL,'c42head');hp=imp(PHYS,'c42physics');c34=imp(C34,'c42trainhelpers');c41=imp(C41,'c42adapterhelpers');a.selftest()
    checked[str(Path(__file__).resolve().relative_to(Path.cwd()))]=b.sha(__file__)

def budget(N):return dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0)
def owner(x):return (x[:,1]>.1).astype(int)
def masks(x):return [x[:,1]<=.15+1e-12,x[:,1]>=.1/1.5-1e-12]
def audit(path,artifact_key='artifacts_sha256'):
    mp=path/'MANIFEST.json';v=b.read(mp);checked[str(mp)]=b.sha(mp)
    for k,h in v['source_sha256'].items():b.verify(k,h,checked)
    for k,h in v[artifact_key].items():b.verify(path/k,h,checked)
    return v

def inputs_ref():
    b.verify(b.BF,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8',checked)
    prot=b.FIX/'PROTOCOL.json';b.verify(prot,b.read(b.BF)['source_sha256'][str(prot)],checked)
    inp=b.FIX/'inputs/B.npz';b.verify(inp,b.read(prot)['inputs_sha256'][str(inp)],checked)
    with np.load(inp,allow_pickle=False) as z: ids=z['sample_id'].copy();xy=z['xy'].copy();y=z['y'].copy()
    assert np.array_equal(ids,np.arange(2000,4000)) and xy.shape==(2000,2)
    return ids,xy,y

def physics_split():
    mp=C33/'MANIFEST.json';cm=b.read(mp);checked[str(mp)]=b.sha(mp)
    assert cm['status']=='C33_B_ENRICHED_ATLAS_COMPLETE' and cm['reference_test_labels_read'] is False
    ps=C33/'PHYSICS_SPLIT.csv';b.verify(ps,cm['artifacts_sha256']['PHYSICS_SPLIT.csv'],checked)
    d=pd.read_csv(ps,float_precision='round_trip');X=d[['Mach','alpha']].to_numpy();H=d.holdout.to_numpy()
    assert X.shape==(5403,2) and len(np.unique(X,axis=0))==5403 and H.dtype==bool and H.sum()==1067
    assert [int((v&~H).sum()) for v in masks(X)]==[3504,2860] and [int((v&H).sum()) for v in masks(X)]==[865,695]
    return d,X,H

def disjoint(x,y):return float(np.max(abs(x[:,None,:]-y[None,:,:]),axis=2).min())>1e-10

def freeze():
    assert not F.exists(),F
    mt=audit(T41);me=audit(E41);md=audit(D41);rm=audit(R,'artifact_sha256')
    assert mt['status']=='C41_B0_COMPLETE' and me['status']=='C41_B0_EVAL_COMPLETE' and md['status']=='C41_B0_DIAGNOSTIC_COMPLETE'
    assert all(v['budget']==budget(50) and v['new_shooting']==0 for v in (mt,me,md))
    assert mt['b0_kind']=='LINEAR' and mt['new_refinement_guard'] and mt['all_physics_guards'] and not mt['reference_test_labels_read']
    assert mt['stages'][0]['spectrum_frozen'] and mt['stages'][1]['preserved_exactly'] and mt['routed_joint_fd4']==49
    assert mt['n_unique_physics']==5403 and mt['n_physics_holdout']==1067 and len(set(mt['refinement_anchor_ids']))==29
    s=mt['stages'][0]['selected'];assert s['step']==1000 and s['joint']==29 and s['guard'] and s['holdout_positive_count']==s['holdout_n']==865
    assert all(s[k]<=2 for k in ('anchor_ratio_max','train_ratio_max','holdout_ratio_max'))
    assert me['optimizer_steps']==0 and me['checkpoint_selection_after_eval'] is False and md['diagnostic_only'] and md['promoted'] is False
    assert rm['status']=='C34_B_PAIRED_RELEASE_COMPLETE' and all(rm[k]==50 for k in ('n_unique_anchors','n_spectral_anchors','n_modal_anchors')) and rm['n_spectral_only_anchors']==rm['ref_overlap']==rm['holdout_overlap']==0
    d=pd.read_csv(R/'TRAIN_B_50.csv',float_precision='round_trip');xy=d[['Mach','alpha']].to_numpy();assert len(d)==d.global_index.nunique()==50
    with np.load(R/'TRAIN_B_50_MODES.npz',allow_pickle=False) as z:
        a.grid(z['y']);assert str(z['branch'])=='B' and np.array_equal(d.global_index,z['global_index']) and z['p_real'].shape==z['p_imag'].shape==(50,751)
        assert np.allclose(xy,np.column_stack([z['Mach'],z['alpha']]),rtol=0,atol=1e-12) and np.allclose(d.cr_ref,z['cr'],rtol=0,atol=1e-12) and np.allclose(d.ci_ref,z['ci'],rtol=0,atol=1e-12)
    ids,ref,_=inputs_ref();_,X,H=physics_split();assert disjoint(xy,ref) and disjoint(xy,X[H])
    q=pd.read_csv(E41/'POINTWISE.csv').sort_values('sample_id');assert np.array_equal(q.sample_id,ids) and np.allclose(q[['Mach','alpha']],ref,rtol=0,atol=1e-12)
    assert [int(q[k].sum()) for k in ('spectral_pass','modal_pass_fd4','joint_pass_fd4')]==[1997,1997,1994]
    phys=pd.read_csv(E41/'PHYSICS_SAMPLE.csv');assert phys.exploratory_guard.all() and (phys.physics_ratio_max<=2).all()
    # POINTWISE uses p_rel and p_overlap, not *_fd4 (the latter are anchor-table names).
    print(q.loc[~q.joint_pass_fd4,['sample_id','expert','Mach','alpha','spectral_pass','modal_pass_fd4','ci_abs','ci_reg','omega_i_abs','p_rel','p_overlap','q_overlap_fd4']].to_string(index=False))
    cp=T41/'CANDIDATE.pt';assert checked[str(cp)]==b.sha(cp)
    record=dict(status='C41_B50_DIRECT_DEVELOPMENT_FREEZE_COMPLETE',branch='B',atlas='C2',seed=34567,budget=budget(50),checkpoint=str(cp),checkpoint_sha256=b.sha(cp),selected_step=1000,routed_anchor_joint=49,ref2000_joint=1994,ref2000_n=2000,ref2000_success=.997,ref2000_overlap=0,physics_guards=True,reference_scope='DEVELOPMENT_NOT_BLIND',independent_blind_validation=False,B0_initialization='FROM_SCRATCH_THEN_REFINED',B1_initialization='HISTORICAL_WARM_START',full_branch_from_scratch=False,minimum_budget_established=False,new_shooting=0,source_sha256=checked)
    F.mkdir(exist_ok=False);b.write(F/'MANIFEST.json',record)
    with (F/'SOURCES.sha256').open('x') as f:
        for k,h in sorted(checked.items()):f.write(f'{h}  {k}\n')
    print(record['status'],b.sha(F/'MANIFEST.json'),flush=True)

def prepare():
    assert not RELEASE.exists();fm=b.read(F/'MANIFEST.json');assert fm['status']=='C41_B50_DIRECT_DEVELOPMENT_FREEZE_COMPLETE';checked[str(F/'MANIFEST.json')]=b.sha(F/'MANIFEST.json')
    # Verify certified source data; geometry only determines order. No model predictions or REF labels.
    for fn in ('MANIFEST.json','TRAIN_B_50.csv','TRAIN_B_50_MODES.npz'):b.verify(R/fn,fm['source_sha256'][str(R/fn)],checked)
    d=pd.read_csv(R/'TRAIN_B_50.csv',float_precision='round_trip');xy=d[['Mach','alpha']].to_numpy();assert len(d)==50 and d.candidate_id.tolist()==[0]*42+list(range(1,9))
    _,ref,_=inputs_ref();ds,X,H=physics_split();assert disjoint(xy,ref) and disjoint(xy,X[H])
    # Nested deterministic geometry-only maximin within the historical 42, protect both owners.
    Z=np.column_stack([xy[:42,0]/1.493,(np.log10(xy[:42,1])+3)/3]);o=owner(xy[:42]);order=[]
    for e in (0,1):
        ix=np.flatnonzero(o==e);cen=Z[ix].mean(0);order.append(int(ix[np.argmin(np.linalg.norm(Z[ix]-cen,axis=1))]))
    while len(order)<42:
        dist=np.linalg.norm(Z[:,None]-Z[order][None,:],axis=2).min(1);dist[order]=-1
        order.append(int(np.argmax(dist)))
    assert sorted(order)==list(range(42));order+=list(range(42,50))
    with np.load(R/'TRAIN_B_50_MODES.npz',allow_pickle=False) as z:
        y=z['y'].copy();p0=z['p_real'].copy();p1=z['p_imag'].copy();assert np.array_equal(z['global_index'],d.global_index)
        assert np.allclose(z['cr'],d.cr_ref,rtol=0,atol=1e-12) and np.allclose(z['ci'],d.ci_ref,rtol=0,atol=1e-12)
    RELEASE.mkdir()
    with (RELEASE/'PHYSICS_SPLIT.csv').open('xb') as f:f.write((C33/'PHYSICS_SPLIT.csv').read_bytes())
    ph=b.sha(RELEASE/'PHYSICS_SPLIT.csv');assert ph==checked[str(C33/'PHYSICS_SPLIT.csv')]
    for N in BUDGETS:
        ix=np.array(sorted(order[:N]));sub=d.iloc[ix].reset_index(drop=True);x=sub[['Mach','alpha']].to_numpy();am=masks(x);assert all(v.sum()>=4 for v in am) and all((owner(x)==e).sum()>=3 for e in (0,1));assert all((v&(sub.candidate_id.to_numpy()==0)).sum()>=4 for v in am)
        q=RELEASE/f'N{N:03d}';q.mkdir();fn='ANCHORS.csv';pn='MODES.npz';sub.to_csv(q/fn,index=False,mode='x',float_format='%.17g')
        with (q/pn).open('xb') as f:np.savez_compressed(f,branch='B',y=y,global_index=sub.global_index.to_numpy(),Mach=x[:,0],alpha=x[:,1],cr=sub.cr_ref.to_numpy(),ci=sub.ci_ref.to_numpy(),p_real=p0[ix],p_imag=p1[ix])
        b.write(q/'MANIFEST.json',dict(status='C42_PAIRED_RELEASE_COMPLETE',budget=budget(N),source_rows=ix.tolist(),source_sha256=dict(checked),artifact_sha256={k:b.sha(q/k) for k in (fn,pn)},physics_split_sha256=ph,selection='GEOMETRY_ONLY_NESTED_MAXIMIN',ref_overlap=0,holdout_overlap=0,anchor_ids=sub.global_index.astype(int).tolist()))
        print('C42_RELEASE',N,'LOCAL',[int(v.sum()) for v in am],'OWNED',np.bincount(owner(x),minlength=2).tolist(),flush=True)
    print('C42_RELEASES_COMPLETE',flush=True)

def load_budget(N):
    q=RELEASE/f'N{N:03d}';rm=b.read(q/'MANIFEST.json');checked[str(q/'MANIFEST.json')]=b.sha(q/'MANIFEST.json');assert rm['status']=='C42_PAIRED_RELEASE_COMPLETE' and rm['budget']==budget(N) and rm['ref_overlap']==rm['holdout_overlap']==0
    # Do not open the N50 source eigenpairs or historical weights in training. Verify only isolated release files.
    for k,h in rm['artifact_sha256'].items():b.verify(q/k,h,checked)
    ps=RELEASE/'PHYSICS_SPLIT.csv';b.verify(ps,rm['physics_split_sha256'],checked);ds=pd.read_csv(ps,float_precision='round_trip');X=ds[['Mach','alpha']].to_numpy();H=ds.holdout.to_numpy();assert X.shape==(5403,2) and H.dtype==bool and H.sum()==1067
    d=pd.read_csv(q/'ANCHORS.csv',float_precision='round_trip').rename(columns={'global_index':'anchor_id'});xy=d[['Mach','alpha']].to_numpy();assert len(d)==d.anchor_id.nunique()==N and d.anchor_id.tolist()==rm['anchor_ids']
    with np.load(q/'MODES.npz',allow_pickle=False) as z:
        a.grid(z['y']);assert str(z['branch'])=='B' and np.array_equal(z['global_index'],d.anchor_id) and np.allclose(xy,np.column_stack([z['Mach'],z['alpha']]),rtol=0,atol=1e-12) and np.allclose(z['cr'],d.cr_ref,rtol=0,atol=1e-12) and np.allclose(z['ci'],d.ci_ref,rtol=0,atol=1e-12)
        raw=z['p_real']+1j*z['p_imag']
    assert raw.shape==(N,751) and (d.ci_ref>0).all() and disjoint(xy,X[H]);r,err=zip(*(a.canonical(v,'B') for v in raw));d['raw_reference_parity_delta']=err
    return d,np.array(r),xy,X,H

def model_new(expert,seed,device='cpu',adapter=False):
    from code.models.global_kh_pinn import GlobalKHPINN
    class Local(GlobalKHPINN):
        def normalize_parameters(self,M,alpha):
            lo,hi=(.001,.15) if expert==0 else (.1/1.5,.999)
            return torch.cat((2*M/1.493-1,2*(alpha-lo)/(hi-lo)-1),dim=-1)
        def eigenvalue(self,M,alpha):
            out=self.spectral_head(self.encode(M,alpha));return 1.+.3*out[...,0:1],.05*torch.nn.functional.softplus(out[...,1:2])+1e-10
        def mode(self,M,alpha,y):
            pr,pi=super().mode(M,alpha,y)
            if not hasattr(self,'spatial_adapter'):return pr,pi
            z=self.encode(M,alpha);u=torch.tanh(y).square();t=(y/self.y_extent).square();fs=[u,t,torch.exp(-y.square()/4),torch.exp(-y.square()/16)];fs.extend(torch.cos(k*torch.pi*y/self.y_extent) for k in (1,2,4,8));corr=self.spatial_adapter(torch.cat([z,*fs],dim=-1));g=torch.as_tensor(self.gauge_y,dtype=y.dtype,device=y.device);factor=(u-torch.tanh(g).square())*torch.exp(-y.square()/36)*(alpha/.15).square();return pr+factor*corr[...,0:1],pi+factor*corr[...,1:2]
    torch.manual_seed(seed+expert*100003)
    v=Local(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999)
    if adapter:
        assert expert==0
        v.spatial_adapter=torch.nn.Sequential(torch.nn.Linear(104,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh(),torch.nn.Linear(64,2));torch.nn.init.zeros_(v.spatial_adapter[-1].weight);torch.nn.init.zeros_(v.spatial_adapter[-1].bias)
    return v.to(device=device,dtype=torch.float64)

def tensors(d,r,device):
    T=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    ma,aa,cr,ci=[T(d[k].to_numpy()[:,None]) for k in ('Mach','alpha','cr_ref','ci_ref')];js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2];yy=T(a.Y[js][None,:,None]).expand(len(d),-1,-1).clone();rr=r[:,js];qq=a.fd(r)[:,js];w=T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*(abs(rr)>.02*np.max(abs(r),axis=1)[:,None]));return ma,aa,cr,ci,yy,torch.as_tensor(rr,device=device),torch.as_tensor(qq,device=device),w

def stage(v,d,r,train,expert,seed,phase,steps,device,history):
    T=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device);ts=tensors(d,r,device);rng=np.random.default_rng(seed);v.requires_grad_(True);opt=torch.optim.Adam(v.parameters(),lr=1e-3)
    low=(train[:,0]<=1.)&(train[:,1]<=.01);pools=[np.flatnonzero(low),np.flatnonzero(~low)] if expert==0 else [np.arange(len(train))];orders=[rng.permutation(q) for q in pools];cursors=[0]*len(pools)
    for step in range(1,steps+1):
        lr=(1e-3 if step<=steps//2 else 3e-4) if phase=='PRE' else (1e-4 if step<=steps//2 else 3e-5) if phase=='JOINT' else (1e-5 if step<=steps//2 else 3e-6)
        for g in opt.param_groups:g['lr']=lr
        ix=[]
        for k in range(len(pools)):
            if cursors[k]>=len(orders[k]):orders[k]=rng.permutation(pools[k]);cursors[k]=0
            n=64//len(pools);ix.extend(orders[k][cursors[k]:cursors[k]+n]);cursors[k]+=n
        z=hp.supervised(v,*ts);pp,rb,_=c34.train_phys(v,T(train[ix]),rng);terms=dict(spectral=z['spectral']+z['positive_anchor'],modal=z['pressure']+z['derivative']+z['overlap'],pde=hp.aggregate(pp),robin=hp.aggregate(rb));wf={'PRE':.1,'JOINT':.5,'POLISH':1.}[phase];c34.normalized_step(v,opt,terms,dict(spectral=1.,modal=1.,pde=wf,robin=wf))
        if step==1 or step%250==0 or step==steps:
            row=dict(expert=expert,phase=phase,step=step,**{k:float(w.detach()) for k,w in terms.items()});history.append(row);print('C42_STAGE',row,flush=True)

def tail(v,d,r,train,expert,seed,device,steps,history,adapter=False):
    T=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device);ts=tensors(d,r,device);tx=T(train);ax=T(d[['Mach','alpha']].to_numpy());rng=np.random.default_rng(seed)
    v.requires_grad_(False);start=c41.summarize_phys(c41.point_residuals(v,tx,hp));astart=c41.summarize_phys(c41.point_residuals(v,ax,hp))
    # Self-derived targets: no historical model, heldout coordinates or excluded eigenpairs.
    target=lambda z:{k:max(.2*z[k],1e-12) for k in KEYS};bt=target(start);ba=target(astart)
    def enable():
        v.requires_grad_(False)
        if adapter:v.spatial_adapter.requires_grad_(True)
        elif expert==0:v.mode_head.requires_grad_(True)
        else:v.requires_grad_(True)
    enable();params=[p0 for p0 in v.parameters() if p0.requires_grad];opt=torch.optim.Adam(params,lr=1e-4);order=rng.permutation(len(tx));cursor=0
    for step in range(1,steps+1):
        if step==1 or (step-1)%100==0:
            v.requires_grad_(False);z=c41.point_residuals(v,tx,hp);enable();hard=np.unique(np.r_[np.argsort(-z[:,0],kind='stable')[:32],np.argsort(-z[:,1],kind='stable')[:16]])
        if cursor>=len(order):order=rng.permutation(len(tx));cursor=0
        ix=np.unique(np.r_[hard,order[cursor:cursor+32]]);cursor+=32
        for g in opt.param_groups:g['lr']=1e-4 if step<=steps//2 else 3e-5
        z=hp.supervised(v,*ts);modal=z['pressure']+z['derivative']+z['overlap'];spec=z['spectral']+z['positive_anchor'];pp,rb,_=hp.phys(v,tx[ix],64);ap,ab,_=hp.phys(v,ax,64)
        phys=c41.constraint_loss(pp,rb,bt,margin=1.)+c41.constraint_loss(ap,ab,ba,margin=1.);loss=modal+(spec if expert==1 else 0)+ (1. if step<=steps//2 else 3.)*phys
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True);opt.step()
        if step==1 or step%100==0 or step==steps:
            row=dict(expert=expert,phase='ADAPTER' if adapter else 'TAIL',step=step,modal=float(modal.detach()),spectral=float(spec.detach()),physics=float(phys.detach()));history.append(row);print('C42_TAIL',row,flush=True)
    return dict(train_start=start,anchor_start=astart,train_target=bt,anchor_target=ba)

def train(args):
    d,r,xy,X,H=load_budget(args.N);device='cpu' if args.smoke else 'cuda';assert args.smoke or torch.cuda.is_available();out=args.out;assert not out.exists();out.mkdir(parents=True)
    am=masks(xy);xm=masks(X);history=[];stages=[];models=[];scales=lambda n:2 if args.smoke else n
    for e in (0,1):
        v=model_new(e,args.seed,device);tr=X[xm[e]&~H];pre=am[e]&(d.candidate_id.to_numpy()==0);phases={}
        for phase,mask,n in [('PRE',pre,2000),('JOINT',am[e],4000),('POLISH',am[e],2000)]:
            phases[phase]=d.loc[mask,'anchor_id'].astype(int).tolist();stage(v,d.loc[mask],r[mask],tr,e,args.seed+e*100003+len(phases),phase,scales(n),device,history)
        assert set().union(*(set(ids) for ids in phases.values()))==set(d.loc[am[e],'anchor_id'])
        ds=d.loc[am[e]];rr=r[am[e]];phases['TAIL']=ds.anchor_id.astype(int).tolist();tgt=tail(v,ds,rr,tr,e,args.seed+1000,device,scales(2000),history)
        if e==0:
            # Initialize zero adapter, replay all existing weights exactly; no historical checkpoints.
            w=model_new(e,args.seed,device,adapter=True);miss=w.load_state_dict(v.state_dict(),strict=False);assert not miss.unexpected_keys and all(k.startswith('spatial_adapter.') for k in miss.missing_keys);v=w;phases['ADAPTER']=ds.anchor_id.astype(int).tolist();atgt=tail(v,ds,rr,tr,e,args.seed+2000,device,scales(2000),history,adapter=True)
        else:atgt=None
        v.cpu().eval().requires_grad_(False);models.append(v);stages.append(dict(expert=e,phase_anchor_ids=phases,tail_targets=tgt,adapter_targets=atgt))
    allids=set().union(*(set(ids) for st in stages for ids in st['phase_anchor_ids'].values()));assert allids==set(d.anchor_id) and len(allids)==args.N
    df=pd.DataFrame([row for e,v in enumerate(models) for row in a.evaluate(v,d,r,am[e],'B',args.seed,e)]);routed=df[df.routed];assert len(routed)==args.N and routed.anchor_id.nunique()==args.N
    b.save(out/'HISTORY.csv',pd.DataFrame(history));b.save(out/'LOCAL_FINAL.csv',df);b.save(out/'ROUTED_FINAL.csv',routed)
    with (out/'CANDIDATE.pt').open('xb') as f:torch.save(dict(branch='B',atlas='C2',seed=args.seed,budget=budget(args.N),models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),f)
    for k,h in checked.items():assert b.sha(k)==h,k
    b.write(out/'MANIFEST.json',dict(status='C42_SMOKE_COMPLETE' if args.smoke else 'C42_TRAIN_COMPLETE',budget=budget(args.N),seed=args.seed,initialization='BOTH_EXPERTS_FROM_SCRATCH',checkpoint_selection='FIXED_LAST_STEP_NO_HISTORICAL_OR_HOLDOUT_SELECTION',stages=stages,routed_joint_fd4=int(routed.joint_pass_fd4.sum()),reference_test_labels_read=False,historical_weights_loaded=False,holdout_used_for_optimizer=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:b.sha(v) for v in sorted(out.iterdir())}));print('C42_TRAIN_COMPLETE',args.N,args.seed,flush=True)

def evaluate(args):
    d0,r0,ax,X,H=load_budget(args.N);mt=audit(args.train_dir);seed=args.seed
    assert mt['status']=='C42_TRAIN_COMPLETE' and mt['seed']==seed and mt['budget']==budget(args.N) and not mt['historical_weights_loaded'] and not mt['reference_test_labels_read'] and not mt['holdout_used_for_optimizer']
    cp=torch.load(args.train_dir/'CANDIDATE.pt',map_location='cpu',weights_only=False);assert cp['budget']==budget(args.N) and cp['seed']==seed
    models=[model_new(e,seed,adapter=e==0) for e in (0,1)]
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True);v.eval().requires_grad_(False)
    am=masks(ax);xm=masks(X);local=pd.DataFrame([row for e,v in enumerate(models) for row in a.evaluate(v,d0,r0,am[e],'B',seed,e)]);assert int(local.loc[local.routed,'joint_pass_fd4'].sum())==mt['routed_joint_fd4']
    need,read,sha,save,write,guard=b.need,b.read,b.sha,b.save,b.write,b.guard
    verify=b.verify;HAR,BF,FIX,REF,HIST=b.HAR,b.BF,b.FIX,b.REF,b.HIST;h=imp(HAR,'harm');branch='B'
    ids,xy,y=inputs_ref();assert disjoint(ax,xy);h.native_grid(y)
    expert=owner(xy);pred=[a.predict(models[int(e)],float(M),float(alpha)) for e,(M,alpha) in zip(expert,xy)];c=np.array([v[0] for v in pred]);pp=np.array([v[1] for v in pred]);qq=np.array([v[2] for v in pred]);assert np.isfinite(c).all() and np.isfinite(pp).all() and np.isfinite(qq).all()
    # Only now read classical evaluation labels. Historical comparison is also evaluation only.
    vm=REF/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(vm,m['source_sha256'][str(vm)],checked); v=read(vm)
    rp=REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; mp=REF/f'MODES_{branch}_2000_QC_PROVISIONAL.npz'
    for path in (rp,mp): verify(path,m['source_sha256'][str(path)],checked); need(checked[str(path)]==v['output_sha256'][path.name],'V55 output provenance')
    ref=pd.read_csv(rp); ref=ref[ref.branch==branch].sort_values('sample_id').reset_index(drop=True)
    need(np.array_equal(ref.sample_id,ids) and np.allclose(ref[['Mach','alpha']],xy,rtol=0,atol=1e-12),'V55 pairing')
    with np.load(mp,allow_pickle=False) as z:
        need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'V55 mode alignment'); rr=z['p_real']+1j*z['p_imag']
    r,yfull=h.reflect(rr,y,branch); need(np.allclose(yfull,a.Y,rtol=0,atol=1e-12),'full grid')
    rows=[]
    for i in range(len(ids)):
        M,alpha=map(float,xy[i]); cr=complex(ref.cr_ref[i],ref.ci_ref[i]); sp=a.spectral(c[i],cr,alpha); mod=h.modal(pp[i],r[i],yfull); ad=a.modal(pp[i],r[i],qq[i],a.fd(r[i]))
        def accept(qov):return bool(mod['p_rel']<=.35 and mod['p_overlap']>=.90 and qov>=.80)
        mf=accept(mod['q_overlap_fd4']); ma=accept(ad['q_overlap']); m2=accept(mod['q_overlap_fd2']); mc=accept(mod['q_overlap_fd4_coarse']); j=sp['spectral_pass'] and mf
        rows.append(dict(sample_id=int(ids[i]),Mach=M,alpha=alpha,expert=expert[i],cr_ref=cr.real,ci_ref=cr.imag,**sp,**mod,q_overlap_ad=ad['q_overlap'],q_rel_ad=ad['q_rel'],modal_pass_fd4=mf,modal_pass_ad=ma,joint_pass_fd4=j,joint_pass_ad=sp['spectral_pass'] and ma,joint_pass_fd2=sp['spectral_pass'] and m2,joint_pass_fd4_coarse=sp['spectral_pass'] and mc))
    d=pd.DataFrame(rows)
    rec=m['models']['B']['34567'];verify(rec['checkpoint'],rec['checkpoint_sha256'],checked)
    original=p.setup(m,'B',34567)
    for v in original:v.eval().requires_grad_(False)
    phys=[];geo=pd.DataFrame(xy,columns=['Mach','alpha']);ix=np.arange(2000)%10==0
    for e in (0,1):
        pairs=[('ANCHOR',ax[am[e]]),('TRAIN',X[xm[e]&~H]),('HOLDOUT',X[xm[e]&H]),('OFF_ANCHOR',xy[ix&(expert==e)])]
        for scope,coords in pairs:
            base=hp.diagnose(original[e],a.T(coords));cur=hp.diagnose(models[e],a.T(coords));ratio,ratio_ok=guard(cur,base)
            # C41/C36: B0 includes train ratios; B1 train ratios are diagnostic only.
            # C36 train/anchor positivity floor, and positive heldout; no trust radius to historical weights in a scratch experiment.
            required_ratio=not (e==1 and scope=='TRAIN');positive=cur['positive_count']==cur['n']
            if e==1 and scope in ('ANCHOR','TRAIN'):positive=positive and cur['ci_min']>=1e-9-1e-12
            ok=bool(positive and (ratio_ok or not required_ratio))
            phys.append(dict(expert=e,scope=scope,n=len(coords),ratio_required=required_ratio,ratio_pass=ratio_ok,positive_pass=positive,**{'original_'+k:base[k] for k in KEYS},**{'candidate_'+k:cur[k] for k in KEYS},positive_count=cur['positive_count'],physics_ratio_max=ratio,exploratory_guard=ok))
    ph=pd.DataFrame(phys);accepted=bool(d.joint_pass_fd4.sum()>=1981 and ph.exploratory_guard.all())
    summary=dict(N=args.N,seed=seed,n=2000,spectral=int(d.spectral_pass.sum()),modal=int(d.modal_pass_fd4.sum()),joint=int(d.joint_pass_fd4.sum()),joint_ad=int(d.joint_pass_ad.sum()),joint_fd2=int(d.joint_pass_fd2.sum()),joint_fd4_coarse=int(d.joint_pass_fd4_coarse.sum()),strict_99=bool(d.joint_pass_fd4.sum()>=1981),anchor_joint=mt['routed_joint_fd4'],physics_ratio_max=float(ph.loc[ph.ratio_required,'physics_ratio_max'].max()),all_physics_guards=bool(ph.exploratory_guard.all()),accepted_development=accepted)
    for k,h0 in checked.items():assert b.sha(k)==h0,k
    out=args.out;out.mkdir(parents=True,exist_ok=False);save(out/'POINTWISE.csv',d);save(out/'SUMMARY.csv',pd.DataFrame([summary]));save(out/'PHYSICS_SAMPLE.csv',ph)
    with (out/'PREDICTIONS.npz').open('xb') as f:np.savez_compressed(f,sample_id=ids,y=a.Y,cr=c.real,ci=c.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
    write(out/'MANIFEST.json',dict(status='C42_EVAL_COMPLETE',budget=budget(args.N),seed=seed,summary=summary,optimizer_steps=0,new_shooting=0,checkpoint_selection_after_eval=False,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,historical_physics_comparison='POST_TRAINING_ONLY',source_sha256=checked,artifacts_sha256={v.name:sha(v) for v in sorted(out.iterdir())}));print(pd.DataFrame([summary]).to_string(index=False),flush=True);print(ph.to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['freeze','prepare','preflight','train','eval'],required=True);ap.add_argument('--N',type=int,choices=BUDGETS);ap.add_argument('--seed',type=int,choices=SEEDS);ap.add_argument('--out',type=Path);ap.add_argument('--train-dir',type=Path);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert Path.cwd().name=='Part_III';init()
    if args.mode=='freeze':freeze()
    elif args.mode=='prepare':prepare()
    elif args.mode=='preflight':
        assert args.N is not None;d,r,x,X,H=load_budget(args.N);_,ref,_=inputs_ref();assert disjoint(x,ref);print('C42_PREFLIGHT_PASS',args.N,[int(v.sum()) for v in masks(x)])
    elif args.mode=='train':assert args.N and args.seed and args.out;train(args)
    else:assert args.N and args.seed and args.out and args.train_dir;evaluate(args)

if __name__=='__main__':main()
