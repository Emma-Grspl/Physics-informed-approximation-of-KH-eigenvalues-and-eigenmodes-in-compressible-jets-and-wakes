#!/usr/bin/env python3
"""C44 same-budget continuation of strict C43. No historical weights, holdout or REF labels in optimization or selection."""
import argparse, copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

LE=Path('code/scripts/learning'); AN=Path('results/analysis')
BASE=LE/'c32_svd_direct_and_b0_basis_v1.py'; PHYS=LE/'c32_b_physics_pilot_v1.py'; C34=LE/'c34_b_densified_atlas_v1.py'; C41=LE/'c41_b0_spatial_adapter_v1.py'
F=AN/'C41_B50_DIRECT_DEVELOPMENT_FREEZE_V1'; T41=Path('results/learning/global_pinn/C41_B0_SPATIAL_ADAPTER_V1/LINEAR'); E41=AN/'C41_B0_SPATIAL_ADAPTER_V1/LINEAR'; D41=E41.parent/'LINEAR_LAST_DIAGNOSTIC'
R=Path('assets/anchors/C34_B_PAIRED_RELEASE_V1/N050'); RELEASE=Path('assets/anchors/C42_B_STRICT_PAIRED_RELEASE_V1'); C33=Path('results/learning/global_pinn/C33_B_ENRICHED_ATLAS_V1/C2')
BUDGETS=(50,); SEEDS=(34567,)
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
            z=self.encode(M,alpha);u=torch.tanh(y).square();t=(y/self.y_extent).square();fs=[u,t,torch.exp(-y.square()/4),torch.exp(-y.square()/16)];fs.extend(torch.cos(k*torch.pi*y/self.y_extent) for k in (1,2,4,8));corr=self.spatial_adapter(torch.cat([z,*fs],dim=-1));g=torch.as_tensor(self.gauge_y,dtype=y.dtype,device=y.device);factor=(u-torch.tanh(g).square())*torch.exp(-y.square()/36)*(alpha/(.15 if expert==0 else .999)).square();return pr+factor*corr[...,0:1],pi+factor*corr[...,1:2]
    torch.manual_seed(seed+expert*100003)
    v=Local(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999)
    if adapter:
        v.spatial_adapter=torch.nn.Sequential(torch.nn.Linear(104,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh(),torch.nn.Linear(64,2));torch.nn.init.zeros_(v.spatial_adapter[-1].weight);torch.nn.init.zeros_(v.spatial_adapter[-1].bias)
    return v.to(device=device,dtype=torch.float64)

def tensors(d,r,device):
    T=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    ma,aa,cr,ci=[T(d[k].to_numpy()[:,None]) for k in ('Mach','alpha','cr_ref','ci_ref')];js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2];yy=T(a.Y[js][None,:,None]).expand(len(d),-1,-1).clone();rr=r[:,js];qq=a.fd(r)[:,js];w=T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*(abs(rr)>.02*np.max(abs(r),axis=1)[:,None]));return ma,aa,cr,ci,yy,torch.as_tensor(rr,device=device),torch.as_tensor(qq,device=device),w

def probe(v,ds,rr,tx,e,seed,phase,step,history,base):
    v0=copy.deepcopy(v).cpu().eval().requires_grad_(False)
    q=pd.DataFrame(a.evaluate(v0,ds,rr,np.ones(len(ds),bool),'B',seed,e))
    ax=a.T(ds[['Mach','alpha']].to_numpy()); ph=hp.diagnose(v0,a.T(tx)); pa=hp.diagnose(v0,ax)
    ar=max(pa[k]/max(base[0][k],1e-15) for k in KEYS);tr=max(ph[k]/max(base[1][k],1e-15) for k in KEYS)
    # Rank on paired training anchors and physics training coordinates only.
    # The historical comparison and all holdout checks are deferred to eval.
    row=dict(expert=e,phase=phase,step=step,local_n=len(q),owned_joint=int(q.loc[q.routed,'joint_pass_fd4'].sum()),joint=int(q.joint_pass_fd4.sum()),spectral=int(q.spectral_pass.sum()),modal=int(q.modal_pass_fd4.sum()),joint_ad=int(q.joint_pass_ad.sum()),p_rel_max=float(q.p_rel_fd4.max()),q_overlap_min=float(q.q_overlap_fd4.min()),ci_ratio_max=float((q.ci_abs/q.ci_tolerance).max()),complex_max=float(q.c_complex_rel.max()),anchor_ratio_self=ar,train_ratio_self=tr,anchor_ci_min=pa['ci_min'],train_ci_min=ph['ci_min'],**{'anchor_'+k:pa[k] for k in KEYS},**{'train_'+k:ph[k] for k in KEYS})
    history.append(row);print('C44_PROBE',row,flush=True)
    return row,p.clone(v0)

def modal_phase(v,ds,rr,tx,e,seed,device,steps,history,base,adapter):
    assert e==0
    T=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    ts=tensors(ds,rr,device);t=T(tx);ax=T(ds[['Mach','alpha']].to_numpy());rng=np.random.default_rng(20261201)
    # Fixed self-derived targets, never recomputed from historical weights or validation data.
    targets=tuple({k:max(float(q[k])*(.12 if k=='pde_max' else .75 if k=='pde_mean' else 1.5),1e-15) for k in KEYS} for q in base)
    def key(row):
        excess=max(row[scope+'_'+k]/target[k] for scope,target in zip(('anchor','train'),targets) for k in KEYS)
        peak=max(row[scope+'_pde_max']/target['pde_max'] for scope,target in zip(('anchor','train'),targets))
        return (row['owned_joint'],min(row['joint'],row['joint_ad']),row['spectral'],row['modal'],-max(0.,excess-1.),-peak,-row['p_rel_max'],row['q_overlap_min'])
    def enable():
        v.requires_grad_(False)
        (v.spatial_adapter if adapter else v.mode_head).requires_grad_(True)
    enable();params=[q for q in v.parameters() if q.requires_grad];opt=torch.optim.Adam(params,lr=1e-4 if adapter else 1e-5)
    order=rng.permutation(len(t));cursor=0;phase='ADAPTER' if adapter else 'TAIL'
    best,beststate=probe(v,ds,rr,tx,e,seed,phase,0,history,base)
    fixed={k:w.detach().cpu().clone() for k,w in v.state_dict().items() if not k.startswith('spatial_adapter.' if adapter else 'mode_head.')}
    for step in range(1,steps+1):
        if step==1 or (step-1)%100==0:
            v.requires_grad_(False);z=c41.point_residuals(v,t,hp);enable();hard=np.unique(np.r_[np.argsort(-z[:,0],kind='stable')[:32],np.argsort(-z[:,1],kind='stable')[:16]])
        if cursor>=len(order):order=rng.permutation(len(t));cursor=0
        ix=np.unique(np.r_[hard,order[cursor:cursor+32]]);cursor+=32
        for g in opt.param_groups:g['lr']=(1e-4 if adapter else 1e-5) if step<=steps//2 else (3e-5 if adapter else 3e-6)
        z=hp.supervised(v,*ts);modal=z['pressure']+z['derivative']+z['overlap'];pp,rb,_=hp.phys(v,t[ix],64);ap,ab,_=hp.phys(v,ax,64)
        phys=c41.constraint_loss(pp,rb,targets[1],margin=1.)+c41.constraint_loss(ap,ab,targets[0],margin=1.)
        loss=modal+(1. if step<=steps//2 else 3.)*phys
        assert torch.isfinite(loss).item();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True);opt.step()
        if step==1 or step%250==0 or step==steps:
            row,state=probe(v,ds,rr,tx,e,seed,phase,step,history,base)
            if key(row)>key(best):best,beststate=row,state
    v.load_state_dict(beststate,strict=True)
    assert all(torch.equal(v.state_dict()[k].detach().cpu(),w) for k,w in fixed.items())
    print('C44_MODAL_SELECTED',phase,best,flush=True)
    return best,targets

def spectral_refine(v,ds,rr,tx,seed,history,base,smoke,parent_state):
    from scipy.optimize import minimize,LinearConstraint
    import math
    c36=imp(LE/'c36_b1_hard_trust_v1.py','c43slsqp')
    v.cpu().eval().requires_grad_(False);ax=a.T(ds[['Mach','alpha']].to_numpy());tr=a.T(tx);target=a.T(ds[['cr_ref','ci_ref']].to_numpy())
    W0=c36.last_matrix(v);fixed=p.clone(v); norm=W0.square().sum().clamp_min(1e-15)
    Ha=c36.cache_fixed_mode(v,ax);Ht=c36.cache_fixed_mode(v,tr)
    def physical(raw):return torch.complex(1.+.3*raw[:,0],.05*torch.nn.functional.softplus(raw[:,1])+1e-10)
    ca=physical(Ha[-1]@W0.T);ct=physical(Ht[-1]@W0.T);fa,ra=c36.cached_residual(ca,ax,Ha);ft,rt=c36.cached_residual(ct,tr,Ht)
    direct=hp.diagnose(v,ax)
    for k,z in dict(pde_mean=fa.mean(),pde_max=fa.max(),robin_mean=ra.mean(),robin_max=ra.max()).items():assert np.isclose(float(z),direct[k],rtol=1e-6,atol=1e-12),k
    def key(row):
        feasible=(row['anchor_ratio_self']<=2. and row['train_ratio_self']<=2. and min(row['anchor_ci_min'],row['train_ci_min'])>=1e-9-1e-12)
        return (feasible,row['owned_joint'],min(row['joint'],row['joint_ad']),-max(row['ci_ratio_max'],row['complex_max']/.02),-row['complex_max'],-row['ci_ratio_max'],-max(row['anchor_ratio_self'],row['train_ratio_self']))
    v.load_state_dict(parent_state,strict=True)
    best,beststate=probe(v,ds,rr,tx,1,seed,'C43_PARENT',0,history,base)
    v.load_state_dict(fixed,strict=True)
    row,state=probe(v,ds,rr,tx,1,seed,'POLISH_SPECTRUM',0,history,base)
    if key(row)>key(best):best,beststate=row,state
    H=torch.cat([Ha[-1],Ht[-1]]);_,sing,Vh=torch.linalg.svd(H,full_matrices=False)
    tau=torch.minimum(torch.minimum(torch.full_like(target[:,1],.01),.1*target[:,1].abs().clamp_min(.05)),.002/ax[:,1]);sc=.02*torch.linalg.vector_norm(target,dim=1)
    for rank in ((4,) if smoke else (8,12,16,20,24)):
        k=min(rank,int((sing>sing[0]*1e-7).sum()));
        if k<2:continue
        V=Vh[:k].T*(math.sqrt(len(H))/sing[:k])[None,:];A=Ha[-1]@V;T=Ht[-1]@V;P=H@V
        # Structural positivity; impose the C36 floor on the raw softplus input.
        floor=math.log(math.expm1((1e-9-1e-10)/.05));C=np.zeros((len(H),2*k));C[:,k:]=.1*P.numpy();lower=floor-(H@W0.T)[:,1].numpy()
        if np.any(lower>0):print('C44_SLSQP_START_BELOW_FLOOR',flush=True);continue
        con=LinearConstraint(C,lower,np.full(len(H),np.inf))
        def trust(x):
            D=.1*a.T(x.reshape(2,k))@V.T;return float(.999-D.square().sum()/norm)
        def jac(x):
            D=.1*a.T(x.reshape(2,k))@V.T;return (-.2*(D@V)/norm).numpy().ravel()
        for weight in ((.1,) if smoke else (0.,.01,.03,.1)):
            def objective(x):
                z=torch.tensor(x,dtype=torch.float64,requires_grad=True).reshape(2,k);raw=Ha[-1]@W0.T+.1*A@z.T;c=physical(raw);err=torch.stack([c.real,c.imag],1)-target
                err2=(err[:,1]/tau).square()+err.square().sum(1)/sc.square();f,r=c36.cached_residual(physical(Ht[-1]@W0.T+.1*T@z.T),tr,Ht)
                loss=err2.mean()+.5*torch.logsumexp(8*err2,0)/8+weight*(f.mean()/ft.mean().clamp_min(1e-14)+.25*f.max()/ft.max().clamp_min(1e-14)+r.mean()/rt.mean().clamp_min(1e-14)+.25*r.max()/rt.max().clamp_min(1e-14))+.01*(.1*z@V.T).square().sum()/norm
                g=torch.autograd.grad(loss,z)[0];assert torch.isfinite(loss) and torch.isfinite(g).all();return float(loss.detach()),g.detach().numpy().ravel()
            try:res=minimize(objective,np.zeros(2*k),jac=True,method='SLSQP',constraints=[con,dict(type='ineq',fun=trust,jac=jac)],options=dict(maxiter=2 if smoke else 150,ftol=1e-9))
            except (RuntimeError,ValueError,AssertionError) as exc:print('C44_SLSQP_REJECT',rank,weight,repr(exc),flush=True);continue
            print('C44_SLSQP',rank,weight,res.success,res.message,flush=True)
            if not res.success or not np.isfinite(res.x).all() or trust(res.x)<-1e-7 or np.min(C@res.x-lower)<-1e-8:continue
            D=.1*a.T(res.x.reshape(2,k))@V.T
            for fraction in (1.,.5,.25):
                c36.put_matrix(v,W0+fraction*D);row,state=probe(v,ds,rr,tx,1,seed,f'SLSQP_R{rank}_W{weight}_F{fraction}',1,history,base)
                if key(row)>key(best):best,beststate=row,state
            c36.put_matrix(v,W0)
    v.load_state_dict(beststate,strict=True)
    prefix='spectral_head.net.'+str(len(v.spectral_head.net)-1)+'.'
    assert all(torch.equal(w,fixed[k]) for k,w in v.state_dict().items() if not k.startswith(prefix))
    return best

def train(args):
    d,r,xy,X,H=load_budget(args.N);device='cpu' if args.smoke else 'cuda';assert args.smoke or torch.cuda.is_available()
    root=Path('results/learning/global_pinn/C43_B_STRICT_RECOVERY_V1')/f'N{args.N:03d}_seed{args.seed}'
    b.verify(LE/'c43_b_strict_recovery_v1.py','e6365321457d3d1071b2249113df6f807920cdeefb4ae28a7419ee935a506776',checked)
    b.verify(LE/'c36_b1_hard_trust_v1.py','e14671b8565c9dbfab275cce0ab485ec088b571a0d1eb704a8297218016f7950',checked)
    mt=audit(root);assert mt['status']=='C43_TRAIN_COMPLETE' and mt['seed']==args.seed and mt['budget']==budget(args.N)
    assert mt['initialization']=='BOTH_EXPERTS_FROM_SCRATCH' and not mt['historical_weights_loaded'] and not mt['reference_test_labels_read'] and not mt['holdout_used_for_optimizer'] and mt['new_shooting']==0
    assert set().union(*(set(ids) for st in mt['stages'] for ids in st['phase_anchor_ids'].values()))==set(d.anchor_id)
    cp=torch.load(root/'CANDIDATE.pt',map_location='cpu',weights_only=False);assert cp['budget']==budget(args.N) and cp['seed']==args.seed and cp['atlas']=='C2'
    out=args.out;assert not out.exists();out.mkdir(parents=True)
    am=masks(xy);xm=masks(X);history=[];stages=[];models=[];steps=2 if args.smoke else 2000
    for e in (0,1):
        ds=d.loc[am[e]].reset_index(drop=True);rr=r[am[e]];tr=X[xm[e]&~H];ids=ds.anchor_id.astype(int).tolist();ax=a.T(ds[['Mach','alpha']].to_numpy());phases=copy.deepcopy(mt['stages'][e]['phase_anchor_ids'])
        v=model_new(e,args.seed,adapter=True);parent_state=cp['models'][f'expert_{e}'];v.load_state_dict(parent_state,strict=True);v.eval().requires_grad_(False)
        base=(hp.diagnose(v,ax),hp.diagnose(v,a.T(tr)))
        if e==0:
            # Starting B0 exactly equals POLISH, including a zero adapter in the C43 pilot.
            assert mt['stages'][0]['tail_selected']['step']==mt['stages'][0]['adapter_selected']['step']==0
            old=torch.load(root/'EXPERT_0_POLISH.pt',map_location='cpu',weights_only=False)
            assert all(torch.equal(parent_state[k],w) for k,w in old.items())
            v.to(device);phases['C44_TAIL']=ids;tb,targets=modal_phase(v,ds,rr,tr,e,args.seed,device,steps,history,base,False)
            phases['C44_ADAPTER']=ids;ab,_=modal_phase(v,ds,rr,tr,e,args.seed,device,steps,history,base,True)
            v.cpu().eval().requires_grad_(False)
            assert all(torch.equal(w,parent_state[k]) for k,w in v.state_dict().items() if not k.startswith(('mode_head.','spatial_adapter.')))
            st=dict(expert=e,phase_anchor_ids=phases,tail_selected=tb,adapter_selected=ab,self_targets=targets,spectrum_frozen=True)
        else:
            old=torch.load(root/'EXPERT_1_POLISH.pt',map_location='cpu',weights_only=False)
            # Restore only last spectral affine layer; all other C43 weights (including adapter) stay fixed.
            prefix='spectral_head.net.'+str(len(v.spectral_head.net)-1)+'.'
            assert all(torch.equal(parent_state[k],w) for k,w in old.items() if k.startswith('spectral_head.') and not k.startswith(prefix))
            state=p.clone(v)
            for k,w in old.items():
                if k.startswith(prefix):state[k]=w
            v.load_state_dict(state,strict=True);phases['C44_SLSQP']=ids
            sb=spectral_refine(v,ds,rr,tr,args.seed,history,base,args.smoke,parent_state)
            assert all(torch.equal(w,parent_state[k]) for k,w in v.state_dict().items() if not k.startswith(prefix))
            st=dict(expert=e,phase_anchor_ids=phases,spectral_selected=sb,mode_frozen=True)
        models.append(v);stages.append(st)
    assert set().union(*(set(ids) for st in stages for ids in st['phase_anchor_ids'].values()))==set(d.anchor_id)
    df=pd.DataFrame([row for e,v in enumerate(models) for row in a.evaluate(v,d,r,am[e],'B',args.seed,e)]);routed=df[df.routed];assert len(routed)==args.N and routed.anchor_id.nunique()==args.N
    b.save(out/'HISTORY.csv',pd.DataFrame(history));b.save(out/'LOCAL_FINAL.csv',df);b.save(out/'ROUTED_FINAL.csv',routed)
    with (out/'CANDIDATE.pt').open('xb') as f:torch.save(dict(branch='B',atlas='C2',seed=args.seed,budget=budget(args.N),models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),f)
    for k,h in checked.items():assert b.sha(k)==h,k
    b.write(out/'MANIFEST.json',dict(status='C44_SMOKE_COMPLETE' if args.smoke else 'C44_TRAIN_COMPLETE',budget=budget(args.N),seed=args.seed,initialization='BOTH_EXPERTS_FROM_SCRATCH',continuation_parent=str(root),continuation_same_budget=True,checkpoint_selection='PAIRED_TRAIN_ANCHORS_AND_TRAIN_PHYSICS_ONLY',stages=stages,routed_joint_fd4=int(routed.joint_pass_fd4.sum()),reference_test_labels_read=False,historical_weights_loaded=False,holdout_used_for_optimizer=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:b.sha(v) for v in sorted(out.iterdir())}));print('C44_TRAIN_COMPLETE',args.N,args.seed,flush=True)

def evaluate(args):
    d0,r0,ax,X,H=load_budget(args.N);mt=audit(args.train_dir);seed=args.seed
    assert mt['status']=='C44_TRAIN_COMPLETE' and mt['seed']==seed and mt['budget']==budget(args.N) and not mt['historical_weights_loaded'] and not mt['reference_test_labels_read'] and not mt['holdout_used_for_optimizer']
    cp=torch.load(args.train_dir/'CANDIDATE.pt',map_location='cpu',weights_only=False);assert cp['budget']==budget(args.N) and cp['seed']==seed
    models=[model_new(e,seed,adapter=True) for e in (0,1)]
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
    write(out/'MANIFEST.json',dict(status='C44_EVAL_COMPLETE',budget=budget(args.N),seed=seed,summary=summary,optimizer_steps=0,new_shooting=0,checkpoint_selection_after_eval=False,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,historical_physics_comparison='POST_TRAINING_ONLY',source_sha256=checked,artifacts_sha256={v.name:sha(v) for v in sorted(out.iterdir())}));print(pd.DataFrame([summary]).to_string(index=False),flush=True);print(ph.to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['preflight','train','eval'],required=True);ap.add_argument('--N',type=int,choices=BUDGETS);ap.add_argument('--seed',type=int,choices=SEEDS);ap.add_argument('--out',type=Path);ap.add_argument('--train-dir',type=Path);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert Path.cwd().name=='Part_III';init()
    if args.mode=='preflight':
        assert args.N is not None;d,r,x,X,H=load_budget(args.N);_,ref,_=inputs_ref();assert disjoint(x,ref);print('C44_PREFLIGHT_PASS',args.N,[int(v.sum()) for v in masks(x)])
    elif args.mode=='train':assert args.N and args.seed and args.out;train(args)
    else:assert args.N and args.seed and args.out and args.train_dir;evaluate(args)

if __name__=='__main__':main()
