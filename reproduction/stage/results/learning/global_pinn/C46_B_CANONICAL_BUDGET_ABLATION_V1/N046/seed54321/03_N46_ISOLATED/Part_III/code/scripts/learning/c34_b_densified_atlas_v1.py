#!/usr/bin/env python3
"""C34 B46/B50 C2 enrichment, same C33 algorithm and frozen physics split; paired labels only.
Training and reference scoring are separate processes. Exploratory warm starts, not strict ancestry certification.
"""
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
N=46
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

def normalized_step(model,opt,terms,coeff):
    # Unit-gradient groups, no arbitrary 1e4 coefficient ceiling.
    params=[v for v in model.parameters() if v.requires_grad]; accum=[torch.zeros_like(v) for v in params]; norms={}
    for k,v in terms.items():
        if not torch.isfinite(v):raise RuntimeError('nonfinite objective '+k)
        gs=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True)
        norm=torch.sqrt(sum((z.detach().square().sum() for z in gs if z is not None),torch.zeros((),dtype=params[0].dtype,device=params[0].device)))
        val=float(norm); norms[k]=val
        if not np.isfinite(val):raise RuntimeError('nonfinite gradient '+k)
        if val<=1e-12:continue
        for i,z in enumerate(gs):
            if z is not None:accum[i].add_(z.detach(),alpha=coeff[k]/val)
    opt.zero_grad(set_to_none=True)
    for v,z in zip(params,accum):v.grad=z
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    return norms

def train_phys(model,xy,rng,ny=48):
    from code.models.global_kh_pinn import multiplied_pressure_residual,asymptotic_robin_residual
    ma,aa=xy[:,0:1],xy[:,1:2]
    # Resample y within equal-width strata; same seeded schedule across comparable charts.
    yy=15*(np.arange(ny)[None,:]+rng.random((len(xy),ny)))/ny
    y=torch.as_tensor(yy[:,:,None],dtype=xy.dtype,device=xy.device).requires_grad_(True)
    mm=ma[:,None,:].expand_as(y); al=aa[:,None,:].expand_as(y)
    rr,ii=multiplied_pressure_residual(M=mm,alpha=al,y=y,**model(mm,al,y)); pp=(rr.square()+ii.square()).reshape(len(xy),-1).mean(1)
    yb=torch.full_like(ma,15.).requires_grad_(True);rr,ii=asymptotic_robin_residual(M=ma,alpha=aa,y=yb,**model(ma,aa,yb)); rb=(rr.square()+ii.square()).reshape(-1)
    _,ci=model.eigenvalue(ma,aa); return pp,rb,ci.reshape(-1)

def local_eval(model,d,r,mask,atlas,e):
    df=pd.DataFrame(a.evaluate(model,d,r,mask,'B',seed,e)); df['routed']=owner(df[['Mach','alpha']].to_numpy(),atlas)==e; return df

def fit_chart(model,hist,sv,d,r,mask,train,hold,atlas,e,steps,history):
    ids=np.flatnonzero(mask); ds=d.iloc[ids]; ma=a.T(ds.Mach.to_numpy()[:,None]); aa=a.T(ds.alpha.to_numpy()[:,None]); cr=a.T(ds.cr_ref.to_numpy()[:,None]); ci=a.T(ds.ci_ref.to_numpy()[:,None])
    js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2]; yy=a.T(a.Y[js][None,:,None]).expand(len(ids),-1,-1).clone()
    rr=r[ids][:,js]; qq=a.fd(r[ids])[:,js]; w=a.T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*(abs(rr)>.02*np.max(abs(r[ids]),axis=1)[:,None])); rr=torch.tensor(rr);qq=torch.tensor(qq)
    basea=p.physics_diagnostic(a,hist,d,mask); baseh=hphys.diagnose(hist,hold); best=None; beststate=None; unguarded=None; unguardedstate=None
    def measure(phase,step):
        nonlocal best,beststate,unguarded,unguardedstate
        model.requires_grad_(False); df=local_eval(model,d,r,mask,atlas,e); da=p.physics_diagnostic(a,model,d,mask); dh=hphys.diagnose(model,hold)
        ar,ag=b.guard(da,basea); hr,hg=b.guard(dh,baseh); pos=dh['positive_count']==dh['n']; routed=df[df.routed]
        row=dict(expert=e,phase=phase,step=step,n=len(df),owned_n=len(routed),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_fd4.sum()),joint=int(df.joint_pass_fd4.sum()),joint_ad=int(df.joint_pass_ad.sum()),owned_joint=int(routed.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),complex_max=float(df.c_complex_rel.max()),q_overlap_min=float(df.q_overlap_ad.min()),anchor_ratio_max=ar,holdout_ratio_max=hr,holdout_positive_count=dh['positive_count'],holdout_n=dh['n'],guard=bool(ag and hg and pos),**{'holdout_'+k:dh[k] for k in KEYS})
        def rank(v):return (v['owned_joint'],min(v['joint'],v['joint_ad']),v['spectral'],v['modal'],-max(v['ci_ratio_max'],v['complex_max']/.02),-v['holdout_ratio_max'])
        if row['guard'] and (best is None or rank(row)>rank(best)):best=row;beststate=p.clone(model)
        if unguarded is None or rank(row)>rank(unguarded):unguarded=row;unguardedstate=p.clone(model)
        history.append(row); print('C33_B_CHART',atlas,row,flush=True);model.requires_grad_(True)
    model.load_state_dict(hist.state_dict());measure('historical',0)
    model.load_state_dict(sv.state_dict());measure('svd_start',0)
    # Start from historical, not from already infeasible SVD; SVD remains an independently measured fallback candidate.
    model.load_state_dict(hist.state_dict());model.requires_grad_(True)
    rng=np.random.default_rng(20261201+e);opt=torch.optim.Adam(model.parameters(),lr=3e-6)
    coeff=dict(spectral=1.,modal=1.,pde=1.,robin=1.,positive=1.)
    order=rng.permutation(len(train)); cursor=0; visited=set(); norms=None
    for step in range(1,steps+1):
        if cursor>=len(order):order=rng.permutation(len(train));cursor=0
        ix=order[cursor:cursor+32];cursor+=32;visited.update(map(int,ix))
        z=hphys.supervised(model,ma,aa,cr,ci,yy,rr,qq,w);pp,rb,cip=train_phys(model,train[ix],rng)
        terms=dict(spectral=z['spectral']+z['positive_anchor'],modal=z['pressure']+z['derivative']+z['overlap'],pde=hphys.aggregate(pp),robin=hphys.aggregate(rb),positive=hphys.aggregate(torch.relu((1e-8-cip)/.005).square()))
        norms=normalized_step(model,opt,terms,coeff)
        if step==1 or step%100==0 or step==steps:
            print('C33_GRADIENT_NORMS',atlas,e,step,norms,flush=True)
            measure('adam',step)
        if step==steps//2:
            for group in opt.param_groups:group['lr']=1e-6
    b.need(len(visited)==len(train),'not all training coordinates visited')
    # No feasible candidate: preserve historical weights and explicitly mark failure, do not label it admissible.
    if beststate is None:
        best=next(v for v in history if v['expert']==e and v['phase']=='historical')
        beststate=p.clone(hist)
    model.load_state_dict(beststate);model.requires_grad_(False)
    return dict(expert=e,selected=best,best_unguarded=unguarded,training_coordinates=len(train),visited_coordinates=len(visited),heldout_coordinates=len(hold),baseline_anchor=basea,baseline_holdout=baseh,gradient_group_weights=coeff),unguardedstate

def train(out,atlas,steps):
    d,r,ax=setup(atlas);X,old=coordinates();held=split(X,ax);am=masks(ax,atlas);xm=masks(X,atlas);ao=owner(ax,atlas);xo=owner(X,atlas)
    b.need([int(v.sum()) for v in am]==({46:[25,28],50:[29,30]}[N]),'local anchor counts')
    for e in range(len(am)):
        b.need(np.all(am[e][ao==e]) and np.all(xm[e][xo==e]) and (xm[e]&held).any(),'coverage')
    b.need(not out.exists() and steps>=200 and steps%100==0,'output/steps');out.mkdir(parents=True,exist_ok=False)
    a.save(out/'PHYSICS_SPLIT.csv',pd.DataFrame(dict(Mach=X[:,0],alpha=X[:,1],holdout=held,previous=[k in old for k in map(tuple,np.round(X,12))])))
    a.save(out/'ANCHOR_ASSIGNMENT.csv',pd.DataFrame(dict(anchor_id=d.anchor_id,Mach=ax[:,0],alpha=ax[:,1],owner=ao,**{f'local_{e}':v for e,v in enumerate(am)})))
    a.save(out/'PHYSICS_ASSIGNMENT.csv',pd.DataFrame(dict(Mach=X[:,0],alpha=X[:,1],owner=xo,**{f'local_{e}':v for e,v in enumerate(xm)})))
    models=copy.deepcopy(original);history=[];stages=[];ung={}
    for e,model in enumerate(models):
        st,us=fit_chart(model,original[e],svd[e],d,r,am[e],a.T(X[xm[e]&~held]),a.T(X[xm[e]&held]),atlas,e,steps,history);stages.append(st);ung[f'expert_{e}']=us
    df=pd.concat([local_eval(v,d,r,am[e],atlas,e) for e,v in enumerate(models)],ignore_index=True);routed=df[df.routed];b.need(len(routed)==N and routed.anchor_id.nunique()==N,'routed paired anchors')
    for path,digest in checked.items():b.need(b.sha(path)==digest,'input modified '+path)
    a.save(out/'HISTORY.csv',pd.DataFrame(history));a.save(out/'LOCAL_FINAL.csv',df);a.save(out/'ROUTED_FINAL.csv',routed)
    for name,states in [('CANDIDATE.pt',{f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),('UNGUARDED_DIAGNOSTIC.pt',ung)]:
        with (out/name).open('xb') as f:torch.save(dict(atlas=atlas,branch='B',seed=seed,budget=BUDGET,models=states),f)
    result=dict(status='C34_B_DENSIFIED_ATLAS_COMPLETE',atlas=atlas,seed=seed,budget=BUDGET,steps_per_expert=steps,initialization='HISTORICAL_C2_WARM_START',n_experts=len(models),n_unique_physics=len(X),n_physics_holdout=int(held.sum()),stages=stages,routed_joint_fd4=int(routed.joint_pass_fd4.sum()),routed_joint_ad=int(routed.joint_pass_ad.sum()),all_physics_guards=all(z['selected']['guard'] for z in stages),reference_test_labels_read=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:b.sha(v) for v in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result);print('C34_B_DENSIFIED_ATLAS_COMPLETE',atlas,N,result['routed_joint_fd4'],result['all_physics_guards'],flush=True)

def direct_eval(out,atlas,train_dir):
    d0,r0,ax=setup(atlas); mt=b.read(train_dir/'MANIFEST.json')
    b.need(mt['status']=='C34_B_DENSIFIED_ATLAS_COMPLETE' and mt['atlas']==atlas and mt['budget']==BUDGET and mt['reference_test_labels_read'] is False and mt['new_shooting']==0,'training manifest')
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
    manifest=dict(status='C34_B_DENSIFIED_EVAL_COMPLETE',atlas=atlas,candidate=str(train_dir),training_guard=mt['all_physics_guards'],budget=BUDGET,summary=summary,physics_scope='every tenth FIX1 coordinate, routed expert, historical relative diagnostics; not certification',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,reference_labels_for_training=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print(pd.DataFrame([summary]).to_string(index=False),flush=True); print(pd.DataFrame(phys).to_string(index=False),flush=True); print('C34_B_DENSIFIED_EVAL_COMPLETE',atlas,summary['joint'],flush=True)


def main():
    global N,BUDGET
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['train','eval','preflight'],required=True);ap.add_argument('--atlas',choices=['C2'],required=True);ap.add_argument('--out',type=Path);ap.add_argument('--train-dir',type=Path);ap.add_argument('--steps',type=int,default=800);ap.add_argument('--N',type=int,choices=[46,50],required=True);args=ap.parse_args()
    N=args.N; BUDGET=dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(34567)
    if args.mode=='preflight':
        d,r,ax=setup(args.atlas);X,old=coordinates();held=split(X,ax);am=masks(ax,args.atlas);xm=masks(X,args.atlas)
        for e in range(len(am)):
            print('C33_PREFLIGHT',args.atlas,e,'ANCHORS',int(am[e].sum()),'TRAIN',int((xm[e]&~held).sum()),'HOLD',int((xm[e]&held).sum()),flush=True)
        print('C34_B_PREFLIGHT_PASS',args.atlas,N,flush=True)
    else:
        assert args.out is not None and not args.out.exists()
        if args.mode=='train':train(args.out,args.atlas,args.steps)
        else:
            assert args.train_dir is not None
            direct_eval(args.out,args.atlas,args.train_dir)

if __name__=='__main__':main()
