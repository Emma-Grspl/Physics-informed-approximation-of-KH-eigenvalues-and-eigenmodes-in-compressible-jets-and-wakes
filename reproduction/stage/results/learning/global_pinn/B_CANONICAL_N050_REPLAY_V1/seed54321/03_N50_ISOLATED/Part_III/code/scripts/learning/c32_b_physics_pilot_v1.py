#!/usr/bin/env python3
"""C32 B42 physics pilot: raw vs alpha-weighted. No REF labels or new classical solves."""
import argparse, importlib.util, sys, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
BASE=Path('code/scripts/learning/c32_svd_direct_and_b0_basis_v1.py')
BASE_SHA='35a9897529e97a00c58b32a235ac6a23fc3f2868f397d470b385642826972e3d'

def load(path):
    spec=importlib.util.spec_from_file_location('c32_base',path); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b); return b

def phys(model,xy,ny=48):
    from code.models.global_kh_pinn import multiplied_pressure_residual,asymptotic_robin_residual
    m,a=xy[:,0:1],xy[:,1:2]
    y=torch.linspace(0,15,ny,dtype=xy.dtype,device=xy.device).view(1,-1,1).expand(len(xy),-1,-1).clone().requires_grad_(True)
    mm=m[:,None,:].expand_as(y); aa=a[:,None,:].expand_as(y)
    r,i=multiplied_pressure_residual(M=mm,alpha=aa,y=y,**model(mm,aa,y))
    pde=(r.square()+i.square()).reshape(len(xy),-1).mean(1)
    yb=torch.full_like(m,15.).requires_grad_(True)
    r,i=asymptotic_robin_residual(M=m,alpha=a,y=yb,**model(m,a,yb))
    robin=(r.square()+i.square()).reshape(-1)
    _,ci=model.eigenvalue(m,a)
    return pde,robin,ci.reshape(-1)

def weights(xy,arm):
    a=xy[:,1]
    return torch.ones_like(a) if arm=='RAW' else (.03/a).clamp(1.,10.).square()

def aggregate(v): return v.mean()+.25*v.max()

def diagnose(model,xy,arm='RAW'):
    model.requires_grad_(False)
    pieces=[]
    for x in xy.split(24):
        with torch.enable_grad(): pp,rr,ci=phys(model,x,64)
        pieces.append(torch.stack([pp,rr,ci]).detach().cpu().numpy().T)
    v=np.concatenate(pieces); assert np.isfinite(v).all()
    w=weights(xy,arm).detach().cpu().numpy()
    return dict(pde_mean=float(v[:,0].mean()),pde_max=float(v[:,0].max()),robin_mean=float(v[:,1].mean()),robin_max=float(v[:,1].max()),weighted_pde_mean=float(np.mean(w*v[:,0])),weighted_robin_mean=float(np.mean(w*v[:,1])),positive_count=int((v[:,2]>0).sum()),ci_min=float(v[:,2].min()),n=len(v))

def supervised(model,ma,aa,cr,ci,yy,r,q,w):
    rr,ii=model.eigenvalue(ma,aa)
    tau=torch.minimum(torch.minimum(torch.full_like(ci,.01),.1*ci.abs().clamp_min(.05)),.002/aa)
    u=((ii-ci)/tau).square(); v=((rr-cr).square()+(ii-ci).square())/(.02**2*(cr.square()+ci.square()).clamp_min(1e-24))
    # Positivity margin normalized by tau, not tiny near-neutral ci_ref.
    pos=torch.relu((torch.minimum(.25*ci,torch.full_like(ci,1e-4))-ii)/tau).square()
    y=yy.detach().requires_grad_(True); pr,pi=model.mode(ma[:,None,:].expand_as(y),aa[:,None,:].expand_as(y),y)
    qr=torch.autograd.grad(pr.sum(),y,create_graph=True,retain_graph=True)[0]; qi=torch.autograd.grad(pi.sum(),y,create_graph=True,retain_graph=True)[0]
    p=torch.complex(pr.squeeze(-1),pi.squeeze(-1))*w; z=torch.complex(qr.squeeze(-1),qi.squeeze(-1))*w
    r=r*w; q=q*w; sq=lambda v:v.abs().square().sum(1)
    align=(p.conj()*r).sum(1)/sq(p).clamp_min(1e-30)
    ep=sq(align[:,None]*p-r)/sq(r).clamp_min(1e-30); eq=sq(align[:,None]*z-q)/sq(q).clamp_min(1e-30)
    ov=(z.conj()*q).sum(1).abs().square()/(sq(z)*sq(q)).clamp_min(1e-60)
    return {'spectral':aggregate(u+v),'positive_anchor':aggregate(pos),'pressure':aggregate(ep/.05**2),'derivative':aggregate(eq),'overlap':aggregate(1-ov.clamp(0,1))}

def run(a,p,model,historical,d,ref,mask,train,hold,arm,e,seed,steps,history):
    ids=np.flatnonzero(mask); ds=d.iloc[ids]; ma=a.T(ds.Mach.to_numpy()[:,None]); aa=a.T(ds.alpha.to_numpy()[:,None]); cr=a.T(ds.cr_ref.to_numpy()[:,None]); ci=a.T(ds.ci_ref.to_numpy()[:,None])
    js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2]
    yy=a.T(a.Y[js][None,:,None]).expand(len(ids),-1,-1).clone(); r=ref[ids][:,js]; q=a.fd(ref[ids])[:,js]
    sel=abs(r)>.02*np.max(abs(ref[ids]),axis=1)[:,None]; w=a.T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*sel)
    r=torch.tensor(r); q=torch.tensor(q); start=p.clone(model); hist=p.clone(historical)
    guardkeys=('pde_mean','pde_max','robin_mean','robin_max')
    base_a=p.physics_diagnostic(a,historical,d,mask); base_h=diagnose(historical,hold,arm)
    best=None; beststate=None
    def measure(phase,step):
        nonlocal best,beststate
        model.requires_grad_(False); df=pd.DataFrame(a.evaluate(model,d,ref,mask,'B',seed,e)); pa=p.physics_diagnostic(a,model,d,mask); ph=diagnose(model,hold,arm)
        ar=max(pa[k]/max(base_a[k],1e-15) for k in guardkeys); hr=max(ph[k]/max(base_h[k],1e-15) for k in guardkeys)
        guard=all(pa[k]<=2*base_a[k]+1e-12 and ph[k]<=2*base_h[k]+1e-12 for k in guardkeys)
        row=dict(expert=e,arm=arm,phase=phase,step=step,n=len(df),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_ad.sum()),joint=int(df.joint_pass_ad.sum()),joint_fd4=int(df.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),complex_max=float(df.c_complex_rel.max()),q_overlap_min=float(df.q_overlap_ad.min()),p_rel_max=float(df.p_rel_ad.max()),anchor_ratio_max=ar,holdout_ratio_max=hr,guard=bool(guard),**{'holdout_'+k:v for k,v in ph.items()})
        def rank(z):return (min(z['joint'],z['joint_fd4']),z['spectral'],z['modal'],z['holdout_positive_count'],-max(z['ci_ratio_max'],z['complex_max']/.02),-z['holdout_ratio_max'])
        if guard and (best is None or rank(row)>rank(best)):best=row; beststate=p.clone(model)
        history.append(row); print('C32_PHYSICS_BLOCK',row,flush=True); model.requires_grad_(True); return row
    model.load_state_dict(hist,strict=True); measure('historical',0)
    model.load_state_dict(start,strict=True); measure('svd_start',0)
    params=list(model.parameters())
    def terms(x):
        z=supervised(model,ma,aa,cr,ci,yy,r,q,w); pp,rr,ii=phys(model,x); ww=weights(x,arm)
        z.update(pde=aggregate(ww*pp),robin=aggregate(ww*rr),positive_physics=aggregate(torch.relu((1e-8-ii)/.005).square()))
        return z
    # Fixed gradient preconditioning computed solely on training coordinates.
    rng=np.random.default_rng(20261130+e); ix=rng.choice(len(train),48,replace=False)
    z=terms(train[ix]); norms={}
    for k,v in z.items():
        gs=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True)
        norms[k]=float(torch.sqrt(sum((g.square().sum() for g in gs if g is not None),torch.zeros((),dtype=torch.float64))).detach())
    assert all(np.isfinite(list(norms.values())))
    refnorm=max(norms['spectral'],1e-6)
    scales={k:float(np.clip(refnorm/max(v,1e-8),1e-4,1e4)) for k,v in norms.items()}
    # A zero initial positivity gradient must not cause a huge future weight.
    scales['positive_anchor']=1.; scales['positive_physics']=1.
    coeff={'spectral':1.,'positive_anchor':1.,'pressure':.5,'derivative':.5,'overlap':.5,'pde':.5,'robin':.5,'positive_physics':1.}
    print('C32_GRADIENT_PRECONDITION',e,norms,scales,flush=True)
    opt=torch.optim.Adam(params,lr=1e-5)
    # Cycle through every training coordinate, rather than repeatedly drawing with replacement.
    order=rng.permutation(len(train)); cursor=0; used=set()
    for step in range(1,steps+1):
        if cursor>=len(order):order=rng.permutation(len(train));cursor=0
        ix=order[cursor:cursor+48];cursor+=48;used.update(map(int,ix))
        opt.zero_grad(set_to_none=True); z=terms(train[ix]); loss=sum(coeff[k]*scales[k]*v for k,v in z.items()); a.need(torch.isfinite(loss).item(),'nonfinite loss'); loss.backward();torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True);opt.step()
        if step%100==0 or step==steps:measure('adam',step)
    a.need(len(used)==len(train),'training bank not fully traversed')
    a.need(beststate is not None,'no guarded candidate');model.load_state_dict(beststate,strict=True);model.requires_grad_(False)
    return dict(expert=e,selected=best,gradient_norms=norms,gradient_scales=scales,weights=coeff,training_coordinates=len(train),visited_coordinates=len(used),heldout_coordinates=len(hold),original_anchor_physics=base_a,original_holdout_physics=base_h)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['RAW','ALPHA_WEIGHTED'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--steps',type=int,default=600);args=ap.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(34567)
    b=load(BASE);b.need(b.sha(BASE)==BASE_SHA,'base SHA');b.need(not args.out.exists() and args.steps>=100,'output/steps')
    a,p,s,m,seed,original,models,checked,parent=b.initialize('B','basis');checked[str(BASE)]=BASE_SHA
    d,ref,masks=a.load_inputs(m,checked,{})['B']
    apath=a.ATLAS/'ATLAS_PARTITION.npz';b.verify(apath,m['source_sha256'][str(apath)],checked)
    with np.load(apath,allow_pickle=False) as z: X=z['physics_xy'].copy(); xm=[z[f'physics_mask_{e}'].copy() for e in (0,1)]
    b.need(X.shape==(4201,2) and np.isfinite(X).all() and (X[:,1]>0).all() and len(np.unique(X,axis=0))==4201,'physics bank');b.need([int(v.sum()) for v in xm]==[3390,2800] and np.all(xm[0]|xm[1]) and (xm[0]&xm[1]).sum()==1989,'physics masks')
    # Split globally so shared physics points cannot leak across experts' splits.
    # Explicitly exclude paired anchor coordinates from held-out physics.
    ax=d[['Mach','alpha']].to_numpy(); isanchor=np.any(np.all(np.isclose(X[:,None,:],ax[None,:,:],rtol=0,atol=1e-12),axis=2),axis=1)
    avail=np.flatnonzero(~isanchor);rng=np.random.default_rng(20261130); held=np.zeros(len(X),dtype=bool);held[rng.choice(avail,len(avail)//5,replace=False)]=True
    # No labels read for these coordinates; held-out physics is for model selection, not blind test.
    args.out.mkdir(parents=True,exist_ok=False);history=[];stages=[]
    a.save(args.out/'PHYSICS_SPLIT.csv',pd.DataFrame(dict(Mach=X[:,0],alpha=X[:,1],expert0=xm[0],expert1=xm[1],holdout=held)))
    for e in (0,1):
        train=a.T(X[xm[e]&~held]);hold=a.T(X[xm[e]&held]);b.need(len(train)>48 and len(hold)>0,'split')
        stages.append(run(a,p,models[e],original[e],d,ref,masks[e],train,hold,args.arm,e,seed,args.steps,history))
    df=pd.DataFrame([r for e,v in enumerate(models) for r in a.evaluate(v,d,ref,masks[e],'B',seed,e)]);routed=df[df.routed];b.need(len(routed)==42,'routing')
    for k,h in checked.items():b.need(b.sha(k)==h,'changed input '+k)
    out=args.out;a.save(out/'HISTORY.csv',pd.DataFrame(history));a.save(out/'LOCAL_FINAL.csv',df);a.save(out/'ROUTED_FINAL.csv',routed)
    with (out/'PHYSICS_PILOT_CANDIDATE.pt').open('xb') as f:torch.save(dict(status='PHYSICS_PILOT_NOT_RELEASE',branch='B',seed=seed,budget=42,arm=args.arm,models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)},parent_sha256=checked[str(parent/'SVD_PILOT_CANDIDATE.pt')]),f)
    result=dict(status='C32_B_PHYSICS_PILOT_COMPLETE',arm=args.arm,seed=seed,budget=m['budget'],stages=stages,routed_joint_ad=int(routed.joint_pass_ad.sum()),routed_joint_fd4=int(routed.joint_pass_fd4.sum()),reference_test_labels_read=False,new_shooting=0,steps_per_expert=args.steps,all_physics_guards=all(st['selected']['guard'] for st in stages),source_sha256=checked,script_sha256=b.sha(__file__),artifacts_sha256={v.name:b.sha(v) for v in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result);print('C32_B_PHYSICS_PILOT_COMPLETE',args.arm,result['routed_joint_fd4'],flush=True);print('NO_REF2000_LABELS NO_NEW_SHOOTING NO_FROZEN_FILES_MODIFIED')
if __name__=='__main__':main()
