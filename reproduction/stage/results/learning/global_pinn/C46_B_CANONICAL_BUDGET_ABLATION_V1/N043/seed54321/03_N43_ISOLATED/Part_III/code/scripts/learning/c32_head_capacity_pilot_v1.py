#!/usr/bin/env python3
"""Anchor-only warm-start capacity pilot, not a final PINN training campaign."""
import argparse, copy, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

AUDIT_SHA='22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820'

def load_audit(path):
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest()!=AUDIT_SHA: raise RuntimeError('audit source SHA mismatch')
    spec=importlib.util.spec_from_file_location('c32_verified_audit',path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def clone(model): return {k:v.detach().clone() for k,v in model.state_dict().items()}
def sq(x): return x.abs().square().sum(dim=-1)

def spectral_loss(model,ma,aa,cr,ci):
    rr,ii=model.eigenvalue(ma,aa)
    tau=torch.minimum(torch.minimum(torch.full_like(ci,.01),.1*ci.abs().clamp_min(.05)),.002/aa)
    u=(ii-ci)/tau; v=((rr-cr).square()+(ii-ci).square())/(.02**2*(cr.square()+ci.square()).clamp_min(1e-24))
    # Smooth mean plus worst-anchor term. Positivity margin is an optimization aid, not a new evaluation threshold.
    z=u.square()+v+torch.relu((1e-10-ii)/tau).square()*10
    return z.mean()+.25*z.max()

def modal_loss(model,ma,aa,y,ref,qref,mask):
    y=y.detach().requires_grad_(True)
    pr,pi=model.mode(ma,aa,y)
    qr=torch.autograd.grad(pr.sum(),y,create_graph=True,retain_graph=True)[0]
    qi=torch.autograd.grad(pi.sum(),y,create_graph=True,retain_graph=True)[0]
    p=torch.complex(pr.squeeze(-1),pi.squeeze(-1)); q=torch.complex(qr.squeeze(-1),qi.squeeze(-1))
    p=p*mask; q=q*mask; ref=ref*mask; qref=qref*mask
    align=(p.conj()*ref).sum(-1)/sq(p).clamp_min(1e-30)
    ep=sq(align[:,None]*p-ref)/sq(ref).clamp_min(1e-30)
    eq=sq(align[:,None]*q-qref)/sq(qref).clamp_min(1e-30)
    overlap=(q.conj()*qref).sum(-1).abs().square()/(sq(q)*sq(qref)).clamp_min(1e-60)
    z=ep/.05**2+eq+1-overlap.clamp(0,1)
    return z.mean()+.25*z.max()

def setup(m,branch,seed):
    from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
    from code.models.global_kh_pinn import GlobalKHPINN
    rec=m['models'][branch][str(seed)]; ck=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False)
    if branch=='A':
        assert ck['model_class']=='GlobalKHPINNACoreFactorSpectralV1' and ck['budget']==42
        models=[GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).double()]
        models[0].load_state_dict(ck['model'],strict=True)
    else:
        assert ck['branch']=='B' and ck['budget']==42 and ck['n_experts']==2 and ck['spectral_anchors']==ck['modal_anchors']==42 and ck['spectral_only_anchors']==0
        assert ck['config']==dict(M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999)
        models=[GlobalKHPINN(branch='B',**ck['config']).double() for _ in range(2)]
        for e,model in enumerate(models): model.load_state_dict(ck['models'][f'expert_{e}'],strict=True)
    return models

def physics_diagnostic(a,model,d,mask):
    from code.models.global_kh_pinn import multiplied_pressure_residual, asymptotic_robin_residual
    vals=[]
    for i in np.flatnonzero(mask):
        r=d.iloc[i]; y=a.T(np.linspace(0,15,64)[:,None]).requires_grad_(True); ma=torch.full_like(y,float(r.Mach)); aa=torch.full_like(y,float(r.alpha))
        rr,ri=multiplied_pressure_residual(M=ma,alpha=aa,y=y,**model(ma,aa,y)); pde=float((rr.square()+ri.square()).mean().detach())
        y=a.T([[15.]]).requires_grad_(True); ma=torch.full_like(y,float(r.Mach)); aa=torch.full_like(y,float(r.alpha))
        rr,ri=asymptotic_robin_residual(M=ma,alpha=aa,y=y,**model(ma,aa,y)); robin=float((rr.square()+ri.square()).mean().detach())
        vals.append((pde,robin))
    v=np.asarray(vals); a.need(np.isfinite(v).all(),'physics diagnostic nonfinite'); return dict(pde_mean=float(v[:,0].mean()),pde_max=float(v[:,0].max()),robin_mean=float(v[:,1].mean()),robin_max=float(v[:,1].max()))

def pilot(a,model,d,ref,mask,b,seed,e,stage,blocks,history,pointwise):
    model.eval().requires_grad_(False); orig=clone(model)
    prefix='spectral_head' if stage=='spectral' else 'mode_head'
    head=getattr(model,prefix); head.requires_grad_(True)
    ids=np.flatnonzero(mask); ds=d.iloc[ids]
    ma=a.T(ds.Mach.to_numpy()[:,None]); aa=a.T(ds.alpha.to_numpy()[:,None]); cr=a.T(ds.cr_ref.to_numpy()[:,None]); ci=a.T(ds.ci_ref.to_numpy()[:,None])
    if stage=='spectral':
        objective=lambda:spectral_loss(model,ma,aa,cr,ci)
    else:
        # full positive half of the harmonized mask, with parity weights for y>0.
        js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12)); yy=a.T(a.Y[js][None,:,None]).expand(len(ids),-1,-1).clone()
        m=ma[:,None,:].expand_as(yy); al=aa[:,None,:].expand_as(yy)
        r=ref[ids][:,js]; q=a.fd(ref[ids])[:,js]
        sel=(abs(r)>.02*np.max(abs(ref[ids]),axis=1)[:,None]); weights=np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*sel
        objective=lambda:modal_loss(model,m,al,yy,torch.tensor(r),torch.tensor(q),a.T(weights))
    def measure(block):
        model.requires_grad_(False)
        rows=a.evaluate(model,d,ref,mask,b,seed,e); df=pd.DataFrame(rows)
        phys=physics_diagnostic(a,model,d,mask)
        row=dict(branch=b,seed=seed,expert=e,stage=stage,block=block,n=len(df),spectral=int(df.spectral_pass.sum()),modal_ad=int(df.modal_pass_ad.sum()),joint_ad=int(df.joint_pass_ad.sum()),joint_fd4=int(df.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),complex_max=float(df.c_complex_rel.max()),p_rel_mean=float(df.p_rel_ad.mean()),p_rel_max=float(df.p_rel_ad.max()),q_rel_mean=float(df.q_rel_ad.mean()),q_overlap_min=float(df.q_overlap_ad.min()),**phys)
        history.append(row); print('C32_PILOT_BLOCK',row,flush=True)
        head.requires_grad_(True)
        return row,rows
    first,rows=measure(0)
    # Pilot checkpoint selection uses only paired anchors. Physics is recorded, not certified.
    def rank(r):
        if stage=='spectral': return (r['spectral'],-max(r['ci_ratio_max'],r['complex_max']/.02),-r['ci_ratio_max'])
        return (r['modal_ad'],-r['q_rel_mean'], -r['p_rel_mean'])
    best=first; best_rows=rows; state=clone(model); calls=0; error=None
    opt=torch.optim.LBFGS(head.parameters(),lr=.5,max_iter=20,history_size=30,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-13)
    def closure():
        nonlocal calls
        opt.zero_grad(set_to_none=True); loss=objective(); a.need(torch.isfinite(loss).item(),'nonfinite objective'); loss.backward(); a.need(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in head.parameters()),'nonfinite gradient'); calls+=1; return loss
    for k in range(1,blocks+1):
        try: opt.step(closure); row,rows=measure(k)
        except (RuntimeError,ValueError) as exc:
            error=str(exc); print('C32_PILOT_STAGE_STOP',b,e,stage,error,flush=True); break
        if rank(row)>rank(best): best=row; best_rows=rows; state=clone(model)
    model.load_state_dict(state,strict=True); model.requires_grad_(False)
    a.need(all(torch.equal(v,orig[k]) for k,v in model.state_dict().items() if not k.startswith(prefix+'.')),'frozen block changed')
    for r in best_rows: pointwise.append(dict(stage=stage,selected_block=best['block'],**r))
    # Guard exact unchanged outputs for the nonoptimized component at anchors.
    if stage=='spectral': a.need(best['modal_ad']==first['modal_ad'] and best['p_rel_mean']==first['p_rel_mean'] and best['q_rel_mean']==first['q_rel_mean'],'modal drift')
    else: a.need(best['spectral']==first['spectral'] and best['ci_ratio_max']==first['ci_ratio_max'],'spectral drift')
    return dict(branch=b,seed=seed,expert=e,stage=stage,selected_block=best['block'],closure_calls=calls,stage_error=error,before=first,after=best)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--audit-script',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--branch',choices=['A','B'],required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--blocks',type=int,default=8); args=ap.parse_args(); a=load_audit(args.audit_script); a.selftest()
    a.need(a.ROOT.name=='Part_III' and not args.out.exists(),'new output required'); a.need(args.blocks>0 and args.blocks<=20,'blocks'); torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(args.seed)
    a.need(a.sha(a.AB)==a.AB_SHA,'AB manifest'); m=a.read(a.AB); a.need(m['status']=='FINAL_AB_BASELINES_FROZEN' and m['budget']==dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0) and m['routing_cut']==.1,'budget')
    checked={str(a.AB):a.AB_SHA}; inventory={}
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']: a.need(a.sha(k)==m['runtime_sources_sha256'][k],'runtime '+k)
        else: a.need(k=='code/__init__.py' and Path(k).stat().st_size==0,'runtime source')
        checked[k]=a.sha(k)
    import code as package
    package.__path__=[str(a.ROOT/'code')]; sys.path.insert(0,str(a.ROOT))
    inputs=a.load_inputs(m,checked,inventory); b=args.branch; seed=args.seed; d,ref,masks=inputs[b]
    rec=m['models'][b][str(seed)]; a.need(a.sha(rec['checkpoint'])==rec['checkpoint_sha256'],'parent SHA'); checked[rec['checkpoint']]=rec['checkpoint_sha256']
    models=setup(m,b,seed); args.out.mkdir(parents=True,exist_ok=False); history=[]; pointwise=[]; stages=[]
    for e,model in enumerate(models):
        stages.append(pilot(a,model,d,ref,masks[e],b,seed,e,'spectral',args.blocks,history,pointwise))
        if b=='B' and e==0: stages.append(pilot(a,model,d,ref,masks[e],b,seed,e,'modal',args.blocks,history,pointwise))
    final=[]
    for e,model in enumerate(models): final.extend(a.evaluate(model,d,ref,masks[e],b,seed,e))
    df=pd.DataFrame(final); routed=df[df.routed].copy(); a.need(len(routed)==42,'routed count')
    for k,h in checked.items(): a.need(a.sha(k)==h,'source changed '+k)
    out=args.out; a.save(out/'HISTORY.csv',pd.DataFrame(history)); a.save(out/'SELECTED_STAGES.csv',pd.DataFrame([{**{k:v for k,v in s.items() if k not in ('before','after')},**{'before_'+k:v for k,v in s['before'].items()},**{'after_'+k:v for k,v in s['after'].items()}} for s in stages])); a.save(out/'LOCAL_FINAL.csv',df); a.save(out/'ROUTED_FINAL.csv',routed)
    # Explicitly noncanonical format; no existing baseline loaders should silently accept it.
    with (out/'PILOT_CANDIDATE.pt').open('xb') as f: torch.save(dict(status='ANCHOR_ONLY_CAPACITY_PILOT',branch=b,seed=seed,budget=42,parent=rec['checkpoint'],parent_sha256=rec['checkpoint_sha256'],models={f'expert_{e}':clone(v) for e,v in enumerate(models)}),f)
    result=dict(status='C32_HEAD_CAPACITY_PILOT_COMPLETE',branch=b,seed=seed,budget=m['budget'],parent_sha256=rec['checkpoint_sha256'],stage_errors=sum(s['stage_error'] is not None for s in stages),stages=stages,routed_joint_ad=int(routed.joint_pass_ad.sum()),routed_joint_fd4=int(routed.joint_pass_fd4.sum()),all_local_ad=bool(df.joint_pass_ad.all()),all_local_fd4=bool(df.joint_pass_fd4.all()),reference_test_labels_read=False,new_shooting=0,physics_scope='diagnostic only at anchors, not physics-constrained training or final validation',A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=a.sha(__file__),audit_script_sha256=AUDIT_SHA,artifacts_sha256={p.name:a.sha(p) for p in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result); print('C32_HEAD_CAPACITY_PILOT_COMPLETE',b,seed,result['routed_joint_ad'],result['routed_joint_fd4'],'STAGE_ERRORS',result['stage_errors']); print('NO_REF2000_LABELS NO_NEW_SHOOTING NO_FROZEN_FILES_MODIFIED')
if __name__=='__main__': main()
