#!/usr/bin/env python3
"""Warm-start joint physics-informed pilot, paired anchors only, no REF2000."""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
PILOT_SHA='db6fa14751471fddcf599079b248c12ea7d9fcdce66a659d18b868e90a3105de'
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def terms(model,ma,aa,cr,ci,yy,ref,qref,weights,phys_y):
    from code.models.global_kh_pinn import multiplied_pressure_residual, asymptotic_robin_residual
    rr,ii=model.eigenvalue(ma,aa)
    tau=torch.minimum(torch.minimum(torch.full_like(ci,.01),.1*ci.abs().clamp_min(.05)),.002/aa)
    u=((ii-ci)/tau).square(); v=((rr-cr).square()+(ii-ci).square())/(.02**2*(cr.square()+ci.square()).clamp_min(1e-24))
    # Positive margin relative to true unstable growth, only for underprediction.
    pos=torch.relu((.25*ci-ii)/torch.minimum(tau,ci).clamp_min(1e-12)).square()
    y=yy.detach().requires_grad_(True); pr,pi=model.mode(ma[:,None,:].expand_as(y),aa[:,None,:].expand_as(y),y)
    qr=torch.autograd.grad(pr.sum(),y,create_graph=True,retain_graph=True)[0]; qi=torch.autograd.grad(pi.sum(),y,create_graph=True,retain_graph=True)[0]
    p=torch.complex(pr.squeeze(-1),pi.squeeze(-1))*weights; q=torch.complex(qr.squeeze(-1),qi.squeeze(-1))*weights
    r=ref*weights; s=qref*weights
    sq=lambda z:z.abs().square().sum(-1)
    align=(p.conj()*r).sum(-1)/sq(p).clamp_min(1e-30)
    ep=sq(align[:,None]*p-r)/sq(r).clamp_min(1e-30); eq=sq(align[:,None]*q-s)/sq(s).clamp_min(1e-30)
    ov=(q.conj()*s).sum(-1).abs().square()/(sq(q)*sq(s)).clamp_min(1e-60)
    y=phys_y.detach().requires_grad_(True); m=ma[:,None,:].expand_as(y); al=aa[:,None,:].expand_as(y)
    x,z=multiplied_pressure_residual(M=m,alpha=al,y=y,**model(m,al,y)); pde=(x.square()+z.square()).mean()
    y=torch.full_like(ma,15.).requires_grad_(True); x,z=asymptotic_robin_residual(M=ma,alpha=aa,y=y,**model(ma,aa,y)); robin=(x.square()+z.square()).mean()
    agg=lambda x:x.mean()+.25*x.max()
    return dict(spectral=agg(u+v),positivity=agg(pos),pressure=agg(ep/.05**2),derivative=agg(eq),overlap=agg(1-ov.clamp(0,1)),pde=pde,robin=robin)

def run(a,p,model,d,ref,mask,b,seed,e,adam_steps,blocks,history,original_phys):
    ids=np.flatnonzero(mask); ds=d.iloc[ids]; ma=a.T(ds.Mach.to_numpy()[:,None]); aa=a.T(ds.alpha.to_numpy()[:,None]); cr=a.T(ds.cr_ref.to_numpy()[:,None]); ci=a.T(ds.ci_ref.to_numpy()[:,None])
    js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2]
    yy=a.T(a.Y[js][None,:,None]).expand(len(ids),-1,-1).clone(); r=ref[ids][:,js]; q=a.fd(ref[ids])[:,js]
    sel=abs(r)>.02*np.max(abs(ref[ids]),axis=1)[:,None]; weights=a.T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*sel)
    py=a.T(np.linspace(0,15,64)[None,:,None]).expand(len(ids),-1,-1).clone()
    model.eval().requires_grad_(True); params=list(model.parameters())
    compute=lambda:terms(model,ma,aa,cr,ci,yy,torch.tensor(r),torch.tensor(q),weights,py)
    initial={k:float(v.detach()) for k,v in compute().items()}
    # Fixed scales per expert, based on starting losses with floors. No REF labels.
    scales={k:max(initial[k],floor) for k,floor in dict(spectral=.1,positivity=1.,pressure=.04,derivative=.01,overlap=.01,pde=1e-8,robin=1e-8).items()}
    weights_loss=dict(spectral=1.,positivity=1.,pressure=.5,derivative=.5,overlap=.5,pde=.5,robin=.5)
    # Physics scales use original baseline, not degraded modal pilot.
    for k in ('pde','robin'): scales[k]=max(original_phys[k+'_mean'],1e-8)
    def objective():
        t=compute(); return sum(weights_loss[k]*v/scales[k] for k,v in t.items())
    def measure(phase,block):
        model.requires_grad_(False); df=pd.DataFrame(a.evaluate(model,d,ref,mask,b,seed,e)); phys=p.physics_diagnostic(a,model,d,mask)
        row=dict(branch=b,seed=seed,expert=e,phase=phase,block=block,n=len(df),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_ad.sum()),joint=int(df.joint_pass_ad.sum()),joint_fd4=int(df.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),ci_min=float(df.ci_pred.min()),complex_max=float(df.c_complex_rel.max()),p_rel_max=float(df.p_rel_ad.max()),q_rel_mean=float(df.q_rel_ad.mean()),q_overlap_min=float(df.q_overlap_ad.min()),**phys)
        # Exploratory protection, not physical certification. Require both mean and max.
        row['physics_guard']=all(row[k]<=2*original_phys[k]+1e-12 for k in ('pde_mean','pde_max','robin_mean','robin_max'))
        row['eligible']=bool(row['physics_guard'] and row['p_rel_max']<=max(.05,original_pmax))
        history.append(row); print('C32_JOINT_BLOCK',row,flush=True); model.requires_grad_(True); return row
    original_pmax=max(x['p_rel_ad'] for x in a.evaluate(model,d,ref,mask,b,seed,e)); original_pmax=max(original_pmax,.05)
    def rank(r):return (r['joint'],r['spectral'],r['modal'],-max(r['ci_ratio_max'],r['complex_max']/.02),-r['q_rel_mean'])
    first=measure('start',0); best=None; state=None; best_any=first; state_any=p.clone(model)
    def consider(row):
        nonlocal best,state,best_any,state_any
        if row['eligible'] and (best is None or rank(row)>rank(best)):best=row; state=p.clone(model)
        if rank(row)>rank(best_any):best_any=row; state_any=p.clone(model)
    consider(first)
    opt=torch.optim.Adam(params,lr=1e-4); calls=0
    for k in range(1,adam_steps+1):
        opt.zero_grad(set_to_none=True); loss=objective(); a.need(torch.isfinite(loss).item(),'nonfinite Adam loss'); loss.backward(); torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True); opt.step(); calls+=1
        if k%50==0 or k==adam_steps:consider(measure('adam',k))
    # Restart LBFGS from best eligible Adam checkpoint if any, otherwise best anchor candidate.
    model.load_state_dict(state if state is not None else state_any,strict=True)
    opt=torch.optim.LBFGS(params,lr=.5,max_iter=20,history_size=30,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-13)
    def closure():
        nonlocal calls
        opt.zero_grad(set_to_none=True); loss=objective(); a.need(torch.isfinite(loss).item(),'nonfinite LBFGS loss'); loss.backward(); a.need(all(x.grad is not None and torch.isfinite(x.grad).all().item() for x in params),'nonfinite gradients'); calls+=1; return loss
    for k in range(1,blocks+1): opt.step(closure); consider(measure('lbfgs',k))
    model.load_state_dict(state if state is not None else state_any,strict=True); model.requires_grad_(False)
    return dict(expert=e,initial=first,selected=best if best is not None else best_any,guarded_candidate_available=best is not None,best_unguarded=best_any,scales=scales,weights=weights_loss,objective_calls=calls)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--audit-script',type=Path,required=True); ap.add_argument('--pilot-script',type=Path,required=True); ap.add_argument('--branch',choices=['A','B'],required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--adam-steps',type=int,default=300); ap.add_argument('--blocks',type=int,default=8); args=ap.parse_args()
    p=load(args.pilot_script,'pilot'); a=p.load_audit(args.audit_script); a.need(a.sha(args.pilot_script)==PILOT_SHA,'pilot source'); a.selftest(); a.need(a.ROOT.name=='Part_III' and not args.out.exists(),'new output only'); a.need(0<args.adam_steps<=2000 and 0<args.blocks<=30,'budget'); torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(args.seed)
    a.need(a.sha(a.AB)==a.AB_SHA,'AB manifest'); m=a.read(a.AB); a.need(m['budget']==dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0) and m['routing_cut']==.1,'budget'); checked={str(a.AB):a.AB_SHA,str(args.audit_script):p.AUDIT_SHA,str(args.pilot_script):PILOT_SHA}
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']:a.need(a.sha(k)==m['runtime_sources_sha256'][k],'runtime '+k)
        else:a.need(k=='code/__init__.py' and Path(k).stat().st_size==0,'runtime source')
        checked[k]=a.sha(k)
    import code as package
    package.__path__=[str(a.ROOT/'code')]; sys.path.insert(0,str(a.ROOT))
    b,seed=args.branch,args.seed; d,ref,masks=a.load_inputs(m,checked,{})[b]; rec=m['models'][b][str(seed)]; a.need(a.sha(rec['checkpoint'])==rec['checkpoint_sha256'],'parent'); checked[rec['checkpoint']]=rec['checkpoint_sha256']; models=p.setup(m,b,seed)
    original=[p.physics_diagnostic(a,v,d,masks[e]) for e,v in enumerate(models)]
    prev=Path('results/learning/global_pinn/C32_HARMONIZED_DIRECT_HEAD_PILOT_V1')/f'{b}_seed{seed}'; pm=a.read(prev/'MANIFEST.json'); a.need(pm['status']=='C32_HEAD_CAPACITY_PILOT_COMPLETE' and pm['parent_sha256']==rec['checkpoint_sha256'] and pm['budget']==m['budget'] and pm['stage_errors']==0 and not pm['reference_test_labels_read'],'pilot provenance'); checked[str(prev/'MANIFEST.json')]=a.sha(prev/'MANIFEST.json')
    for name,h in pm['artifacts_sha256'].items():a.need(a.sha(prev/name)==h,'pilot artifact '+name); checked[str(prev/name)]=h
    cp=torch.load(prev/'PILOT_CANDIDATE.pt',map_location='cpu',weights_only=False); a.need(cp['parent_sha256']==rec['checkpoint_sha256'] and cp['branch']==b and cp['seed']==seed and cp['budget']==42,'pilot checkpoint')
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True)
    args.out.mkdir(parents=True,exist_ok=False); history=[]; stages=[]
    for e,v in enumerate(models):stages.append(run(a,p,v,d,ref,masks[e],b,seed,e,args.adam_steps,args.blocks,history,original[e]))
    df=pd.DataFrame([row for e,v in enumerate(models) for row in a.evaluate(v,d,ref,masks[e],b,seed,e)]); routed=df[df.routed].copy(); a.need(len(routed)==42,'routed count')
    for k,h in checked.items():a.need(a.sha(k)==h,'source changed '+k)
    out=args.out; a.save(out/'HISTORY.csv',pd.DataFrame(history)); a.save(out/'LOCAL_FINAL.csv',df); a.save(out/'ROUTED_FINAL.csv',routed)
    with (out/'JOINT_PILOT_CANDIDATE.pt').open('xb') as f:torch.save(dict(status='JOINT_ANCHOR_PILOT_NOT_RELEASE',branch=b,seed=seed,budget=42,parent=str(prev/'PILOT_CANDIDATE.pt'),parent_sha256=checked[str(prev/'PILOT_CANDIDATE.pt')],models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),f)
    result=dict(status='C32_JOINT_ANCHOR_PILOT_COMPLETE',branch=b,seed=seed,budget=m['budget'],stages=stages,routed_joint_ad=int(routed.joint_pass_ad.sum()),routed_joint_fd4=int(routed.joint_pass_fd4.sum()),all_local_ad=bool(df.joint_pass_ad.all()),all_local_fd4=bool(df.joint_pass_fd4.all()),all_physics_guards=all(x['guarded_candidate_available'] for x in stages),physics_scope='PDE and Robin in objective at paired anchor coordinates only; no off-anchor certification',reference_test_labels_read=False,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=a.sha(__file__),artifacts_sha256={x.name:a.sha(x) for x in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result); print('C32_JOINT_ANCHOR_PILOT_COMPLETE',b,seed,result['routed_joint_ad'],result['all_physics_guards']); print('NO_REF2000_LABELS NO_NEW_SHOOTING NO_FROZEN_FILES_MODIFIED')
if __name__=='__main__':main()
