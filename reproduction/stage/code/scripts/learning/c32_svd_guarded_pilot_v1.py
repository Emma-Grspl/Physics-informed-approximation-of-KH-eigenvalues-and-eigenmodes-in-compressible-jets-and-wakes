#!/usr/bin/env python3
"""Regularized spectral last-layer SVD and guarded modal repair. Paired anchors only."""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
PILOT_SHA='db6fa14751471fddcf599079b248c12ea7d9fcdce66a659d18b868e90a3105de'
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def ridge_delta(X, residual, reg):
    # Ridge in a parameter-update basis, with regularization relative to sigma_max.
    U,s,Vh=np.linalg.svd(X,full_matrices=False)
    if not len(s) or s[0]<=0: raise RuntimeError('degenerate spectral design')
    coeff=s/(s*s+(reg*s[0])**2)
    return Vh.T@(coeff*(U.T@residual)),s

def selftest():
    rng=np.random.default_rng(42); X=rng.normal(size=(12,25)); y=rng.normal(size=12)
    d,s=ridge_delta(X,y,1e-8)
    assert np.linalg.norm(X@d-y)<1e-10
    assert np.linalg.norm(ridge_delta(X,y,.1)[0])<np.linalg.norm(d)
    print('C32_SVD_SELFTEST_PASS',flush=True)

def run(a,p,model,d,ref,mask,b,seed,e,blocks,history,original_phys,original_state):
    ids=np.flatnonzero(mask); ds=d.iloc[ids]
    ma=a.T(ds.Mach.to_numpy()[:,None]); aa=a.T(ds.alpha.to_numpy()[:,None]); cr=a.T(ds.cr_ref.to_numpy()[:,None]); ci=a.T(ds.ci_ref.to_numpy()[:,None]); tau=torch.minimum(torch.minimum(torch.full_like(ci,.01),.1*ci.abs().clamp_min(.05)),.002/aa)
    model.eval().requires_grad_(False)
    start=p.clone(model)
    def measure(phase,block,**extra):
        model.requires_grad_(False); df=pd.DataFrame(a.evaluate(model,d,ref,mask,b,seed,e)); phys=p.physics_diagnostic(a,model,d,mask)
        r=dict(branch=b,seed=seed,expert=e,phase=phase,block=block,n=len(df),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_ad.sum()),joint=int(df.joint_pass_ad.sum()),joint_fd4=int(df.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),ci_min=float(df.ci_pred.min()),complex_max=float(df.c_complex_rel.max()),p_rel_max=float(df.p_rel_ad.max()),q_rel_mean=float(df.q_rel_ad.mean()),q_overlap_min=float(df.q_overlap_ad.min()),**phys,**extra)
        r['physics_ratio_max']=max(r[k]/max(original_phys[k],1e-15) for k in ('pde_mean','pde_max','robin_mean','robin_max'))
        r['physics_guard']=all(r[k]<=2*original_phys[k]+1e-12 for k in ('pde_mean','pde_max','robin_mean','robin_max'))
        history.append(r); print('C32_SVD_BLOCK',r,flush=True); return r
    first=measure('joint_start',0); best=first; state=start; best_guard=None; guard_state=None
    def rank(r):return (min(r['joint'],r['joint_fd4']),r['spectral'],r['modal'],-max(r['ci_ratio_max'],r['complex_max']/.02),-r['physics_ratio_max'],-r['q_rel_mean'])
    def consider(r):
        nonlocal best,state,best_guard,guard_state
        if rank(r)>rank(best):best=r; state=p.clone(model)
        if r['physics_guard'] and (best_guard is None or rank(r)>rank(best_guard)):best_guard=r; guard_state=p.clone(model)
    consider(first)
    if b=='B' and e==1:
        a.need(first['joint']==first['joint_fd4']==len(ids) and first['physics_guard'],'B1 starting gate')
        return dict(expert=e,initial=first,selected=first,best_unguarded=first,guarded_candidate_available=True,all_anchor_guarded=True,svd=[],modal_closure_calls=0)
    model.load_state_dict(original_state,strict=True); consider(measure('historical',0)); model.load_state_dict(start,strict=True)
    # Actual forward representation: affine last layer, then A factorization.
    layers=model.spectral_head.net; last=layers[-1]; a.need(isinstance(last,torch.nn.Linear) and last.out_features==2 and last.bias is not None,'spectral last layer')
    with torch.no_grad():
        z=layers[:-1](model.encode(ma,aa)); H=torch.cat([z,torch.ones_like(z[:,:1])],dim=1).numpy()
        base=torch.cat([last.weight,last.bias[:,None]],dim=1).numpy().copy()
        rr,ii=model.eigenvalue(ma,aa); pred=torch.cat([rr,ii],dim=1).numpy()
    aa_np=aa.numpy().ravel(); factors=np.stack([aa_np,np.sqrt(aa_np)],axis=1) if b=='A' else np.ones_like(pred)
    a.need(np.allclose((H@base.T)*factors,pred,rtol=1e-11,atol=1e-12),'affine spectral replay')
    target=np.column_stack([cr.numpy().ravel(),ci.numpy().ravel()]); scale_c=.02*np.linalg.norm(target,axis=1)
    scales=np.column_stack([scale_c,np.minimum(tau.numpy().ravel(),scale_c)])
    # No labels outside paired anchors. Regularization is on the parameter update.
    designs=[H*factors[:,k,None]/scales[:,k,None] for k in range(2)]
    residuals=[(target[:,k]-pred[:,k])/scales[:,k] for k in range(2)]
    records=[]; candidates=[]
    for k,reg in enumerate([1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,1e-6,1e-7,1e-8],1):
        sols=[ridge_delta(designs[j],residuals[j],reg) for j in range(2)]; delta=np.stack([v[0] for v in sols]); ratio=float(np.linalg.norm(delta)/max(np.linalg.norm(base),1e-15))
        rec=dict(reg=reg,relative_weight_update=ratio,singular_values=[v[1].tolist() for v in sols]); records.append(rec)
        # Exploratory trust radius: do not let anchor fitting create enormous weights.
        if ratio>1.0: print('C32_SVD_TRUST_SKIP',b,e,reg,ratio,flush=True); continue
        model.load_state_dict(start,strict=True)
        with torch.no_grad():
            new=a.T(base+delta); last.weight.copy_(new[:,:-1]); last.bias.copy_(new[:,-1])
        r=measure('svd',k,reg=reg,relative_weight_update=ratio); consider(r); candidates.append((r,p.clone(model)))
    # B0 repair: freeze spectral/encoder; optimize modal supervision and explicit physics guards.
    calls=0
    if b=='B' and e==0:
        # Repair both the best anchor candidate and the original C32 joint state.
        starts=[('best_anchor',state),('joint',start)]
        js=np.flatnonzero((a.Y>=-1e-12)&(a.Y<=12+1e-12))[::2]
        yy=a.T(a.Y[js][None,:,None]).expand(len(ids),-1,-1).clone(); r=ref[ids][:,js]; q=a.fd(ref[ids])[:,js]
        sel=abs(r)>.02*np.max(abs(ref[ids]),axis=1)[:,None]; w=a.T(np.sqrt(np.where(abs(a.Y[js])<1e-12,1.,2.))[None,:]*sel)
        py=a.T(np.linspace(0,15,64)[None,:,None]).expand(len(ids),-1,-1).clone()
        from code.models.global_kh_pinn import multiplied_pressure_residual,asymptotic_robin_residual
        def objective(weight):
            ml=p.modal_loss(model,ma[:,None,:].expand_as(yy),aa[:,None,:].expand_as(yy),yy,torch.tensor(r),torch.tensor(q),w)
            y=py.detach().requires_grad_(True); mm=ma[:,None,:].expand_as(y); al=aa[:,None,:].expand_as(y)
            x,z=multiplied_pressure_residual(M=mm,alpha=al,y=y,**model(mm,al,y)); pp=(x.square()+z.square()).reshape(len(ids),-1).mean(1)
            y=torch.full_like(ma,15.).requires_grad_(True); x,z=asymptotic_robin_residual(M=ma,alpha=aa,y=y,**model(ma,aa,y)); bb=(x.square()+z.square()).reshape(len(ids),-1).mean(1)
            phys=[pp.mean(),pp.max(),bb.mean(),bb.max()]; keys=['pde_mean','pde_max','robin_mean','robin_max']
            # Penalize exceeding original residual scales, including worst anchor.
            guard=sum(torch.relu(v/max(original_phys[k],1e-15)-1.).square() for k,v in zip(keys,phys))
            return ml+weight*guard
        for label,ss in starts:
            for weight in [1.,10.,100.]:
                model.load_state_dict(ss,strict=True); model.requires_grad_(False); model.mode_head.requires_grad_(True); params=list(model.mode_head.parameters())
                for k in range(1,blocks+1):
                    # Fresh curvature memory per block, avoiding stale line search state.
                    opt=torch.optim.LBFGS(params,lr=.5,max_iter=20,history_size=20,line_search_fn='strong_wolfe',tolerance_grad=1e-12,tolerance_change=1e-15)
                    def closure():
                        nonlocal calls
                        opt.zero_grad(set_to_none=True); loss=objective(weight); a.need(torch.isfinite(loss).item(),'modal loss'); loss.backward(); a.need(all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in params),'modal grad'); calls+=1; return loss
                    opt.step(closure); row=measure('modal_repair_'+label,k,physics_weight=weight); consider(row); model.mode_head.requires_grad_(True)
                a.need(all(torch.equal(v,ss[k]) for k,v in model.state_dict().items() if not k.startswith('mode_head.')),'modal repair changed frozen block')
    # Always retain guarded and unguarded diagnostics separately. Do not claim a scientific pass.
    model.load_state_dict(guard_state if guard_state is not None else state,strict=True); model.requires_grad_(False)
    selected=best_guard if best_guard is not None else best
    return dict(expert=e,initial=first,selected=selected,best_unguarded=best,guarded_candidate_available=best_guard is not None,all_anchor_guarded=bool(selected['physics_guard'] and selected['joint']==selected['joint_fd4']==len(ids)),svd=records,modal_closure_calls=calls)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--audit-script',type=Path,required=True); ap.add_argument('--pilot-script',type=Path,required=True); ap.add_argument('--branch',choices=['A','B'],required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--blocks',type=int,default=8); args=ap.parse_args()
    p=load(args.pilot_script,'pilot'); a=p.load_audit(args.audit_script); a.need(a.sha(args.pilot_script)==PILOT_SHA,'pilot source'); a.selftest(); selftest(); a.need(a.ROOT.name=='Part_III' and not args.out.exists(),'new output only'); a.need(0<args.blocks<=12,'budget'); torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(args.seed)
    a.need(a.sha(a.AB)==a.AB_SHA,'AB manifest'); m=a.read(a.AB); a.need(m['budget']==dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0) and m['routing_cut']==.1,'budget'); checked={str(a.AB):a.AB_SHA,str(args.audit_script):p.AUDIT_SHA,str(args.pilot_script):PILOT_SHA}
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']:a.need(a.sha(k)==m['runtime_sources_sha256'][k],'runtime '+k)
        else:a.need(k=='code/__init__.py' and Path(k).stat().st_size==0,'runtime source')
        checked[k]=a.sha(k)
    import code as package
    package.__path__=[str(a.ROOT/'code')]; sys.path.insert(0,str(a.ROOT))
    b,seed=args.branch,args.seed; d,ref,masks=a.load_inputs(m,checked,{})[b]; rec=m['models'][b][str(seed)]; a.need(a.sha(rec['checkpoint'])==rec['checkpoint_sha256'],'parent'); checked[rec['checkpoint']]=rec['checkpoint_sha256']; models=p.setup(m,b,seed)
    original=[p.physics_diagnostic(a,v,d,masks[e]) for e,v in enumerate(models)]; original_states=[p.clone(v) for v in models]
    prev=Path('results/learning/global_pinn/C32_HARMONIZED_DIRECT_HEAD_PILOT_V1')/f'{b}_seed{seed}'; pm=a.read(prev/'MANIFEST.json'); a.need(pm['status']=='C32_HEAD_CAPACITY_PILOT_COMPLETE' and pm['parent_sha256']==rec['checkpoint_sha256'] and pm['budget']==m['budget'] and pm['stage_errors']==0 and not pm['reference_test_labels_read'],'pilot provenance'); checked[str(prev/'MANIFEST.json')]=a.sha(prev/'MANIFEST.json')
    for name,h in pm['artifacts_sha256'].items():a.need(a.sha(prev/name)==h,'pilot artifact '+name); checked[str(prev/name)]=h
    cp=torch.load(prev/'PILOT_CANDIDATE.pt',map_location='cpu',weights_only=False); a.need(cp['parent_sha256']==rec['checkpoint_sha256'] and cp['branch']==b and cp['seed']==seed and cp['budget']==42,'pilot checkpoint')
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True)
    joint=Path('results/learning/global_pinn/C32_HARMONIZED_DIRECT_JOINT_PILOT_V1')/f'{b}_seed{seed}'
    jm=a.read(joint/'MANIFEST.json'); a.need(jm['status']=='C32_JOINT_ANCHOR_PILOT_COMPLETE' and jm['budget']==m['budget'] and not jm['reference_test_labels_read'] and jm['new_shooting']==0,'joint provenance')
    a.need(jm['script_sha256']=='bb0d8a3f34b6109a2e1ff7f4ed198e97ac2653a7ca02b80b1fd960a053574c3d','joint script provenance')
    checked[str(joint/'MANIFEST.json')]=a.sha(joint/'MANIFEST.json')
    for name,h in jm['source_sha256'].items():a.need(a.sha(name)==h,'joint source '+name); checked[name]=h
    for name,h in jm['artifacts_sha256'].items():a.need(a.sha(joint/name)==h,'joint artifact '+name); checked[str(joint/name)]=h
    jcp=torch.load(joint/'JOINT_PILOT_CANDIDATE.pt',map_location='cpu',weights_only=False); a.need(jcp['parent_sha256']==checked[str(prev/'PILOT_CANDIDATE.pt')] and jcp['branch']==b and jcp['seed']==seed and jcp['budget']==42,'joint checkpoint provenance')
    for e,v in enumerate(models):v.load_state_dict(jcp['models'][f'expert_{e}'],strict=True)
    args.out.mkdir(parents=True,exist_ok=False); history=[]; stages=[]
    for e,v in enumerate(models):stages.append(run(a,p,v,d,ref,masks[e],b,seed,e,args.blocks,history,original[e],original_states[e]))
    df=pd.DataFrame([row for e,v in enumerate(models) for row in a.evaluate(v,d,ref,masks[e],b,seed,e)]); routed=df[df.routed].copy(); a.need(len(routed)==42,'routed count')
    for k,h in checked.items():a.need(a.sha(k)==h,'source changed '+k)
    out=args.out; a.save(out/'HISTORY.csv',pd.DataFrame(history)); a.save(out/'LOCAL_FINAL.csv',df); a.save(out/'ROUTED_FINAL.csv',routed)
    with (out/'SVD_PILOT_CANDIDATE.pt').open('xb') as f:torch.save(dict(status='SVD_ANCHOR_PILOT_NOT_RELEASE',branch=b,seed=seed,budget=42,parent=str(joint/'JOINT_PILOT_CANDIDATE.pt'),parent_sha256=checked[str(joint/'JOINT_PILOT_CANDIDATE.pt')],models={f'expert_{e}':p.clone(v) for e,v in enumerate(models)}),f)
    result=dict(status='C32_SVD_GUARDED_PILOT_COMPLETE',branch=b,seed=seed,budget=m['budget'],stages=stages,routed_joint_ad=int(routed.joint_pass_ad.sum()),routed_joint_fd4=int(routed.joint_pass_fd4.sum()),all_local_ad=bool(df.joint_pass_ad.all()),all_local_fd4=bool(df.joint_pass_fd4.all()),all_physics_guards=all(x['selected']['physics_guard'] for x in stages),all_anchor_guarded=all(x['all_anchor_guarded'] for x in stages),physics_scope='SVD paired-anchor spectral fit, anchor guard selection and B0 modal physics repair; no off-anchor certification',reference_test_labels_read=False,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=a.sha(__file__),artifacts_sha256={x.name:a.sha(x) for x in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',result); print('C32_SVD_GUARDED_PILOT_COMPLETE',b,seed,result['routed_joint_ad'],result['all_physics_guards']); print('NO_REF2000_LABELS NO_NEW_SHOOTING NO_FROZEN_FILES_MODIFIED')
if __name__=='__main__':main()
