#!/usr/bin/env python3
"""Development-only local ci blend, fixed after REF2000 diagnostic; no fitting.
Load CANDIDATE.pt using original C41 model construction, then call attach_local_ci
on expert 1 with checkpoint['local_ci'].  Bare state_dict loading is NOT sufficient.
"""
import copy, importlib.util, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch

NAME='C41_B50_B1_LOCAL_CI_V1'
SEED=12345
TAG=f'N050_seed{SEED}'
LE=Path('code/scripts/learning')
R=LE/'c41_b50_robustness_replay_v1.py'
R_SHA='fb748a9ba5092a2ee8567f5db28f782ba8a38840eb43a5000e1910d7e994297c'
C41=LE/'c41_b0_spatial_adapter_v1.py'
C41_SHA='cee044e279480c9e22745f0fa13b6f900b7ee314d90d743ab768a479c9c9160f'
TRAIN=Path('results/learning/global_pinn')
AN=Path('results/analysis')
OLD=TRAIN/'C41_B50_ROBUSTNESS_REPLAY_V1'/TAG
OVER=TRAIN/'C41_B50_B1_OVERLAP_CI_V1'/TAG
OLD_E=AN/'C41_B50_ROBUSTNESS_REPLAY_V1'/TAG
OVER_E=AN/'C41_B50_B1_OVERLAP_CI_V1'/TAG
OUT=TRAIN/NAME/TAG
RES=AN/NAME/TAG
RULE=dict(kind='MACH_SMOOTHSTEP_CI_ONLY',lo=1.,hi=1.25,development_ref_informed=True)

def need(ok,msg):
    if not bool(ok):raise RuntimeError('LOCAL_CI_STOP: '+str(msg))

def load(p):return torch.load(p,map_location='cpu',weights_only=False)

def same(x,y):return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)

def attach_local_ci(model,local):
    """One shared encoder and spectral feature trunk; two last affine heads."""
    need(local['rule']==RULE,'unexpected gate')
    weight=local['weight'];bias=local['bias'];last=model.spectral_head.net[-1]
    need(isinstance(last,torch.nn.Linear) and weight.shape==last.weight.shape and bias.shape==last.bias.shape,'last layer')
    need(torch.equal(weight[0].cpu(),last.weight[0].detach().cpu()) and torch.equal(bias[0].cpu(),last.bias[0].detach().cpu()),'real output changed')
    def eigenvalue(self,M,alpha):
        h=self.spectral_head.net[:-1](self.encode(M,alpha))
        u=self.spectral_head.net[-1](h)
        v=torch.nn.functional.linear(h,weight.to(h),bias.to(h))
        t=((M-1.)/.25).clamp(0.,1.);g=t*t*(3.-2.*t)
        ci=torch.where(g==0,u[...,1:2],torch.where(g==1,v[...,1:2],(1.-g)*u[...,1:2]+g*v[...,1:2]))
        return u[...,0:1],ci
    model.eigenvalue=types.MethodType(eigenvalue,model)
    return model

def patched_eval(q):
    # Reuse the exact original evaluator; only attach the additional ci head after load.
    src=C41.read_text();src=src[src.index('def direct_eval('):src.index('\ndef main():')]
    old='    if diagnostic:\n        last=torch.load'
    need(src.count(old)==1,'evaluator injection point')
    src=src.replace(old,"    attach_local_ci(models[1],cp['local_ci'])\n    if diagnostic:\n        last=torch.load",1)
    q.attach_local_ci=attach_local_ci
    exec(compile(src,str(C41),'exec'),q.__dict__)
    return q.direct_eval

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    need(Path.cwd().name=='Part_III','repo cwd')
    need(not OUT.exists() and not RES.exists(),'output already exists')
    import hashlib
    need(hashlib.sha256(R.read_bytes()).hexdigest()==R_SHA,'replay source')
    spec=importlib.util.spec_from_file_location('replay_local',R);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    checked={};r.verify(R,R_SHA,checked);r.verify(C41,C41_SHA,checked)
    r.register(Path(__file__).resolve().relative_to(Path.cwd()),checked)
    mt=r.audit(OLD/'C41/LINEAR',checked);mo=r.audit(OVER,checked);mb=r.audit(OLD/'B1',checked)
    for m in (mt,mo,mb):need(m['seed']==SEED and m['budget']==r.BUDGET and m['new_shooting']==0,'parent contract')
    need(mt['b0_kind']==mo['b0_kind']=='LINEAR' and mt['all_physics_guards'] and mo['all_physics_guards'],'parents')
    need(mo['variant']=='C41_B50_B1_OVERLAP_CI_V1' and mo['selected_from']=='OVERLAP_CI','overlap parent')
    r.verify(OVER/'CANDIDATE.pt','c4dbf8dfc60bc406b0ea967d6b9fdf3a538276a130985b1fe004bfdabd808484',checked)
    cp=load(OLD/'C41/LINEAR/CANDIDATE.pt');alt=load(OVER/'CANDIDATE.pt')
    for c in (cp,alt):need(c['seed']==SEED and c['budget']==r.BUDGET and c['atlas']=='C2' and c['branch']=='B','checkpoint')
    need(same(cp['models']['expert_0'],alt['models']['expert_0']),'B0 changed')
    q=r.stage_module(41,SEED,OLD);d,modes,ax,X,_,held,am,xm=r.geometry(q);checked.update(q.checked)
    v0=q.new_model('LINEAR');v0.load_state_dict(cp['models']['expert_0'],strict=True)
    v1=copy.deepcopy(q.original[1]);v1.load_state_dict(cp['models']['expert_1'],strict=True)
    w=copy.deepcopy(v1);w.load_state_dict(alt['models']['expert_1'],strict=True)
    for v in (v0,v1,w):v.eval().requires_grad_(False)
    prefix='spectral_head.net.'+str(len(v1.spectral_head.net)-1)+'.'
    s0,s1=v1.state_dict(),w.state_dict()
    need(set(s0)==set(s1) and all(torch.equal(s0[k],s1[k]) for k in s0 if k not in (prefix+'weight',prefix+'bias')),'nonlast weights changed')
    local=dict(rule=RULE,weight=s1[prefix+'weight'].clone(),bias=s1[prefix+'bias'].clone())
    blend=attach_local_ci(copy.deepcopy(v1),local)
    # Verify exact endpoint behavior and convexity on every available B1 coordinate.
    with torch.no_grad():
        x=q.a.T(np.concatenate([ax[am[1]],X[xm[1]]]))
        cr,ci=blend.eigenvalue(x[:,0:1],x[:,1:2]);cr0,c0=v1.eigenvalue(x[:,0:1],x[:,1:2]);cr1,c1=w.eigenvalue(x[:,0:1],x[:,1:2]);lo=x[:,0:1]<=1.;hi=x[:,0:1]>=1.25
        for a,b in ((cr,cr0),(cr0,cr1),(ci[lo],c0[lo]),(ci[hi],c1[hi])):need(torch.allclose(a,b,rtol=0,atol=1e-12),'endpoint replay')
        need(torch.isfinite(ci).all() and (ci>=torch.minimum(c0,c1)-1e-12).all() and (ci<=torch.maximum(c0,c1)+1e-12).all(),'convexity')
    before=q.local_eval(v1,d,modes,am[1],'C2',1);after=q.local_eval(blend,d,modes,am[1],'C2',1)
    need(np.array_equal(before.anchor_id,after.anchor_id),'anchor pairing')
    nr=bool(np.all(after.joint_pass_fd4.to_numpy()[before.joint_pass_fd4.to_numpy(dtype=bool)]) and np.all(after.joint_pass_ad.to_numpy()[before.joint_pass_ad.to_numpy(dtype=bool)]))
    need(np.array_equal(before.modal_pass_fd4,after.modal_pass_fd4),'modal gate')
    rows=[]
    for scope in ('ANCHOR','TRAIN','HOLDOUT'):
        if scope=='ANCHOR':
            base=q.p.physics_diagnostic(q.a,q.original[1],d,am[1]);cur=q.p.physics_diagnostic(q.a,blend,d,am[1]);xx=ax[am[1]]
        else:
            xx=X[xm[1] & (held if scope=='HOLDOUT' else ~held)]
            base=q.hphys.diagnose(q.original[1],q.a.T(xx));cur=q.hphys.diagnose(blend,q.a.T(xx))
        ratio,ok=q.b.guard(cur,base)
        with torch.no_grad():
            x=q.a.T(xx);ci=blend.eigenvalue(x[:,0:1],x[:,1:2])[1];mn=float(ci.min())
        positive=bool(mn>0);floor=bool(mn>=1e-9-1e-12) if scope!='HOLDOUT' else positive
        rows.append(dict(scope=scope,n=len(xx),physics_ratio_max=float(ratio),physics_guard=bool(ok),ci_min=mn,positive=positive,positivity_guard=floor,**{'base_'+k:float(base[k]) for k in q.KEYS},**{'candidate_'+k:float(cur[k]) for k in q.KEYS}))
    ph=pd.DataFrame(rows);print(ph.to_string(index=False),flush=True)
    # TRAIN ratio is reported as an additional diagnostic; C36 originally enforced anchor and holdout ratios only.
    guards=bool(mt['new_refinement_guard'] and nr and ph.positivity_guard.all() and ph.loc[ph.scope!='TRAIN','physics_guard'].all())
    localdf=pd.concat([q.local_eval(v0,d,modes,am[0],'C2',0),after],ignore_index=True);routed=localdf[localdf.routed]
    need(len(routed)==routed.anchor_id.nunique()==50,'routed budget')
    cpnew=copy.deepcopy(cp);cpnew['local_ci']=local
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'CANDIDATE.pt').open('xb') as f:torch.save(cpnew,f)
    r.save(OUT/'LOCAL_FINAL.csv',localdf);r.save(OUT/'ROUTED_FINAL.csv',routed);r.save(OUT/'B1_PHYSICS.csv',ph)
    m=copy.deepcopy(mt);m.update(variant=NAME,local_ci_rule=RULE,reference_scope='DEVELOPMENT_NOT_BLIND',ref2000_informed_rule=True,reference_test_labels_read=False,optimizer_steps=0,parent_paths=[str(OLD/'C41/LINEAR'),str(OVER)],anchor_nonregression=nr,all_physics_guards=guards,routed_joint_fd4=int(routed.joint_pass_fd4.sum()),routed_joint_ad=int(routed.joint_pass_ad.sum()),source_sha256=checked,artifacts_sha256={v.name:r.sha(v) for v in sorted(OUT.iterdir())})
    m['stages'][1]=dict(expert=1,variant=NAME,rule=RULE,guard=guards,anchor_nonregression=nr,optimizer_steps=0)
    for k,h in checked.items():need(r.sha(k)==h,'changed source '+k)
    r.write(OUT/'MANIFEST.json',m)
    print('LOCAL_CI_FIXED_BEFORE_NEW_EVAL',guards,flush=True)
    patched_eval(q)(RES,'C2',OUT,False)
    ev=r.audit(RES,checked);r.audit(OLD_E,checked);r.audit(OVER_E,checked)
    def points(path):return pd.read_csv(path/'POINTWISE.csv').sort_values('sample_id').reset_index(drop=True)
    a,b,c=points(OLD_E),points(OVER_E),points(RES)
    for z in (b,c):
        need(len(z)==2000 and np.array_equal(a.sample_id,z.sample_id) and np.array_equal(a.expert,z.expert),'point pairing')
        need(np.allclose(a[['Mach','alpha','cr_ref','ci_ref']],z[['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-12),'reference pairing')
        need(np.allclose(a.cr_pred,z.cr_pred,rtol=0,atol=1e-12),'cr replay')
    with np.load(OLD_E/'PREDICTIONS.npz',allow_pickle=False) as u,np.load(RES/'PREDICTIONS.npz',allow_pickle=False) as v:
        need(np.array_equal(u['sample_id'],v['sample_id']),'prediction IDs')
        for k in ('cr','p_real','p_imag','q_real','q_imag'):need(np.allclose(u[k],v[k],rtol=0,atol=1e-12),'unchanged prediction '+k)
    mask=(a.expert==0)|(a.Mach<=1.);hi=(a.expert==1)&(a.Mach>=1.25)
    need(np.allclose(c.loc[mask,'ci_pred'],a.loc[mask,'ci_pred'],rtol=0,atol=1e-12) and np.allclose(c.loc[hi,'ci_pred'],b.loc[hi,'ci_pred'],rtol=0,atol=1e-12),'REF endpoint replay')
    j=int(c.joint_pass_fd4.sum());off=bool(pd.read_csv(RES/'PHYSICS_SAMPLE.csv').exploratory_guard.all())
    report=dict(status='C41_LOCAL_CI_EVAL_COMPLETE',seed=SEED,budget=r.BUDGET,rule=RULE,ref2000_informed_rule=True,independent_blind_validation=False,joint=j,pct=j/20,old_joint=int(a.joint_pass_fd4.sum()),overlap_joint=int(b.joint_pass_fd4.sum()),anchor_nonregression=nr,original_physics_guards=guards,off_anchor_guard=off,additional_train_ratio_guard=bool(ph.loc[ph.scope=='TRAIN','physics_guard'].all()),accepted_development=bool(j>=1981 and guards and off),robustness_established=False,optimizer_steps=0,new_shooting=0,checkpoint_sha256=r.sha(OUT/'CANDIDATE.pt'),train_manifest_sha256=r.sha(OUT/'MANIFEST.json'),eval_manifest_sha256=r.sha(RES/'MANIFEST.json'))
    r.write(RES.parent/(TAG+'_REPORT.json'),report)
    print(c.groupby('expert')[['spectral_pass','modal_pass_fd4','joint_pass_fd4']].agg(['sum','count']).to_string(),flush=True)
    print('C41_LOCAL_CI_RESULT',report,flush=True)

if __name__=='__main__':main()
