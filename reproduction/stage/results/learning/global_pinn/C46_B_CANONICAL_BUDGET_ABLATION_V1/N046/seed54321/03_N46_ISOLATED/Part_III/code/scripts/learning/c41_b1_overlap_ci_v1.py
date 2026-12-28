#!/usr/bin/env python3
"""C41 N50 seed12345: ci-only inter-expert consistency on existing train collocations.
No new classical labels, no shooting, no REF2000 in training or selection.
"""
import argparse
import ast
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch

NAME = 'C41_B50_B1_OVERLAP_CI_V1'
SEED = 12345
TAG = f'N050_seed{SEED}'
LE = Path('code/scripts/learning')
REPLAY = LE / 'c41_b50_robustness_replay_v1.py'
REPLAY_SHA = 'fb748a9ba5092a2ee8567f5db28f782ba8a38840eb43a5000e1910d7e994297c'
OLD = Path('results/learning/global_pinn/C41_B50_ROBUSTNESS_REPLAY_V1') / TAG
OLD_EVAL = Path('results/analysis/C41_B50_ROBUSTNESS_REPLAY_V1') / TAG
OUT = Path('results/learning/global_pinn') / NAME / TAG
RES = Path('results/analysis') / NAME / TAG


def require(ok, message):
    if not bool(ok):
        raise RuntimeError('C41_OVERLAP_CI_STOP: ' + str(message))


def load_replay():
    import hashlib
    require(hashlib.sha256(REPLAY.read_bytes()).hexdigest() == REPLAY_SHA, 'replay source hash')
    spec = importlib.util.spec_from_file_location('c41_radius2_replay', REPLAY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def same_state(a, b, skip_prefix=None):
    return set(a) == set(b) and all(torch.equal(v, b[k]) for k, v in a.items() if not (skip_prefix and k.startswith(skip_prefix)))


def key(v):
    # Exactly the original C36 candidate-selection key.
    return (v['owned_joint'], min(v['joint'], v['joint_ad']), v['spectral'],
            -max(v['ci_ratio_max'], v['complex_max']/.02), -v['holdout_ratio_max'])


def context(r):
    checked = {}
    r.verify(REPLAY, REPLAY_SHA, checked)
    r.register(Path(__file__).resolve().relative_to(Path.cwd()), checked)
    mb = r.audit(OLD/'B1', checked)
    for stage in (37, 39):
        r.audit(OLD/f'C{stage}'/'LINEAR', checked)
    mt = r.audit(OLD/'C41/LINEAR', checked)
    require(mb['status'] == 'C41_REPLAY_B1_COMPLETE' and mt['status'] == 'C41_B0_COMPLETE', 'parent status')
    for m in (mb, mt):
        require(m['seed'] == SEED and m['budget'] == r.BUDGET and not m['reference_test_labels_read'] and m['new_shooting'] == 0, 'parent contract')
    require(mt['b0_kind'] == 'LINEAR' and mt['new_refinement_guard'] and mt['all_physics_guards'], 'B0 must be admissible')
    oldrow = mb['stages'][1]['selected']
    require(oldrow['guard'] and oldrow['joint'] == 28 and oldrow['owned_joint'] == 24 and .99 <= oldrow['relative_weight_update'] <= 1., 'C36 selected parent replay')
    require(mt['stages'][1]['selected'] == oldrow, 'C41 B1 selection mismatch')
    cp = torch.load(OLD/'C41/LINEAR/CANDIDATE.pt', map_location='cpu', weights_only=False)
    cb = torch.load(OLD/'B1/CANDIDATE.pt', map_location='cpu', weights_only=False)
    c35 = torch.load(OLD/'B1/C35_SELECTED.pt', map_location='cpu', weights_only=False)
    require(cp['seed'] == cb['seed'] == c35['seed'] == SEED and cp['budget'] == cb['budget'] == r.BUDGET, 'parent checkpoint metadata')
    require(same_state(cp['models']['expert_1'], cb['models']['expert_1']), 'B1 state replay')
    z = r.stage_module(36, SEED, OLD)
    d, modes, xy, X, _, held, am, xm = r.geometry(z)
    model = copy.deepcopy(z.original[1])
    model.load_state_dict(c35['model'], strict=True)
    model.eval().requires_grad_(False)
    prefix = 'spectral_head.net.' + str(len(model.spectral_head.net)-1) + '.'
    require(same_state(model.state_dict(), cp['models']['expert_1'], prefix), 'C35/C36 nonlast parameters')
    require(same_state(model.state_dict(), z.original[1].state_dict(), prefix), 'historical nonlast parameters')
    Wref = z.last_matrix(z.original[1]); W0 = z.last_matrix(model)
    update = float(torch.linalg.vector_norm(W0-Wref)/torch.linalg.vector_norm(Wref))
    require(np.isclose(update, mb['c35_selected']['selected']['relative_weight_update'], rtol=0, atol=1e-10), 'C35 exact incumbent')
    patched, replacements = "", ["CI_ONLY", "TRAIN_OVERLAP_CONSISTENCY", "R1_START", "R2_CAP", "POINTWISE_ANCHOR_NONREGRESSION"]
    checked.update(z.checked)
    print('PARENT_AND_GEOMETRY_PASS', 'B1_local', int(am[1].sum()), 'B1_train', int((xm[1]&~held).sum()), 'B1_holdout', int((xm[1]&held).sum()), 'C35_update', update, flush=True)
    q = r.stage_module(41, SEED, OLD)
    d2, modes2, xy2, X2, _, held2, am2, xm2 = r.geometry(q)
    require(np.array_equal(xy,xy2) and np.array_equal(modes,modes2) and np.array_equal(X,X2) and np.array_equal(held,held2) and all(np.array_equal(u,v) for u,v in zip(xm,xm2)), 'geometry replay')
    v0=q.new_model('LINEAR');v0.load_state_dict(cp['models']['expert_0'],strict=True);v0.eval().requires_grad_(False)
    model.load_state_dict(cp['models']['expert_1'],strict=True);model.eval().requires_grad_(False)
    with torch.no_grad():
        x=q.a.T(X[xm[0]&xm[1]&~held]);teacher=torch.cat([v0.eigenvalue(t[:,0:1],t[:,1:2])[1].reshape(-1) for t in x.split(128)])
    require(len(teacher)==2028 and int((xm[0]&xm[1]&held).sum())==493 and torch.isfinite(teacher).all() and (teacher>0).all(),'teacher overlap')
    checked.update(q.checked)
    print('OVERLAP_TRAIN_ONLY_PASS',len(teacher),flush=True)
    return checked, mb, mt, cp, z, d, modes, xy, X, held, am, xm, model, prefix, teacher, replacements


def fit_overlap(z,model,d,modes,mask,X,held,xm,teacher,oldrow,history):
    from scipy.optimize import minimize, LinearConstraint
    a=z.a;train=a.T(X[xm[1]&~held]);hold=a.T(X[xm[1]&held]);over=xm[0][xm[1]&~held]
    require(int(over.sum())==len(teacher)==2028,'overlap alignment')
    oi=torch.as_tensor(np.flatnonzero(over),dtype=torch.long)
    ax=a.T(d.loc[mask,['Mach','alpha']].to_numpy());target=a.T(d.loc[mask,['cr_ref','ci_ref']].to_numpy())
    W0=z.last_matrix(model);Wref=z.last_matrix(z.original[1]);normref=Wref.square().sum().clamp_min(1e-15)
    Ht=z.cache_fixed_mode(model,train);Ha=z.cache_fixed_mode(model,ax);H=torch.cat([Ha[-1],Ht[-1]],0)
    ca=Ha[-1]@W0.T;ct=Ht[-1]@W0.T
    fa,ra=z.cached_residual(torch.complex(ca[:,0],ca[:,1]),ax,Ha)
    ft,rt=z.cached_residual(torch.complex(ct[:,0],ct[:,1]),train,Ht)
    inc=z.p.physics_diagnostic(a,model,d,mask)
    for k,v in zip(z.KEYS,(fa.mean(),fa.max(),ra.mean(),ra.max())):require(np.isclose(float(v),inc[k],rtol=1e-6,atol=1e-12),'cached physics '+k)
    basea=z.p.physics_diagnostic(a,z.original[1],d,mask);baseh=z.hphys.diagnose(z.original[1],hold)
    old=z.local_eval(model,d,modes,mask,'C2',1);oldpass=old.joint_pass_fd4.to_numpy();oldad=old.joint_pass_ad.to_numpy()
    require(int(oldpass.sum())==oldrow['joint'] and int(old.loc[old.routed,'joint_pass_fd4'].sum())==oldrow['owned_joint'],'incumbent gates')
    tau=torch.minimum(torch.minimum(torch.full_like(target[:,1],.01),.1*target[:,1].abs().clamp_min(.05)),.002/ax[:,1]);sc=.02*torch.linalg.vector_norm(target,dim=1)
    def terms(W):
        pa=Ha[-1]@W.T;pt=Ht[-1]@W.T;err=pa-target
        zz=(err[:,1]/tau).square()+err.square().sum(1)/sc.square()
        anchor=zz.mean()+.5*torch.logsumexp(8*zz,0)/8
        coh=((pt[oi,1]-teacher)/.005).square().mean()
        f,rb=z.cached_residual(torch.complex(pt[:,0],pt[:,1]),train,Ht)
        phy=f.mean()/ft.mean().clamp_min(1e-14)+rb.mean()/rt.mean().clamp_min(1e-14)+.25*f.max()/ft.max().clamp_min(1e-14)+.25*rb.max()/rt.max().clamp_min(1e-14)
        reg=(W-Wref).square().sum()/normref
        return anchor,coh,phy,reg
    best=None;beststate=None
    def measure(phase,rank,weight,fraction):
        nonlocal best,beststate
        W=z.last_matrix(model);require(torch.equal(W[0],W0[0]),'cr row changed')
        df=z.local_eval(model,d,modes,mask,'C2',1);da=z.p.physics_diagnostic(a,model,d,mask);dh=z.hphys.diagnose(model,hold)
        ar,ag=z.b.guard(da,basea);hr,hg=z.b.guard(dh,baseh);rr=df[df.routed]
        anchor,coh,phy,reg=map(float,terms(W));update=float(np.sqrt(reg));mn=float((Ht[-1]@W.T)[:,1].min());ma=float((Ha[-1]@W.T)[:,1].min())
        guard=bool(ag and hg and dh['positive_count']==dh['n'] and min(mn,ma)>=1e-9-1e-12 and update<=2.)
        nr=bool(df.modal_pass_fd4.all() and np.all(df.joint_pass_fd4.to_numpy()[oldpass]) and np.all(df.joint_pass_ad.to_numpy()[oldad]))
        score=anchor+3.*coh+.1*phy+.01*reg
        row=dict(expert=1,phase=phase,rank=rank,physics_weight=.1,coherence_weight=weight,fraction=fraction,solver_ok=True,n=len(df),owned_n=len(rr),spectral=int(df.spectral_pass.sum()),modal=int(df.modal_pass_fd4.sum()),joint=int(df.joint_pass_fd4.sum()),joint_ad=int(df.joint_pass_ad.sum()),owned_joint=int(rr.joint_pass_fd4.sum()),ci_ratio_max=float((df.ci_abs/df.ci_tolerance).max()),complex_max=float(df.c_complex_rel.max()),q_overlap_min=float(df.q_overlap_ad.min()),anchor_ratio_max=ar,holdout_ratio_max=hr,holdout_positive_count=dh['positive_count'],holdout_n=dh['n'],train_ci_min=mn,anchor_ci_min=ma,relative_weight_update=update,anchor_loss=anchor,coherence_loss=coh,physical_loss=phy,selection_score=score,guard=guard,anchor_nonregression=nr)
        require(np.isfinite(score),'finite candidate score');history.append(row);print('C41_OVERLAP_CI_CANDIDATE',row,flush=True)
        if guard and nr and (best is None or score<best['selection_score']-1e-12):best=row;beststate=z.p.clone(model)
    measure('incumbent_R1',0,0.,0.);require(best is not None,'incumbent guard')
    _,sing,Vh=torch.linalg.svd(H,full_matrices=False)
    for rank in (12,16,20,24):
        k=min(rank,int((sing>sing[0]*1e-7).sum()))
        if k<2:continue
        V=Vh[:k].T*(np.sqrt(len(H))/sing[:k])[None,:]
        constraint=LinearConstraint((.01*H@V).numpy(),(1e-9-(H@W0.T)[:,1]).numpy(),np.full(len(H),np.inf))
        def matrix(x):return torch.stack([W0[0],W0[1]+.01*(V@x)])
        def trust(v):return float(.999*4.-(matrix(a.T(v))-Wref).square().sum()/normref)
        def trust_jac(v):
            x=a.T(v);return (-.02*((matrix(x)-Wref)[1]@V)/normref).numpy()
        for weight in (1.,3.,10.):
            def objective(v):
                x=torch.tensor(v,dtype=torch.float64,requires_grad=True);anchor,coh,phy,reg=terms(matrix(x));loss=anchor+weight*coh+.1*phy+.01*reg;grad=torch.autograd.grad(loss,x)[0]
                require(torch.isfinite(loss) and torch.isfinite(grad).all(),'finite objective');return float(loss.detach()),grad.detach().numpy()
            try:sol=minimize(objective,np.zeros(k),jac=True,method='SLSQP',constraints=[constraint,dict(type='ineq',fun=trust,jac=trust_jac)],options=dict(maxiter=150,ftol=1e-10))
            except (ValueError,RuntimeError) as exc:print('OVERLAP_SOLVER_REJECT',k,weight,repr(exc),flush=True);continue
            print('OVERLAP_SOLVER',k,weight,sol.success,sol.status,sol.nit,flush=True)
            if not sol.success or not np.isfinite(sol.x).all() or trust(sol.x)<-1e-7:continue
            for fraction in (1.,.5,.25):
                z.put_matrix(model,matrix(a.T(fraction*sol.x)));measure('overlap_ci',k,weight,fraction)
            z.put_matrix(model,W0)
    model.load_state_dict(beststate,strict=True);require(torch.equal(z.last_matrix(model)[0],W0[0]),'cr row changed')
    return dict(expert=1,selected=best,initial=history[0],training_coordinates=len(train),shared_training_coordinates=len(teacher),heldout_coordinates=len(hold),baseline_anchor=basea,baseline_holdout=baseh,mode_frozen=True,encoder_frozen=True,real_spectrum_frozen=True,trust_reference='HISTORICAL_B1',hard_trust_radius=2.,positivity_floor_training=1e-9,selection='POINTWISE_ANCHOR_NONREGRESSION_COMMON_TRAIN_SCORE')

def train(r):
    require(not OUT.exists(), 'training output exists')
    checked, mb, mt, cp, z, d, modes, xy, X, held, am, xm, model, prefix, teacher, replacements = context(r)
    history=[];oldrow=mb['stages'][1]['selected']
    st=fit_overlap(z,model,d,modes,am[1],X,held,xm,teacher,oldrow,history)
    selected=st['selected'];improved=selected['phase']!='incumbent_R1';state=z.p.clone(model)
    require(selected['guard'] and selected['anchor_nonregression'],'selected guard')
    for scope in ('baseline_anchor','baseline_holdout'):
        current, previous = st[scope], mb['stages'][1][scope]
        require(current.keys() == previous.keys() and all(np.isclose(current[k],previous[k],rtol=1e-8,atol=1e-12) for k in current), 'historical physical baseline changed '+scope)
    require(same_state(state, cp['models']['expert_1'], prefix), 'nonlast B1 weights changed')
    for k in (prefix+'weight',prefix+'bias'):require(torch.equal(state[k][0],cp['models']['expert_1'][k][0]),'B1 cr row changed '+k)
    cpnew = copy.deepcopy(cp)
    cpnew['models']['expert_1'] = state
    require(same_state(cpnew['models']['expert_0'], cp['models']['expert_0']), 'B0 changed')
    # Reconstruct the original C41 architecture, including its selected B0 adapter.
    q = r.stage_module(41, SEED, OLD)
    d2, modes2, xy2, X2, _, held2, am2, xm2 = r.geometry(q)
    require(np.array_equal(xy, xy2) and np.array_equal(modes, modes2) and np.array_equal(X, X2) and np.array_equal(held, held2), 'C41 geometry replay')
    v0 = q.new_model('LINEAR'); v1 = copy.deepcopy(q.original[1])
    v0.load_state_dict(cpnew['models']['expert_0'], strict=True)
    v1.load_state_dict(cp['models']['expert_1'], strict=True)
    for v in (v0, v1): v.eval().requires_grad_(False)
    before = pd.concat([q.local_eval(v,d2,modes2,am2[e],'C2',e) for e,v in enumerate((v0,v1))],ignore_index=True)
    require(int(before.loc[before.routed,'joint_pass_fd4'].sum()) == mt['routed_joint_fd4'], 'original local replay')
    v1.load_state_dict(state, strict=True)
    local = pd.concat([q.local_eval(v,d2,modes2,am2[e],'C2',e) for e,v in enumerate((v0,v1))],ignore_index=True)
    require(np.array_equal(before.modal_pass_fd4,local.modal_pass_fd4), 'local modal gate changed')
    require(np.array_equal(before.loc[before.expert==0,'joint_pass_fd4'],local.loc[local.expert==0,'joint_pass_fd4']), 'B0 local success changed')
    routed = local.loc[local.routed]
    require(len(routed) == routed.anchor_id.nunique() == 50, 'routed budget')
    b1 = local.loc[local.expert==1]
    require(int(b1.joint_pass_fd4.sum()) == selected['joint'] and int(b1.loc[b1.routed,'joint_pass_fd4'].sum()) == selected['owned_joint'], 'selected candidate replay')
    checked.update(q.checked)
    for path, digest in checked.items(): require(r.sha(path) == digest, 'input changed: '+path)
    OUT.mkdir(parents=True, exist_ok=False)
    r.save(OUT/'HISTORY.csv', pd.DataFrame(history)); r.save(OUT/'LOCAL_FINAL.csv', local); r.save(OUT/'ROUTED_FINAL.csv', routed)
    with (OUT/'CANDIDATE.pt').open('xb') as f: torch.save(cpnew, f)
    r.write(OUT/'B1_SELECTION.json', dict(radius=2.0,selected_from='OVERLAP_CI' if improved else 'R1',old=oldrow,new_solver=st,selected=selected,patches=replacements,shared_train_coordinates=2028,shared_holdout_coordinates=493,internal_spectral_distillation=True,new_classical_labels=0,selection_uses_ref2000=False,holdout_used_for_guard_and_selection=True))
    # Retain the C41 evaluator's manifest schema, but explicitly identify the new variant.
    manifest=copy.deepcopy(mt)
    manifest.update(variant=NAME,initialization='FROZEN_C41_B0_AND_OWN_C41_B1_CI_ONLY_OVERLAP',parent=str(OLD/'C41/LINEAR'),hard_trust_radius=2.0,selected_radius=2.0 if improved else 1.0,selected_from='OVERLAP_CI' if improved else 'R1',routed_joint_fd4=int(routed.joint_pass_fd4.sum()),routed_joint_ad=int(routed.joint_pass_ad.sum()),all_physics_guards=bool(mt['new_refinement_guard'] and selected['guard']),source_sha256=checked,artifacts_sha256={v.name:r.sha(v) for v in sorted(OUT.iterdir())})
    manifest['stages'][1]=dict(expert=1,selected=selected,preserved_exactly=not improved,mode_frozen=True,encoder_frozen=True,nonlast_spectral_layers_frozen=True,real_spectrum_frozen=True,internal_spectral_distillation=True)
    r.write(OUT/'MANIFEST.json',manifest)
    print('C41_OVERLAP_CI_TRAIN_COMPLETE','selected_from',manifest['selected_from'],'old_local',oldrow['joint'],'selected_local',selected['joint'],flush=True)


def evaluate(r):
    require(not RES.exists(), 'evaluation output exists')
    checked={}; mt=r.audit(OUT,checked)
    require(mt['variant']==NAME and mt['seed']==SEED and mt['budget']==r.BUDGET and mt['all_physics_guards'], 'variant contract')
    q=r.stage_module(41, SEED, OLD)
    q.direct_eval(RES,'C2',OUT,False)
    me=r.audit(RES,checked); old=r.audit(OLD_EVAL,checked)
    a=pd.read_csv(OLD_EVAL/'POINTWISE.csv').sort_values('sample_id').reset_index(drop=True)
    b=pd.read_csv(RES/'POINTWISE.csv').sort_values('sample_id').reset_index(drop=True)
    require(len(a)==len(b)==2000 and np.array_equal(a.sample_id,b.sample_id) and np.array_equal(a.expert,b.expert),'REF2000 pairing')
    require(np.allclose(a[['Mach','alpha','cr_ref','ci_ref']],b[['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-12),'REF2000 coordinates')
    require(int(a.joint_pass_fd4.sum())==1833,'old REF result')
    mask=a.expert.to_numpy()==0
    require(np.array_equal(a.loc[mask,'joint_pass_fd4'],b.loc[mask,'joint_pass_fd4']),'B0 gate changed')
    require(np.array_equal(a.modal_pass_fd4,b.modal_pass_fd4),'modal gate changed')
    with np.load(OLD_EVAL/'PREDICTIONS.npz',allow_pickle=False) as x,np.load(RES/'PREDICTIONS.npz',allow_pickle=False) as y:
        require(np.array_equal(x['sample_id'],y['sample_id']),'prediction IDs')
        for k in ('cr','ci','p_real','p_imag','q_real','q_imag'):
            require(np.allclose(x[k][mask],y[k][mask],rtol=0,atol=1e-12),'B0 prediction changed '+k)
        for k in ('cr','p_real','p_imag','q_real','q_imag'):
            require(np.allclose(x[k][~mask],y[k][~mask],rtol=0,atol=1e-12),'B1 modal prediction changed '+k)
    ph=pd.read_csv(RES/'PHYSICS_SAMPLE.csv'); joint=int(b.joint_pass_fd4.sum())
    require(joint==me['summary']['joint'] and me['optimizer_steps']==0 and me['checkpoint_selection_after_eval'] is False,'eval contract')
    accepted=bool(joint>=1981 and mt['all_physics_guards'] and ph.exploratory_guard.all())
    report=dict(status='C41_OVERLAP_CI_EVAL_COMPLETE',seed=SEED,budget=r.BUDGET,selected_from=mt['selected_from'],joint=joint,pct=joint/20,old_joint=1833,recovered=int((~a.joint_pass_fd4&b.joint_pass_fd4).sum()),lost=int((a.joint_pass_fd4&~b.joint_pass_fd4).sum()),all_physics_guards=bool(mt['all_physics_guards'] and ph.exploratory_guard.all()),accepted_development=accepted,reference_scope='DEVELOPMENT_NOT_BLIND',robustness_established=False,train_manifest_sha256=r.sha(OUT/'MANIFEST.json'),eval_manifest_sha256=r.sha(RES/'MANIFEST.json'),checkpoint_sha256=r.sha(OUT/'CANDIDATE.pt'))
    r.write(RES.parent/(TAG+'_REPORT.json'),report)
    print(b.groupby('expert')[['spectral_pass','modal_pass_fd4','joint_pass_fd4']].agg(['sum','count']).to_string(),flush=True)
    print('C41_OVERLAP_CI_RESULT',report,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('preflight','train','eval'),required=True);args=ap.parse_args()
    require(Path.cwd().name=='Part_III','repo cwd')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED)
    r=load_replay()
    if args.mode=='preflight':
        require(not OUT.exists() and not RES.exists(),'output exists');context(r);print('C41_OVERLAP_CI_PREFLIGHT_PASS',flush=True)
    elif args.mode=='train':train(r)
    else:evaluate(r)

if __name__=='__main__':main()
