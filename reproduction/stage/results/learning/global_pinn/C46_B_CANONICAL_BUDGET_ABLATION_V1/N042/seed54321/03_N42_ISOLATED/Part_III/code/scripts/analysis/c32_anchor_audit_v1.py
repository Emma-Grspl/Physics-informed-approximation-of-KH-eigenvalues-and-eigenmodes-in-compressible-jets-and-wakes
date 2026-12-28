#!/usr/bin/env python3
"""Read-only audit of the selected A42/B42 models on paired training anchors.
No REF2000 labels, solver calls, parameter updates, or new checkpoints.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd().resolve()
AB = Path('results/analysis/C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json')
AB_SHA = '11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d'
A_CSV = Path('assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv')
B_DATA = Path('assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1')
ATLAS = Path('results/learning/global_pinn/C31_B42_ATLAS_C2_V1/inputs')
Y = np.linspace(-15,15,751)
DT = torch.float64

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C32_AUDIT_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,obj):
    with Path(p).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')
def save(p,d):
    with Path(p).open('x') as f: d.to_csv(f,index=False)
def grid(y): need(np.shape(y)==Y.shape and np.allclose(y,Y,rtol=0,atol=1e-10),'anchor grid')
def fd(p,s=1,order=4):
    q=np.full(p.shape,np.nan+1j*np.nan,dtype=np.complex128)
    if order==2: q[...,s:-s]=(p[...,2*s:]-p[...,:-2*s])/(2*s*.04)
    else: q[...,2*s:-2*s]=(p[...,:-4*s]-8*p[...,s:-3*s]+8*p[...,3*s:-1*s]-p[...,4*s:])/(12*s*.04)
    return q

def canonical(p,branch):
    need(np.shape(p)==Y.shape and np.isfinite(p).all(),'invalid pressure')
    j=400 # y=1
    need(abs(Y[j]-1)<1e-12 and abs(p[j])>1e-12,'gauge')
    p=p/p[j]; sign=-1 if branch=='A' else 1
    reflected=np.concatenate((sign*p[750:375:-1],p[375:]))
    err=float(np.linalg.norm(reflected-p)/np.linalg.norm(p))
    if branch=='A': need(abs(p[375])<=1e-8*max(1.,np.max(abs(p))),'odd center')
    return reflected,err

def modal(p,r,q,qr):
    mask=(abs(Y)<=12+1e-12)&(abs(r)>.02*np.max(abs(r)))
    need(mask.sum()>=2,'empty modal mask')
    u,v=p[mask],r[mask]; a=np.vdot(u,v)/np.vdot(u,u)
    def ov(x,z):
        nx,nz=np.linalg.norm(x),np.linalg.norm(z)
        need(nx>0 and nz>0 and np.isfinite(x).all() and np.isfinite(z).all(),'invalid derivative norm')
        return float(np.clip(abs(np.vdot(x,z))/(nx*nz),0,1))
    x,z=q[mask],qr[mask]
    return dict(p_rel=float(np.linalg.norm(a*u-v)/np.linalg.norm(v)),p_overlap=ov(u,v),q_rel=float(np.linalg.norm(a*x-z)/np.linalg.norm(z)),q_overlap=ov(x,z),q_abs_over_p_ref=float(np.linalg.norm(a*x-z)/np.linalg.norm(v)),q_ref_over_p_ref=float(np.linalg.norm(z)/np.linalg.norm(v)),mask_n=int(mask.sum()))

def spectral(c,r,a):
    d=abs(c.imag-r.imag); reg=d/max(abs(r.imag),.05); om=a*d; ec=abs(c-r)/max(abs(r),1e-12)
    return dict(cr_pred=c.real,ci_pred=c.imag,ci_abs=d,ci_reg=reg,omega_i_abs=om,c_complex_rel=ec,ci_tolerance=min(.01,.1*max(abs(r.imag),.05),.002/a),spectral_pass=bool(d<=.01 and reg<=.1 and om<=.002 and ec<.02 and c.imag>0))

def selftest():
    for b in ('A','B'):
        r=np.sin(Y/3)+.1j*np.sin(Y/5) if b=='A' else 1+.2j*np.cos(Y/3)
        q=np.cos(Y/3)/3+.02j*np.cos(Y/5) if b=='A' else -.2j*np.sin(Y/3)/3
        p,_=canonical(r,b); q=q/r[400]
        mask=abs(Y)<=12
        need(np.max(abs(fd(p)[mask]-q[mask]))<1e-8,'FD selftest')
        m=modal((2+1j)*p,p,(2+1j)*q,q)
        need(m['p_rel']<1e-14 and m['q_rel']<1e-14 and m['q_overlap']>.999999,'alignment selftest')
    need(not spectral(.6+.004j,.6+.001j,1.9)['spectral_pass'],'spectral selftest')
    print('C32_ANALYTICAL_SELFTEST_PASS',flush=True)

def load_inputs(m,checked,inventory):
    def verify(p):
        p=Path(p); k=str(p); need(k in m['source_sha256'],'not frozen: '+k)
        h=sha(p); need(h==m['source_sha256'][k],'hash mismatch '+k); checked[k]=h; return p
    def info(p,z):
        inventory[str(p)]={'keys':{k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files},'stored_derivative_status':'NOT_USED_CHECK_KEYS'}
    a=pd.read_csv(verify(A_CSV)); need(len(a)==42 and a[['Mach','alpha']].drop_duplicates().shape[0]==42,'A budget')
    need(set(a.source)=={'C11_historical','C30J42_new'},'A source types')
    ar=[]; errors=[]
    for row in a.itertuples(index=False):
        historical=row.source=='C11_historical'
        p=verify(Path('classical_ref/modal/C11/slices')/str(row.modal_slice_file) if historical else Path(row.modal_slice_file))
        with np.load(p,allow_pickle=False) as z:
            if str(p) not in inventory: info(p,z)
            grid(z['y']); need(str(z['branch'])=='A','A branch')
            if historical:
                ids=np.atleast_1d(z['global_index']).reshape(-1); ix=np.flatnonzero(ids==int(row.global_index)); need(len(ix)==1,'A gid'); i=int(ix[0])
                raw=np.atleast_2d(z['p_real'])[i]+1j*np.atleast_2d(z['p_imag'])[i]
                val=lambda k: float(np.atleast_1d(z[k]).reshape(-1)[0 if z[k].size==1 else i])
            else:
                need(int(z['candidate_id'])==int(row.candidate_id),'A candidate ID'); raw=z['p_real']+1j*z['p_imag']; val=lambda k:float(z[k])
            for k,w in [('Mach',row.Mach),('alpha',row.alpha),('cr',row.cr_ref),('ci',row.ci_ref)]:
                need(abs(val(k)-float(w))<=1e-10,'A paired '+k+' '+str(p))
        pp,err=canonical(raw,'A'); ar.append(pp); errors.append(err)
    a=a[['Mach','alpha','cr_ref','ci_ref','source']].copy(); a['anchor_id']=np.arange(42); a['raw_reference_parity_delta']=errors
    bp=verify(B_DATA/'MANIFEST.json'); bm=read(bp)
    need(all(bm[k]==42 for k in ('n_unique_anchors','n_spectral_anchors','n_modal_anchors')) and bm['n_spectral_only_anchors']==0,'B budget')
    for name in ('TRAIN_B_42.csv','TRAIN_B_42_MODES.npz'):
        p=verify(B_DATA/name); need(checked[str(p)]==bm['artifact_sha256'][name],'B release digest')
    bcsv=pd.read_csv(verify(B_DATA/'TRAIN_B_42.csv'))
    p=verify(B_DATA/'TRAIN_B_42_MODES.npz')
    with np.load(p,allow_pickle=False) as z:
        info(p,z); grid(z['y']); need(str(z['branch'])=='B','B branch')
        xy=np.column_stack((z['Mach'],z['alpha'])); c=z['cr']+1j*z['ci']; raw=z['p_real']+1j*z['p_imag']; gids=z['global_index']
    need(xy.shape==(42,2) and raw.shape==(42,751) and c.shape==(42,) and len(np.unique(gids))==42,'B shape')
    need(np.array_equal(bcsv.global_index.to_numpy(),gids) and np.allclose(bcsv[['Mach','alpha']].to_numpy(),xy,rtol=0,atol=1e-12),'B CSV pairing')
    for col,values in [('cr_ref',c.real),('ci_ref',c.imag),('cr',c.real),('ci',c.imag)]:
        if col in bcsv: need(np.allclose(bcsv[col],values,rtol=0,atol=1e-10),'B CSV spectral '+col)
    br,errors=zip(*(canonical(v,'B') for v in raw))
    b=pd.DataFrame(dict(Mach=xy[:,0],alpha=xy[:,1],cr_ref=c.real,ci_ref=c.imag,anchor_id=gids,source='B42_PAIRED_RELEASE_V1',raw_reference_parity_delta=errors))
    ap=verify(ATLAS/'ATLAS_PARTITION.npz')
    with np.load(ap,allow_pickle=False) as z:
        need(np.array_equal(z['anchor_xy'],xy) and np.array_equal(z['global_index'],gids),'atlas pairing')
        masks=[z[f'anchor_mask_{e}'].copy() for e in (0,1)]
    need(all(v.shape==(42,) and v.dtype==np.bool_ for v in masks),'atlas masks')
    need([int(x.sum()) for x in masks]==[21,27] and np.all(masks[0]|masks[1]) and (masks[0]&masks[1]).sum()==6,'atlas geometry')
    for d in (a,b): need(len(d)==42 and np.isfinite(d[['Mach','alpha','cr_ref','ci_ref']]).all().all() and (d.alpha>0).all() and (d.ci_ref>0).all() and len(d[['Mach','alpha']].drop_duplicates())==42,'invalid paired data')
    return {'A':(a,np.asarray(ar),[np.ones(42,dtype=bool)]),'B':(b,np.asarray(br),masks)}

def T(x): return torch.as_tensor(x,dtype=DT)
def predict(model,M,a):
    with torch.no_grad(): cr,ci=model.eigenvalue(T([[M]]),T([[a]])); c=complex(cr.item(),ci.item())
    y=T(Y[:,None]).requires_grad_(True); ma=torch.full_like(y,M); aa=torch.full_like(y,a)
    pr,pi=model.mode(ma,aa,y)
    qr=torch.autograd.grad(pr.sum(),y,retain_graph=True)[0]; qi=torch.autograd.grad(pi.sum(),y)[0]
    p=pr.detach().numpy().ravel()+1j*pi.detach().numpy().ravel(); q=qr.detach().numpy().ravel()+1j*qi.detach().numpy().ravel()
    g=p[400]; need(abs(g)>1e-12,'prediction gauge'); return c,p/g,q/g

def evaluate(model,d,ref,mask,branch,seed,e):
    rows=[]
    for i in np.flatnonzero(mask):
        r=d.iloc[i]; c,p,q=predict(model,r.Mach,r.alpha); cr=complex(r.cr_ref,r.ci_ref); v=ref[i]
        s=spectral(c,cr,r.alpha); qref=fd(v); ad=modal(p,v,q,qref); f4=modal(p,v,fd(p),qref); f2=modal(p,v,q,fd(v,1,2)); fc=modal(p,v,q,fd(v,2,4))
        def ok(x): return x['p_rel']<=.35 and x['p_overlap']>=.9 and x['q_overlap']>=.8
        row=dict(branch=branch,seed=seed,expert=e,routed=(branch=='A' or e==int(r.alpha>.1)),**r.to_dict(),**s)
        row.update({k+'_ad':v for k,v in ad.items()}); row.update({k+'_fd4':v for k,v in f4.items()})
        row.update(q_overlap_ad_ref_fd2=f2['q_overlap'],q_overlap_ad_ref_coarse=fc['q_overlap'],modal_pass_ad=ok(ad),modal_pass_fd4=ok(f4),joint_pass_ad=s['spectral_pass'] and ok(ad),joint_pass_fd4=s['spectral_pass'] and ok(f4),reference_stencil_sensitive=(ok(ad)!=ok(f2) or ok(ad)!=ok(fc)))
        mm=(abs(Y)<=12+1e-12)&(abs(v)>.02*np.max(abs(v))); row['autodiff_vs_fd4_rel']=float(np.linalg.norm((q-fd(p))[mm])/max(np.linalg.norm(q[mm]),1e-30)); rows.append(row)
    return rows

def gradient_audit(model,d,ref,mask,branch,seed,e):
    # Each loss is independently differentiated on training anchors. No optimizer.
    from code.models.global_kh_pinn import multiplied_pressure_residual, asymptotic_robin_residual
    model.requires_grad_(True)
    named=list(model.named_parameters()); params=[v for _,v in named]
    terms=['cr_mse','ci_mse','complex_rel_sq','ci_tolerance_sq','pressure_rel_sq','derivative_rel_sq','derivative_overlap_loss','pde','robin']
    accum={k:[torch.zeros_like(p) for p in params] for k in terms}; values={k:0. for k in terms}
    ids=np.flatnonzero(mask); n=len(ids)
    for i in ids:
        r=d.iloc[i]; M,a=float(r.Mach),float(r.alpha); v=ref[i]; qr=fd(v)
        # Fixed deterministic subset of the positive half of the harmonized mask.
        js=np.flatnonzero((Y>=0)&(Y<=12+1e-12)&(abs(v)>.02*np.max(abs(v))))
        need(len(js)>=2,'gradient sample mask'); js=js[np.unique(np.linspace(0,len(js)-1,min(128,len(js))).round().astype(int))]
        ma,aa=T([[M]]),T([[a]]); cr,ci=model.eigenvalue(ma,aa); dc=cr-r.cr_ref; di=ci-r.ci_ref
        tau=min(.01,.1*max(abs(r.ci_ref),.05),.002/a)
        losses=dict(cr_mse=dc.square().mean(),ci_mse=di.square().mean(),complex_rel_sq=((dc.square()+di.square())/max(r.cr_ref**2+r.ci_ref**2,1e-24)).mean(),ci_tolerance_sq=(di/tau).square().mean())
        y=T(Y[js,None]).requires_grad_(True); pr,pi=model.mode(torch.full_like(y,M),torch.full_like(y,a),y)
        qre=torch.autograd.grad(pr.sum(),y,create_graph=True,retain_graph=True)[0]; qim=torch.autograd.grad(pi.sum(),y,create_graph=True,retain_graph=True)[0]
        p=torch.complex(pr.ravel(),pi.ravel()); q=torch.complex(qre.ravel(),qim.ravel()); vp=torch.tensor(v[js]); vq=torch.tensor(qr[js]); align=torch.vdot(p,vp)/torch.vdot(p,p)
        sq=lambda x: x.abs().square().sum()
        losses.update(pressure_rel_sq=sq(align*p-vp)/sq(vp).clamp_min(1e-30),derivative_rel_sq=sq(align*q-vq)/sq(vq).clamp_min(1e-30),derivative_overlap_loss=1-torch.vdot(q,vq).abs().square()/(sq(q)*sq(vq)).clamp_min(1e-60))
        y=T(np.linspace(0,15,64)[:,None]).requires_grad_(True); mt=torch.full_like(y,M); at=torch.full_like(y,a); out=model(mt,at,y)
        rr,ri=multiplied_pressure_residual(M=mt,alpha=at,y=y,**out); losses['pde']=(rr.square()+ri.square()).mean()
        y=T([[15.]]).requires_grad_(True); out=model(ma,aa,y); rr,ri=asymptotic_robin_residual(M=ma,alpha=aa,y=y,**out); losses['robin']=(rr.square()+ri.square()).mean()
        for j,k in enumerate(terms):
            v=losses[k]; need(torch.isfinite(v).item(),'nonfinite '+k)
            gg=torch.autograd.grad(v,params,allow_unused=True,retain_graph=(j<len(terms)-1))
            values[k]+=float(v.detach())/n
            for dst,g in zip(accum[k],gg):
                if g is not None: need(torch.isfinite(g).all().item(),'nonfinite gradient '+k); dst.add_(g.detach(),alpha=1/n)
    rows=[]
    for k in terms:
        row=dict(branch=branch,seed=seed,expert=e,n_local=n,loss=k,loss_mean=values[k]); gs=accum[k]
        for group in ('encoder','spectral_head','mode_head'):
            row[group+'_grad_l2']=float(np.sqrt(sum(float(g.square().sum()) for (name,_),g in zip(named,gs) if name.startswith(group+'.'))))
        row['total_grad_l2']=float(np.sqrt(sum(float(g.square().sum()) for g in gs))); rows.append(row)
    model.requires_grad_(False)
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--selftest',action='store_true'); ap.add_argument('--out',type=Path); a=ap.parse_args(); selftest()
    if a.selftest:return
    need(ROOT.name=='Part_III','run from repository root'); need(a.out is not None and not a.out.exists(),'new output required')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    need(sha(AB)==AB_SHA,'AB freeze hash'); m=read(AB); need(m['status']=='FINAL_AB_BASELINES_FROZEN' and m['budget']==dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0) and m['routing_cut']==.1,'freeze metadata')
    checked={str(AB):AB_SHA}; inventory={}
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']: need(sha(k)==m['runtime_sources_sha256'][k],'runtime '+k)
        else: need(k=='code/__init__.py' and Path(k).is_file(),'unexpected runtime source')
        checked[k]=sha(k)
    need((ROOT/'code/__init__.py').stat().st_size==0,'unexpected code package init')
    # PyTorch may already have imported the Python standard-library code module.
    # Keep its console API and expose the verified repository package path.
    import code as package
    package.__path__=[str(ROOT/'code')]
    sys.path.insert(0,str(ROOT))
    inputs=load_inputs(m,checked,inventory); print('C32_PAIRED_INPUTS_PASS A42 B42',flush=True)
    from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
    from code.models.global_kh_pinn import GlobalKHPINN
    rows=[]; grads=[]; geometry=[]; coverage=[]
    for b,(d,ref,masks) in inputs.items():
        xy=d[['Mach','alpha']].to_numpy(); z=xy.copy()
        if b=='B':z[:,1]=np.log10(z[:,1])
        scale=np.ptp(z,axis=0); need(np.all(scale>0),'degenerate geometry'); z=(z-z.min(axis=0))/scale
        distances=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=-1); np.fill_diagonal(distances,np.inf)
        for i,r in d.iterrows(): geometry.append(dict(branch=b,**r.to_dict(),local_expert0=bool(masks[0][i]),local_expert1=bool(b=='B' and masks[1][i]),nearest_other_anchor_norm=float(distances[i].min())))
        edges=[0,.467,.879,1.048,1.628,2.] if b=='A' else [0,.00443,.00784,.0534,.15,1.]
        for lo,hi in zip(edges[:-1],edges[1:]):
            sel=(d.alpha>lo)&(d.alpha<=hi); coverage.append(dict(branch=b,alpha_lo=lo,alpha_hi=hi,n_anchors=int(sel.sum()),ci_ref_min=float(d.loc[sel,'ci_ref'].min()) if sel.any() else np.nan,ci_ref_max=float(d.loc[sel,'ci_ref'].max()) if sel.any() else np.nan))
        for seed,rec in m['models'][b].items():
            cp=rec['checkpoint']; need(sha(cp)==rec['checkpoint_sha256'],'checkpoint '+cp); checked[cp]=rec['checkpoint_sha256']; ck=torch.load(cp,map_location='cpu',weights_only=False)
            if b=='A':
                need(ck['model_class']=='GlobalKHPINNACoreFactorSpectralV1' and ck['budget']==42,'A metadata'); models=[GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).double()]; models[0].load_state_dict(ck['model'],strict=True)
            else:
                need(ck['branch']=='B' and ck['budget']==42 and ck['n_experts']==2 and ck['spectral_anchors']==ck['modal_anchors']==42 and ck['spectral_only_anchors']==0,'B metadata'); need(ck['config']==dict(M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999),'B config'); models=[GlobalKHPINN(branch='B',**ck['config']).double() for _ in masks]
                for e,model in enumerate(models): model.load_state_dict(ck['models'][f'expert_{e}'],strict=True)
            for e,model in enumerate(models):
                model.eval().requires_grad_(False); need(sum(p.numel() for p in model.parameters())==189924,'parameter count'); before={k:v.detach().clone() for k,v in model.state_dict().items()}
                rr=evaluate(model,d,ref,masks[e],b,int(seed),e); rows.extend(rr)
                grads.extend(gradient_audit(model,d,ref,masks[e],b,int(seed),e)); need(all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),'parameter mutation')
                print('C32_EXPERT_AUDIT_PASS',b,seed,e,len(rr),'AD_JOINT',sum(r['joint_pass_ad'] for r in rr),'FD_JOINT',sum(r['joint_pass_fd4'] for r in rr),flush=True)
    df=pd.DataFrame(rows); routed=df[df.routed].copy(); need(len(df)==186 and len(routed)==168,'anchor evaluation count'); need(routed.groupby(['branch','seed']).size().eq(42).all(),'routed budget')
    summ=[]
    for (b,s,e),g in df.groupby(['branch','seed','expert']):
        summ.append(dict(branch=b,seed=s,scope=f'expert_{e}',n=len(g),spectral_pass=int(g.spectral_pass.sum()),modal_ad=int(g.modal_pass_ad.sum()),joint_ad=int(g.joint_pass_ad.sum()),joint_fd4=int(g.joint_pass_fd4.sum()),q_overlap_ad_min=g.q_overlap_ad.min(),ci_reg_max=g.ci_reg.max(),omega_i_abs_max=g.omega_i_abs.max(),ad_fd_classification_changes=int((g.joint_pass_ad!=g.joint_pass_fd4).sum())))
    for (b,s),g in routed.groupby(['branch','seed']):
        summ.append(dict(branch=b,seed=s,scope='routed',n=len(g),spectral_pass=int(g.spectral_pass.sum()),modal_ad=int(g.modal_pass_ad.sum()),joint_ad=int(g.joint_pass_ad.sum()),joint_fd4=int(g.joint_pass_fd4.sum()),q_overlap_ad_min=g.q_overlap_ad.min(),ci_reg_max=g.ci_reg.max(),omega_i_abs_max=g.omega_i_abs.max(),ad_fd_classification_changes=int((g.joint_pass_ad!=g.joint_pass_fd4).sum())))
    # Verify every input again before publishing results.
    for p,h in checked.items(): need(sha(p)==h,'input changed '+p)
    a.out.mkdir(parents=True,exist_ok=False); out=a.out
    for name,d in [('ANCHOR_POINTWISE.csv',df),('ROUTED_ANCHORS.csv',routed),('SUMMARY.csv',pd.DataFrame(summ)),('LOSS_GRADIENTS.csv',pd.DataFrame(grads)),('ANCHOR_GEOMETRY.csv',pd.DataFrame(geometry)),('ALPHA_COVERAGE.csv',pd.DataFrame(coverage))]:save(out/name,d)
    write(out/'NPZ_INVENTORY.json',inventory)
    write(out/'MANIFEST.json',dict(status='C32_ANCHOR_AUDIT_COMPLETE',budget=m['budget'],n_models=4,n_experts=7,n_local_evaluations=len(df),n_routed_evaluations=len(routed),derivative_reference='FD4 on frozen pressure; FD2 and stride2 FD4 sensitivity; no exact classical derivative claimed',gradient_scope='unweighted candidate losses, deterministic anchor-only subsets, not historical weighted optimizer gradient',A_ancestry_caveat=m['A_ancestry_caveat'],reference_test_labels_read=False,optimizer_steps=0,new_shooting=0,source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={p.name:sha(p) for p in sorted(out.iterdir())}))
    print(pd.DataFrame(summ).to_string(index=False)); print('C32_ANCHOR_AUDIT_COMPLETE',len(df),len(routed)); print('NO_REF2000_LABELS NO_TRAINING NO_NEW_SHOOTING NO_FROZEN_FILES_MODIFIED')
if __name__=='__main__':main()
