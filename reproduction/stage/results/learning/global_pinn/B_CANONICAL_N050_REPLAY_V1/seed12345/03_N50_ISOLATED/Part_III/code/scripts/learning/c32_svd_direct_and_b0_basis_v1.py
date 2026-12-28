#!/usr/bin/env python3
"""C32: frozen SVD direct development evaluation OR paired-anchor-only B0 basis pilot.
No classical root search. Independent outputs. Run from $WORK/Part_III.
"""
import argparse, copy, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from numpy.polynomial import Polynomial, Chebyshev

AN=Path('results/analysis')
LE=Path('results/learning/global_pinn')
PRE=LE/'C32_HARMONIZED_DIRECT_SVD_GUARDED_V1'
AUD=Path('code/scripts/analysis/c32_anchor_audit_v1.py')
PIL=Path('code/scripts/learning/c32_head_capacity_pilot_v1.py')
SVD=Path('code/scripts/learning/c32_svd_guarded_pilot_v1.py')
HAR=Path('code/scripts/analysis/c31_harmonized_metrics_fix1.py')
AB=AN/'C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json'
REF=AN/'C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
FIX=AN/'C31_AB_FINAL_REF2000_3METHODS_FIX1'
BF=AN/'C31_AB_FINAL_BENCHMARK_FREEZE_V1/MANIFEST.json'
HIST=AN/'C31_AB_HARMONIZED_METRICS_FIX1'
HASHES={str(AUD):'22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820',str(PIL):'db6fa14751471fddcf599079b248c12ea7d9fcdce66a659d18b868e90a3105de',str(SVD):'1e461c8c005cb2ba6d59cfb12af7c527a1b5828c708292fbf519d978e29b0054',str(HAR):'0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049',str(AB):'11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d'}
PHYS=('pde_mean','pde_max','robin_mean','robin_max')

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C32_BASIS_STOP: '+str(msg))

def sha(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())
def write(path,obj):
    with Path(path).open('x') as f: json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')
def save(path,df): df.to_csv(path,index=False,mode='x')

def verify(path,digest,checked):
    path=str(path); need(not Path(path).is_absolute() and '..' not in Path(path).parts,'nonrelative source '+path)
    need(sha(path)==digest,'digest '+path); checked[path]=digest

def initialize(branch,mode):
    need(Path.cwd().name=='Part_III','repository')
    checked={}
    for path,h in HASHES.items():
        if mode=='basis' and path==str(HAR): continue
        verify(path,h,checked)
    a=load(AUD,'c32a'); p=load(PIL,'c32p'); s=load(SVD,'c32s')
    a.selftest(); m=read(AB); need(m['budget']==dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0) and m['routing_cut']==.1,'paired budget')
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']: verify(k,m['runtime_sources_sha256'][k],checked)
        else: need(k=='code/__init__.py' and Path(k).stat().st_size==0,'runtime package'); checked[k]=sha(k)
    import code as package
    package.__path__=[str(Path.cwd()/'code')]; sys.path.insert(0,str(Path.cwd()))
    seed=int(m['primary_seeds'][branch]); need(seed=={'A':12345,'B':34567}[branch],'seed')
    rec=m['models'][branch][str(seed)]; verify(rec['checkpoint'],rec['checkpoint_sha256'],checked)
    original=p.setup(m,branch,seed); models=copy.deepcopy(original)
    parent=PRE/f'{branch}_seed{seed}'; pm=read(parent/'MANIFEST.json')
    need(pm['status']=='C32_SVD_GUARDED_PILOT_COMPLETE' and pm['branch']==branch and pm['seed']==seed and pm['budget']==m['budget'] and pm['script_sha256']==HASHES[str(SVD)] and pm['all_physics_guards'] and not pm['reference_test_labels_read'] and pm['new_shooting']==0,'SVD provenance')
    need(pm['routed_joint_fd4']=={'A':42,'B':36}[branch],'SVD anchor replay metadata')
    checked[str(parent/'MANIFEST.json')]=sha(parent/'MANIFEST.json')
    for path,h in pm['source_sha256'].items():
        if mode=='basis': need(not any(t in path.upper() for t in ('REF2000','V55','BENCHMARK')),'unexpected reference source '+path)
        verify(path,h,checked)
    for name,h in pm['artifacts_sha256'].items(): verify(parent/name,h,checked)
    cp=torch.load(parent/'SVD_PILOT_CANDIDATE.pt',map_location='cpu',weights_only=False)
    need(cp['status']=='SVD_ANCHOR_PILOT_NOT_RELEASE' and cp['branch']==branch and cp['seed']==seed and cp['budget']==42,'candidate metadata')
    verify(cp['parent'],cp['parent_sha256'],checked)
    for e,v in enumerate(models): v.load_state_dict(cp['models'][f'expert_{e}'],strict=True)
    for v in original+models: v.eval().requires_grad_(False)
    print('C32_SVD_PARENT_PROVENANCE_PASS',branch,seed,flush=True)
    return a,p,s,m,seed,original,models,checked,parent

def guard(phys,original):
    ratio=max(phys[k]/max(original[k],1e-15) for k in PHYS)
    return float(ratio),bool(all(phys[k]<=2*original[k]+1e-12 for k in PHYS))

def direct_eval(out,b):
    a,p,s,m,seed,original,models,checked,parent=initialize(b,'eval'); h=load(HAR,'harm')
    # Use the original label-free FIX1 inputs; score only after predictions are fixed.
    verify(BF,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8',checked)
    bf=read(BF); protocol=FIX/'PROTOCOL.json'; verify(protocol,bf['source_sha256'][str(protocol)],checked)
    prot=read(protocol); inp=FIX/'inputs'/f'{b}.npz'; verify(inp,prot['inputs_sha256'][str(inp)],checked)
    with np.load(inp,allow_pickle=False) as z: ids=z['sample_id']; xy=z['xy']; y=z['y']
    need(np.array_equal(ids,np.arange(0 if b=='A' else 2000,2000 if b=='A' else 4000)) and xy.shape==(2000,2),'FIX1 coordinates')
    h.native_grid(y)
    c=[]; pp=[]; qq=[]; expert=[]
    for i,(M,alpha) in enumerate(xy):
        e=0 if b=='A' else int(alpha>.1); v,pr,q=a.predict(models[e],float(M),float(alpha)); c.append(v); pp.append(pr); qq.append(q); expert.append(e)
        if (i+1)%500==0: print('C32_DIRECT_PREDICTED',b,i+1,flush=True)
    c=np.asarray(c); pp=np.asarray(pp); qq=np.asarray(qq)
    need(np.isfinite(c).all() and np.isfinite(pp).all() and np.isfinite(qq).all(),'finite predictions')
    # No ref data were accessed by this evaluation until this point.
    vm=REF/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(vm,m['source_sha256'][str(vm)],checked); v=read(vm)
    rp=REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; mp=REF/f'MODES_{b}_2000_QC_PROVISIONAL.npz'
    for path in (rp,mp): verify(path,m['source_sha256'][str(path)],checked); need(checked[str(path)]==v['output_sha256'][path.name],'V55 output provenance')
    ref=pd.read_csv(rp); ref=ref[ref.branch==b].sort_values('sample_id').reset_index(drop=True)
    need(np.array_equal(ref.sample_id,ids) and np.allclose(ref[['Mach','alpha']],xy,rtol=0,atol=1e-12),'V55 pairing')
    with np.load(mp,allow_pickle=False) as z:
        need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'V55 mode alignment'); rr=z['p_real']+1j*z['p_imag']
    r,yfull=h.reflect(rr,y,b); need(np.allclose(yfull,a.Y,rtol=0,atol=1e-12),'full grid')
    hm=read(HIST/'MANIFEST.json'); need(hm['status']=='HARMONIZED_FD_POSTPROCESS_COMPLETE','harmonized provenance')
    checked[str(HIST/'MANIFEST.json')]=sha(HIST/'MANIFEST.json')
    oldname=f'BENCHMARK/{b}_direct_2000.csv'; verify(HIST/oldname,hm['artifacts_sha256'][oldname],checked)
    old=pd.read_csv(HIST/oldname); need(np.array_equal(old.sample_id,ids) and np.allclose(old[['Mach','alpha']],xy,rtol=0,atol=1e-12),'historical geometry')
    oldflag=old.harmonized_joint_pass_fd4.to_numpy(dtype=bool); need(old.harmonized_joint_pass_fd4.isin([True,False]).all() and oldflag.sum()=={'A':1685,'B':1160}[b],'historical harmonized count')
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
    summary=dict(branch=b,seed=seed,n=2000,old_joint=int(oldflag.sum()),spectral=int(d.spectral_pass.sum()),modal=int(d.modal_pass_fd4.sum()),joint=int(d.joint_pass_fd4.sum()),joint_ad=int(d.joint_pass_ad.sum()),joint_fd2=int(d.joint_pass_fd2.sum()),joint_fd4_coarse=int(d.joint_pass_fd4_coarse.sum()),recovered=int((d.transition=='RECOVERED').sum()),lost=int((d.transition=='LOST').sum()),passes_strict_99=bool(d.joint_pass_fd4.sum()>=1981))
    for path,x in checked.items(): need(sha(path)==x,'source changed '+path)
    out.mkdir(parents=True,exist_ok=False); save(out/'POINTWISE.csv',d); save(out/'SUMMARY.csv',pd.DataFrame([summary])); save(out/'PHYSICS_SAMPLE.csv',pd.DataFrame(phys))
    with (out/'PREDICTIONS.npz').open('xb') as f: np.savez_compressed(f,sample_id=ids,y=a.Y,cr=c.real,ci=c.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
    manifest=dict(status='C32_SVD_DIRECT_DEVELOPMENT_COMPLETE',budget=m['budget'],summary=summary,physics_scope='every tenth FIX1 coordinate, routed expert, historical relative diagnostics; not certification',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,reference_labels_for_training=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print(pd.DataFrame([summary]).to_string(index=False),flush=True); print(pd.DataFrame(phys).to_string(index=False),flush=True); print('C32_SVD_DIRECT_DEVELOPMENT_COMPLETE',b,summary['joint'],flush=True)

# A fixed RBF neural feature map on the 21 local paired anchor coordinates.
# No reference values are stored in the model, only weights and feature centers.
def features_np(x,centers,width):
    return np.concatenate((np.ones((len(x),1)),x,np.exp(-.5*np.sum((x[:,None,:]-centers[None,:,:])**2,axis=-1)/width**2)),axis=1)

def polynomial_coeffs(kmax):
    t=Polynomial([0.,1.]); gauge=1/225
    return np.stack([np.pad(((t-gauge)*Chebyshev.basis(k).convert(kind=Polynomial)(2*t-1)).coef,(0,kmax+1-len(((t-gauge)*Chebyshev.basis(k).convert(kind=Polynomial)(2*t-1)).coef))) for k in range(kmax)])

def spatial_np(y,coeff):
    t=(y/15.)**2; ps=[]; qs=[]; ss=[]
    for c in coeff:
        f=Polynomial(c); fp=f.deriv(); fpp=fp.deriv(); ps.append(f(t)); qs.append(fp(t)*2*y/225); ss.append(fpp(t)*(2*y/225)**2+fp(t)*2/225)
    return np.stack(ps,axis=1),np.stack(qs,axis=1),np.stack(ss,axis=1)

class BasisB0(torch.nn.Module):
    def __init__(self,base,centers,lo,span,width,coeff,wr,wi):
        super().__init__(); self.base=base
        for k,x in [('centers',centers),('lo',lo),('span',span),('width',width),('coeff',coeff),('wr',wr),('wi',wi)]: self.register_buffer(k,torch.as_tensor(x,dtype=torch.float64).clone())
        self.register_buffer('mr',torch.zeros((len(wr),len(coeff)),dtype=torch.float64)); self.register_buffer('mi',torch.zeros_like(self.mr))
    def features(self,M,alpha):
        x=(torch.cat((M,torch.log10(alpha)),dim=-1)-self.lo)/self.span
        rb=torch.exp(-.5*(x[...,None,:]-self.centers).square().sum(-1)/self.width.square())
        return torch.cat((torch.ones_like(M),x,rb),dim=-1)
    def eigenvalue(self,M,alpha):
        f=self.features(M,alpha); cr,_=self.base.eigenvalue(M,alpha)
        # Positive spectral head, bounded exponent for numerical safety only.
        return cr+(f@self.wr)[...,None],.01*torch.exp((f@self.wi).clamp(-30.,5.))[...,None]
    def mode(self,M,alpha,y):
        f=self.features(M,alpha); pr,pi=self.base.mode(M,alpha,y); t=(y/15.).square()
        # Factor the gauge explicitly rather than relying on polynomial cancellation.
        ts=2*t-1; v=[torch.ones_like(ts)]
        if len(self.coeff)>1:v.append(ts)
        for _ in range(2,len(self.coeff)):v.append(2*ts*v[-1]-v[-2])
        phi=torch.cat(v,dim=-1)*(t-1/225)
        return pr+alpha*((f@self.mr)*phi).sum(-1,keepdim=True),pi+alpha*((f@self.mi)*phi).sum(-1,keepdim=True)
    def forward(self,M,alpha,y):
        cr,ci=self.eigenvalue(M,alpha); pr,pi=self.mode(M,alpha,y); return dict(cr=cr,ci=ci,pr=pr,pi=pi)

def fields(model,xy,y):
    yy=torch.as_tensor(y,dtype=torch.float64)[None,:,None].expand(len(xy),-1,-1).clone().requires_grad_(True)
    ma=torch.as_tensor(xy[:,0],dtype=torch.float64)[:,None,None].expand_as(yy); aa=torch.as_tensor(xy[:,1],dtype=torch.float64)[:,None,None].expand_as(yy)
    pr,pi=model.mode(ma,aa,yy); out=[]
    for v in (pr,pi):
        q=torch.autograd.grad(v.sum(),yy,create_graph=True,retain_graph=True)[0]; qq=torch.autograd.grad(q.sum(),yy,retain_graph=True)[0]
        out.append([z.detach().numpy()[...,0] for z in (v,q,qq)])
    return tuple(out[0][i]+1j*out[1][i] for i in range(3))

def basis_design(F,alpha,sp): return (alpha[:,None,None,None]*F[:,None,:,None]*sp[None,:,None,:]).reshape(len(F),len(sp),-1)

def residual_coeff(xy,c,y):
    U=1/np.cosh(y)**2; Up=-2*U*np.tanh(y); d=U[None,:]-c[:,None]; h=1-xy[:,0,None]**2*d*d
    return d,-2*Up[None,:],-xy[:,1,None]**2*d*h

def assemble_modal(a,base,model,xy,F,coeff,ref,original):
    # Exact linear operator for the repository's multiplied PDE at fixed c.
    y=a.Y[375:]; p,q,_=fields(base,xy,y); ph,dph,_=spatial_np(y,coeff); X=basis_design(F,xy[:,1],ph); Q=basis_design(F,xy[:,1],dph)
    refp=ref[:,375:]; refq=a.fd(ref)[:,375:]; mask=(y[None,:]<=12+1e-12)&(abs(refp)>.02*np.max(abs(ref),axis=1)[:,None]); parity=np.sqrt(np.where(y==0,1.,2.))[None,:]
    wp=parity/np.maximum(np.sqrt(np.sum(np.where(mask,abs(refp*parity)**2,0),axis=1,keepdims=True)),1e-30)/.05
    wq=parity/np.maximum(np.sqrt(np.sum(np.where(mask,abs(refq*parity)**2,0),axis=1,keepdims=True)),1e-30)
    D=np.concatenate(((X*wp[...,None])[mask],(Q*wq[...,None])[mask]),axis=0).astype(np.complex128)
    target=np.concatenate(((refp-p)[mask]*np.broadcast_to(wp,mask.shape)[mask],(refq-q)[mask]*np.broadcast_to(wq,mask.shape)[mask]))
    with torch.no_grad(): cr,ci=model.eigenvalue(torch.tensor(xy[:,0,None]),torch.tensor(xy[:,1,None])); c=(cr.numpy()+1j*ci.numpy()).ravel()
    yp=np.linspace(0,15,64); bp,bq,bqq=fields(base,xy,yp); f0,f1,f2=spatial_np(yp,coeff); D0,D1,D2=[basis_design(F,xy[:,1],z) for z in (f0,f1,f2)]; C2,C1,C0=residual_coeff(xy,c,yp)
    dp=(C2[...,None]*D2+C1[...,None]*D1+C0[...,None]*D0).reshape(-1,D.shape[1]); rp=(C2*bqq+C1*bq+C0*bp).ravel(); wp=1/np.sqrt(64*max(original['pde_mean'],1e-15))
    kap=xy[:,1]*np.sqrt(1-xy[:,0]**2*c*c+0j); dr=D1[:,-1,:]+kap[:,None]*D0[:,-1,:]; rr=bq[:,-1]+kap*bp[:,-1]; wb=1/np.sqrt(max(original['robin_mean'],1e-15))
    G=np.concatenate((dp*wp,dr*wb)); g=-np.concatenate((rp*wp,rr*wb))
    need(np.isfinite(D).all() and np.isfinite(target).all() and np.isfinite(G).all() and np.isfinite(g).all(),'modal design finite')
    return D,target,G,g

def ridge(X,target,reg):
    # Relative Tikhonov regularization, SVD solves complex or real designs.
    U,s,Vh=np.linalg.svd(X,full_matrices=False); need(len(s)>0 and s[0]>0,'degenerate design'); d=Vh.conj().T@((s/(s*s+(reg*s[0])**2))*(U.conj().T@target)); return d,s

def basis_pilot(out):
    a,p,s,m,seed,original,models,checked,parent=initialize('B','basis'); d,ref,masks=a.load_inputs(m,checked,{})['B']; base=models[0]; e1=models[1]; ids=np.flatnonzero(masks[0]); ds=d.iloc[ids]; xy=ds[['Mach','alpha']].to_numpy(dtype=float); r=ref[ids]; need(len(xy)==21,'B0 budget')
    orig=p.physics_diagnostic(a,original[0],d,masks[0]); orig1=p.physics_diagnostic(a,original[1],d,masks[1]); e1before=p.clone(e1)
    def measure(v,phase,**meta):
        v.eval().requires_grad_(False); z=pd.DataFrame(a.evaluate(v,d,ref,masks[0],'B',seed,0)); phys=p.physics_diagnostic(a,v,d,masks[0]); ratio,ok=guard(phys,orig)
        row=dict(phase=phase,**meta,spectral=int(z.spectral_pass.sum()),modal=int(z.modal_pass_ad.sum()),joint=int(z.joint_pass_ad.sum()),joint_fd4=int(z.joint_pass_fd4.sum()),ci_ratio_max=float((z.ci_abs/z.ci_tolerance).max()),complex_max=float(z.c_complex_rel.max()),ci_min=float(z.ci_pred.min()),p_rel_max=float(z.p_rel_ad.max()),q_rel_mean=float(z.q_rel_ad.mean()),q_overlap_min=float(z.q_overlap_ad.min()),**phys,physics_ratio_max=ratio,physics_guard=ok)
        history.append(row); print('C32_B0_BASIS_BLOCK',row,flush=True); return row
    def rank(z):return (min(z['joint'],z['joint_fd4']),z['spectral'],z['modal'],-max(z['ci_ratio_max'],z['complex_max']/.02),-z['physics_ratio_max'],-z['q_rel_mean'])
    history=[]; before=measure(base,'svd_parent'); need(before['joint']==15 and before['modal']==20 and before['physics_guard'],'B0 parent anchor replay')
    best=before; best_model=base; best_raw=before
    coeff=polynomial_coeffs(8); x=np.column_stack((xy[:,0],np.log10(xy[:,1]))); lo=x.min(0); span=np.ptp(x,axis=0); need(np.all(span>0),'coordinate scale'); centers=(x-lo)/span
    with torch.no_grad(): cr0,_=base.eigenvalue(torch.tensor(xy[:,0,None]),torch.tensor(xy[:,1,None])); cr0=cr0.numpy().ravel()
    cr=ds.cr_ref.to_numpy(); ci=ds.ci_ref.to_numpy(); tau=np.minimum(np.minimum(.01,.1*np.maximum(abs(ci),.05)),.002/xy[:,1]); cscale=.02*np.hypot(cr,ci); sw=np.maximum(ci/np.minimum(tau,cscale),.1)
    candidates=[]; conditioning=[]
    for width in (.12,.25,.5):
        F=features_np(centers,centers,width)
        for reg in (1e-2,1e-3,1e-4):
            wr,sr=ridge(F/cscale[:,None],(cr-cr0)/cscale,reg); wi,si=ridge(F*sw[:,None],np.log(ci/.01)*sw,reg)
            # Avoid huge unregularized spectral coefficients. Positivity follows from exp.
            norm=float(np.hypot(np.linalg.norm(wr),np.linalg.norm(wi))); conditioning.append(dict(width=width,reg=reg,cr_condition=float(sr[0]/max(sr[-1],1e-300)),log_ci_condition=float(si[0]/max(si[-1],1e-300)),weight_norm=norm))
            if not np.isfinite(norm) or norm>100: print('C32_B0_SPECTRAL_TRUST_SKIP',width,reg,norm,flush=True); continue
            v=BasisB0(base,centers,lo,span,width,coeff,wr,wi).eval().requires_grad_(False); row=measure(v,'spectral_basis',width=width,reg=reg,weight_norm=norm)
            if rank(row)>rank(best_raw):best_raw=row
            if row['physics_guard'] and rank(row)>rank(best):best=row;best_model=copy.deepcopy(v)
            candidates.append((row,v,F))
    need(candidates,'no spectral candidate')
    # Predeclare: take the top spectral candidate for each width, ranked only on training anchors.
    for width in (.12,.25,.5):
        group=[c for c in candidates if c[0]['width']==width]
        if not group: continue
        row,v,F=max(group,key=lambda z:(z[0]['spectral'],-max(z[0]['ci_ratio_max'],z[0]['complex_max']/.02),-z[0]['weight_norm']))
        D,target,G,g=assemble_modal(a,base,v,xy,F,coeff,r,orig)
        for weight in (1.,10.,100.):
            X=np.concatenate((D,np.sqrt(weight)*G)); y=np.concatenate((target,np.sqrt(weight)*g)); U,sv,Vh=np.linalg.svd(X,full_matrices=False); rhs=U.conj().T@y
            for reg in (1e-3,1e-4,1e-5):
                w=Vh.conj().T@((sv/(sv*sv+(reg*sv[0])**2))*rhs); need(np.isfinite(w).all(),'nonfinite modal coefficients'); norm=float(np.linalg.norm(w))
                if norm>1e4: print('C32_B0_MODAL_TRUST_SKIP',width,weight,reg,norm,flush=True); continue
                with torch.no_grad(): v.mr.copy_(torch.tensor(w.real.reshape(v.mr.shape))); v.mi.copy_(torch.tensor(w.imag.reshape(v.mi.shape)))
                z=measure(v,'modal_basis',width=width,reg=row['reg'],modal_reg=reg,physics_weight=weight,weight_norm=row['weight_norm'],modal_weight_norm=norm)
                if rank(z)>rank(best_raw):best_raw=z
                if z['physics_guard'] and rank(z)>rank(best):best=z;best_model=copy.deepcopy(v)
    need(all(torch.equal(v,e1before[k]) for k,v in e1.state_dict().items()),'B1 mutated')
    local=pd.DataFrame(a.evaluate(best_model,d,ref,masks[0],'B',seed,0)+a.evaluate(e1,d,ref,masks[1],'B',seed,1)); routed=local[local.routed].copy(); need(len(local)==48 and len(routed)==42,'local/routed counts')
    e1phys=p.physics_diagnostic(a,e1,d,masks[1]); need(guard(e1phys,orig1)[1] and int(local[local.expert==1].joint_pass_ad.sum())==27,'B1 replay')
    for path,x in checked.items(): need(sha(path)==x,'source changed '+path)
    out.mkdir(parents=True,exist_ok=False); save(out/'HISTORY.csv',pd.DataFrame(history)); save(out/'CONDITIONING.csv',pd.DataFrame(conditioning)); save(out/'LOCAL_FINAL.csv',local); save(out/'ROUTED_FINAL.csv',routed)
    architecture='RBF_LOG_ALPHA_POSITIVE_CI_MODAL_CORRECTION' if isinstance(best_model,BasisB0) else 'UNCHANGED_SVD_PARENT'
    # Full checkpoint can be rebuilt by the loader below using the parent baseline configuration.
    with (out/'BASIS_PILOT_CANDIDATE.pt').open('xb') as f: torch.save(dict(branch='B',seed=seed,budget=42,architecture=architecture,models={'expert_0':p.clone(best_model),'expert_1':p.clone(e1)},parent=str(parent/'SVD_PILOT_CANDIDATE.pt'),parent_sha256=checked[str(parent/'SVD_PILOT_CANDIDATE.pt')]),f)
    manifest=dict(status='C32_B0_BASIS_PILOT_COMPLETE',budget=m['budget'],seed=seed,architecture=architecture,initial=before,selected=best,best_unguarded=best_raw,routed_joint_ad=int(routed.joint_pass_ad.sum()),routed_joint_fd4=int(routed.joint_pass_fd4.sum()),all_local_ad=bool(local.joint_pass_ad.all()),all_local_fd4=bool(local.joint_pass_fd4.all()),all_physics_guards=True,all_anchor_guarded=bool(local.joint_pass_ad.all() and local.joint_pass_fd4.all()),B1_preserved=True,reference_test_labels_read=False,new_shooting=0,physics_scope='modal linear least squares at fixed predicted spectrum on paired-anchor coordinates only; historical guard means/maxima; no off-anchor certification',derivative_reference='FD4 on paired anchor pressure',source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print('C32_B0_BASIS_PILOT_COMPLETE',manifest['routed_joint_fd4'],architecture,flush=True); print('NO_REF2000_LABELS NO_NEW_SHOOTING NO_FROZEN_FILES_MODIFIED',flush=True)

def restore_basis(base,cp):
    st=cp['models']['expert_0']
    if cp['architecture']=='UNCHANGED_SVD_PARENT':base.load_state_dict(st,strict=True); return base
    need(cp['architecture']=='RBF_LOG_ALPHA_POSITIVE_CI_MODAL_CORRECTION','architecture')
    model=BasisB0(base,*[st[k].cpu().numpy() for k in ('centers','lo','span','width','coeff','wr','wi')]); model.load_state_dict(st,strict=True); return model.eval().requires_grad_(False)

def selftest():
    coeff=polynomial_coeffs(8); y=np.array([0.,1.,3.,15.]); v,q,z=spatial_np(y,coeff); need(np.max(abs(v[1]))<1e-12 and np.max(abs(q[0]))<1e-12,'gauge and parity'); need(np.max(abs(v))<2,'bounded basis')
    rng=np.random.default_rng(13); X=rng.normal(size=(16,25))+1j*rng.normal(size=(16,25)); t=rng.normal(size=16)+1j*rng.normal(size=16); w,s=ridge(X,t,1e-8); need(np.linalg.norm(X@w-t)<1e-9,'complex ridge')
    print('C32_BASIS_ANALYTICAL_SELFTEST_PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['eval','basis']); ap.add_argument('--branch',choices=['A','B']); ap.add_argument('--out',type=Path); ap.add_argument('--selftest',action='store_true'); args=ap.parse_args(); selftest()
    if args.selftest:return
    need(args.mode and args.branch and args.out and not args.out.exists(),'new output only'); torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(34567)
    if args.mode=='eval':direct_eval(args.out,args.branch)
    else:need(args.branch=='B','B0 only'); basis_pilot(args.out)
if __name__=='__main__':main()
