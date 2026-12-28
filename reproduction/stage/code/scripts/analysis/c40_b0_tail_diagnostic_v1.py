#!/usr/bin/env python3
"""C40: read-only evaluation of C39 rejected mode-tail checkpoints; paired-anchor counterfactual; no training or new solves."""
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
N=50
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

def local_eval(model,d,r,mask,atlas,e):
    df=pd.DataFrame(a.evaluate(model,d,r,mask,'B',seed,e)); df['routed']=owner(df[['Mach','alpha']].to_numpy(),atlas)==e; return df

PARENT_C36=Path('results/learning/global_pinn/C36_B1_HARD_TRUST_V1/C2_N050_seed34567')
C36_SCRIPT=Path('code/scripts/learning/c36_b1_hard_trust_v1.py')
C34_SCRIPT=Path('code/scripts/learning/c34_b_densified_atlas_v1.py')
C36_SHA='e14671b8565c9dbfab275cce0ab485ec088b571a0d1eb704a8297218016f7950'
C34_SHA='b9d157d2cda412cd278b7cf41efcdf8d883b2f7e0e29ada548ead2fa06825f8c'
ARM='LINEAR'

def new_model(arm,device='cpu'):
    from code.models.global_kh_pinn import GlobalKHPINN
    class LocalB0(GlobalKHPINN):
        def normalize_parameters(self,M,alpha):
            import math
            mn=2*M/1.493-1
            an=2*(alpha-.001)/(.15-.001)-1 if arm=='LINEAR' else 2*torch.log(alpha/.001)/math.log(.15/.001)-1
            return torch.cat((mn,an),dim=-1)
        def eigenvalue(self,M,alpha):
            out=self.spectral_head(self.encode(M,alpha))
            return 1.+.3*out[...,0:1], .05*torch.nn.functional.softplus(out[...,1:2])+1e-10
    torch.manual_seed(34567)
    model=LocalB0(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999).to(device=device,dtype=torch.float64)
    assert sum(v.numel() for v in model.parameters())==189924
    return model

def load_parent():
    b.verify(C36_SCRIPT,C36_SHA,checked);b.verify(C34_SCRIPT,C34_SHA,checked)
    mp=PARENT_C36/'MANIFEST.json';mt=b.read(mp);checked[str(mp)]=b.sha(mp)
    b.need(mt['status']=='C36_B1_TRUST_COMPLETE' and mt['budget']==BUDGET and mt['atlas']=='C2' and mt['reference_test_labels_read'] is False and mt['all_physics_guards'],'C36 parent manifest')
    for path,digest in mt['source_sha256'].items():b.verify(path,digest,checked)
    for name,digest in mt['artifacts_sha256'].items():b.verify(PARENT_C36/name,digest,checked)
    cp=torch.load(PARENT_C36/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    b.need(cp['budget']==BUDGET and cp['seed']==seed and cp['atlas']=='C2' and cp['branch']=='B','parent metadata')
    models=copy.deepcopy(original)
    for e,v in enumerate(models):v.load_state_dict(cp['models'][f'expert_{e}'],strict=True);v.requires_grad_(False).eval()
    return models,mt,cp

def anchor_residual_probe(model, row, exact=False):
    # Counterfactual on paired TRAIN anchors only; this never changes network weights.
    from code.models.global_kh_pinn import multiplied_pressure_residual, asymptotic_robin_residual
    def inputs(y):
        y=a.T(y).requires_grad_(True)
        ma=torch.full_like(y,float(row.Mach)); aa=torch.full_like(y,float(row.alpha))
        z=dict(model(ma,aa,y))
        if exact:
            z['cr']=torch.full_like(z['cr'],float(row.cr_ref))
            z['ci']=torch.full_like(z['ci'],float(row.ci_ref))
        return ma,aa,y,z
    with torch.enable_grad():
        ma,aa,y,z=inputs(np.linspace(0,15,64)[:,None])
        rr,ri=multiplied_pressure_residual(M=ma,alpha=aa,y=y,**z)
        v=(rr.square()+ri.square()).detach().cpu().numpy().reshape(-1)
        ma,aa,yb,z=inputs([[15.]])
        rr,ri=asymptotic_robin_residual(M=ma,alpha=aa,y=yb,**z)
        robin=float((rr.square()+ri.square()).mean().detach())
    b.need(v.shape==(64,) and np.isfinite(v).all() and np.isfinite(robin),'counterfactual finite')
    return float(v.mean()),robin,float(np.linspace(0,15,64)[np.argmax(v)]),float(v.max())

def per_coordinate(model,xy):
    rows=[]
    for batch in xy.split(24):
        with torch.enable_grad(): u,v,c=hphys.phys(model,batch,64)
        rows.append(torch.stack([u,v,c],dim=1).detach().cpu().numpy())
    z=np.concatenate(rows); b.need(np.isfinite(z).all(),'physics finite')
    return z

def diagnostic_detail(model,d0,am,training,ba):
    rows=[]
    for row in d0.loc[am].itertuples(index=False):
        pp,rb,yp,peak=anchor_residual_probe(model,row)
        pe,re,ye,peak_e=anchor_residual_probe(model,row,exact=True)
        rows.append(dict(anchor_id=int(row.anchor_id),Mach=float(row.Mach),alpha=float(row.alpha),pde_pred=pp,pde_exact_c=pe,pde_exact_over_pred=pe/max(pp,1e-30),robin_pred=rb,robin_exact_c=re,y_peak_pred=yp,y_peak_exact_c=ye,pointwise_peak_pred=peak,pointwise_peak_exact_c=peak_e,violates_pred=bool(pp>2*ba['pde_max']+1e-12),violates_exact_c=bool(pe>2*ba['pde_max']+1e-12)))
    df=pd.DataFrame(rows)
    # Full training-coordinate residuals are label-free. Holdout coordinates are not mined.
    z=per_coordinate(model,training)
    tr=pd.DataFrame(training.detach().cpu().numpy(),columns=['Mach','alpha'])
    tr['pde']=z[:,0];tr['robin']=z[:,1];tr['ci_pred']=z[:,2]
    print('C40_ANCHOR_COUNTERFACTUAL',ARM,flush=True)
    print(df.sort_values('pde_pred',ascending=False).to_string(index=False),flush=True)
    print('C40_WORST_TRAIN_PDE',ARM,flush=True)
    print(tr.nlargest(15,'pde').to_string(index=False),flush=True)
    return df,tr

def direct_eval(out,atlas,train_dir):
    d0,r0,ax=setup(atlas); mt=b.read(train_dir/'MANIFEST.json')
    b.need(mt['status']=='C39_B0_COMPLETE' and mt['atlas']==atlas and mt['budget']==BUDGET and mt['reference_test_labels_read'] is False and mt['new_shooting']==0,'training manifest')
    checked[str(train_dir/'MANIFEST.json')]=b.sha(train_dir/'MANIFEST.json')
    for path,digest in mt['source_sha256'].items(): b.verify(path,digest,checked)
    for name,digest in mt['artifacts_sha256'].items(): b.verify(train_dir/name,digest,checked)
    b.verify(Path('code/scripts/learning/c39_b0_residual_tail_v1.py'),'b69cf9f489b5a9690d72c7e3b43d5063c3b482e4cc98b25cee2b6d7df4048583',checked)
    b.need(mt['arm']==ARM and mt['b0_kind']=='C36_FALLBACK' and mt['stages'][0]['scratch_admissible'] is False,'expected rejected scratch checkpoint')
    models,parent_manifest,parent_cp=load_parent()
    fallback=torch.load(train_dir/'CANDIDATE.pt',map_location='cpu',weights_only=False)
    b.need(fallback['arm']==ARM and fallback['b0_kind']=='C36_FALLBACK' and fallback['budget']==BUDGET,'fallback metadata')
    for e in (0,1):
        b.need(all(torch.equal(v,parent_cp['models'][f'expert_{e}'][k]) for k,v in fallback['models'][f'expert_{e}'].items()),'fallback != C36')
    raw=torch.load(train_dir/'LAST_SCRATCH.pt',map_location='cpu',weights_only=False)
    b.need(raw['arm']==ARM,'scratch arm')
    models[0]=new_model(ARM);models[0].load_state_dict(raw['model'],strict=True);models[0].eval().requires_grad_(False)
    need_kind='REJECTED_MODE_TAIL_'+ARM
    X,_=coordinates();held=split(X,ax);am=masks(ax,atlas);xm=masks(X,atlas)
    hold=a.T(X[xm[0]&held]);training=a.T(X[xm[0]&~held]); incumbent,_,_=load_parent()
    local=pd.concat([local_eval(v,d0,r0,mask,atlas,e) for e,(v,mask) in enumerate(zip(models,am))],ignore_index=True)
    hist=pd.read_csv(train_dir/'HISTORY.csv'); last=hist.iloc[-1]
    b.need(last.phase=='MODE_TAIL' and int(last.step)==2000 and not bool(last.guard),'last history row')
    q=local[local.expert==0]; b.need(len(q)==29 and int(q.joint_pass_fd4.sum())==int(last.joint),'scratch anchor replay')
    rows_guard=[]
    for scope in ('anchors','physics_train','physics_holdout'):
        def diag(model):
            if scope=='anchors':return p.physics_diagnostic(a,model,d0,am[0])
            return hphys.diagnose(model,training if scope=='physics_train' else hold)
        base=diag(original[0]); inc=diag(incumbent[0]); cur=diag(models[0]); ratio,ok=b.guard(cur,base)
        for k in KEYS:
            rows_guard.append(dict(scope=scope,metric=k,historical=base[k],C36=inc[k],scratch=cur[k],ratio_historical=cur[k]/max(base[k],1e-15),component_pass=bool(cur[k]<=2*base[k]+1e-12)))
        print('C40_GUARD',scope,ratio,ok,flush=True)
        if scope in ('anchors','physics_train','physics_holdout'):
            key={'anchors':'anchor_ratio_max','physics_train':'train_ratio_max','physics_holdout':'holdout_ratio_max'}[scope]
            b.need(np.isclose(ratio,float(last[key]),rtol=1e-7,atol=1e-10),'guard replay '+scope)
            if scope=='physics_holdout':b.need(cur['positive_count']==int(last.holdout_positive_count),'positive replay')
    guard_table=pd.DataFrame(rows_guard)
    ba=p.physics_diagnostic(a,original[0],d0,am[0])
    probes,train_points=diagnostic_detail(models[0],d0,am[0],training,ba)
    b.need(np.isclose(probes.pde_pred.max(),guard_table.loc[(guard_table.scope=='anchors')&(guard_table.metric=='pde_max'),'scratch'].iloc[0],rtol=1e-8,atol=1e-12),'anchor residual replay')
    b.need(np.isclose(train_points.pde.max(),guard_table.loc[(guard_table.scope=='physics_train')&(guard_table.metric=='pde_max'),'scratch'].iloc[0],rtol=1e-8,atol=1e-12),'train residual replay')
    print(guard_table.to_string(index=False),flush=True)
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
    out.mkdir(parents=True,exist_ok=False); save(out/'POINTWISE.csv',d); save(out/'SUMMARY.csv',pd.DataFrame([summary])); save(out/'PHYSICS_SAMPLE.csv',pd.DataFrame(phys)); save(out/'GUARD_COMPONENTS.csv',guard_table); save(out/'LOCAL_SCRATCH.csv',local); save(out/'ANCHOR_COUNTERFACTUAL.csv',probes); save(out/'TRAIN_POINT_RESIDUALS.csv',train_points)
    with (out/'PREDICTIONS.npz').open('xb') as f: np.savez_compressed(f,sample_id=ids,y=a.Y,cr=c.real,ci=c.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
    manifest=dict(status='C40_REJECTED_TAIL_DIAGNOSTIC_COMPLETE',arm=ARM,b0_kind=need_kind,atlas=atlas,candidate=str(train_dir),training_guard=False,diagnostic_only=True,promoted=False,counterfactual_scope='PAIRED_TRAIN_ANCHORS_ONLY',counterfactual_used_for_training=False,budget=BUDGET,summary=summary,physics_scope='every tenth FIX1 coordinate, routed expert, historical relative diagnostics; not certification',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,reference_labels_for_training=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print(pd.DataFrame([summary]).to_string(index=False),flush=True); print(pd.DataFrame(phys).to_string(index=False),flush=True); print('C40_REJECTED_TAIL_DIAGNOSTIC_COMPLETE',atlas,summary['joint'],flush=True)


def main():
    global ARM
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['LINEAR','LOG'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--train-dir',type=Path,required=True);args=ap.parse_args();ARM=args.arm
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(34567)
    assert not args.out.exists()
    assert args.train_dir==Path('results/learning/global_pinn/C39_B0_RESIDUAL_TAIL_V1')/ARM
    direct_eval(args.out,'C2',args.train_dir)
if __name__=='__main__':main()
