#!/usr/bin/env python3
"""C33 A V2: from-scratch historical-subset curriculum, paired budget throughout, no evaluation labels in training."""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path.cwd(); LE=Path('code/scripts/learning'); AN=Path('code/scripts/analysis')
AUD=AN/'c32_anchor_audit_v1.py'; HEAD=LE/'c32_head_capacity_pilot_v1.py'; JOINT=LE/'c32_joint_anchor_pilot_v1.py'; SVD=LE/'c32_svd_guarded_pilot_v1.py'; HAR=AN/'c31_harmonized_metrics_fix1.py'
AB=Path('results/analysis/C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json')
SPECTRUM=Path('classical_ref/spectral/C11/reference_jet_all_full.csv'); WEIGHTS=Path('assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json')
ORDER=[0,1,2,41,29,7,11,9,15,13,14,24,22,18,17,21,20,19,16,23,6,26,27,12,28,25,10,30,5,8,35,36,3,4,32,33,38,39,31,34,37,40]
HASHES={str(AUD):'22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820',str(HEAD):'db6fa14751471fddcf599079b248c12ea7d9fcdce66a659d18b868e90a3105de',str(JOINT):'bb0d8a3f34b6109a2e1ff7f4ed198e97ac2653a7ca02b80b1fd960a053574c3d',str(SVD):'1e461c8c005cb2ba6d59cfb12af7c527a1b5828c708292fbf519d978e29b0054',str(HAR):'0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049',str(AB):'11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d'}
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def init():
    a=load(AUD,'a'); checked={}
    def verify(path,digest):
        a.need(a.sha(path)==digest,'hash '+str(path)); checked[str(path)]=digest; return Path(path)
    for k,v in HASHES.items(): verify(k,v)
    m=a.read(AB)
    for k in ('code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        verify(k,m['runtime_sources_sha256'][k])
    a.need(Path('code/__init__.py').stat().st_size==0,'package'); checked['code/__init__.py']=a.sha('code/__init__.py')
    import code as pkg
    pkg.__path__=[str(ROOT/'code')]; sys.path.insert(0,str(ROOT))
    checked[str(Path(__file__).resolve().relative_to(ROOT))]=a.sha(__file__)
    p=load(HEAD,'head'); j=load(JOINT,'joint'); s=load(SVD,'svd'); a.selftest(); s.selftest()
    return a,p,j,s,m,checked,verify

def model_new(seed,device):
    from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).to(device=device,dtype=torch.float64)
    assert sum(p.numel() for p in model.parameters())==189924
    return model

def inputs(a,m,verify,N):
    path=verify(a.A_CSV,m['source_sha256'][str(a.A_CSV)])
    ids=sorted(ORDER[:N]); assert len(ids)==len(set(ids))==N
    raw=pd.read_csv(path,skiprows=lambda i:i>0 and i-1 not in ids)
    assert len(raw)==N and len(raw[['Mach','alpha']].drop_duplicates())==N
    ref=[]
    for row in raw.itertuples(index=False):
        hist=row.source=='C11_historical'; assert hist or row.source=='C30J42_new'
        fp=Path('classical_ref/modal/C11/slices')/str(row.modal_slice_file) if hist else Path(row.modal_slice_file)
        verify(fp,m['source_sha256'][str(fp)])
        with np.load(fp,allow_pickle=False) as z:
            a.grid(z['y']); assert str(z['branch'])=='A'
            if hist:
                ix=np.flatnonzero(np.atleast_1d(z['global_index']).reshape(-1)==int(row.global_index)); assert len(ix)==1; i=int(ix[0]); v=np.atleast_2d(z['p_real'])[i]+1j*np.atleast_2d(z['p_imag'])[i]
                val=lambda k:float(np.atleast_1d(z[k]).reshape(-1)[0 if z[k].size==1 else i])
            else:
                assert int(z['candidate_id'])==int(row.candidate_id); v=z['p_real']+1j*z['p_imag']; val=lambda k:float(z[k])
            for k,x in [('Mach',row.Mach),('alpha',row.alpha),('cr',row.cr_ref),('ci',row.ci_ref)]: assert abs(val(k)-float(x))<=1e-10,(k,fp)
        ref.append(a.canonical(v,'A')[0])
    d=raw[['Mach','alpha','cr_ref','ci_ref','source']].copy(); d['anchor_id']=ids
    assert np.isfinite(d[['Mach','alpha','cr_ref','ci_ref']]).all().all() and (d.ci_ref>0).all()
    return d,np.array(ref),np.ones(N,dtype=bool)

def stage(model,d,ref,support,w,seed,phase,steps,device):
    from code.models.global_kh_pinn import multiplied_pressure_residual,asymptotic_robin_residual
    def T(x):return torch.as_tensor(x,device=device,dtype=torch.float64)
    ma,aa,cr,ci=[T(d[k].to_numpy()[:,None]) for k in ('Mach','alpha','cr_ref','ci_ref')]
    ix=np.unique(np.linspace(0,375,128).round().astype(int)); yy=np.linspace(0,15,376)[ix]; r=T(ref[:,375:][:,ix].real); i=T(ref[:,375:][:,ix].imag)
    M0=ma.repeat_interleave(len(ix),0); A0=aa.repeat_interleave(len(ix),0); Y0=T(np.tile(yy,len(d))[:,None])
    model.requires_grad_(phase!='F0'); model.mode_head.requires_grad_(True)
    frozen={k:v.detach().clone() for k,v in model.state_dict().items() if phase=='F0' and not k.startswith('mode_head.')}
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3); rng=np.random.default_rng(seed); hist=[]
    for step in range(1,steps+1):
        lr=(1e-3 if step<=2000 else 3e-4 if step<=5000 else 1e-4 if step<=8000 else 3e-5) if phase=='PRE' else (1e-4 if phase=='F0' else 3e-5 if step<=750 else 1e-5 if step<=1500 else 3e-6)
        for g in opt.param_groups:g['lr']=lr
        xy=support[rng.integers(0,len(support),512)]; M,A=T(xy[:,0:1]),T(xy[:,1:2]); y=np.concatenate([rng.uniform(0,4,384),rng.uniform(4,15,128)]);rng.shuffle(y); y=T(y[:,None]).requires_grad_(True)
        x,z=multiplied_pressure_residual(M=M,alpha=A,y=y,**model(M,A,y)); pde=(x.square()+z.square()).mean()
        yb=torch.full_like(M,15.).requires_grad_(True); x,z=asymptotic_robin_residual(M=M,alpha=A,y=yb,**model(M,A,yb)); robin=(x.square()+z.square()).mean()
        c1,c2=model.eigenvalue(ma,aa); e1=(c1-cr).square(); e2=(c2-ci).square(); relative=((e1+e2)/(cr.square()+ci.square()+1e-6)).mean()
        pred=model(M0,A0,Y0); mode=(((pred['pr'].reshape(len(d),-1)-r).square()+(pred['pi'].reshape(len(d),-1)-i).square()).sum(1)/(r.square()+i.square()).sum(1).clamp_min(1e-30)).mean()
        _,ci_phys=model.eigenvalue(M,A); neg=torch.relu(-ci_phys).square().mean()
        terms=dict(pde=pde,robin=robin,cr_anchor=e1.mean(),ci_anchor=e2.mean(),mode_anchor=mode,ci_negative=neg)
        loss=sum(float(w[k])*v for k,v in terms.items())+.2*relative;opt.zero_grad(set_to_none=True); assert torch.isfinite(loss);loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad);opt.step()
        if step==1 or step%250==0 or step==steps:
            row=dict(phase=phase,step=step,lr=lr,total=float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()});hist.append(row);print('C33_A_STAGE',row,flush=True)
    assert all(torch.equal(model.state_dict()[k],v) for k,v in frozen.items()),'F0 frozen parameters changed'
    return hist

def verify_all(a,checked):
    for k,h in checked.items():assert a.sha(k)==h,k

def train(args):
    a,p,j,s,m,checked,verify=init(); N=args.N; d,ref,mask=inputs(a,m,verify,N)
    verify(SPECTRUM,m['source_sha256'][str(SPECTRUM)]);verify(WEIGHTS,m['source_sha256'][str(WEIGHTS)])
    support=pd.read_csv(SPECTRUM,usecols=['branch','Mach','alpha']);support=support.loc[support.branch=='A',['Mach','alpha']].to_numpy(); assert len(support)>=1000 and np.isfinite(support).all()
    w=a.read(WEIGHTS)['A']; device=torch.device('cpu' if args.smoke else 'cuda'); assert args.smoke or torch.cuda.is_available(),'production requires CUDA'
    model=model_new(args.seed,device); out=args.out;out.mkdir(parents=True,exist_ok=False);a.save(out/'TRAIN_ANCHORS.csv',d)
    init_hash=p.clone(model); history=[]
    # Only the historical rows already contained in the selected budget are used
    # in PRE and F0. JOINT and all C32 refinements use the full selected budget.
    ix=np.flatnonzero(d.source.to_numpy()=='C11_historical')
    assert len(ix)>0 and len(ix)<=N and len(set(d.iloc[ix].anchor_id))==len(ix)
    dh=d.iloc[ix].reset_index(drop=True); rh=ref[ix]
    phase_rows={phase:dh.anchor_id.astype(int).tolist() if phase in ('PRE','F0') else d.anchor_id.astype(int).tolist() for phase in ('PRE','F0','JOINT','HEAD','C32_JOINT','SVD')}
    assert set().union(*(set(v) for v in phase_rows.values()))==set(d.anchor_id)
    for phase,steps in [('PRE',10000),('F0',2000),('JOINT',2000)]:
        sub,rr=(dh,rh) if phase in ('PRE','F0') else (d,ref)
        print('C33_CURRICULUM_PHASE',phase,len(sub),phase_rows[phase],flush=True)
        history+=stage(model,sub,rr,support,w,args.seed,phase,2 if args.smoke else steps,device)
    model=model.cpu().eval().requires_grad_(False); original=p.clone(model); phys=p.physics_diagnostic(a,model,d,mask);a.save(out/'PRETRAIN_HISTORY.csv',pd.DataFrame(history))
    with (out/'PRE_C32.pt').open('xb') as f:torch.save(dict(model=original,seed=args.seed,N=N),f)
    st={}; h=[]; pts=[]; blocks=1 if args.smoke else 8
    st['head']=p.pilot(a,model,d,ref,mask,'A',args.seed,0,'spectral',blocks,h,pts);assert st['head']['stage_error'] is None;a.save(out/'HEAD_HISTORY.csv',pd.DataFrame(h));h=[]
    st['joint']=j.run(a,p,model,d,ref,mask,'A',args.seed,0,2 if args.smoke else 300,blocks,h,phys);a.save(out/'JOINT_HISTORY.csv',pd.DataFrame(h));h=[]
    st['svd']=s.run(a,p,model,d,ref,mask,'A',args.seed,0,blocks,h,phys,original);a.save(out/'SVD_HISTORY.csv',pd.DataFrame(h))
    df=pd.DataFrame(a.evaluate(model,d,ref,mask,'A',args.seed,0));a.save(out/'ANCHORS_FINAL.csv',df)
    with (out/'CANDIDATE.pt').open('xb') as f:torch.save(dict(model=p.clone(model),seed=args.seed,N=N,initialization='FROM_SCRATCH'),f)
    verify_all(a,checked);a.write(out/'MANIFEST.json',dict(status='C33_A_STRICT_SMOKE_COMPLETE' if args.smoke else 'C33_A_STRICT_TRAIN_COMPLETE',seed=args.seed,N=N,budget=dict(spectral=N,modal=N,unique_coordinates=N,spectral_only=0),initialization='FROM_SCRATCH',curriculum='HISTORICAL_SUBSET_THEN_FULL_BUDGET',phase_anchor_rows=phase_rows,anchor_rows=sorted(ORDER[:N]),stages=st,anchor_joint=int(df.joint_pass_fd4.sum()),physics_guard=st['svd']['selected']['physics_guard'],reference_test_labels_read=False,new_shooting=0,source_sha256=checked,artifacts_sha256={v.name:a.sha(v) for v in sorted(out.iterdir())}));print('C33_A_STRICT_TRAIN_COMPLETE',N,args.seed,int(df.joint_pass_fd4.sum()),flush=True)

def evaluate(args):
    a,p,j,s,m,checked,verify=init(); t=args.train_dir;tm=a.read(t/'MANIFEST.json');assert tm['status']=='C33_A_STRICT_TRAIN_COMPLETE' and tm['N']==args.N and tm['seed']==args.seed and tm['reference_test_labels_read'] is False and tm['curriculum']=='HISTORICAL_SUBSET_THEN_FULL_BUDGET'
    checked[str(t/'MANIFEST.json')]=a.sha(t/'MANIFEST.json')
    for k,h in tm['source_sha256'].items():verify(k,h)
    for k,h in tm['artifacts_sha256'].items():verify(t/k,h)
    model=model_new(args.seed,'cpu');original=model_new(args.seed,'cpu');model.load_state_dict(torch.load(t/'CANDIDATE.pt',map_location='cpu',weights_only=False)['model']);original.load_state_dict(torch.load(t/'PRE_C32.pt',map_location='cpu',weights_only=False)['model']);model.eval().requires_grad_(False);original.eval().requires_grad_(False)
    h=load(HAR,'harm'); fix=Path('results/analysis/C31_AB_FINAL_REF2000_3METHODS_FIX1'); bf=Path('results/analysis/C31_AB_FINAL_BENCHMARK_FREEZE_V1/MANIFEST.json'); refdir=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')
    verify(bf,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8');prot=fix/'PROTOCOL.json';verify(prot,a.read(bf)['source_sha256'][str(prot)]);inp=fix/'inputs/A.npz';verify(inp,a.read(prot)['inputs_sha256'][str(inp)])
    with np.load(inp,allow_pickle=False) as z:ids=z['sample_id'];xy=z['xy'];y=z['y']
    assert np.array_equal(ids,np.arange(2000)) and xy.shape==(2000,2);h.native_grid(y)
    predictions=[a.predict(model,float(M),float(alpha)) for M,alpha in xy];c=np.array([v[0] for v in predictions]);pp=np.array([v[1] for v in predictions]);qq=np.array([v[2] for v in predictions]); assert np.isfinite(c).all() and np.isfinite(pp).all() and np.isfinite(qq).all()
    vm=refdir/'MANIFEST_V55_QC_PROVISIONAL.json';verify(vm,m['source_sha256'][str(vm)]);v=a.read(vm);rp=refdir/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv';mp=refdir/'MODES_A_2000_QC_PROVISIONAL.npz'
    for path in (rp,mp):verify(path,m['source_sha256'][str(path)]);assert checked[str(path)]==v['output_sha256'][path.name]
    ref=pd.read_csv(rp);ref=ref[ref.branch=='A'].sort_values('sample_id').reset_index(drop=True);assert np.array_equal(ref.sample_id,ids) and np.allclose(ref[['Mach','alpha']],xy,rtol=0,atol=1e-12)
    with np.load(mp,allow_pickle=False) as z:assert np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y);rr=z['p_real']+1j*z['p_imag']
    r,yfull=h.reflect(rr,y,'A');assert np.allclose(yfull,a.Y,rtol=0,atol=1e-12)
    rows=[]
    for k,(M,alpha) in enumerate(xy):
        cr=complex(ref.cr_ref[k],ref.ci_ref[k]);sp=a.spectral(c[k],cr,alpha);mod=h.modal(pp[k],r[k],yfull);ad=a.modal(pp[k],r[k],qq[k],a.fd(r[k]));accept=lambda q:bool(mod['p_rel']<=.35 and mod['p_overlap']>=.9 and q>=.8);mf=accept(mod['q_overlap_fd4']);ma=accept(ad['q_overlap']);m2=accept(mod['q_overlap_fd2']);mc=accept(mod['q_overlap_fd4_coarse']);j=sp['spectral_pass'];rows.append(dict(sample_id=int(ids[k]),Mach=M,alpha=alpha,cr_ref=cr.real,ci_ref=cr.imag,**sp,**mod,q_overlap_ad=ad['q_overlap'],q_rel_ad=ad['q_rel'],modal_pass_fd4=mf,modal_pass_ad=ma,joint_pass_fd4=j and mf,joint_pass_ad=j and ma,joint_pass_fd2=j and m2,joint_pass_fd4_coarse=j and mc))
    d=pd.DataFrame(rows);geo=pd.DataFrame(xy,columns=['Mach','alpha']);mask=np.arange(2000)%10==0;base=p.physics_diagnostic(a,original,geo,mask);cur=p.physics_diagnostic(a,model,geo,mask);ratio=max(cur[k]/max(base[k],1e-15) for k in base);guard=all(cur[k]<=2*base[k]+1e-12 for k in base)
    summary=dict(N=args.N,seed=args.seed,n=2000,spectral=int(d.spectral_pass.sum()),modal=int(d.modal_pass_fd4.sum()),joint=int(d.joint_pass_fd4.sum()),joint_ad=int(d.joint_pass_ad.sum()),joint_fd2=int(d.joint_pass_fd2.sum()),joint_fd4_coarse=int(d.joint_pass_fd4_coarse.sum()),strict_99=bool(d.joint_pass_fd4.sum()>=1981),anchor_joint=tm['anchor_joint'],anchor_physics_guard=tm['physics_guard'],physics_ratio_max=ratio,off_anchor_guard=guard)
    verify_all(a,checked);out=args.out;out.mkdir(parents=True,exist_ok=False);a.save(out/'POINTWISE.csv',d);a.save(out/'SUMMARY.csv',pd.DataFrame([summary]));a.save(out/'PHYSICS_SAMPLE.csv',pd.DataFrame([dict(n=200,**{'original_'+k:v for k,v in base.items()},**{'candidate_'+k:v for k,v in cur.items()})]));a.write(out/'MANIFEST.json',dict(status='C33_A_STRICT_EVAL_COMPLETE',budget=tm['budget'],curriculum=tm['curriculum'],summary=summary,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,optimizer_steps=0,new_shooting=0,checkpoint_selection_after_eval=False,source_sha256=checked,artifacts_sha256={v.name:a.sha(v) for v in sorted(out.iterdir())}));print(pd.DataFrame([summary]).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['train','eval'],required=True);ap.add_argument('--N',type=int,choices=[22,23,24,25,26,27,28,29,30,34,38,42],required=True);ap.add_argument('--seed',type=int,choices=[12345,23456,34567],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--train-dir',type=Path);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);assert not args.out.exists();assert ROOT.name=='Part_III'
    if args.mode=='train':train(args)
    else:assert not args.smoke and args.train_dir is not None;evaluate(args)
if __name__=='__main__':main()
