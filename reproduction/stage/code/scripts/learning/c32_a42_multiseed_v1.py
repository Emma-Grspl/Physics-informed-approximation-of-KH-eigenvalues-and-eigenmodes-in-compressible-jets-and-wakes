#!/usr/bin/env python3
"""Replay the C32 A42 refinement on independent V25 parents; frozen scoring separately."""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
AN=Path('results/analysis'); LE=Path('results/learning/global_pinn')
AUD=Path('code/scripts/analysis/c32_anchor_audit_v1.py')
PIL=Path('code/scripts/learning/c32_head_capacity_pilot_v1.py')
JOINT=Path('code/scripts/learning/c32_joint_anchor_pilot_v1.py')
SVD=Path('code/scripts/learning/c32_svd_guarded_pilot_v1.py')
HAR=Path('code/scripts/analysis/c31_harmonized_metrics_fix1.py')
BASE=Path('code/scripts/learning')
PROTO=Path('code/scripts/analysis/c31_v25_protocol.py')
AB=AN/'C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json'
OLD30=Path('assets/anchors/C12d/C12D_ANCHORS_A_N030.csv')
BUDGET=dict(spectral=42,modal=42,unique_coordinates=42,spectral_only=0)
HASHES={str(AUD):'22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820',str(PIL):'db6fa14751471fddcf599079b248c12ea7d9fcdce66a659d18b868e90a3105de',str(JOINT):'bb0d8a3f34b6109a2e1ff7f4ed198e97ac2653a7ca02b80b1fd960a053574c3d',str(SVD):'1e461c8c005cb2ba6d59cfb12af7c527a1b5828c708292fbf519d978e29b0054',str(HAR):'0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049',str(AB):'11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d',str(BASE/'c31_v25_c28s_train.py'):'7bf5e531bb40ce16213dd44dda12a8d622b1c58765da42061843d57762178f92',str(BASE/'c31_v25_c30f0_train.py'):'406f42b4724481feb3dce6ec95a2128cd163bc40ae1dbfd2927160c3dfbeeaea',str(BASE/'c31_v25_c30j42_train.py'):'f200781991c726e8013a66feb41f2fec432cbbdefa64bde179fe6412a82eb51c','code/scripts/analysis/c31_v25_c30j42_common.py':'33236184160f005aef3628d7f439416e63f5f37e2e4a9e363e8a437b4bf41a9c',str(PROTO):'b40b70fffc93fd066181fb1db19e1ed1fd8565e0def362eda9edc613fddd9007'}

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def initialize(seed):
    a=load(AUD,'c32audit'); checked={}
    a.need(Path.cwd().name=='Part_III' and seed in (23456,34567),'root/seed')
    def verify(path,digest):
        path=str(path); a.need(a.sha(path)==digest,'source digest '+path); checked[path]=digest
    for path,h in HASHES.items(): verify(path,h)
    checked[str(Path(__file__).resolve().relative_to(Path.cwd()))]=a.sha(__file__)
    m=a.read(AB); a.need(m['budget']==BUDGET,'budget')
    for k in ('code/__init__.py','code/models/__init__.py','code/models/global_kh_pinn.py','code/models/global_kh_pinn_A_corefactor.py','code/models/global_kh_pinn_A_corefactor_spectral_v1.py'):
        if k in m['runtime_sources_sha256']: verify(k,m['runtime_sources_sha256'][k])
        else: a.need(k=='code/__init__.py' and Path(k).stat().st_size==0,'package'); checked[k]=a.sha(k)
    import code as package
    package.__path__=[str(Path.cwd()/'code')]; sys.path.insert(0,str(Path.cwd()))
    p=load(PIL,'c32head'); j=load(JOINT,'c32joint'); s=load(SVD,'c32svd'); v=load(PROTO,'v25provenance')
    a.selftest(); s.selftest()
    # validate_a does not invoke audit_source() or open obsolete V19 references.
    chain=[]
    for stage in ('c28','f0','j42'):
        cp=v.validate_a(stage,seed).relative_to(Path.cwd()); st=cp.parent/'status.json'; meta=a.read(st)
        if stage in ('c28','f0'): a.need(meta.get('performance_threshold_selected') is False,'historical selection flag')
        for path in (cp,st): checked[str(path)]=a.sha(path)
        chain.append(str(cp))
    a.need(len(set(chain))==3,'parent chain')
    ck=torch.load(chain[-1],map_location='cpu',weights_only=False)
    from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
    model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).double()
    model.load_state_dict(ck['model'],strict=True); model.eval().requires_grad_(False)
    print('C32_V25_PARENT_CHAIN_PASS',seed,checked[chain[-1]],flush=True)
    return a,p,j,s,m,model,checked,chain

def load_A(a,m,checked):
    def verify(path):
        path=Path(path); k=str(path); a.need(k in m['source_sha256'],'not frozen '+k); h=a.sha(path); a.need(h==m['source_sha256'][k],'digest '+k); checked[k]=h; return path
    raw=pd.read_csv(verify(a.A_CSV)); a.need(len(raw)==42 and raw[['Mach','alpha']].drop_duplicates().shape[0]==42,'42 unique')
    old=pd.read_csv(OLD30); checked[str(OLD30)]=a.sha(OLD30)
    hist=raw[raw.source=='C11_historical']; a.need(len(hist)==len(old)==30 and len(raw[raw.source=='C30J42_new'])==12,'30+12')
    cols=['global_index','Mach','alpha','cr_ref','ci_ref','modal_slice_file']; x=hist[cols].sort_values('global_index').reset_index(drop=True); z=old[cols].sort_values('global_index').reset_index(drop=True)
    a.need(np.array_equal(x.global_index,z.global_index) and np.array_equal(x.modal_slice_file,z.modal_slice_file) and np.allclose(x[['Mach','alpha','cr_ref','ci_ref']],z[['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-12),'30 anchors not same subset')
    refs=[]; errors=[]
    for row in raw.itertuples(index=False):
        historical=row.source=='C11_historical'; path=verify(Path('classical_ref/modal/C11/slices')/str(row.modal_slice_file) if historical else Path(row.modal_slice_file))
        with np.load(path,allow_pickle=False) as zz:
            a.grid(zz['y']); a.need(str(zz['branch'])=='A','branch')
            if historical:
                ids=np.atleast_1d(zz['global_index']).reshape(-1); ix=np.flatnonzero(ids==int(row.global_index)); a.need(len(ix)==1,'gid'); i=int(ix[0]); pressure=np.atleast_2d(zz['p_real'])[i]+1j*np.atleast_2d(zz['p_imag'])[i]
                val=lambda k:float(np.atleast_1d(zz[k]).reshape(-1)[0 if zz[k].size==1 else i])
            else:
                a.need(int(zz['candidate_id'])==int(row.candidate_id),'candidate id'); pressure=zz['p_real']+1j*zz['p_imag']; val=lambda k:float(zz[k])
            for k,w in [('Mach',row.Mach),('alpha',row.alpha),('cr',row.cr_ref),('ci',row.ci_ref)]: a.need(abs(val(k)-float(w))<=1e-10,'pair '+k)
        pp,err=a.canonical(pressure,'A'); refs.append(pp); errors.append(err)
    d=raw[['Mach','alpha','cr_ref','ci_ref','source']].copy(); d['anchor_id']=np.arange(42); d['raw_reference_parity_delta']=errors
    a.need(np.isfinite(d[['Mach','alpha','cr_ref','ci_ref']]).all().all() and (d.alpha>0).all() and (d.ci_ref>0).all(),'valid paired data')
    print('C32_A_PAIRED_30_SUBSET_42_PASS',flush=True)
    return d,np.asarray(refs),np.ones(42,dtype=bool)

def audit_hashes(a,checked):
    for path,h in checked.items(): a.need(a.sha(path)==h,'source changed '+path)

def train(seed,out):
    a,p,j,s,m,model,checked,chain=initialize(seed); d,ref,mask=load_A(a,m,checked); original=p.clone(model); phys=p.physics_diagnostic(a,model,d,mask)
    out.mkdir(parents=True,exist_ok=False); stages={}; hist=[]; point=[]
    stages['head']=p.pilot(a,model,d,ref,mask,'A',seed,0,'spectral',8,hist,point); a.need(stages['head']['stage_error'] is None,'head error')
    a.save(out/'HEAD_HISTORY.csv',pd.DataFrame(hist)); hist=[]
    stages['joint']=j.run(a,p,model,d,ref,mask,'A',seed,0,300,8,hist,phys); a.save(out/'JOINT_HISTORY.csv',pd.DataFrame(hist)); hist=[]
    stages['svd']=s.run(a,p,model,d,ref,mask,'A',seed,0,8,hist,phys,original); a.save(out/'SVD_HISTORY.csv',pd.DataFrame(hist))
    df=pd.DataFrame(a.evaluate(model,d,ref,mask,'A',seed,0)); a.save(out/'ANCHORS_FINAL.csv',df)
    with (out/'CANDIDATE.pt').open('xb') as f: torch.save(dict(branch='A',seed=seed,budget=42,model=p.clone(model),parent=chain[-1],parent_sha256=checked[chain[-1]],status='C32_A42_FROZEN_DEVELOPMENT_CANDIDATE'),f)
    audit_hashes(a,checked)
    manifest=dict(status='C32_A42_REFINEMENT_COMPLETE',seed=seed,budget=BUDGET,chain=chain,stages=stages,anchor_joint=int(df.joint_pass_fd4.sum()),anchor_joint_ad=int(df.joint_pass_ad.sum()),physics_guard=stages['svd']['selected']['physics_guard'],all_anchor_guarded=stages['svd']['all_anchor_guarded'],reference_test_labels_read=False,new_shooting=0,source_sha256=checked,artifacts_sha256={x.name:a.sha(x) for x in sorted(out.iterdir())})
    a.write(out/'MANIFEST.json',manifest); print('C32_A42_REFINEMENT_COMPLETE',seed,manifest['anchor_joint'],manifest['physics_guard'],flush=True)

def evaluate(seed,train_dir,out):
    a,p,j,s,m,original,checked,chain=initialize(seed); tm=a.read(train_dir/'MANIFEST.json')
    a.need(tm['status']=='C32_A42_REFINEMENT_COMPLETE' and tm['seed']==seed and tm['budget']==BUDGET and tm['chain']==chain and tm['reference_test_labels_read'] is False and tm['new_shooting']==0,'train manifest')
    checked[str(train_dir/'MANIFEST.json')]=a.sha(train_dir/'MANIFEST.json')
    for path,h in tm['source_sha256'].items(): a.need(a.sha(path)==h,'train source '+path); checked[path]=h
    for name,h in tm['artifacts_sha256'].items(): path=train_dir/name; a.need(a.sha(path)==h,'train artifact '+name); checked[str(path)]=h
    import copy
    model=copy.deepcopy(original); cp=torch.load(train_dir/'CANDIDATE.pt',map_location='cpu',weights_only=False); a.need(cp['seed']==seed and cp['parent_sha256']==checked[chain[-1]],'candidate provenance'); model.load_state_dict(cp['model'],strict=True)
    h=load(HAR,'harmonized'); fix=AN/'C31_AB_FINAL_REF2000_3METHODS_FIX1'; bf=AN/'C31_AB_FINAL_BENCHMARK_FREEZE_V1/MANIFEST.json'; refdir=AN/'C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
    def verify(path,digest): a.need(a.sha(path)==digest,'eval source '+str(path)); checked[str(path)]=digest
    verify(bf,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8'); prot=fix/'PROTOCOL.json'; verify(prot,a.read(bf)['source_sha256'][str(prot)]); inp=fix/'inputs/A.npz'; verify(inp,a.read(prot)['inputs_sha256'][str(inp)])
    with np.load(inp,allow_pickle=False) as z: ids=z['sample_id']; xy=z['xy']; y=z['y']
    a.need(np.array_equal(ids,np.arange(2000)) and xy.shape==(2000,2),'coordinates'); h.native_grid(y)
    c=[]; pp=[]; qq=[]
    for i,(M,alpha) in enumerate(xy):
        v,pr,q=a.predict(model,float(M),float(alpha)); c.append(v); pp.append(pr); qq.append(q)
        if (i+1)%500==0: print('C32_A_PREDICTED',seed,i+1,flush=True)
    c=np.asarray(c); pp=np.asarray(pp); qq=np.asarray(qq); a.need(np.isfinite(c).all() and np.isfinite(pp).all() and np.isfinite(qq).all(),'finite')
    # Only now open REF labels; candidate is immutable and there is no optimization here.
    vm=refdir/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(vm,m['source_sha256'][str(vm)]); v=a.read(vm)
    rp=refdir/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; mp=refdir/'MODES_A_2000_QC_PROVISIONAL.npz'
    for path in (rp,mp): verify(path,m['source_sha256'][str(path)]); a.need(checked[str(path)]==v['output_sha256'][path.name],'V55 provenance')
    ref=pd.read_csv(rp); ref=ref[ref.branch=='A'].sort_values('sample_id').reset_index(drop=True); a.need(np.array_equal(ref.sample_id,ids) and np.allclose(ref[['Mach','alpha']],xy,rtol=0,atol=1e-12),'reference pairing')
    with np.load(mp,allow_pickle=False) as z:
        a.need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'mode pairing'); rr=z['p_real']+1j*z['p_imag']
    r,yfull=h.reflect(rr,y,'A'); a.need(np.allclose(yfull,a.Y,rtol=0,atol=1e-12),'full grid')
    rows=[]
    for i,(M,alpha) in enumerate(xy):
        cr=complex(ref.cr_ref[i],ref.ci_ref[i]); sp=a.spectral(c[i],cr,alpha); mod=h.modal(pp[i],r[i],yfull); ad=a.modal(pp[i],r[i],qq[i],a.fd(r[i]))
        def accept(q):return bool(mod['p_rel']<=.35 and mod['p_overlap']>=.9 and q>=.8)
        mf=accept(mod['q_overlap_fd4']); ma=accept(ad['q_overlap']); m2=accept(mod['q_overlap_fd2']); mc=accept(mod['q_overlap_fd4_coarse']); j=sp['spectral_pass']
        rows.append(dict(sample_id=int(ids[i]),Mach=M,alpha=alpha,cr_ref=cr.real,ci_ref=cr.imag,**sp,**mod,q_overlap_ad=ad['q_overlap'],q_rel_ad=ad['q_rel'],modal_pass_fd4=mf,modal_pass_ad=ma,joint_pass_fd4=j and mf,joint_pass_ad=j and ma,joint_pass_fd2=j and m2,joint_pass_fd4_coarse=j and mc))
    d=pd.DataFrame(rows); geo=pd.DataFrame(xy,columns=['Mach','alpha']); mask=np.arange(2000)%10==0; base=p.physics_diagnostic(a,original,geo,mask); curr=p.physics_diagnostic(a,model,geo,mask); ratio=max(curr[k]/max(base[k],1e-15) for k in base); guard=all(curr[k]<=2*base[k]+1e-12 for k in base)
    summary=dict(branch='A',seed=seed,n=2000,spectral=int(d.spectral_pass.sum()),modal=int(d.modal_pass_fd4.sum()),joint=int(d.joint_pass_fd4.sum()),joint_ad=int(d.joint_pass_ad.sum()),joint_fd2=int(d.joint_pass_fd2.sum()),joint_fd4_coarse=int(d.joint_pass_fd4_coarse.sum()),passes_strict_99=bool(d.joint_pass_fd4.sum()>=1981),anchor_joint=tm['anchor_joint'],anchor_physics_guard=tm['physics_guard'],physics_ratio_max=ratio,off_anchor_exploratory_guard=guard)
    audit_hashes(a,checked); out.mkdir(parents=True,exist_ok=False); a.save(out/'POINTWISE.csv',d); a.save(out/'SUMMARY.csv',pd.DataFrame([summary])); a.save(out/'PHYSICS_SAMPLE.csv',pd.DataFrame([dict(n=200,**{'original_'+k:v for k,v in base.items()},**{'candidate_'+k:v for k,v in curr.items()},physics_ratio_max=ratio,exploratory_guard=guard)]))
    with (out/'PREDICTIONS.npz').open('xb') as f: np.savez_compressed(f,sample_id=ids,y=a.Y,cr=c.real,ci=c.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
    a.write(out/'MANIFEST.json',dict(status='C32_A42_EVAL_COMPLETE',seed=seed,budget=BUDGET,summary=summary,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,source_sha256=checked,artifacts_sha256={x.name:a.sha(x) for x in sorted(out.iterdir())})); print(pd.DataFrame([summary]).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['preflight','train','eval'],required=True); ap.add_argument('--seed',type=int,choices=[23456,34567],required=True); ap.add_argument('--out',type=Path); ap.add_argument('--train-dir',type=Path); args=ap.parse_args(); torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(args.seed)
    if args.mode=='preflight':
        a,p,j,s,m,model,checked,chain=initialize(args.seed); load_A(a,m,checked); audit_hashes(a,checked); print('C32_A42_PREFLIGHT_PASS',args.seed,flush=True)
    else:
        assert args.out is not None and not args.out.exists(),'new output required'
        if args.mode=='train': train(args.seed,args.out)
        else: assert args.train_dir is not None; evaluate(args.seed,args.train_dir,args.out)
if __name__=='__main__': main()
