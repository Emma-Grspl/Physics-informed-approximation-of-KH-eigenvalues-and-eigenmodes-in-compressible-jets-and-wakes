#!/usr/bin/env python3
"""Evaluate the already selected B42 basis candidate, without optimization.
The scoring routine is copied from the verified C32 SVD development evaluator;
only the candidate loader and output status are changed.
"""
import argparse, importlib.util, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
SOURCE=Path('code/scripts/learning/c32_svd_direct_and_b0_basis_v1.py')
SOURCE_SHA='35a9897529e97a00c58b32a235ac6a23fc3f2868f397d470b385642826972e3d'
BASIS=Path('results/learning/global_pinn/C32_HARMONIZED_DIRECT_BASIS_V1/B_seed34567')

def initialize_basis_eval(b):
    need(b=='B','B only')
    a,p,s,m,seed,original,models,checked,parent=base.initialize(b,'eval')
    verify(SOURCE,SOURCE_SHA,checked)
    checked[str(Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__))]=sha(__file__)
    bm=read(BASIS/'MANIFEST.json')
    need(bm['status']=='C32_B0_BASIS_PILOT_COMPLETE' and bm['script_sha256']==SOURCE_SHA and bm['seed']==seed and bm['budget']==m['budget'],'basis manifest')
    need(bm['architecture']=='RBF_LOG_ALPHA_POSITIVE_CI_MODAL_CORRECTION' and bm['B1_preserved'] and bm['all_physics_guards'] and bm['routed_joint_fd4']==41 and not bm['reference_test_labels_read'] and bm['new_shooting']==0,'basis scope')
    checked[str(BASIS/'MANIFEST.json')]=sha(BASIS/'MANIFEST.json')
    for path,digest in bm['source_sha256'].items():
        need(not any(x in path.upper() for x in ('REF2000','V55','BENCHMARK')),'unexpected source '+path)
        verify(path,digest,checked)
    for name,digest in bm['artifacts_sha256'].items(): verify(BASIS/name,digest,checked)
    cp=torch.load(BASIS/'BASIS_PILOT_CANDIDATE.pt',map_location='cpu',weights_only=False)
    need(cp['branch']==b and cp['seed']==seed and cp['budget']==42 and cp['architecture']==bm['architecture'],'checkpoint metadata')
    need(cp['parent']==str(parent/'SVD_PILOT_CANDIDATE.pt'),'parent path')
    verify(cp['parent'],cp['parent_sha256'],checked)
    need(set(cp['models']['expert_1'])==set(models[1].state_dict()) and all(torch.equal(t,cp['models']['expert_1'][k]) for k,t in models[1].state_dict().items()),'B1 changed')
    models[0]=base.restore_basis(models[0],cp)
    d,ref,masks=a.load_inputs(m,checked,{})['B']
    local=pd.DataFrame(a.evaluate(models[0],d,ref,masks[0],'B',seed,0)+a.evaluate(models[1],d,ref,masks[1],'B',seed,1))
    need(len(local)==48 and int(local.routed.sum())==42,'anchor counts')
    need([int(local[local.expert==e].joint_pass_fd4.sum()) for e in (0,1)]==[20,27],'local replay')
    need(int(local[local.routed].joint_pass_fd4.sum())==41,'routed replay')
    for e in (0,1): need(guard(p.physics_diagnostic(a,models[e],d,masks[e]),p.physics_diagnostic(a,original[e],d,masks[e]))[1],'anchor guard')
    print('C32_BASIS_REPLAY_PASS 20 27 41 B1_UNCHANGED',flush=True)
    return a,p,s,m,seed,original,models,checked,BASIS

def direct_eval(out,b):
    a,p,s,m,seed,original,models,checked,parent=initialize_basis_eval(b); h=load(HAR,'harm')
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
    manifest=dict(status='C32_BASIS_DIRECT_DEVELOPMENT_COMPLETE',budget=m['budget'],summary=summary,physics_scope='every tenth FIX1 coordinate, routed expert, historical relative diagnostics; not certification',candidate='C32_HARMONIZED_DIRECT_BASIS_V1/B_seed34567',reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,reference_labels_for_training=False,checkpoint_selection_after_eval=False,optimizer_steps=0,new_shooting=0,A_ancestry_caveat=m['A_ancestry_caveat'],source_sha256=checked,script_sha256=sha(__file__),artifacts_sha256={x.name:sha(x) for x in sorted(out.iterdir())})
    write(out/'MANIFEST.json',manifest); print(pd.DataFrame([summary]).to_string(index=False),flush=True); print(pd.DataFrame(phys).to_string(index=False),flush=True); print('C32_BASIS_DIRECT_DEVELOPMENT_COMPLETE',b,summary['joint'],flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True,type=Path); args=ap.parse_args()
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA: raise RuntimeError('source integrity')
    spec=importlib.util.spec_from_file_location('c32_basis_verified',SOURCE)
    global base
    base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
    for k in ('need','verify','sha','read','write','save','load','guard','HAR','BF','FIX','REF','HIST'):
        globals()[k]=getattr(base,k)
    need(not args.out.exists(),'new output only')
    torch.set_num_threads(1); torch.set_num_interop_threads(1); base.selftest()
    direct_eval(args.out,'B')
if __name__=='__main__':main()
