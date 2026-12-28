#!/usr/bin/env python3
"""C48 controlled RNG sensitivity: same frozen C47 worker/solver and bounds;
change only sampling distribution of ci to log-uniform, same RNG streams.
No reference labels in preparation or shooting workers. Separate output tree.
"""
import argparse, ast, hashlib, importlib.util, inspect, json, sys, tempfile, textwrap
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SHA='9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf'
KERNEL_SHA='3122d45eb468ab6584a079fd1e0a5eab8000c2f9450240c74fa1a82e7265bdee'
SCORE_SHA='628efc13dea2a4cc64ab5332f407a3b7b5ad3a2ad7e4e5be9a9bbebd587b725a'
HAR_SHA='0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049'
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
RUN=BASE/'RANDOM_LOGUNIFORM_V1'; OUT=BASE/'RANDOM_LOGUNIFORM_SCORE_V1'
OLD_SEED='seed=complex(rng.uniform(-.3,1.3),rng.uniform(1e-4,.4))'
NEW_SEED='seed=complex(rng.uniform(-.3,1.3),float(np.exp(rng.uniform(np.log(1e-4),np.log(.4)))))'

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C48_LOGUNIFORM_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def imp(p,name,digest):
    need(sha(p)==digest,'SHA '+str(p)); s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def init_seed(master,sid):
    rng=np.random.default_rng(np.random.SeedSequence([master,int(sid)]))
    return complex(rng.uniform(-.3,1.3),float(np.exp(rng.uniform(np.log(1e-4),np.log(.4)))))
def seeds(master,ids): return np.asarray([init_seed(master,sid) for sid in ids])

def patch_one(k):
    # Patch exactly one assignment in the in-memory function. The source on disk,
    # solver/fallbacks, QC, modal reconstruction and timing remain unchanged.
    source=textwrap.dedent(inspect.getsource(k.one)); need(source.count(OLD_SEED)==1,'seed patch not unique')
    new=source.replace(OLD_SEED,NEW_SEED,1)
    # Prove reversibility of the one textual replacement; AST also validates syntax.
    need(new.count(NEW_SEED)==1 and new.replace(NEW_SEED,OLD_SEED,1)==source,'patch scope')
    ast.parse(new)
    # Use the actual module globals so the original worker's RANDOM_MASTER update
    # is seen by the patched function. Compiling a function has no side effects.
    exec(compile(new,str(k.__file__)+'::C48_LOGUNIFORM_ONE','exec'),k.__dict__)
    return k

def setup():
    home=Path(__file__).resolve().parent; r=imp(home/'c47_ab_random_shooting_3seeds_v1.py','c48_random_original',RANDOM_SHA)
    original_plan=r.plan; original_load=r.load_kernel
    def plan():
        q=original_plan(); q.update(status='C47_RANDOM_PROTOCOL_LOCKED',worker_sha256=sha(__file__),original_random_worker_sha256=RANDOM_SHA,variant='LOGUNIFORM_CI_ONLY',random_seed_scheme='numpy.SeedSequence([master,sample_id]); same two RNG draws as C47; cr uniform, log ci uniform; same bounds; one initial complex seed',ci_distribution='log_uniform',cr_distribution='uniform',seed_patch={'old':OLD_SEED,'new':NEW_SEED},kernel_sha256=KERNEL_SHA)
        return q
    r.RUN=RUN; r.plan=plan; r.seed_values=seeds
    def load(): return patch_one(original_load())
    r.load_kernel=load
    return r

def selftest(r):
    # Verify both distributions use the same real draw and same quantile for ci.
    # The source patch is compared to the frozen original kernel, no solver call.
    k=r.load_kernel(); need(k.NUM_CONFIG==r.CONFIG,'kernel configuration')
    for master in r.MASTERS:
        ids=np.arange(4000); z=seeds(master,ids); original=[]
        for sid in ids:
            rng=np.random.default_rng(np.random.SeedSequence([master,int(sid)])); original.append(complex(rng.uniform(-.3,1.3),rng.uniform(1e-4,.4)))
        original=np.asarray(original); need(np.array_equal(z.real,original.real),'cr draw mismatch'); need(np.all((z.imag>=1e-4)&(z.imag<=.4)),'ci bounds')
        q1=(original.imag-1e-4)/(.4-1e-4); q2=np.log(z.imag/1e-4)/np.log(.4/1e-4); need(np.allclose(q1,q2,rtol=0,atol=2e-15),'RNG quantile mismatch')
    print('C48_LOGUNIFORM_SELFTEST_PASS 12000 SEEDS SAME_CR SAME_QUANTILES',flush=True)

def score(r):
    need(not OUT.exists(),'score output exists'); ph=r.locked(); gate=r.read(RUN/'PILOT_GATE.json'); need(gate['protocol_sha256']==ph and gate['status']=='C47_RANDOM_PILOT_PASS','pilot gate')
    for f,h in gate['pilot_manifest_sha256'].items(): r.verify(RUN/f,h)
    home=Path(__file__).resolve().parent; f=imp(home/'c47_ab_final_score_v1.py','c48_score_original',SCORE_SHA); h=imp(Path('code/scripts/analysis/c31_harmonized_metrics_fix1.py'),'c48_har_original',HAR_SHA); f.selftest(h)
    refs={}; modes={}; grids={}; chunks={}; summary=[]; errors=[]; times=[]; data={}
    # All chunks fully validated before scoring, including exact RNG replay.
    for i,(b,s) in enumerate(r.GROUPS):
        frames=[]; pp=[]
        for j in range(40):
            task=i*40+j; *_,d=r.decode(task); q,m=r.validate_chunk(task,ph); mf=d/'MANIFEST.json'; chunks[str(mf)]=sha(mf); q=q.copy().assign(cpu_model=m['cpu_model'],node=m['node'],task=task)
            with np.load(d/'MODES.npz',allow_pickle=False) as z: pp.append(z['p_real']+1j*z['p_imag'])
            frames.append(q)
        q=pd.concat(frames,ignore_index=True); need(len(q)==2000 and q.sample_id.is_unique,'complete group'); data[b,s]=(q,np.concatenate(pp))
    need(len(chunks)==240,'all 240 chunks required')
    # Reference labels read ONLY after all chunks have been written and sealed.
    ab=r.read(r.FREEZE); refdir=h.V55; vm=refdir/'MANIFEST_V55_QC_PROVISIONAL.json'; r.verify(vm,ab['source_sha256'][str(vm)]); v=r.read(vm)
    rp=refdir/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; r.verify(rp,v['output_sha256'][rp.name]); r.verify(rp,ab['source_sha256'][str(rp)]); ref=pd.read_csv(rp,float_precision='round_trip')
    # Verify identical reference coordinates and modal data.
    for b in ('A','B'):
        ids,xy,y=r.geometry(RUN/'inputs'/f'{b}.npz',b); d=ref[ref.branch==b].sort_values('sample_id').reset_index(drop=True); need(np.array_equal(d.sample_id,ids) and np.allclose(d[['Mach','alpha']],xy,rtol=0,atol=1e-12),'reference pairing')
        mp=refdir/f'MODES_{b}_2000_QC_PROVISIONAL.npz'; r.verify(mp,v['output_sha256'][mp.name]); r.verify(mp,ab['source_sha256'][str(mp)])
        with np.load(mp,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'mode pairing'); modes[b]=z['p_real']+1j*z['p_imag']
        refs[b]=d; grids[b]=y
    tmp=Path(tempfile.mkdtemp(prefix='.RANDOM_LOGUNIFORM_SCORE_V1_',dir=BASE))
    # Optional C48 harmonized 241-grid analysis shares its tested functions.
    c48path=home/'c48_ab_harmonization_v1.py'; c48=imp(c48path,'c48_common',C48_SHA)
    for (b,s),(q,pp) in data.items():
        d=f.score_group(h,q,pp,refs[b],modes[b],grids[b],b,'random'); hist,tanh,pos=c48.spectral(d); need(np.array_equal(hist,h.flags(d,'harmonized_spectral_pass')),'spectral replay'); pf,yf=h.reflect(pp,grids[b],b); rf,yr=h.reflect(modes[b],grids[b],b); need(np.array_equal(yf,yr),'grid')
        cm=pd.DataFrame([c48.grid241(p,r,yf,h) for p,r in zip(pf,rf)]); modal=(cm.grid241_p_rel<=.35)&(cm.grid241_p_overlap>=.9)&(cm.grid241_q_overlap>=.8)&(cm.grid241_mask_n>=32)&h.flags(d,'root_accepted')&h.flags(d,'modal_available'); qc=h.flags(d,'numeric_qc_pass'); native=h.flags(d,'harmonized_modal_pass_fd4')
        d=pd.concat([d,cm],axis=1); d['historical_joint']=h.flags(d,'harmonized_joint_pass_fd4'); d['tanh_native_joint_positive']=pos&native; d['tanh_grid241_joint_positive']=pos&modal; d['tanh_grid241_certified_joint_positive']=pos&modal&qc
        d.to_csv(tmp/f'{b}_random_loguniform_{s}_POINTWISE.csv',index=False,mode='x'); row=dict(branch=b,seed=s,n=2000,roots=int(d.root_accepted.sum()),modes=int(d.modal_available.sum()),qc=int(qc.sum()),historical_joint=int(d.historical_joint.sum()),historical_certified_joint=int(d.harmonized_certified_joint_pass.sum()),tanh_native_joint_positive=int(d.tanh_native_joint_positive.sum()),tanh_grid241_joint_positive=int(d.tanh_grid241_joint_positive.sum()),tanh_grid241_certified_joint_positive=int(d.tanh_grid241_certified_joint_positive.sum()))
        row.update(mean_total_s=float(d.total_s.mean()),median_total_s=float(d.total_s.median()),sum_total_s=float(d.total_s.sum()),cost_per_historical_joint=float(d.total_s.sum()/max(1,d.historical_joint.sum())) if d.historical_joint.any() else np.nan); summary.append(row); print('C48_LOGUNIFORM_GROUP',row,flush=True)
        for m in h.METRICS: errors.append(dict(branch=b,seed=s,metric=m,**f.stat(d[m])))
        for cpu,g in d.groupby('cpu_model'):
            for m in f.TIMES: times.append(dict(branch=b,seed=s,cpu_model=cpu,metric=m,**f.stat(g[m])))
        data[b,s]=d
    tab=pd.DataFrame(summary); tab.to_csv(tmp/'PER_SEED.csv',index=False,mode='x'); agg=[]; permutations=[]
    for b,g in tab.groupby('branch'):
        for col in ['roots','modes','qc','historical_joint','historical_certified_joint','tanh_native_joint_positive','tanh_grid241_joint_positive','tanh_grid241_certified_joint_positive']:
            x=100*g[col]/g.n; agg.append(dict(branch=b,metric=col,count=int(g[col].sum()),n=int(g.n.sum()),mean_pct=x.mean(),std_pp=x.std(ddof=1),min_pct=x.min()))
        rr,_=c48.permutations({s:data[b,s] for s in r.MASTERS}); permutations.extend(dict(branch=b,**row) for row in rr)
    for name,rows in [('AGGREGATE',agg),('ERRORS',errors),('TIMING_BY_CPU',times),('RANDOM_PERMUTATIONS',permutations)]: pd.DataFrame(rows).to_csv(tmp/(name+'.csv'),index=False,mode='x')
    # Compare against the sealed original C47 uniform campaign, point by point.
    olddir=BASE/'FINAL_SCORE_V1'; oldmf=olddir/'MANIFEST.json'; old_sha='07e2a66ff41e1804cdb604017865edf0184a38c8037b9bba80046541b0b4ad54'; r.verify(oldmf,old_sha); oldm=r.read(oldmf)
    comp=[]; matched=[]
    for (b,s),d in data.items():
        name=f'{b}_random_{s}_POINTWISE.csv'; r.verify(olddir/name,oldm['artifacts_sha256'][name]); old=pd.read_csv(olddir/name,float_precision='round_trip').sort_values('sample_id').reset_index(drop=True); d=d.sort_values('sample_id').reset_index(drop=True)
        need(np.array_equal(old.sample_id,d.sample_id) and np.array_equal(old.seed_cr,d.seed_cr) and np.allclose(old[['Mach','alpha']],d[['Mach','alpha']],rtol=0,atol=1e-12),'paired uniform geometry/RNG')
        for newcol,oldcol in [('root_accepted','root_accepted'),('historical_joint','harmonized_joint_pass_fd4'),('harmonized_certified_joint_pass','harmonized_certified_joint_pass')]:
            a=h.flags(old,oldcol); z=h.flags(d,newcol); comp.append(dict(branch=b,seed=s,metric=newcol,both=int((a&z).sum()),uniform_only=int((a&~z).sum()),loguniform_only=int((~a&z).sum()),neither=int((~a&~z).sum())))
        common=old.cpu_model==d.cpu_model
        for cpu in sorted(set(old.cpu_model[common])):
            sel=common&(old.cpu_model==cpu)
            if sel.any(): matched.append(dict(branch=b,seed=s,cpu_model=cpu,n=int(sel.sum()),mean_uniform_s=float(old.loc[sel,'total_s'].mean()),mean_loguniform_s=float(d.loc[sel,'total_s'].mean()),ratio_of_means=float(old.loc[sel,'total_s'].mean()/d.loc[sel,'total_s'].mean())))
    pd.DataFrame(comp).to_csv(tmp/'PAIRED_UNIFORM_VS_LOGUNIFORM.csv',index=False,mode='x'); pd.DataFrame(matched).to_csv(tmp/'MATCHED_CPU_UNIFORM_VS_LOGUNIFORM.csv',index=False,mode='x')
    r.write(tmp/'MANIFEST.json',dict(status='C48_LOGUNIFORM_SCORE_COMPLETE',n=12000,reference_status=v['certification_status'],reference_manifest_sha256=sha(vm),uniform_score_manifest_sha256=old_sha,protocol_sha256=ph,script_sha256=sha(__file__),original_score_sha256=SCORE_SHA,harmonization_script_sha256=C48_SHA,chunk_manifest_sha256=chunks,artifacts_sha256={f.name:sha(f) for f in sorted(tmp.iterdir()) if f.is_file()},training_updates=0,new_shooting=0)); need(not OUT.exists(),'output appeared'); tmp.rename(OUT); print(tab.to_string(index=False)); print('C48_LOGUNIFORM_SCORE_COMPLETE 12000 NO_NEW_SHOOTING NO_TRAINING',flush=True)

C48_SHA='f915c71e091125a6a12d394721c9a2a7de295db81d7724de2a81fe251308b638'
def main():
    a=argparse.ArgumentParser(); a.add_argument('--mode',choices=('selftest','prepare','chunk','pilot-check','status','score'),required=True); a.add_argument('--task',type=int); q=a.parse_args(); need(Path.cwd().name=='Part_III','repo guard')
    r=setup()
    if q.mode=='selftest': selftest(r)
    elif q.mode=='prepare': selftest(r); r.prepare(); print('C48_LOGUNIFORM_PREPARED',sha(RUN/'PROTOCOL.json'),flush=True)
    elif q.mode=='chunk': need(q.task is not None,'task required'); r.run_task(q.task)
    elif q.mode=='pilot-check': r.pilot_check(); print('C48_LOGUNIFORM_PILOT_PASS',flush=True)
    elif q.mode=='status': r.status()
    else: score(r)
if __name__=='__main__': main()
