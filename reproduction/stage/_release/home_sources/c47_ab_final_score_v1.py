#!/usr/bin/env python3
"""Part III: read-only inputs, post-hoc scoring of all C47 shootings.
Historical FIX1 + harmonized FD4, no solver calls or model inference.
"""
import argparse, importlib.util, json, os, tempfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OUT=BASE/'FINAL_SCORE_V1'
HAR=Path('code/scripts/analysis/c31_harmonized_metrics_fix1.py')
HSH='0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049'
RSH='9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf'
PSH='005485d3145443977c99b54096e362fbe1d188ded61875a95beab074af3f58c1'
TIMES=['init_s','shoot_s','independent_s','mode_s','total_s','total_without_independent_s']
EXPECTED={'random':[(179,141),(177,140),(180,145),(174,8),(184,4),(148,3)],'pinn_seeded':[(2000,1913),(1999,1912),(2000,1913),(1990,312),(1988,307),(1991,305)]}

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C47_SCORE_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,obj):
    with Path(p).open('x') as f: json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def imp(p,name,h):
    need(sha(p)==h,'SHA '+str(p)); spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def score_group(h,q,p,ref,r,y,b,method):
    q=q.copy().reset_index(drop=True); ref=ref.reset_index(drop=True)
    need(np.array_equal(q.sample_id,ref.sample_id),'reference IDs')
    need(np.allclose(q[['Mach','alpha']],ref[['Mach','alpha']],rtol=0,atol=1e-12),'reference geometry')
    # Reproduce historical FIX1 scoring before calling its successor.
    j=int(np.argmin(abs(y-1))); need(np.all(abs(r[:,j])>1e-12),'REF gauge'); pref=r/r[:,j,None]
    c=q.cr_pred.to_numpy()+1j*q.ci_pred.to_numpy(); cref=ref.cr_ref.to_numpy()+1j*ref.ci_ref.to_numpy()
    vc=np.isfinite(c)&h.flags(q,'root_accepted'); vp=h.flags(q,'modal_available')&np.isfinite(p).all(axis=1)
    ec=np.full(len(q),np.nan); ep=ec.copy(); ec[vc]=abs(c[vc]-cref[vc])/np.maximum(abs(cref[vc]),1e-12)
    pp=p[vp]; rr=pref[vp]; phase=np.angle(np.sum(np.conj(rr)*pp,axis=1)); ep[vp]=np.linalg.norm(pp*np.exp(-1j*phase[:,None])-rr,axis=1)/np.linalg.norm(rr,axis=1)
    q['cr_ref']=cref.real; q['ci_ref']=cref.imag; q['spectral_error']=ec; q['modal_error']=ep
    q['spectral_pass']=vc&(ec<.02); q['modal_pass']=vp&(ep<.05); q['positive_pass']=vc&(c.imag>0)
    q['joint_positive_pass']=q.spectral_pass&q.modal_pass&q.positive_pass; q['certified_joint_pass']=q.joint_positive_pass&q.numeric_qc_pass
    pf,yf=h.reflect(p,y,b); rf,yr=h.reflect(r,y,b); need(np.array_equal(yf,yr),'full grid')
    return h.evaluate(q,pf,rf,yf,ref,method)

def stat(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if not len(x): return dict(valid_n=0,mean=np.nan,median=np.nan,p95=np.nan,min=np.nan,max=np.nan,sum=0.)
    return dict(valid_n=len(x),mean=x.mean(),median=np.median(x),p95=np.quantile(x,.95),min=x.min(),max=x.max(),sum=x.sum())

def selftest(h):
    h.selftest(); y=np.linspace(0,15,376)
    for b in ('A','B'):
        r=np.exp(-y*y*.1)*(1+.2j)*(y if b=='A' else 1); r=r/r[25]; r=np.stack([r]*3); p=r.copy(); p[1]=np.nan+1j*np.nan
        ref=pd.DataFrame(dict(sample_id=[0,1,2],Mach=[.5]*3,alpha=[.5]*3,cr_ref=[.5]*3,ci_ref=[.1]*3))
        q=ref.drop(columns=['cr_ref','ci_ref']).assign(cr_pred=[.5,np.nan,.5],ci_pred=[.1,np.nan,.106],root_accepted=[True,False,True],modal_available=[True,False,True],numeric_qc_pass=[False,False,True])
        d=score_group(h,q,p,ref,r,y,b,'pinn_seeded'); need(d.harmonized_joint_pass_fd4.tolist()==[True,False,False],'joint test'); need(not d.harmonized_certified_joint_pass.any(),'QC test'); need(d.harmonized_modal_pass_fd4.tolist()==[True,False,True],'modal test')
    print('C47_SCORE_SELFTEST_PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('selftest','score'),required=True); a=ap.parse_args()
    h=imp(HAR,'harmonized',HSH); selftest(h)
    if a.mode=='selftest': return
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard')
    home=Path(__file__).resolve().parent
    r=imp(home/'c47_ab_random_shooting_3seeds_v1.py','random_worker',RSH)
    p=imp(home/'c47_ab_pinn_shooting_3seeds_v1.py','pinn_worker',PSH)
    sources={str(HAR):HSH,str(Path(__file__).resolve()):sha(__file__),str(home/'c47_ab_random_shooting_3seeds_v1.py'):RSH,str(home/'c47_ab_pinn_shooting_3seeds_v1.py'):PSH}
    def verify(path,expected):
        need(sha(path)==expected,'source SHA '+str(path)); sources[str(path)]=expected
    verify(r.FREEZE,r.FREEZE_SHA); ab=read(r.FREEZE); need(ab['status']=='FINAL_AB_BASELINES_FROZEN','baseline freeze')
    vpath=h.V55/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(vpath,ab['source_sha256'][str(vpath)]); v=read(vpath)
    refp=h.V55/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; verify(refp,ab['source_sha256'][str(refp)]); verify(refp,v['output_sha256'][refp.name]); full=pd.read_csv(refp,float_precision='round_trip')
    need(len(full)==4000 and full.sample_id.is_unique,'reference size'); refs={}; modes={}; ys={}
    for b in ('A','B'):
        ref=full[full.branch==b].sort_values('sample_id').reset_index(drop=True); ids,xy,y=r.geometry(r.OLD/'inputs'/f'{b}.npz',b)
        need(np.array_equal(ref.sample_id,ids) and np.allclose(ref[['Mach','alpha']],xy,rtol=0,atol=1e-12),'reference geometry')
        mp=h.V55/f'MODES_{b}_2000_QC_PROVISIONAL.npz'; verify(mp,ab['source_sha256'][str(mp)]); verify(mp,v['output_sha256'][mp.name])
        with np.load(mp,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'reference mode grid/IDs'); m=z['p_real']+1j*z['p_imag']
        h.native_grid(y); need(m.shape==(2000,376) and np.isfinite(m).all() and (np.linalg.norm(m,axis=1)>0).all(),'reference modes'); refs[b]=ref; modes[b]=m; ys[b]=y
    rh=r.locked(); _,ph=p.locked(); protocols={'random':rh,'pinn_seeded':ph}; chunks={}; summary=[]; errors=[]; timings=[]; hw=[]; failures=[]; data={}
    tmp=Path(tempfile.mkdtemp(prefix='.FINAL_SCORE_V1_',dir=BASE))
    for method,w in [('random',r),('pinn_seeded',p)]:
        verify(w.RUN/'PROTOCOL.json',protocols[method]); gate=w.RUN/'PILOT_GATE.json'; g=read(gate); need(g['protocol_sha256']==protocols[method] and g['status']==('C47_RANDOM_PILOT_PASS' if method=='random' else 'C47_PINN_PILOT_PASS'),'pilot gate'); sources[str(gate)]=sha(gate)
        for name,hs in g['pilot_manifest_sha256'].items(): verify(w.RUN/name,hs)
        for i,(b,s) in enumerate(w.GROUPS):
            frames=[]; pp=[]
            for j in range(40):
                task=i*40+j; *_,d=w.decode(task)
                q=w.validate_chunk(task,rh)[0] if method=='random' else w.validate(task,ph); mf=d/'MANIFEST.json'; m=read(mf); chunks[str(mf)]=sha(mf)
                q=q.copy(); q['cpu_model']=m['cpu_model']; q['node']=m['node']; q['task']=task; frames.append(q)
                with np.load(d/'MODES.npz',allow_pickle=False) as z: pp.append(z['p_real']+1j*z['p_imag'])
            q=pd.concat(frames,ignore_index=True); need(len(q)==2000 and q.sample_id.is_unique,'group size'); need((int(q.root_accepted.sum()),int(q.numeric_qc_pass.sum()))==EXPECTED[method][i],'logged count mismatch')
            for k in TIMES: need(np.isfinite(q[k]).all() and (q[k]>=0).all(),'timing '+k)
            d=score_group(h,q,np.concatenate(pp),refs[b],modes[b],ys[b],b,method); meta=dict(branch=b,method=method,seed=s,budget=27 if b=='A' and method=='pinn_seeded' else 46 if method=='pinn_seeded' else None)
            data[b,method,s]=d; d.to_csv(tmp/f'{b}_{method}_{s}_POINTWISE.csv',index=False,mode='x')
            counts=dict(n=2000,roots=int(d.root_accepted.sum()),modes=int(d.modal_available.sum()),qc=int(d.numeric_qc_pass.sum()),spectral=int(d.harmonized_spectral_pass.sum()),modal=int(d.harmonized_modal_pass_fd4.sum()),joint=int(d.harmonized_joint_pass_fd4.sum()),certified_joint=int(d.harmonized_certified_joint_pass.sum()),old_joint=int(d.old_joint_pass.sum()),joint_fd2=int(d.harmonized_joint_pass_fd2.sum()),joint_fd4_coarse=int(d.harmonized_joint_pass_fd4_coarse.sum()))
            summary.append(dict(meta,**counts)); print('C47_SCORE_GROUP',b,method,s,counts,flush=True)
            for k in h.METRICS: errors.append(dict(meta,metric=k,**stat(d[k])))
            for label,sub in [('all',d),('root_accepted',d[d.root_accepted]),('joint_pass',d[d.harmonized_joint_pass_fd4]),('joint_fail',d[~d.harmonized_joint_pass_fd4])]:
                for k in TIMES: timings.append(dict(meta,subset=label,metric=k,**stat(sub[k])))
            for cpu,sub in d.groupby('cpu_model',dropna=False):
                for k in TIMES: hw.append(dict(meta,cpu_model=cpu,metric=k,**stat(sub[k])))
            for (status,criteria),n in d.groupby(['status','failed_criteria'],dropna=False).size().items(): failures.append(dict(meta,status=status,failed_criteria=criteria,count=n))
    need(len(chunks)==480,'chunk count')
    # Direct scores use the already sealed pointwise FD4 evaluations; no new model calls.
    for b,s in p.GROUPS:
        rec=p.RECORDS[b][s]; p.expected(b,s); em=Path(rec['em']); verify(em,rec['em_sha']); m=read(em); f=em.parent/'POINTWISE.csv'; verify(f,m['artifacts_sha256'][f.name]); d=pd.read_csv(f,float_precision='round_trip').sort_values('sample_id').reset_index(drop=True)
        need(np.array_equal(d.sample_id,refs[b].sample_id),'direct IDs'); need(np.allclose(d[['Mach','alpha','cr_ref','ci_ref']],refs[b][['Mach','alpha','cr_ref','ci_ref']],rtol=0,atol=1e-12),'direct reference mismatch')
        flags={k:h.flags(d,k) for k in ('spectral_pass','modal_pass_fd4','joint_pass_fd4','joint_pass_fd2','joint_pass_fd4_coarse')}; need(np.array_equal(flags['joint_pass_fd4'],flags['spectral_pass']&flags['modal_pass_fd4']),'direct joint gate'); need(flags['joint_pass_fd4'].sum()==rec['joint'],'direct joint count')
        meta=dict(branch=b,method='direct',seed=s,budget=27 if b=='A' else 46)
        summary.append(dict(meta,n=2000,spectral=int(flags['spectral_pass'].sum()),modal=int(flags['modal_pass_fd4'].sum()),joint=int(flags['joint_pass_fd4'].sum()),joint_fd2=int(flags['joint_pass_fd2'].sum()),joint_fd4_coarse=int(flags['joint_pass_fd4_coarse'].sum())))
        d.to_csv(tmp/f'{b}_direct_{s}_POINTWISE.csv',index=False,mode='x')
        for k in h.METRICS:
            if k in d: errors.append(dict(meta,metric=k,**stat(d[k])))
    table=pd.DataFrame(summary); need(len(table)==18 and table.n.sum()==36000,'summary count'); table.to_csv(tmp/'PER_SEED.csv',index=False,mode='x'); agg=[]
    for (b,method),g in table.groupby(['branch','method']):
        need(len(g)==3,'seed count'); row=dict(branch=b,method=method,seeds=3,n=int(g.n.sum()))
        for k in ['roots','modes','qc','spectral','modal','joint','certified_joint','old_joint','joint_fd2','joint_fd4_coarse']:
            if g[k].notna().all():
                x=100*g[k]/g.n; row.update({k+'_count':int(g[k].sum()),k+'_mean_pct':x.mean(),k+'_std_pp':x.std(ddof=1),k+'_min_pct':x.min()})
        agg.append(row)
    pd.DataFrame(agg).to_csv(tmp/'AGGREGATE.csv',index=False,mode='x')
    for name,rows in [('ERROR_STATISTICS',errors),('TIMING_PER_SEED',timings),('TIMING_BY_CPU',hw),('FAILURE_COUNTS',failures)]: pd.DataFrame(rows).to_csv(tmp/(name+'.csv'),index=False,mode='x')
    ratios=[]; pooled=[]; qc_rows=[]
    for b in ('A','B'):
        rr=pd.concat([d for (bb,mm,s),d in data.items() if bb==b and mm=='random']); pp=pd.concat([d for (bb,mm,s),d in data.items() if bb==b and mm=='pinn_seeded'])
        for method,frame in [('random',rr),('pinn_seeded',pp)]:
            for k in TIMES: pooled.append(dict(branch=b,method=method,metric=k,**stat(frame[k])))
            for (cpu,seed),g in frame.groupby(['cpu_model','random_master' if method=='random' else 'model_seed']):
                eligible=g[g.modal_available & g.root_accepted]
                for flag in ('independent_pass','raw_parity_pass','matching_pass','boundary_pass','numeric_qc_pass'):
                    qc_rows.append(dict(branch=b,method=method,seed=int(seed),cpu_model=cpu,flag=flag,n_reconstructed=len(eligible),pass_count=int(eligible[flag].sum()),fail_count=int((~eligible[flag]).sum())))
        # Coordinate-matched comparisons within each shared CPU model.
        for cpu in sorted(set(rr.cpu_model)&set(pp.cpu_model)):
            u=rr[rr.cpu_model==cpu]; w=pp[pp.cpu_model==cpu]
            for k in TIMES:
                x=u.groupby('sample_id')[k].mean(); y=w.groupby('sample_id')[k].mean(); ix=x.index.intersection(y.index)
                if len(ix) and y.loc[ix].sum()>0: ratios.append(dict(branch=b,cpu_model=cpu,metric=k,matched_coordinates=len(ix),random_observations=int(u.sample_id.isin(ix).sum()),pinn_observations=int(w.sample_id.isin(ix).sum()),ratio_of_mean_times=x.loc[ix].mean()/y.loc[ix].mean()))
    pd.DataFrame(ratios,columns=['branch','cpu_model','metric','matched_coordinates','random_observations','pinn_observations','ratio_of_mean_times']).to_csv(tmp/'MATCHED_CPU_TIMING_RATIOS.csv',index=False,mode='x')
    pd.DataFrame(pooled).to_csv(tmp/'TIMING_POOLED.csv',index=False,mode='x')
    pd.DataFrame(qc_rows).to_csv(tmp/'QC_BREAKDOWN.csv',index=False,mode='x')
    write(tmp/'MANIFEST.json',dict(status='C47_FINAL_SCORE_COMPLETE',shooting_attempts=24000,direct_evaluations_reused=12000,reference_status='V55_CONSOLIDATED_QC_PROVISIONAL',independent_blind_validation=False,thresholds=h.THRESHOLDS,primary='historical harmonized FD4; missing predictions fail; QC separate',direct_timing='not measured here',training_updates=0,new_shooting=0,source_sha256=sources,chunk_manifest_sha256=chunks,artifacts_sha256={f.name:sha(f) for f in sorted(tmp.iterdir()) if f.is_file()}))
    need(not OUT.exists(),'output appeared'); tmp.rename(OUT); print(table.to_string(index=False)); print(pd.DataFrame(agg).to_string(index=False)); print('C47_FINAL_SCORE_COMPLETE 24000 SHOOTING 12000 DIRECT_REUSED 480 CHUNKS',flush=True)

if __name__=='__main__': main()
