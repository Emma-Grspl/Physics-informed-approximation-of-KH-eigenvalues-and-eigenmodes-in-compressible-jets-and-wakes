#!/usr/bin/env python3
"""C48: preserve C47; alternative spectral criteria, modal grid sensitivity,
paired transitions, QC diagnostics, random permutations and V56 evidence audit.
Only direct frozen-model forward passes; no optimizer or classical solver calls.
"""
import argparse, hashlib, importlib.util, itertools, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
SCORE=BASE/'FINAL_SCORE_V1'; TIMING=BASE/'DIRECT_TIMING_V1'
OUT=BASE/'C48_HARMONIZATION_V1'
HAR=Path('code/scripts/analysis/c31_harmonized_metrics_fix1.py')
REF=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')
SCORE_SHA='07e2a66ff41e1804cdb604017865edf0184a38c8037b9bba80046541b0b4ad54'
TIMING_SHA='91ac84b1f8c8c06df1a51a43c2ba90195b54cdb05daad2f12d91853418032b09'
HSH='0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049'
PSH='005485d3145443977c99b54096e362fbe1d188ded61875a95beab074af3f58c1'
RSH='9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf'
FLAGS=['independent_pass','raw_parity_pass','matching_pass','boundary_pass','numeric_qc_pass']
MASTERS=(20261126,20261127,20261128)
EXPECTED={('A','direct'):[1997,2000,1998],('B','direct'):[1981,1988,1996],('A','pinn_seeded'):[2000,1999,2000],('B','pinn_seeded'):[1990,1988,1991],('A','random'):[144,142,150],('B','random'):[106,115,85]}

def need(ok,msg):
    if not bool(ok): raise RuntimeError('C48_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def imp(p,name):
    s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def flag(d,k):
    x=d[k]; need(x.notna().all() and x.isin([True,False]).all(),'boolean '+k); return x.to_numpy(bool)
def same(a,b,msg,tol=1e-10):
    need(np.allclose(a,b,rtol=0,atol=tol,equal_nan=True),msg)
def csv(p): return pd.read_csv(p,float_precision='round_trip')
def spectral(d):
    c=d.cr_pred.to_numpy()+1j*d.ci_pred.to_numpy(); r=d.cr_ref.to_numpy()+1j*d.ci_ref.to_numpy(); valid=np.isfinite(c)
    if 'root_accepted' in d: valid &= flag(d,'root_accepted')
    ci=np.abs(c.imag-r.imag); cr=np.abs(c.real-r.real)
    common=valid&(ci<=.01)&(ci/np.maximum(abs(r.imag),.05)<=.10)&(d.alpha.to_numpy()*ci<=.002)
    tanh=common&(cr<=.01)&(cr/np.maximum(abs(r.real),.05)<=.10)
    historic=common&(abs(c-r)/np.maximum(abs(r),1e-12)<.02)&(c.imag>0)
    return historic,tanh,tanh&(c.imag>0)

def grid241(p,r,y,h):
    # Interpolate on [-15,15] with 0.1 spacing, FD4 before restricting to
    # the 241-point [-12,12] region. The maximum is from the full STORED
    # reference, not necessarily the complete infinite-domain mode.
    yy=np.linspace(-15,15,301); w=abs(yy)<=12+1e-12
    def ip(v): return np.interp(yy,y,v.real)+1j*np.interp(yy,y,v.imag)
    rr=ip(r); m=w&(abs(rr)>=.02*np.max(abs(r))); n=int(m.sum())
    o=dict(grid241_mask_n=n,grid241_p_rel=np.nan,grid241_p_overlap=np.nan,grid241_q_overlap=np.nan)
    if n<32 or not np.isfinite(p).all(): return o
    pp=ip(p); u=pp[m]; v=rr[m]; nu=np.linalg.norm(u); nv=np.linalg.norm(v)
    if min(nu,nv)<=0: return o
    a=np.vdot(u,v)/np.vdot(u,u)
    q=h.deriv(pp,.1)[m]; t=h.deriv(rr,.1)[m]; nq=np.linalg.norm(q); nt=np.linalg.norm(t)
    o.update(grid241_p_rel=np.linalg.norm(a*u-v)/nv,grid241_p_overlap=min(1.,abs(np.vdot(u,v))/(nu*nv)))
    if min(nq,nt)>0: o['grid241_q_overlap']=min(1.,abs(np.vdot(q,t))/(nq*nt))
    return o

def permutations(ds):
    # Stop at first HISTORICAL numerical QC pass, NOT at reference agreement.
    # If none passes, spend all allowed attempts and count failure.
    rows=[]; points=[]
    for order in itertools.permutations(MASTERS):
        n=len(ds[order[0]]); ix=ds[order[0]].sample_id.to_numpy()
        for s in order: need(np.array_equal(ds[s].sample_id,ix),'permutation IDs')
        for cap in (1,2,3):
            spent=np.zeros(n); calls=np.zeros(n,int); sel=np.full(n,-1,int)
            success=np.zeros(n,bool); tanh=np.zeros(n,bool)
            for s in order[:cap]:
                d=ds[s]; active=sel<0; spent[active]+=d.total_s.to_numpy()[active]; calls[active]+=1
                take=active&flag(d,'numeric_qc_pass'); sel[take]=s
                success[take]=flag(d,'historical_joint')[take]; tanh[take]=flag(d,'tanh_grid241_joint_positive')[take]
            rows.append(dict(order='-'.join(map(str,order)),max_attempts=cap,n=n,certified=int((sel>=0).sum()),joint_certified=int(success.sum()),tanh_grid241_certified=int(tanh.sum()),mean_attempts=calls.mean(),total_s=spent.sum(),mean_s=spent.mean(),median_s=np.median(spent),cost_per_joint_certified=spent.sum()/success.sum() if success.any() else np.nan))
            points.append(pd.DataFrame(dict(sample_id=ix,order='-'.join(map(str,order)),max_attempts=cap,selected_master=sel,attempts=calls,total_s=spent,joint_certified=success,tanh_grid241_certified=tanh)))
    return rows,points

def selftest(h):
    h.selftest(); y=np.linspace(-15,15,751); r=np.exp(-.1*y*y+.2j*y); o=grid241((2-3j)*r,r,y,h)
    need(o['grid241_mask_n']>=32 and o['grid241_p_rel']<1e-13 and o['grid241_q_overlap']>1-1e-13,'grid alignment')
    need(np.isnan(grid241(r*np.nan,r,y,h)['grid241_p_rel']),'missing mode')
    d=pd.DataFrame(dict(cr_pred=[.51,.021,.5],ci_pred=[.1,.1,.1],cr_ref=[.5,.02,.5],ci_ref=[.1,.1,.1],alpha=[.1]*3,root_accepted=[True,True,False])); a,b,c=spectral(d); need(not a[2] and not b[2] and not c[2],'missing root')
    # A small absolute real error can fail the relative-complex gate, while a large c_r can pass it but fail |delta cr|.
    d=pd.DataFrame(dict(cr_pred=[.008,1.015],ci_pred=[.1,.1],cr_ref=[0.,1.],ci_ref=[.1,.1],alpha=[.1]*2)); a,b,c=spectral(d); need(a.tolist()==[False,True] and b.tolist()==[False,False],'threshold non-equivalence 1')
    d.loc[0,'cr_pred']=.004; a,b,c=spectral(d); need(not a[0] and b[0],'threshold non-equivalence 2')
    z={s:pd.DataFrame(dict(sample_id=[0,1],total_s=[1.,2.],numeric_qc_pass=[s==MASTERS[0],s==MASTERS[1]],historical_joint=[False,True],tanh_grid241_joint_positive=[False,True])) for s in MASTERS}; rows,pts=permutations(z); need(len(rows)==18 and len(pts)==18 and rows[2]['certified']==2 and rows[2]['joint_certified']==1 and rows[2]['total_s']==5.,'first-QC-stop test')
    print('C48_SELFTEST_PASS',flush=True)

def ref_audit(v,verify,refdf):
    # Only assess presence, linkage and reported metrics, never promote certification.
    root=Path('results/analysis'); a=root/'C31_V56_ALL_REFERENCE_AUDIT_V1'; b=root/'C31_V56B_L40_MODAL_GRID_FIX_V1'
    vm=REF/'MANIFEST_V55_QC_PROVISIONAL.json'; vh=sha(vm); geom=v['final_geometry_sha256']; result={'V55_status':v['certification_status'],'V55_sha256':vh,'geometry_sha256':geom,'required_next_steps':v['required_next_steps'],'scientific_certification':'NOT_ESTABLISHED_BY_THIS_AUDIT','reports':{}}
    reports=[(a/'CONTINUITY_SUMMARY.json',a/'CONTINUITY_ALL_4000.csv','continuity_csv_sha256','source_geometry_sha256','source_manifest_sha256'),(a/'NUMERIC_SUMMARY.json',a/'NUMERIC_CONVERGENCE_ALL_4000.csv','summary_csv_sha256','source_geometry_sha256',None),(b/'NUMERIC_SUMMARY_CORRECTED.json',b/'NUMERIC_CONVERGENCE_ALL_4000_CORRECTED.csv','csv_sha256','provenance_geometry_sha256','source_V55_manifest_sha256')]
    for j,c,hkey,gkey,vkey in reports:
        info={'csv':str(c),'summary_present':j.is_file(),'csv_present':c.is_file()}; result['reports'][str(j)]=info
        if not (j.is_file() and c.is_file()): continue
        try:
            m=read(j); verify(c,m[hkey]); verify(j,sha(j)); need(m[gkey]==geom,'reference audit geometry');
            if vkey: need(m[vkey]==vh,'reference audit parent hash')
            q=csv(c).sort_values('sample_id'); need(len(q)==4000 and np.array_equal(q.sample_id,refdf.sample_id),'reference audit IDs'); same(q[['Mach','alpha']],refdf[['Mach','alpha']],'reference audit coordinates',1e-9); need(np.array_equal(q.branch,refdf.branch),'reference audit branches')
            if 'cr_ref' in q: same(q[['cr_ref','ci_ref']],refdf[['cr_ref','ci_ref']],'reference audit eigenvalues',1e-10)
            info.update(status='LINKED_SUMMARY_CSV_PASS_NOT_CERTIFICATION',summary=m)
        except (KeyError,ValueError,RuntimeError,OSError) as exc: info.update(status='REVIEW_REQUIRED',error=str(exc))
    # Inventory and verify available raw paired chunks, not just summaries.
    raw_a=a/'NUMERIC_RAW_V1'; raw_b=b/'L40_MODAL_RAW_V1'
    for folder,label in [(raw_a,'V56_RAW'),(raw_b,'V56B_RAW')]:
        ok=[]; bad=[]; missing=[]; statuses={}; linked=0
        for i in range(80):
            jp=folder/f'chunk_{i:03d}.json'; zp=folder/f'chunk_{i:03d}.npz'
            if not (jp.exists() or zp.exists()): missing.append(i); continue
            try:
                m=read(jp); verify(zp,m['mode_npz_sha256']); verify(jp,sha(jp))
                ids=np.arange(i*50,(i+1)*50); need(m['chunk']==i and m['geometry_sha256']==geom and m['source_V55_manifest_sha256']==vh,'raw V55 link'); need([q['sample_id'] for q in m['pointwise']]==ids.tolist(),'raw IDs')
                with np.load(zp,allow_pickle=False) as z:
                    need(np.array_equal(z['sample_id'],ids),'raw NPZ IDs')
                if label=='V56B_RAW':
                    oj=raw_a/jp.name; oz=raw_a/zp.name
                    if oj.is_file() and oz.is_file():
                        verify(oj,m['source_V56_chunk_json_sha256']); verify(oz,m['source_V56_chunk_npz_sha256']); linked+=1
                ok.append(i)
                for q in m['pointwise']: statuses[q['status']]=statuses.get(q['status'],0)+1
            except (KeyError,ValueError,RuntimeError,OSError) as exc: bad.append(dict(chunk=i,error=str(exc)))
        result[label]=dict(verified_chunks=len(ok),expected_chunks=80,missing=missing,invalid=bad,point_statuses=statuses,linked_parent_chunks=linked if label=='V56B_RAW' else None)
    for p in (a,b):
        info={} 
        if p.is_dir():
            for x in sorted(p.iterdir()):
                if x.is_dir(): info[x.name]=sum(1 for f in x.iterdir() if f.is_file())
                elif x.is_file(): info[x.name]=x.stat().st_size
        result[str(p)]=info
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=('selftest','run'),required=True); args=ap.parse_args()
    need(sha(HAR)==HSH,'historical scorer SHA'); h=imp(HAR,'c48_har'); selftest(h)
    if args.mode=='selftest': return
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'repo/output guard')
    sources={}; home=Path(__file__).resolve().parent
    def verify(p,expected):
        p=Path(p); key=str(p); need(p.is_file(),'missing '+key)
        if key not in sources: sources[key]=sha(p)
        need(sources[key]==expected,'SHA '+key)
    for f,hsh in [(HAR,HSH),(SCORE/'MANIFEST.json',SCORE_SHA),(TIMING/'MANIFEST.json',TIMING_SHA),(home/'c47_ab_pinn_shooting_3seeds_v1.py',PSH),(home/'c47_ab_random_shooting_3seeds_v1.py',RSH)]: verify(f,hsh)
    sm=read(SCORE/'MANIFEST.json'); tm=read(TIMING/'MANIFEST.json'); need(sm['status']=='C47_FINAL_SCORE_COMPLETE' and sm['shooting_attempts']==24000 and sm['direct_evaluations_reused']==12000 and tm['score_manifest_sha256']==SCORE_SHA and tm['n']==12000,'C47 contract')
    for folder,m in [(SCORE,sm),(TIMING,tm)]:
        for f,hs in m['artifacts_sha256'].items(): verify(folder/f,hs)
    for f,hs in sm['source_sha256'].items(): verify(f,hs)
    p=imp(home/'c47_ab_pinn_shooting_3seeds_v1.py','c48_pinn'); r=p.r; protocol,ph=p.locked(); rh=r.locked(); need(sm['source_sha256'][str(p.RUN/'PROTOCOL.json')]==ph and sm['source_sha256'][str(r.RUN/'PROTOCOL.json')]==rh,'locked protocols')
    for f,hs in protocol['runtime_sources_sha256'].items(): verify(f,hs)
    for f,hs in protocol['extra_sources_sha256'].items(): verify(f,hs)
    for b,s in p.GROUPS:
        rec=p.RECORDS[b][s]; verify(rec['cp'],rec['cp_sha']); verify(rec['em'],rec['em_sha'])
        if b=='B': verify(rec['lock'],rec['lock_sha'])
    k=r.load_kernel(); k.torch_setup()
    v=read(REF/'MANIFEST_V55_QC_PROVISIONAL.json'); refp=REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'; verify(refp,v['output_sha256'][refp.name]); refdf=csv(refp).sort_values('sample_id').reset_index(drop=True); need(np.array_equal(refdf.sample_id,np.arange(4000)),'V55 IDs')
    audit=ref_audit(v,verify,refdf)
    tmp=Path(tempfile.mkdtemp(prefix='.C48_HARMONIZATION_V1_',dir=BASE)); write(tmp/'REFERENCE_AUDIT.json',audit)
    print('C48_REFERENCE_REPORTS',json.dumps({j:x.get('status','MISSING') for j,x in audit['reports'].items()}),flush=True)
    for label in ('V56_RAW','V56B_RAW'): print('C48_REFERENCE_RAW',label,audit[label]['verified_chunks'],'/80',audit[label]['point_statuses'],flush=True)
    timing=csv(TIMING/'POINTWISE.csv'); data={}; summary=[]; qc=[]; strata=[]; errors=[]; chunk_seen=set()
    for b in ('A','B'):
        ref=refdf[refdf.branch==b].reset_index(drop=True); ids,xy,y=r.geometry(r.RUN/'inputs'/f'{b}.npz',b); same(ref[['Mach','alpha']],xy,'reference coords'); need(np.array_equal(ref.sample_id,ids),'reference ids')
        mp=REF/f'MODES_{b}_2000_QC_PROVISIONAL.npz'; verify(mp,v['output_sha256'][mp.name]);
        with np.load(mp,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids) and np.array_equal(z['y'],y),'reference mode pairing'); rr=z['p_real']+1j*z['p_imag']
        rf,yf=h.reflect(rr,y,b)
        for method in ('direct','pinn_seeded','random'):
            seeds=[s for bb,s in (r.GROUPS if method=='random' else p.GROUPS) if bb==b]
            for i,s in enumerate(seeds):
                d=csv(SCORE/f'{b}_{method}_{s}_POINTWISE.csv').sort_values('sample_id').reset_index(drop=True); need(np.array_equal(d.sample_id,ids),'score ids'); same(d[['Mach','alpha','cr_ref','ci_ref']],ref[['Mach','alpha','cr_ref','ci_ref']],'score ref')
                if method=='direct':
                    # No stored raw direct pressure in final score. Recreate it from frozen checkpoint, replay original modal values.
                    _,_,e,c=p.expected(b,s); models=p.models(b,s); z=[]
                    for (M,a),j,ce in zip(xy,e,c):
                        model=models[int(j)]; need(abs(k.spec_pred(model,float(M),float(a))-ce)<=1e-12,'direct spectrum replay'); z.append(k.normalize(k.mode_pred(model,float(M),float(a),y),y))
                    pp=np.asarray(z); del models
                    t=timing[(timing.branch==b)&(timing.seed==s)].sort_values('sample_id'); need(np.array_equal(t.sample_id,ids),'timing IDs'); same(t[['Mach','alpha','cr_pred','ci_pred']],d[['Mach','alpha','cr_pred','ci_pred']],'timing alignment'); d['total_s']=t.total_s.to_numpy()
                    old_spec=flag(d,'spectral_pass'); old_modal=flag(d,'modal_pass_fd4'); old_joint=flag(d,'joint_pass_fd4'); old2=flag(d,'joint_pass_fd2'); oldc=flag(d,'joint_pass_fd4_coarse'); valid_p=np.ones(len(d),bool)
                else:
                    w=r if method=='random' else p; phash=rh if method=='random' else ph; g=w.GROUPS.index((b,s)); pp=[]
                    for j in range(40):
                        task=g*40+j; *_,folder=w.decode(task); mf=folder/'MANIFEST.json'; verify(mf,sm['chunk_manifest_sha256'][str(mf)]); chunk_seen.add(str(mf)); m=read(mf); need(m['protocol_sha256']==phash and m['n']==50,'chunk protocol');
                        for f,hs in m['artifacts_sha256'].items(): verify(folder/f,hs)
                        with np.load(folder/'MODES.npz',allow_pickle=False) as z:
                            need(np.array_equal(z['sample_id'],ids[j*50:(j+1)*50]) and np.array_equal(z['y'],y),'chunk mode pairing'); pp.append(z['p_real']+1j*z['p_imag'])
                    pp=np.concatenate(pp); old_spec=flag(d,'harmonized_spectral_pass'); old_modal=flag(d,'harmonized_modal_pass_fd4'); old_joint=flag(d,'harmonized_joint_pass_fd4'); old2=flag(d,'harmonized_joint_pass_fd2'); oldc=flag(d,'harmonized_joint_pass_fd4_coarse'); valid_p=flag(d,'modal_available')&flag(d,'root_accepted')
                d['cr_abs']=abs(d.cr_pred-d.cr_ref); d['cr_reg']=d.cr_abs/np.maximum(abs(d.cr_ref),.05)
                if method!='direct':
                    d.loc[~flag(d,'root_accepted'),['cr_abs','cr_reg']]=np.nan
                hist,ts,tsp=spectral(d); need(np.array_equal(hist,old_spec),'historical spectral replay'); need(int(old_joint.sum())==EXPECTED[b,method][i] and np.array_equal(old_joint,old_spec&old_modal),'C47 joint replay')
                pf,yy=h.reflect(pp,y,b); need(np.array_equal(yy,yf),'full grid'); modal=[]; coarse=[]
                for j in range(len(d)):
                    if valid_p[j]: modal.append(h.modal(pf[j],rf[j],yf)); coarse.append(grid241(pf[j],rf[j],yf,h))
                    else: modal.append(dict({key:np.nan for key in h.METRICS[7:]},mask_n=0)); coarse.append(grid241(pf[j],rf[j],yf,h))
                mm=pd.DataFrame(modal); cc=pd.DataFrame(coarse)
                for name in ['p_rel','p_overlap','q_overlap_fd4','q_overlap_fd2','q_overlap_fd4_coarse','mask_n']: same(mm[name],d[name],'native modal replay '+name,1e-8)
                mp4=(mm.p_rel<=.35)&(mm.p_overlap>=.9)&(mm.q_overlap_fd4>=.8); need(np.array_equal(mp4,old_modal),'native FD4 classifications replay')
                for name in cc: d[name]=cc[name]
                modal241=(cc.grid241_p_rel<=.35)&(cc.grid241_p_overlap>=.9)&(cc.grid241_q_overlap>=.8)&(cc.grid241_mask_n>=32)&valid_p
                d['historical_joint']=old_joint; d['tanh_spectral_exact']=ts; d['tanh_spectral_positive']=tsp; d['tanh_native_joint']=ts&old_modal; d['tanh_native_joint_positive']=tsp&old_modal; d['tanh_native32_joint_positive']=tsp&old_modal&(mm.mask_n>=32); d['grid241_modal_pass']=modal241; d['tanh_grid241_joint']=ts&modal241; d['tanh_grid241_joint_positive']=tsp&modal241
                metrics=['historical_joint','tanh_spectral_exact','tanh_spectral_positive','tanh_native_joint','tanh_native_joint_positive','tanh_native32_joint_positive','grid241_modal_pass','tanh_grid241_joint','tanh_grid241_joint_positive'];
                d['historical_spectral']=old_spec; d['historical_modal']=old_modal; d['historical_fd2_joint']=old2; d['historical_fd4_coarse_joint']=oldc
                meta=dict(branch=b,method=method,seed=s); row=dict(meta,n=2000,fd2_changes=int((old_joint!=old2).sum()),fd4_coarse_changes=int((old_joint!=oldc).sum()),native_mask_lt32=int((valid_p&(mm.mask_n<32)).sum()),grid241_mask_lt32=int((valid_p&(cc.grid241_mask_n<32)).sum()))
                for name in metrics: row[name]=int(d[name].sum())
                if method=='direct' and 'modal_pass_ad' in d:
                    row['historical_vs_direct_ad_modal_changes']=int((old_modal!=flag(d,'modal_pass_ad')).sum())
                row['historical_to_tanh_native_gained']=int((~old_joint&flag(d,'tanh_native_joint_positive')).sum()); row['historical_to_tanh_native_lost']=int((old_joint&~flag(d,'tanh_native_joint_positive')).sum())
                if method!='direct':
                    q=flag(d,'numeric_qc_pass'); d['historical_certified_joint']=old_joint&q; d['tanh_native_certified_joint_positive']=flag(d,'tanh_native_joint_positive')&q; d['tanh_grid241_certified_joint_positive']=flag(d,'tanh_grid241_joint_positive')&q
                    for name in ['historical_certified_joint','tanh_native_certified_joint_positive','tanh_grid241_certified_joint_positive']: row[name]=int(d[name].sum())
                    # Separate measured flags, including overlapping failures. No altered QC definition.
                    roots=flag(d,'root_accepted'); c=d.cr_pred.to_numpy()+1j*d.ci_pred.to_numpy(); kap=d.alpha.to_numpy()*np.sqrt(1-d.Mach.to_numpy()**2*c*c+0j); kap=np.where(kap.real<0,-kap,kap)
                    d['kappa_real']=np.where(roots,kap.real,np.nan); d['kappa_imag']=np.where(roots,kap.imag,np.nan); d['ideal_L_for_1pct_from_unit_amplitude']=np.where(roots&(kap.real>0),np.log(100)/np.maximum(kap.real,1e-300),np.nan)
                    amp=d.boundary_amplitude.to_numpy(float); good=valid_p&(kap.real>0)&np.isfinite(amp)&(amp>0); ext=np.full(len(d),np.nan); ext[good]=40+np.maximum(0,np.log(amp[good]/.01))/kap.real[good]; d['ideal_L_from_measured_L40_amplitude']=ext
                    # Proxy: compare the stored |p(15)| tail to L40, normalized by max on stored half-domain.
                    tail=np.full(len(d),np.nan); vmask=valid_p&(kap.real>0); tail[vmask]=abs(pp[vmask,-1])/np.max(abs(pp[vmask]),axis=1)*np.exp(-25*kap.real[vmask]); d['tail_proxy_L40_from_L15']=tail
                    d['qc_pattern']=[''.join('1' if z else '0' for z in tup) if eligible else 'NOT_RECONSTRUCTED' for tup,eligible in zip(d[FLAGS].to_numpy(bool),valid_p)]
                    for patt,gp in d.groupby('qc_pattern'): qc.append(dict(meta,pattern=patt,n=len(gp),joint=int(gp.historical_joint.sum())))
                    for col,bins in [('alpha',[0,.003,.01,.03,.1,.3,1,np.inf]),('Mach',[-np.inf,.5,1,1.25,1.5,np.inf]),('kappa_real',[-np.inf,.001,.005,.01,.025,.05,.1,np.inf])]:
                        lab=pd.cut(d[col],bins,right=False); g=d.assign(bin=lab.astype(str));
                        for label,gp in g[valid_p].groupby('bin'):
                            strata.append(dict(meta,variable=col,bin=label,n=len(gp),**{f:int(gp[f].sum()) for f in FLAGS},joint=int(gp.historical_joint.sum()),boundary_median=gp.boundary_amplitude.median(),independent_residual_median=gp.independent_residual.median(),matching_error_median=gp.matching_error.median()))
                for label in ['historical_joint','tanh_native_joint_positive','tanh_grid241_joint_positive']+(['historical_certified_joint','tanh_grid241_certified_joint_positive'] if method!='direct' else []):
                    good=flag(d,label); total=d.total_s.sum(); row['cost_per_'+label]=total/good.sum() if good.any() else np.nan
                for label,valid in [('all_finite',np.ones(len(d),bool)),('historical_joint',old_joint),('tanh_grid241_joint_positive',flag(d,'tanh_grid241_joint_positive'))]:
                    for name in ['ci_abs','cr_abs','ci_reg','cr_reg','c_complex_rel','p_rel','p_overlap','q_overlap_fd4','grid241_p_rel','grid241_q_overlap']:
                        if name not in d: continue
                        vals=d.loc[valid,name].to_numpy(float); vals=vals[np.isfinite(vals)]; errors.append(dict(meta,subset=label,metric=name,n=len(vals),median=np.median(vals) if len(vals) else np.nan,p95=np.quantile(vals,.95) if len(vals) else np.nan,max=vals.max() if len(vals) else np.nan))
                summary.append(row); data[b,method,s]=d; d.to_csv(tmp/f'{b}_{method}_{s}_POINTWISE.csv',index=False,mode='x'); print('C48_GROUP',b,method,s,row['historical_joint'],row['tanh_native_joint_positive'],row['tanh_grid241_joint_positive'],flush=True)
    need(len(chunk_seen)==480 and len(data)==18,'campaign completeness')
    table=pd.DataFrame(summary); table.to_csv(tmp/'PER_SEED.csv',index=False,mode='x'); agg=[]
    for (b,m),g in table.groupby(['branch','method']):
        for col in ['historical_joint','tanh_native_joint','tanh_native_joint_positive','tanh_native32_joint_positive','tanh_grid241_joint','tanh_grid241_joint_positive','historical_certified_joint','tanh_native_certified_joint_positive','tanh_grid241_certified_joint_positive']:
            if g[col].notna().all():
                x=100*g[col]/g.n; agg.append(dict(branch=b,method=m,criterion=col,count=int(g[col].sum()),n=int(g.n.sum()),mean_pct=x.mean(),std_pp=x.std(ddof=1),min_pct=x.min(),all_three_strict_99=bool((x>99).all())))
    trans=[]; perm=[]; permp=[]; candidates=[]; pilot=[]
    for (b,m,s),d in data.items():
        if m=='direct': continue
        cols=['sample_id','Mach','alpha','cr_pred','ci_pred','root_residual','independent_residual','matching_error','raw_center_error','boundary_amplitude','kappa_real','kappa_imag','ideal_L_from_measured_L40_amplitude','tail_proxy_L40_from_L15','qc_pattern']+FLAGS
        q=d.loc[flag(d,'root_accepted')&flag(d,'modal_available'),cols].copy().assign(branch=b,method=m,seed=s)
        candidates.append(q)
    cand=pd.concat(candidates,ignore_index=True); cand.to_csv(tmp/'QC_RECONSTRUCTED_CANDIDATES.csv',index=False,mode='x')
    # Deterministic pilot only, no use of reference agreement or reference eigenvalues.
    for (b,m,pattern),g in cand.groupby(['branch','method','qc_pattern']):
        g=g.sort_values(['kappa_real','sample_id','seed']); n=len(g); ix=sorted(set([0,n//2,n-1])); pilot.append(g.iloc[ix].assign(stratum_size=n))
    pd.concat(pilot,ignore_index=True).to_csv(tmp/'QC_DOMAIN_PILOT_CANDIDATES.csv',index=False,mode='x')
    for b,s in p.GROUPS:
        a=data[b,'direct',s]; d=data[b,'pinn_seeded',s]; need(np.array_equal(a.sample_id,d.sample_id),'paired IDs')
        for col in ['historical_joint','tanh_native_joint_positive','tanh_grid241_joint_positive']:
            u=flag(a,col); w=flag(d,col)
            trans.append(dict(branch=b,seed=s,criterion=col,both=int((u&w).sum()),direct_only=int((u&~w).sum()),hybrid_only=int((~u&w).sum()),neither=int((~u&~w).sum())))
    for b in ('A','B'):
        rows,points=permutations({s:data[b,'random',s] for s in MASTERS}); perm.extend(dict(branch=b,**row) for row in rows); permp.extend(x.assign(branch=b) for x in points)
    for name,rows in [('AGGREGATE',agg),('TRANSITIONS',trans),('RANDOM_PERMUTATIONS',perm),('QC_PATTERNS',qc),('QC_STRATA',strata),('ERRORS',errors)]: pd.DataFrame(rows).to_csv(tmp/(name+'.csv'),index=False,mode='x')
    pd.concat(permp,ignore_index=True).to_csv(tmp/'RANDOM_PERMUTATIONS_POINTWISE.csv',index=False,mode='x')
    write(tmp/'MANIFEST.json',dict(status='C48_HARMONIZATION_COMPLETE',evaluations=36000,direct_forward_replay=12000,new_shooting=0,training_updates=0,reference_status=v['certification_status'],grid241='FD4 on interpolated 301-point [-15,15] grid, mask 241 points [-12,12], >=2% stored full reference maximum, minimum 32; proxy not exact archived tanh derivative',qc='original QC unchanged',spectral='tanh five exact thresholds plus separate positivity gate',random_selection='first original numerical QC pass, never reference-guided',source_sha256=sources,script_sha256=sha(__file__),artifacts_sha256={f.name:sha(f) for f in sorted(tmp.iterdir()) if f.is_file()}))
    need(not OUT.exists(),'output appeared'); tmp.rename(OUT); print(pd.DataFrame(agg).to_string(index=False)); print('C48_HARMONIZATION_COMPLETE 36000 DIRECT_REPLAY 12000 NO_SHOOTING NO_TRAINING',flush=True)

if __name__=='__main__': main()
