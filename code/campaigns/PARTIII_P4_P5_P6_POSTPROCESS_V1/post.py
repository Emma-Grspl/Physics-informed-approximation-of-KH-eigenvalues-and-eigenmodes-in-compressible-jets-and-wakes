#!/usr/bin/env python3
"""Frozen P1/P2/P10 postprocessing: never train, infer or solve."""
import argparse, ast, csv, hashlib, importlib.util, json, os, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOTS={'P1':'PARTIII_P1_V3_FULL_RUN_V1_20261215','DIRECT':'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218','SHOOT':'PARTIII_P2_SHOOTING_RUN_V1_20261219','REF':'PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216','P10':'PARTIII_P10_INTERFACE_RUN_V1_20261222'}
HASH={'P1':'4c185fe994e14f383b3b0c8515f7a2364aa7d626e5c5f1262b30f773f6c6ebe7','DIRECT':'d6fd4fc4d2be2596ce1fc158cb4d16a099baaea43b2dd6c37da8795e7c9bcaa7','SHOOT':'967bb48778e63727f0d29d90f318a8835d38ea6b080e822a2fb34c037acfe41e','REF':'90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922','P10':'d85c4210285739fad6847b8b9808ef2346aed8945f40ea004bbb3ce74ab6d38f'}
THRESHOLDS={'strict':(.005,.05,.001,.1,.95),'canonical':(.01,.1,.002,.35,.8),'permissive':(.02,.2,.004,.5,.7)}
def need(x,msg):
    if not bool(x):raise RuntimeError('P456_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def ck(p,h):need(Path(p).is_file() and sha(p)==h,'SHA '+str(p))
def js(p):return json.loads(Path(p).read_text())
def rd(p):return pd.read_csv(p,float_precision='round_trip',low_memory=False)
def region(m,a):return np.char.add(np.where(m<1,'M0',np.where(m<1.4,'M1','M2')),np.where(a<=.1,'_LOW','_HIGH'))
def imp(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def manifests(roots):
    result={}
    for k,r in roots.items():
        p=r/'FINAL/MANIFEST.json';ck(p,HASH[k]);m=js(p)
        for n,h in m['artifacts'].items():ck(p.parent/n,h)
        result[k]=m
        print('SOURCE_PASS',k,len(m['artifacts']),flush=True)
    for k in ['DIRECT','SHOOT','P10']:need(result[k]['reference_manifest_sha256']==HASH['REF'],'reference binding '+k)
    return result

def spectral(d,l):
    sa,sr,so,pr,qo=THRESHOLDS[l]
    return (d.ci_pred>0)&(d.cr_abs<=sa)&(d.ci_abs<=sa)&(d.cr_reg<=sr)&(d.ci_reg<=sr)&(d.omega_i_abs<=so)
def modal(d,l,prefix):
    sa,sr,so,pr,qo=THRESHOLDS[l]
    return (d[prefix+'mask_n']>=32)&(d[prefix+'p_rel']<=pr)&(d[prefix+'p_overlap']>=.9)&(d[prefix+'q_overlap']>=qo)
def gates(d,prefix,eligible,expected=True):
    for l in THRESHOLDS:
        d[l+'_spectral']=spectral(d,l)
        d[l+'_modal']=modal(d,l,prefix)
        d[l+'_pass']=d[l+'_spectral']&d[l+'_modal']&eligible
    need(np.array_equal(d.canonical_spectral,d.spectral),'spectral replay')
    if expected:need(np.array_equal(d.canonical_pass,d.joint),'canonical replay')
    need((~d.strict_pass|d.canonical_pass).all() and (~d.canonical_pass|d.permissive_pass).all(),'nested gates')
def rates(t,keys,flags):
    out=[]
    for k,g in t.groupby(keys,sort=True,dropna=False):
        if not isinstance(k,tuple):k=(k,)
        r=dict(zip(keys,k));r['n']=len(g);r['unique_coordinates']=g[['branch','sample_id']].drop_duplicates().shape[0] if {'branch','sample_id'}<=set(g) else g[['Mach','alpha']].drop_duplicates().shape[0]
        for c in flags:r[c+'_n']=int(g[c].sum());r[c+'_rate']=float(g[c].mean())
        out.append(r)
    return pd.DataFrame(out)
def dist(t,keys,metrics):
    out=[]
    for k,g in t.groupby(keys,sort=True,dropna=False):
        if not isinstance(k,tuple):k=(k,)
        r=dict(zip(keys,k));r['n']=len(g)
        for c in metrics:
            x=g[c].to_numpy(dtype=float);v=x[np.isfinite(x)];r[c+'_finite_n']=len(v)
            for tag,q in [('p05',.05),('median',.5),('p95',.95),('max',1)]:r[c+'_'+tag]=float(np.quantile(v,q)) if len(v) else np.nan
        out.append(r)
    return pd.DataFrame(out)
def classify(d,prefix,eligible,root_ok,modal_available,cert_reject,inference_error):
    # Exclusive primary class, plus nonexclusive diagnostics (no claim of wrong branch from mismatch).
    is_pass=d.canonical_pass
    sp=d.canonical_spectral
    mo=d.canonical_modal
    q=d[prefix+'q_overlap']
    available=(d[prefix+'mask_n']>=32)&np.isfinite(d[prefix+'p_rel'])&np.isfinite(d[prefix+'p_overlap'])&np.isfinite(q)
    d['failure_class']=np.select([is_pass,inference_error,~root_ok,cert_reject,~modal_available,~sp&~mo&available,~sp,~available,~mo],
      ['PASS','INFERENCE_ERROR','NO_ACCEPTED_ROOT','CERTIFICATION_OR_PARITY_GATE','MODE_NOT_AVAILABLE','SPECTRAL_AND_MODAL_MISMATCH','SPECTRAL_MISMATCH','MODAL_METRICS_UNAVAILABLE','MODAL_MISMATCH'],default='UNCLASSIFIED')
    need(not (d.failure_class=='UNCLASSIFIED').any(),'unclassified failure')
    finite=np.isfinite(d.cr_pred)&np.isfinite(d.ci_pred)
    d['fail_spectral_nonfinite']=~finite;d['fail_positive_growth']=finite&(d.ci_pred<=0)
    for col,lim in [('cr_abs',.01),('ci_abs',.01),('cr_reg',.1),('ci_reg',.1),('omega_i_abs',.002)]:d['fail_'+col]=d[col]>lim
    d['fail_pressure_rel']=d[prefix+'p_rel']>.35;d['fail_pressure_overlap']=d[prefix+'p_overlap']<.9;d['fail_derivative_overlap']=q<.8
    d['modal_metric_available']=available
    return d

def direct_arrays(roots,man,kit,d,out,compact):
    ref=roots['REF']/'FINAL';dr=roots['DIRECT']
    plan=js(dr/'PLAN.json');freeze=js(dr/'NUMERICAL_FREEZE.json')
    ck(dr/'PLAN.json',man['DIRECT']['plan_sha256']);ck(dr/'NUMERICAL_FREEZE.json',man['DIRECT']['numerical_freeze_sha256'])
    ck(kit/'predict.py',plan['worker_sha256'])
    for n,h in plan['source_bindings'].items():ck(kit/'runtime'/n,h)
    scorer=imp(kit/'predict.py','original_p2_scoring');sc=scorer.scorers();y=scorer.Y
    spec=rd(ref/'SPECTRUM_CERTIFIED.csv').set_index('sample_id'); refs={};rr=[]
    for b in 'AB':
        with np.load(ref/f'MODES_{b}_1000.npz',allow_pickle=False) as z:
            need(np.allclose(z['y'],y,rtol=0,atol=1e-12),'reference grid')
            for sid,p,q in zip(z['sample_id'],z['p_real']+1j*z['p_imag'],z['q_real']+1j*z['q_imag']):
                v=spec.loc[sid];need(v.branch==b,'reference branch');refs[int(sid)]=(v.cr,v.ci,p,q)
                mask=(abs(y)<=12+1e-12)&(abs(p)>.02*np.max(abs(p)))
                fd=sc[0].deriv(p,.04)
                rr.append(dict(branch=b,sample_id=int(sid),Mach=v.Mach,alpha=v.alpha,region=region(np.array([v.Mach]),np.array([v.alpha]))[0],reference_q_norm=float(np.linalg.norm(q[mask])),reference_pressure_norm=float(np.linalg.norm(p[mask])),reference_FD4_vs_ODE_rel=float(np.linalg.norm((fd-q)[mask])/np.linalg.norm(q[mask]))))
    need(len(refs)==2000,'reference count')
    refd=pd.DataFrame(rr);refd.to_csv(out/'P6_REFERENCE_FD4_POINTWISE.csv',index=False)
    dist(refd,['branch','region'],['reference_q_norm','reference_FD4_vs_ODE_rel']).to_csv(out/'P6_REFERENCE_FD4_REGIONS.csv',index=False)
    lookup=d.set_index(['model','seed','sample_id']);detail=[]
    for i,rec in enumerate(plan['models']):
        folder=dr/'chunks'/f'{i:03d}';receipt=freeze['chunks'][str(i)]
        ck(folder/'RESULT.json',receipt['result_sha256'])
        z=js(folder/'RESULT.json'); need(z['model']==rec and z['state_before_sha256']==z['state_after_sha256'] and not z['reference_labels_read'] and z['predictions_sha256']==receipt['predictions_sha256'],'direct receipt')
        if compact:continue
        ck(folder/'PREDICTIONS.npz',receipt['predictions_sha256'])
        with np.load(folder/'PREDICTIONS.npz',allow_pickle=False) as src:
            a={k:src[k] for k in src.files}
        ids=a['sample_id'];need(len(ids)==len(set(ids))==1000 and np.array_equal(a['y'],y),'array identity')
        for j,sid in enumerate(ids):
            sid=int(sid);old=lookup.loc[(rec['model'],rec['seed'],sid)]
            need(np.array_equal(a['xy'][j],[old.Mach,old.alpha]) and a['expert'][j]==old.expert,'coordinate')
            p=a['p_real'][j]+1j*a['p_imag'][j];q=a['q_real'][j]+1j*a['q_imag'][j];c=complex(a['cr'][j],a['ci'][j])
            score=scorer.score_one(c,p,q,refs[sid],old.alpha,sc)
            for n,v in score.items():need(np.isclose(v,old[n],rtol=1e-10,atol=1e-12,equal_nan=True),f'P2 score {i} {sid} {n}')
            r,t=refs[sid][2:];mask=(abs(y)<=12+1e-12)&(abs(r)>.02*np.max(abs(r)))
            scale=np.vdot(p[mask],r[mask])/np.vdot(p[mask],p[mask]);fd=sc[0].deriv(p,.04)
            detail.append(dict(model=rec['model'],seed=rec['seed'],branch=rec['branch'],sample_id=sid,region=old.region,Mach=old.Mach,alpha=old.alpha,reference_q_norm=np.linalg.norm(t[mask]),ad_scaled_q_norm_ratio=np.linalg.norm(scale*q[mask])/np.linalg.norm(t[mask]),fd4_scaled_q_norm_ratio=np.linalg.norm(scale*fd[mask])/np.linalg.norm(t[mask]),ad_vs_fd4_pressure_scaled_rel=np.linalg.norm(scale*(q-fd)[mask])/np.linalg.norm(t[mask]),ad_q_rel=score['ad_q_rel'],fd4_q_rel=score['native_q_rel'],ad_q_overlap=score['ad_q_overlap'],fd4_q_overlap=score['native_q_overlap']))
        print('P6_DIRECT_REPLAY_PASS',rec['model'],rec['seed'],1000,flush=True)
    if not compact:
        need(len(detail)==9000,'array replay count')
        x=pd.DataFrame(detail);x.to_csv(out/'P6_DIRECT_FIELD_REPLAY.csv',index=False)
        dist(x,['model','seed','region'],['reference_q_norm','ad_scaled_q_norm_ratio','fd4_scaled_q_norm_ratio','ad_vs_fd4_pressure_scaled_rel','ad_q_rel','fd4_q_rel']).to_csv(out/'P6_DIRECT_FIELD_REGIONS.csv',index=False)
    return len(detail)

def main(roots,kit,out,compact):
    need(not out.exists(),'output exists');man=manifests(roots)
    tmp=Path(tempfile.mkdtemp(prefix='.P456_',dir=out.parent))
    try:
        # P1 and P2 never pooled together.
        p=rd(roots['P1']/'FINAL/POINTWISE.csv');d=rd(roots['DIRECT']/'FINAL/POINTWISE.csv');s=rd(roots['SHOOT']/'FINAL/POINTWISE.csv');pl=rd(roots['SHOOT']/'FINAL/PIPELINES.csv')
        need((len(p),len(d),len(s),len(pl))==(180000,9000,27000,81000),'population')
        keys=['model','method','seed','sample_id','pipeline'];d['method']='DIRECT';d['pipeline']='direct'
        for t in (p,d,s,pl):
            need(not t.duplicated(keys).any(),'duplicate logical key')
            t['region']=region(t.Mach.to_numpy(),t.alpha.to_numpy())
        p['cohort']='P1_HISTORICAL';d['cohort']='P2_INDEPENDENT';s['cohort']='P2_INDEPENDENT';pl['cohort']='P2_INDEPENDENT'
        ep=p.pipeline.isin(['direct','original'])|((p.pipeline=='original_certified')&(p.cert_status=='ORIGINAL_CERTIFIED'))|((p.pipeline=='augmented')&p.cert_status.isin(['ORIGINAL_CERTIFIED','REFINED_CERTIFIED']))
        ed=d.inference_status=='PREDICTED';es=s.numerically_certified
        gates(p,'fd4_exactref_',ep);gates(d,'native_',ed);gates(s,'native_',es)
        for t in (d,s):
            need(np.array_equal(t.strict_pass,t.strict_joint) and np.array_equal(t.permissive_pass,t.permissive_joint),'P2 strict/permissive replay')
        # All three frozen P2 shooting pipelines: non-primary metrics are limited to persisted flags.
        for l,col in [('strict','strict_joint'),('canonical','joint'),('permissive','permissive_joint')]:pl[l+'_pass']=pl[col]
        need((~pl.strict_pass|pl.canonical_pass).all() and (~pl.canonical_pass|pl.permissive_pass).all(),'P2 pipeline nesting')
        check=pl[pl.pipeline=='augmented'].merge(s,on=keys,suffixes=('_pl','_s'),validate='one_to_one')
        need(len(check)==27000 and all((check[l+'_pass_pl']==check[l+'_pass_s']).all() for l in THRESHOLDS),'augmented pipeline replay')
        results=pd.concat([p,d,pl],ignore_index=True,sort=False)
        flags=['strict_pass','canonical_pass','permissive_pass']
        for name,group in [('SEED',['cohort','model','method','pipeline','seed']),('POOLED',['cohort','model','method','pipeline']),('REGION',['cohort','model','method','pipeline','region'])]:
            rates(results,group,flags).to_csv(tmp/f'P4_THRESHOLD_{name}.csv',index=False)
        # Raw interpolation baseline spectral-only; not an eigenpair success gate.
        raw=rd(roots['DIRECT']/'FINAL/BASELINE_SPECTRAL.csv');need(len(raw)==6000,'raw baseline')
        for l in THRESHOLDS:raw[l+'_spectral']=spectral(raw,l)
        need((raw.canonical_spectral==raw.spectral).all(),'baseline spectral')
        rates(raw,['model','method'],[l+'_spectral' for l in THRESHOLDS]).to_csv(tmp/'P4_P2_RAW_BASELINE_SPECTRAL_ONLY.csv',index=False)
        seam=rd(roots['P10']/'FINAL/PAIR_POINTWISE.csv');seam=seam[(seam.cohort=='GRID')&(seam.alpha==.1)&(seam.support=='C11_SUPPORTED')]
        need(len(seam)==618,'P10 seam')
        rates(seam,['model','seed'],['agreement_strict','agreement_canonical','agreement_permissive']).to_csv(tmp/'P4_P10_SEAM_AGREEMENT.csv',index=False)
        # P5: root failure, gates, modal availability, numerical certificate versus agreement.
        clp=classify(p,'fd4_exactref_',ep,~(p.cert_status=='NO_HISTORICAL_ROOT'),np.isfinite(p.fd4_exactref_p_rel)|p.pipeline.eq('direct'),~ep & p.pipeline.isin(['original_certified','augmented']),np.zeros(len(p),bool))
        cld=classify(d,'native_',ed,np.ones(len(d),bool),np.ones(len(d),bool),np.zeros(len(d),bool),~ed)
        cls=classify(s,'native_',es,s.raw_root_accepted,s.raw_modal_available,~es,np.zeros(len(s),bool))
        counts=[]
        for t in (clp,cld,cls):
            for scope,group in [('SEED',['cohort','model','method','pipeline','seed']),('REGION',['cohort','model','method','pipeline','region']),('POOLED',['cohort','model','method','pipeline'])]:
                x=t.groupby(group+['failure_class'],dropna=False).size().rename('n').reset_index();x['scope']=scope;counts.append(x)
        pd.concat(counts,ignore_index=True).to_csv(tmp/'P5_FAILURE_COUNTS.csv',index=False)
        # Other two P2 pipelines: classification uses only their persisted score/status flags.
        other=pl[pl.pipeline!='augmented'].copy()
        other['failure_class']=np.select([other.joint,~other.raw_root_accepted,(other.pipeline=='original_certified')&~other.numerically_certified,~other.raw_modal_available,~other.spectral],
                  ['PASS','NO_ACCEPTED_ROOT','CERTIFICATION_OR_PARITY_GATE','MODE_NOT_AVAILABLE','SPECTRAL_MISMATCH'],default='MODAL_OR_GATE_MISMATCH')
        other.groupby(['model','method','pipeline','seed','failure_class']).size().rename('n').reset_index().to_csv(tmp/'P5_OTHER_P2_PIPELINE_FAILURE_COUNTS.csv',index=False)
        outcols=['cohort','branch','model','method','pipeline','seed','sample_id','Mach','alpha','region','failure_class','cert_status','cr_pred','ci_pred','cr_ref','ci_ref','strict_pass','canonical_pass','permissive_pass','modal_metric_available']
        outcols+= [c for c in cld.columns if c.startswith('fail_')]
        fail=pd.concat([t.loc[~t.canonical_pass].reindex(columns=outcols) for t in (clp,cld,cls)])
        fail.to_csv(tmp/'P5_FAILURE_POINTWISE.csv',index=False)
        # Explicit matched direct vs assisted output, same model, seed, coordinate.
        x=d.merge(s[s.method=='PINN_SEEDED'],on=['model','seed','sample_id'],suffixes=('_direct','_shoot'),validate='one_to_one')
        need(len(x)==9000 and np.array_equal(x.Mach_direct,x.Mach_shoot) and np.array_equal(x.alpha_direct,x.alpha_shoot),'paired neural')
        x['outcome']=np.select([x.joint_direct&x.joint_shoot,x.joint_direct&~x.joint_shoot,~x.joint_direct&x.joint_shoot],['BOTH_PASS','DIRECT_ONLY','SHOOT_ONLY'],default='NEITHER')
        x.groupby(['model','seed','region_direct','outcome']).size().rename('n').reset_index().to_csv(tmp/'P5_P2_DIRECT_SHOOT_PAIRED.csv',index=False)
        # Verify the bound constants against the actual frozen shooting source; diagnostics only.
        shootkit=kit.parent/'PARTIII_P2_SHOOTING_V1'
        cfgfile=shootkit/'runtime/code/scripts/analysis/c31_final_ab_benchmark_fix1.py'
        ck(roots['SHOOT']/'PLAN.json',man['SHOOT']['plan_sha256'])
        ck(shootkit/'BUNDLE.sha256',js(roots['SHOOT']/'PLAN.json')['bundle_sha256'])
        # Original bundle SHA also binds this source.
        for ln in (shootkit/'BUNDLE.sha256').read_text().splitlines():
            h,n=ln.split('  ',1)
            if n==str(cfgfile.relative_to(shootkit)):ck(cfgfile,h);break
        else:raise RuntimeError('missing frozen shooting source binding')
        tree=ast.parse(cfgfile.read_text())
        node=next(x.value for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='NUM_CONFIG' for t in x.targets))
        cfg={k.arg:ast.literal_eval(k.value) for k in node.keywords}
        need(cfg['cr_half_width']==.075 and cfg['ci_factor']==30 and cfg['cr_global_lower']==-.3 and cfg['cr_global_upper']==1.3,'search configuration')
        s['cr_lower']=np.maximum(-.3,s.seed_cr-.075);s['cr_upper']=np.minimum(1.3,s.seed_cr+.075)
        s['ci_lower_union']=np.where(s.seed_ci<=.005,1e-12,np.maximum(1e-12,s.seed_ci/30))
        s['ci_upper_union']=np.where(s.seed_ci<=.001,np.minimum(.4,np.maximum(s.seed_ci*30,.005)),np.minimum(.4,np.maximum(s.seed_ci*30,s.seed_ci+.001)))
        s['reference_in_cr_window']=s.cr_ref.between(s.cr_lower,s.cr_upper)
        s['reference_in_ci_window']=s.ci_ref.between(s.ci_lower_union,s.ci_upper_union)
        s['reference_in_search_box']=s.reference_in_cr_window&s.reference_in_ci_window
        s['joint_and_in_box']=s.joint&s.reference_in_search_box
        cap=s.groupby(['model','method','seed','region']).agg(n=('joint','size'),success=('joint','sum'),inside_cr=('reference_in_cr_window','sum'),inside_ci=('reference_in_ci_window','sum'),inside_box=('reference_in_search_box','sum'),success_inside_box=('joint_and_in_box','sum')).reset_index()
        cap['conditional_success_inside_box']=cap.success_inside_box/cap.inside_box.replace(0,np.nan)
        cap.to_csv(tmp/'P5_SEARCH_WINDOW_CAPTURE.csv',index=False)
        five=s[(s.method=='PINN_SEEDED')&~s.joint].copy()
        need(len(five)==5 and set(five.model)=={'B46'} and set(five.seed)=={12345} and set(five.cert_status)=={'NO_HISTORICAL_ROOT'},'known failures')
        five['cr_lower']=np.maximum(-.3,five.seed_cr-.075);five['cr_upper']=np.minimum(1.3,five.seed_cr+.075);five['reference_below_cr_lower']=five.cr_lower-five.cr_ref
        need((five.reference_below_cr_lower>0).all(),'bounded failure check')
        det={}
        for line in (roots['SHOOT']/'FINAL/NUMERICAL_DIAGNOSTICS.jsonl').open():
            z=json.loads(line)
            if z['physical_id'] in set(five.physical_id):det[z['physical_id']]=z
        need(len(det)==5,'five diagnostics')
        five['attempt_records']=five.physical_id.map(lambda i:det[i]['shoot']['n_attempt_records']);five['solver_exception']=five.physical_id.map(lambda i:det[i]['shoot']['exception'])
        need((five.attempt_records==5).all() and (five.solver_exception=='').all(),'five diagnostics evidence')
        five.merge(d[['model','seed','sample_id','joint','native_modal']],on=['model','seed','sample_id'],suffixes=('','_direct'),validate='one_to_one').to_csv(tmp/'P5_FIVE_B46_FAILURES.csv',index=False)
        # P6: comparisons separated by population and outcome denominator. No imputed error for failed/absent modes.
        for tag,t,metrics,alt in [
          ('P1_HISTORICAL',p,['fd4_exactref_q_rel','fd4_exactref_q_overlap','storedq_exactref_q_rel','storedq_exactref_q_overlap'],None),
          ('P2_DIRECT',d,['native_q_rel','native_q_overlap','ad_q_rel','ad_q_overlap','common241_q_rel','common241_q_overlap','ad_vs_fd4_rel'],'ad_joint'),
          ('P2_SHOOT',s,['native_q_rel','native_q_overlap','storedq_q_rel','storedq_q_overlap','common241_q_rel','common241_q_overlap','storedq_vs_fd4_rel'],'storedq_joint')]:
            t=t.copy();t['derivative_gate_pass']=t[metrics[1]]>=.8
            if alt:
                t['alternate_only']=t[alt]&~t.joint;t['native_only']=t.joint&~t[alt];t['common_only']=t.common241_joint&~t.joint;t['native_not_common']=t.joint&~t.common241_joint
                t['alternate_minus_native_q_rel']=t[metrics[2]]-t[metrics[0]];metrics=metrics+['alternate_minus_native_q_rel']
            else:t['common_only']=t.grid241_fd4_joint&~t.joint;t['native_not_common']=t.joint&~t.grid241_fd4_joint
            group=['model','method','pipeline','seed','region']
            rates(t,group,['joint','derivative_gate_pass','common_only','native_not_common']+(['alternate_only','native_only'] if alt else [])).to_csv(tmp/f'P6_{tag}_GATES.csv',index=False)
            summaries=[]
            for sample,sub in [('ALL',t),('SPECTRAL_PASS',t[t.spectral]),('JOINT_PASS',t[t.joint])]:
                for scope,keys2 in [('SEED_REGION',group),('POOLED',['model','method','pipeline']),('POOLED_REGION',['model','method','pipeline','region'])]:
                    r=dist(sub,keys2,metrics);r['population']=sample;r['scope']=scope;summaries.append(r)
            pd.concat(summaries,ignore_index=True).to_csv(tmp/f'P6_{tag}_DERIVATIVES.csv',index=False)
        replay=direct_arrays(roots,man,kit,d,tmp,compact)
        report=dict(status='P456_COMPACT_TEST_ONLY' if compact else 'P456_POSTPROCESS_COMPLETE',source_manifests=HASH,counts={'P1_rows':len(p),'P2_direct':len(d),'P2_shoot_primary':len(s),'P2_shoot_all_pipelines':len(pl),'P10_supported_seam':len(seam),'P1_failures':int((~p.joint).sum()),'P2_direct_failures':int((~d.joint).sum()),'P2_shoot_primary_failures':int((~s.joint).sum()),'P2_PINN_shoot_failures':len(five),'P2_direct_recomputed_from_arrays':replay,'P2_reference_FD4_diagnostics':2000},thresholds=THRESHOLDS,training_updates=0,new_shooting=0,new_inference=0,scope=['P1 historical separate; strict/permissive retrospective using pre-existing P2 thresholds','P2 new test unchanged; all logical attempts including failures and aliases retained','P10 seam agreement not reference accuracy','P2 derivatives primary native FD4 vs exact reference ODE; AD/stored derivative and common241 controls','P6 direct full field replay; shooting derivative metrics from scored tables, not new solves','No independent-seed inference or test tuning; finite error quantiles explicitly counted'])
        report['artifacts']={p.name:sha(p) for p in tmp.iterdir() if p.is_file()}
        (tmp/'MANIFEST.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        tmp.rename(out)
        print(report['status'],sha(out/'MANIFEST.json'),json.dumps(report['counts']),flush=True)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--work',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--local-compact-test',action='store_true');x=a.parse_args()
    roots={k:x.work/v for k,v in ROOTS.items()}
    main(roots,x.work/'PARTIII_P2_DIRECT_PREDICTIONS_V1',x.out.resolve(),x.local_compact_test)
