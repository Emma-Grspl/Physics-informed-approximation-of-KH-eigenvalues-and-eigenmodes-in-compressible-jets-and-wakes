#!/usr/bin/env python3
"""Read frozen pairs; seal predictions before reference scoring; no training."""
import argparse,math,time,traceback
from collections import Counter
import numpy as np
import pandas as pd
from common import *
import p2_predict as p2

def inf(out,work):
    import torch
    from models import fresh,digest
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    # P2 prediction implementation, with original gauge and AD derivative.
    audit=p2.imp(HERE/'runtime/code/scripts/analysis/c32_anchor_audit_v1.py','p9_original_predictor')
    p=protocol();query=rows(ck(work/'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/QUERY_COORDINATES.csv',QUERY_SHA))
    need(len(query)==2000 and len({int(x['sample_id']) for x in query})==2000,'query')
    for task,rec in enumerate(p['models']):
        j=verify_task(out,False,task);d=taskdir(out,False,task)
        x=[r for r in query if r['branch']==rec['model'][0]]
        need(len(x)==1000,'query branch')
        for arm in ARMS:
            dest=out/'predictions'/f'{task:03d}_{arm}'
            if dest.exists():
                validate_pred(out,task,arm,query);continue
            models=[]
            for e in range(1 if rec['model']=='A27' else 2):
                cp=torch.load(d/f'{arm}_E{e}.pt',map_location='cpu',weights_only=True)
                er=next(v for v in j['expert_results'] if v['arm']==arm and v['expert']==e)
                need(cp['model']==rec['model'] and cp['seed']==rec['seed'] and cp['expert']==e and cp['arm']==arm and cp['steps']==p['steps_per_expert_per_arm'],'checkpoint metadata')
                m=fresh(rec['model'],rec['seed'],e)
                m.load_state_dict(cp['state'],strict=True);m.eval().requires_grad_(False)
                need(digest(m)==er['final_state_sha256']==cp['final_state_sha256'],'state binding')
                models.append(m)
            before=[digest(m) for m in models]
            P=np.full((1000,751),np.nan+1j*np.nan);Q=P.copy();C=np.full(1000,np.nan+1j*np.nan);diag=[]
            for i,r in enumerate(x):
                M,a=float(r['Mach']),float(r['alpha']);e=int(rec['model'][0]=='B' and a>.1);start=time.perf_counter();error=None
                try:
                    c,u,v=audit.predict(models[e],M,a)
                    need(np.isfinite(c) and np.isfinite(u).all() and np.isfinite(v).all(),'nonfinite prediction')
                    C[i],P[i],Q[i]=c,u,v;status='PREDICTED'
                except Exception:
                    status='PREDICTION_ERROR';error=traceback.format_exc(limit=4)
                    # Preserve finite spectrum if modal evaluation failed.
                    try:
                        with torch.no_grad():cr,ci=models[e].eigenvalue(audit.T([[M]]),audit.T([[a]]));C[i]=complex(cr.item(),ci.item())
                    except Exception:pass
                diag.append(dict(sample_id=int(r['sample_id']),Mach=M,alpha=a,expert=e,status=status,error=error,predict_total_s=time.perf_counter()-start))
            need([digest(m) for m in models]==before,'inference state mutation')
            tmp=newdir(dest.parent,'.'+dest.name+'_')
            np.savez_compressed(tmp/'PREDICTIONS.npz',sample_id=np.array([v['sample_id'] for v in diag]),xy=np.array([[v['Mach'],v['alpha']] for v in diag]),y=Y,cr=C.real,ci=C.imag,p_real=P.real,p_imag=P.imag,q_real=Q.real,q_imag=Q.imag,expert=np.array([v['expert'] for v in diag]))
            wr(tmp/'RESULT.json',dict(status='P9_PREDICTIONS_SEALED',task=task,record=rec,arm=arm,train_freeze_sha256=sha(out/'TRAIN_FREEZE.json'),query_sha256=QUERY_SHA,training_updates=0,p2_reference_labels_read=False,counts=dict(Counter(v['status'] for v in diag)),diagnostics=diag,predictions_sha256=sha(tmp/'PREDICTIONS.npz'),state_sha256=before))
            commit(tmp,dest);print('P9_INFERENCE_PASS',task,arm,flush=True)

def validate_pred(out,task,arm,query):
    rec=protocol()['models'][task];d=out/'predictions'/f'{task:03d}_{arm}';m=js(d/'RESULT.json')
    need(m['status']=='P9_PREDICTIONS_SEALED' and m['task']==task and m['arm']==arm and m['record']==rec,'prediction identity')
    need(m['train_freeze_sha256']==sha(out/'TRAIN_FREEZE.json') and m['query_sha256']==QUERY_SHA and not m['p2_reference_labels_read'] and m['training_updates']==0,'prediction scope')
    j=verify_task(out,False,task)
    need(m['state_sha256']==[v['final_state_sha256'] for v in j['expert_results'] if v['arm']==arm],'prediction state')
    a=npz(ck(d/'PREDICTIONS.npz',m['predictions_sha256']))
    q=[r for r in query if r['branch']==rec['model'][0]]
    need(np.array_equal(a['sample_id'],[int(r['sample_id']) for r in q]) and np.array_equal(a['xy'],[[float(r['Mach']),float(r['alpha'])] for r in q]) and np.array_equal(a['y'],Y),'prediction geometry')
    need(np.array_equal(a['expert'],[int(rec['model'][0]=='B' and float(r['alpha'])>.1) for r in q]),'router')
    need(all(a[k].shape==(1000,751) for k in ('p_real','p_imag','q_real','q_imag')) and a['cr'].shape==a['ci'].shape==(1000,),'array shapes')
    need(len(m['diagnostics'])==1000 and m['counts']==dict(Counter(v['status'] for v in m['diagnostics'])),'record counts')
    for i,r in enumerate(m['diagnostics']):
        need(r['sample_id']==a['sample_id'][i] and [r['Mach'],r['alpha']]==a['xy'][i].tolist() and r['expert']==a['expert'][i],'diagnostic join')
        need(r['status'] in ('PREDICTED','PREDICTION_ERROR'),'prediction status')
        if r['status']=='PREDICTED':need(all(np.isfinite(a[k][i]).all() for k in ('cr','ci','p_real','p_imag','q_real','q_imag')),'finite result')
    return m,a

def refbank(ref):
    ck(ref/'MANIFEST.json',REF_SHA);m=js(ref/'MANIFEST.json')
    for n,h in m['artifacts'].items():ck(ref/n,h)
    spec={int(r['sample_id']):r for r in rows(ref/'SPECTRUM_CERTIFIED.csv')};need(len(spec)==2000,'reference count')
    bank={}
    for b in 'AB':
        z=npz(ref/f'MODES_{b}_1000.npz')
        need(np.allclose(z['y'],Y,rtol=0,atol=1e-12) and all(z[k].shape==(1000,751) and np.isfinite(z[k]).all() for k in ('p_real','p_imag','q_real','q_imag')),'reference grid')
        for i,sid in enumerate(z['sample_id']):
            r=spec[int(sid)];need(r['branch']==b,'reference branch')
            bank[int(sid)]=(float(r['cr']),float(r['ci']),z['p_real'][i]+1j*z['p_imag'][i],z['q_real'][i]+1j*z['q_imag'][i])
    need(len(bank)==2000,'reference count')
    return spec,bank

def summaries(d):
    flags=['spectral','native_modal','joint','strict_joint','permissive_joint','ad_joint','common241_joint']
    metrics=['cr_abs','ci_abs','omega_i_abs','native_p_rel','native_q_rel','native_q_overlap','ad_vs_fd4_rel']
    def summar(g):
        v={'n':len(g),'prediction_errors':int((g.inference_status!='PREDICTED').sum())}
        for f in flags:v[f+'_pass']=int(g[f].sum());v[f+'_rate']=float(g[f].mean())
        for m in metrics:
            x=g[m].to_numpy(float);x=x[np.isfinite(x)]
            v[m+'_finite_n']=len(x);v[m+'_median']=np.median(x) if len(x) else np.nan;v[m+'_p95']=np.quantile(x,.95) if len(x) else np.nan
        return v
    def group(keys):return pd.DataFrame([dict(zip(keys,k),**summar(g)) for k,g in d.groupby(keys,sort=True)])
    j=d.pivot(index=['model','seed','sample_id','region'],columns='arm',values='joint').reset_index()
    need(len(j)==9000 and not j[list(ARMS)].isna().any().any(),'paired rows')
    data=j.DATA_ONLY.astype(bool);pin=j.PINN.astype(bool)
    j['outcome']=np.select([data&pin,~data&pin,data&~pin],['BOTH_PASS','PINN_ONLY','DATA_ONLY_ONLY'],default='NEITHER')
    pairs=j.groupby(['model','seed','region','outcome']).size().rename('n').reset_index()
    po=j.groupby(['model','seed','outcome']).size().rename('n').reset_index()
    return group(['model','seed','arm']),group(['model','arm']),group(['model','seed','arm','region']),pairs,po

def score(out,work,query):
    p=protocol();chunks={}
    for i in range(9):
        for arm in ARMS:
            m,_=validate_pred(out,i,arm,query);d=out/'predictions'/f'{i:03d}_{arm}'
            chunks[d.name]=dict(result_sha256=sha(d/'RESULT.json'),predictions_sha256=m['predictions_sha256'])
    freeze=dict(status='P9_ALL_PREDICTIONS_FROZEN_BEFORE_SCORING',train_freeze_sha256=sha(out/'TRAIN_FREEZE.json'),query_sha256=QUERY_SHA,n_predictions=18000,chunks=chunks)
    fp=out/'PREDICTION_FREEZE.json'
    if fp.exists():need(js(fp)==freeze,'prediction freeze mismatch')
    else:wr(fp,freeze)
    print(freeze['status'],sha(fp),flush=True)
    spec,bank=refbank(work/'PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL')
    sc=p2.scorers();rr=[]
    for task,rec in enumerate(p['models']):
        for arm in ARMS:
            m,a=validate_pred(out,task,arm,query)
            for i,v in enumerate(m['diagnostics']):
                sid=v['sample_id'];r=spec[sid]
                need(r['branch']==rec['model'][0] and float(r['Mach'])==v['Mach'] and float(r['alpha'])==v['alpha'],'reference alignment')
                c=complex(a['cr'][i],a['ci'][i]);u=a['p_real'][i]+1j*a['p_imag'][i];q=a['q_real'][i]+1j*a['q_imag'][i]
                x=p2.score_one(c,u,q,bank[sid],v['alpha'],sc)
                rr.append(dict(model=rec['model'],branch=rec['model'][0],seed=rec['seed'],arm=arm,sample_id=sid,Mach=v['Mach'],alpha=v['alpha'],expert=v['expert'],region=p2.region(v['Mach'],v['alpha']),inference_status=v['status'],predict_total_s=v['predict_total_s'],**x))
    d=pd.DataFrame(rr);need(len(d)==18000 and not d.duplicated(['model','seed','arm','sample_id']).any(),'pointwise rows')
    tmp=newdir(out,'.P9_FINAL_');d.to_csv(tmp/'POINTWISE.csv',index=False)
    for n,v in zip(['SUMMARY.csv','POOLED.csv','REGIONS.csv','PAIRED_REGION.csv','PAIRED_SEED.csv'],summaries(d)):v.to_csv(tmp/n,index=False)
    # Canonical historical P2 direct results are descriptive, separate from the matched arms.
    old=work/'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL'
    ck(old/'MANIFEST.json',DIRECT_SHA);om=js(old/'MANIFEST.json')
    a=pd.read_csv(ck(old/'POINTWISE.csv',om['artifacts']['POINTWISE.csv']))
    need(len(a)==9000,'canonical P2 rows')
    x=a.groupby(['model','seed']).agg(n=('joint','size'),joint_pass=('joint','sum'),spectral_pass=('spectral','sum')).reset_index()
    x['scope']='HISTORICAL_CANONICAL_NOT_MATCHED_ARM';x.to_csv(tmp/'HISTORICAL_CANONICAL_P2.csv',index=False)
    tr=[]
    for i in range(9):
        z=verify_task(out,False,i)
        tr.extend(dict(model=z['record']['model'],seed=z['record']['seed'],**r,gpu=z['environment']['gpu']) for r in z['expert_results'])
    pd.DataFrame(tr).to_csv(tmp/'TRAINING_COST.csv',index=False)
    report=dict(status='P9_MATCHED_ABLATION_SCORED_COMPLETE',protocol_sha256=sha(HERE/'PROTOCOL.json'),prep_manifest_sha256=PREP_SHA,train_freeze_sha256=sha(out/'TRAIN_FREEZE.json'),prediction_freeze_sha256=sha(fp),reference_manifest_sha256=REF_SHA,canonical_direct_manifest_sha256=DIRECT_SHA,n_pairs=9,n_arms=18,n_expert_trainings=len(tr),n_pointwise=len(d),n_prediction_errors=int((d.inference_status!='PREDICTED').sum()),new_shooting=0,scope='Controlled scratch physics-loss block vs identical supervised-only objective; fixed shared structural inductive biases; historical models descriptive only; test not used for training or selection',artifacts={f.name:sha(f) for f in tmp.iterdir()})
    wr(tmp/'MANIFEST.json',report);commit(tmp,out/'FINAL')
    print(report['status'],sha(out/'FINAL/MANIFEST.json'),flush=True)
    print(pd.read_csv(out/'FINAL/POOLED.csv')[['model','arm','n','joint_pass','spectral_pass','native_modal_pass']].to_string(index=False),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--work',type=Path,required=True);x=a.parse_args()
    kitcheck();freeze_train(x.out);need(not(x.out/'FINAL').exists(),'final exists')
    inf(x.out,x.work)
    q=rows(ck(x.work/'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/QUERY_COORDINATES.csv',QUERY_SHA))
    score(x.out,x.work,q)
