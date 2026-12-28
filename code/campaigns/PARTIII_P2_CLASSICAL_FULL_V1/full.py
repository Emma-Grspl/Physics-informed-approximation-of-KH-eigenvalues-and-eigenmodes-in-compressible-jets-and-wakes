#!/usr/bin/env python3
"""P2 full orchestration; original p2.py and five kernels are unchanged."""
import argparse, csv, json, os, platform, tempfile, time
from pathlib import Path
from collections import Counter
import numpy as np
import scipy
import p2 as original
from p2 import need, sha, verify, read, write, rows, csvwrite, modules, solve_case, GEOM, C52_MAN
HERE=Path(__file__).resolve().parent
PLAN_SHA='3a7cede93a7fcefa50904a6e7cbf6747843b5e12e6889445ab0a3c9fb836ec9b'
ORIGINAL_SHA='a7c596332bee6ad19de40c3a9cb43bc47a7be7f2ed2b633251c115753d8dfbbc'

def load_original(pilot):
    verify(HERE/'p2.py',ORIGINAL_SHA)
    p,ph=original.getplan(pilot)
    need(ph==PLAN_SHA,'unexpected pilot plan')
    need(p['target_labels_present'] is False and p['reserve_used'] is False,'plan scope')
    by={c['target']['sample_id']:c for c in p['cases']}
    ids=list(p['pilot_ids'])
    need(len(by)==2000 and len(ids)==len(set(ids))==48 and set(ids)<=set(by),'case count')
    need(Counter(c['target']['branch'] for c in by.values())=={'A':1000,'B':1000},'branch count')
    need(Counter(by[i]['target']['branch'] for i in ids)=={'A':24,'B':24},'pilot branch count')
    need(all(c['target']['kind']=='primary' for c in by.values()),'reserve in plan')
    remain={b:sorted(i for i,c in by.items() if c['target']['branch']==b and i not in ids) for b in ('A','B')}
    need(all(len(x)==976 for x in remain.values()),'remaining counts')
    tasks=ids+remain['A']+remain['B']
    need(len(set(tasks))==2000,'duplicate tasks')
    return p,by,tasks

def validate(d,i,case,ph,worker_sha,roots,v,c51,c52):
    f=d/'RESULT.json';z=read(f);need(z['task']==i and z['plan_sha256']==ph and z['worker_sha256']==worker_sha and z['target']==case['target'],'chunk identity');verify(d/'CONTINUATION.npz',z['continuation_sha256']);verify(d/'MODE.npz',z['mode_sha256']);s=z['continuation']; need(s['target']==z['target'],'continuation target')
    for path in s['paths']:
        parent=roots[path['parent_key']];need(parent['sample_id'] in case['parent_ids'] and path['parent_c']==[parent['cr'],parent['ci']] and path['parent_hash']==C52_MAN,'parent provenance')
    if s['status']==c51.PASS:
        need(len(s['paths'])==2 and len({(a['parent_key'],a['variant']) for a in s['paths']})==2 and s['path_drift']<=v.LIM['endpoint_c'] and max(s['path_mode_error'].values())<=v.LIM['endpoint_mode'] and [s['cr'],s['ci']]==s['paths'][0]['target'],'path gate')
        with np.load(d/'CONTINUATION.npz',allow_pickle=False) as ar:
            need(np.array_equal(ar['y'],np.linspace(0,12,301)) and all(ar[k].shape==(301,) and np.isfinite(ar[k]).all() for k in ('p','q','p_second','q_second')),'continuation modes')
    if z['status']=='P2_CERTIFIED':
        q=z['modal'];need(s['status']==c51.PASS and q['status']==c52.PASS and q['target']==dict(**z['target'],cr=s['cr'],ci=s['ci']) and not q['errors'],'modal gate');need(set(q['metrics'])=={a[0] for a in c52.LEVELS} and set(q['comparisons'])=={'D40_vs_D80','R40_vs_D80','C51_first_vs_D80','C51_second_vs_D80'},'modal diagnostics');need(all(all(0<=a[k]<=c52.LIM[k] for k in ('match','center','robin')) and a['kappa_real']>0 for a in q['metrics'].values()) and all(all(0<=a[k]<=c52.LIM[k] for k in ('p_rel','q_rel')) for a in q['comparisons'].values()),'modal limits')
        with np.load(d/'MODE.npz',allow_pickle=False) as ar:
            pp,qq=ar['p'],ar['q'];sp=-1 if z['target']['branch']=='A' else 1;need(np.array_equal(ar['y'],c52.FULL) and pp.shape==qq.shape==(751,) and np.isfinite(pp).all() and np.isfinite(qq).all() and np.array_equal(pp,sp*pp[::-1]) and np.array_equal(qq,-sp*qq[::-1]) and abs(pp[400]-1)<=1e-12,'mode gauge/parity')
    need(z['status'] in {'P2_CERTIFIED','P2_CONTINUATION_REVIEW','P2_MODAL_REVIEW'},'unknown result status')
    expected='P2_CERTIFIED' if z['modal'] is not None and z['modal']['status']==c52.PASS else 'P2_MODAL_REVIEW' if z['modal'] is not None else 'P2_CONTINUATION_REVIEW'
    need(z['status']==expected,'inconsistent status')
    need((s['status']==c51.PASS)==(z['modal'] is not None),'modal invocation inconsistent')
    if z['status']=='P2_CERTIFIED':
        need(np.isfinite([s['cr'],s['ci']]).all() and s['ci']>0,'invalid eigenvalue')
    return z

def prepare(pilot,out):
    need(not out.exists(),'output exists')
    p,by,tasks=load_original(pilot)
    man=read(pilot/'PILOT_MANIFEST.json'); need(man==read(HERE/'PILOT_EXPECTED.json'),'pilot manifest differs from reviewed log')
    need(man['status']=='P2_PILOT_COMPLETE_ALL_CERTIFIED' and man['plan_sha256']==PLAN_SHA,'pilot gate')
    for n,h in man['artifacts'].items(): verify(pilot/n,h)
    _,v,_,c51,c52=modules(); roots={r['key']:r for r in p['roots']}
    for i,sid in enumerate(tasks[:48]):
        d=pilot/'chunks'/f'{i:03d}'
        verify(d/'RESULT.json',man['chunks'][str(i)])
        z=validate(d,i,by[sid],PLAN_SHA,ORIGINAL_SHA,roots,v,c51,c52)
        need(z['status']=='P2_CERTIFIED','pilot result not certified')
    out.mkdir(); (out/'chunks').mkdir(); (out/'logs').mkdir()
    plan=dict(status='P2_FULL_FROZEN_TASK_MAP',pilot=str(pilot.resolve()),original_plan_sha256=PLAN_SHA,pilot_manifest_sha256=sha(pilot/'PILOT_MANIFEST.json'),geometry_sha256=GEOM,worker_sha256=sha(__file__),original_worker_sha256=ORIGINAL_SHA,tasks=tasks,source_code=p['source_code'],reserve_used=False,neural_inference=0)
    write(out/'FULL_PLAN.json',plan); write(out/'FULL_PLAN_SHA.json',{'sha256':sha(out/'FULL_PLAN.json')})
    csvwrite(out/'TASK_MAP.csv',[dict(task=i,sample_id=sid,branch=by[sid]['target']['branch'],source='PILOT' if i<48 else 'NEW') for i,sid in enumerate(tasks)],['task','sample_id','branch','source'])
    print('P2_FULL_PREFLIGHT_PASS 48 REUSED 1952 NEW',sha(out/'FULL_PLAN.json'),flush=True)

def getfull(out):
    fh=read(out/'FULL_PLAN_SHA.json')['sha256']; verify(out/'FULL_PLAN.json',fh); f=read(out/'FULL_PLAN.json'); pilot=Path(f['pilot']); p,by,tasks=load_original(pilot)
    need(f['worker_sha256']==sha(__file__) and f['original_plan_sha256']==PLAN_SHA and f['geometry_sha256']==GEOM and f['tasks']==tasks and f['source_code']==p['source_code'] and f['original_worker_sha256']==ORIGINAL_SHA,'full plan provenance')
    verify(pilot/'PILOT_MANIFEST.json',f['pilot_manifest_sha256'])
    return f,fh,p,by,tasks,pilot

def worker(out,i):
    f,fh,p,by,tasks,pilot=getfull(out)
    need(48<=i<2000,'new task index'); case=by[tasks[i]]; roots={s['sample_id']:s for s in p['roots']}; parents=[roots[j] for j in case['parent_ids']]
    dst=out/'chunks'/f'{i:04d}'; need(not dst.exists(),'chunk already exists')
    res,arr,mode=solve_case(case,parents)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{i:04d}_',dir=out/'chunks'))
    np.savez_compressed(tmp/'CONTINUATION.npz',y=np.linspace(0,12,301),**arr)
    np.savez_compressed(tmp/'MODE.npz',y=np.r_[-np.linspace(0,15,376)[:0:-1],np.linspace(0,15,376)],**mode)
    res.update(task=i,plan_sha256=fh,worker_sha256=sha(__file__),original_plan_sha256=PLAN_SHA,continuation_sha256=sha(tmp/'CONTINUATION.npz'),mode_sha256=sha(tmp/'MODE.npz'),environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,host=platform.node()))
    write(tmp/'RESULT.json',res); tmp.rename(dst)
    print('P2_CASE',i,tasks[i],res['status'],res['elapsed_s'],flush=True)

def report(out):
    f,fh,p,by,tasks,pilot=getfull(out); pm=read(pilot/'PILOT_MANIFEST.json'); need(pm==read(HERE/'PILOT_EXPECTED.json'),'pilot manifest changed')
    _,v,_,c51,c52=modules(); roots={r['key']:r for r in p['roots']}; hashes={}; counts=Counter(); rows_out=[]; spectra=[]; modes={'A':[],'B':[]};
    final=out/'FINAL'; need(not final.exists(),'final exists'); tmp=Path(tempfile.mkdtemp(prefix='.FINAL_',dir=out))
    with (tmp/'DIAGNOSTICS.jsonl').open('x') as diag:
        for i,sid in enumerate(tasks):
            case=by[sid]; ispilot=i<48; d=(pilot/'chunks'/f'{i:03d}') if ispilot else (out/'chunks'/f'{i:04d}'); rf=d/'RESULT.json'
            if ispilot: verify(rf,pm['chunks'][str(i)])
            z=validate(d,i,case,PLAN_SHA if ispilot else fh,ORIGINAL_SHA if ispilot else sha(__file__),roots,v,c51,c52)
            if not ispilot: need(z['original_plan_sha256']==PLAN_SHA,'source plan mismatch')
            t=z['target']; s=z['continuation']; b=t['branch']; counts[(b,z['status'])]+=1
            hashes[str(i)]=dict(source='PILOT' if ispilot else 'NEW',result_sha256=sha(rf),continuation_sha256=z['continuation_sha256'],mode_sha256=z['mode_sha256'])
            rows_out.append(dict(task=i,**t,region=case['region'],nearest_distance=case['nearest_distance'],status=z['status'],cr=s.get('cr',''),ci=s.get('ci',''),distinct_parents=s.get('distinct_parents',''),path_drift=s.get('path_drift',''),elapsed_s=z['elapsed_s'],source='PILOT' if ispilot else 'NEW'))
            diag.write(json.dumps(z,sort_keys=True,allow_nan=False)+'\n')
            if z['status']=='P2_CERTIFIED':
                spectra.append(dict(sample_id=sid,branch=b,Mach=t['Mach'],alpha=t['alpha'],cr=s['cr'],ci=s['ci']))
                with np.load(d/'MODE.npz',allow_pickle=False) as ar: modes[b].append((sid,ar['p'].copy(),ar['q'].copy()))
            if (i+1)%100==0: print('P2_REPORT_VERIFIED',i+1,flush=True)
    need(len(rows_out)==2000 and len(hashes)==2000,'report incomplete')
    csvwrite(tmp/'SUMMARY.csv',rows_out,list(rows_out[0]))
    csvwrite(tmp/'REVIEW.csv',[r for r in rows_out if r['status']!='P2_CERTIFIED'],list(rows_out[0]))
    csvwrite(tmp/'SPECTRUM_CERTIFIED.csv',sorted(spectra,key=lambda r:r['sample_id']),['sample_id','branch','Mach','alpha','cr','ci'])
    # Full bank only when every primary target has passed. Otherwise leave certified subset and all review rows explicitly available.
    allpass=len(spectra)==2000
    if allpass:
        for b in ('A','B'):
            vals=sorted(modes[b],key=lambda x:x[0]); need(len(vals)==1000,'bank branch count'); pp=np.stack([x[1] for x in vals]); qq=np.stack([x[2] for x in vals]); np.savez_compressed(tmp/f'MODES_{b}_1000.npz',sample_id=np.array([x[0] for x in vals]),y=c52.FULL,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
    man=dict(status='P2_PRIMARY_ALL_CERTIFIED' if allpass else 'P2_PRIMARY_REVIEW_REQUIRED',n_primary=2000,n_certified=len(spectra),n_review=2000-len(spectra),counts={str(k):v for k,v in counts.items()},pilot_reused=48,new_attempts=1952,original_plan_sha256=PLAN_SHA,full_plan_sha256=fh,geometry_sha256=GEOM,pilot_manifest_sha256=f['pilot_manifest_sha256'],chunks=hashes,reserve_used=False,neural_inference=0,artifacts={x.name:sha(x) for x in sorted(tmp.iterdir())})
    write(tmp/'MANIFEST.json',man); tmp.rename(final)
    print('P2_FULL_REPORT',man['status'],man['n_certified'],man['n_review'],flush=True)
    print('COUNTS',man['counts'],flush=True); print('MANIFEST_SHA256',sha(final/'MANIFEST.json'),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['prepare','worker','report']); ap.add_argument('--out',required=True,type=Path); ap.add_argument('--pilot',type=Path); ap.add_argument('--task',type=int); a=ap.parse_args()
    if a.mode=='prepare': prepare(a.pilot,a.out)
    elif a.mode=='worker': worker(a.out,a.task)
    else: report(a.out)
