#!/usr/bin/env python3
"""Rooted, blind-target continuation of REF2000 A/B. No training or reference-label initialization."""
import argparse, csv, hashlib, importlib.util, json, math, tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OUT=BASE/'C51_ROOTED_CONTINUATION_V1'
C50=BASE/'C50_INDEPENDENT_ROOT_AUDIT_V1'
REF=Path('results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1')/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
C50SHA='0a520c98de1bcf7db544de27c86f3c8c25a60dbbe638b9c478b7b26731b07705'
S50SHA='85a19518f714d8c9ecd692a4043c8f75342c4a968629178e0ea34ae33cf49f5a'
ROOTS={'A':1188,'B':3357}
WIDTH=.40; BATCH=12; MAX_PARENTS=12
PASS='ROOTED_TWO_PATH_PASS'
def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,sort_keys=True,allow_nan=False); f.write('\n')
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))
def verify(p,h): need(sha(p)==h,'SHA '+str(p))
def modules():
    p=Path.home()/'c50_independent_root_audit_v1.py'; verify(p,S50SHA); sp=importlib.util.spec_from_file_location('c50',p); s=importlib.util.module_from_spec(sp); sp.loader.exec_module(s); return s.modules()
def coord(r,key,kind):
    return dict(key=key,kind=kind,sample_id=int(r['sample_id']),branch=r['branch'],Mach=float(r['Mach']),alpha=float(r['alpha']))
def xy(r): return np.array([r['Mach'],math.log(r['alpha'])])
def root_data():
    verify(C50/'MANIFEST.json',C50SHA); man=read(C50/'MANIFEST.json'); verify(C50/'PLAN.json',man['plan_sha256']); verify(C50/'SUMMARY.json',man['summary_sha256']); plan=read(C50/'PLAN.json'); rr=read(C50/'SUMMARY.json'); need(len(rr)==46 and len(plan['seeds'])==44,'C50 size')
    for i,h in man['chunks'].items():
        f=C50/'chunks'/f'{int(i):03d}'/'RESULT.json'; verify(f,h); verify(f.parent/'MODES.npz',read(f)['mode_sha256'])
    roots={}; extra=[]
    for b,sid in ROOTS.items():
        cold=[r for r in rr if r['kind']=='cold' and r['sample_id']==sid and r['branch']==b]; neutral=[r for r in rr if r['kind']=='neutral' and r['sample_id']==sid and r['branch']==b]
        need(len(cold)==len(neutral)==1 and cold[0]['status']=='INDEPENDENT_LOCAL_PASS' and neutral[0]['status']=='NEUTRAL_LIMIT_TREND_PASS','C50 root gate')
        r=cold[0]; roots[b]=dict(**coord(r,'V9:'+str(sid),'root'),cr=r['cr'],ci=r['ci']); need(r['ci']>0,'root ci')
    for r in plan['seeds']:
        if r['sample_id']!=ROOTS[r['branch']]: extra.append(coord(r,'V9:'+str(r['sample_id']),'waypoint'))
    return roots,extra

def geometry(roots,extra,targets):
    # Strictly coordinates only, deterministic radial shells rooted in each branch.
    nodes=extra+targets; by={n['key']:n for n in nodes}; need(len(by)==len(nodes),'node keys'); layers={}; loc={}; tasks=[]; previous={b:[root] for b,root in roots.items()}
    for b,root in roots.items():
        z=xy(root)
        for n in nodes:
            if n['branch']!=b: continue
            d=float(np.linalg.norm(xy(n)-z)); need(d>1e-12,'duplicate root coordinate'); wave=int(math.floor(d/WIDTH)); layers.setdefault(wave,[]).append(n)
    for wave,nn in sorted(layers.items()):
        nn.sort(key=lambda n:(n['branch'],n['kind'],n['sample_id']))
        matrices={b:np.array([xy(n) for n in prev]) for b,prev in previous.items()}
        for start in range(0,len(nn),BATCH):
            cs=[]; tid=len(tasks)
            for n in nn[start:start+BATCH]:
                b=n['branch']; x=xy(n); pool=previous[b]; d=matrices[b]-x; norms=np.linalg.norm(d,axis=1)
                inds=sorted(range(len(pool)),key=lambda j:(float(norms[j]),pool[j]['key']))[:MAX_PARENTS]
                # Prefer a second direction among the closest candidates, without target labels.
                if len(inds)>2 and norms[inds[0]]>0:
                    j0=inds[0]; choices=[j for j in inds[1:] if norms[j]>0]
                    if choices:
                        j1=min(choices,key=lambda j:(float(np.dot(d[j0],d[j])/(norms[j0]*norms[j])),float(norms[j]),pool[j]['key'])); inds.remove(j1); inds.insert(1,j1)
                pp=[dict(key=pool[j]['key'],task=loc[pool[j]['key']]['task'] if pool[j]['key'] in loc else None) for j in inds]
                cs.append(dict(target=n,parents=pp)); loc[n['key']]=dict(wave=wave,task=tid)
            tasks.append(dict(wave=wave,cases=cs))
        for n in nn: previous[n['branch']].append(n)
    return tasks

def make_plan():
    roots,extra=root_data(); raw=rows(REF); targets=[coord(r,'REF:'+str(r['sample_id']),'reference') for r in raw]; need(len(targets)==4000 and {n['sample_id'] for n in targets}==set(range(4000)),'REF size')
    need(Counter(n['branch'] for n in targets)=={'A':2000,'B':2000},'branches'); need(all(n['branch']==('A' if n['sample_id']<2000 else 'B') and n['Mach']>=0 and n['alpha']>0 for n in targets),'REF coordinates'); need(len({(n['branch'],n['Mach'],n['alpha']) for n in targets})==4000,'REF duplicates')
    # Compare coordinates with frozen C48 audit without copying spectral labels to plan.
    v,_,_=modules(); audit,_=v.inputs(); need(all(v.coord(audit[n['sample_id']])=={k:n[k] for k in ('sample_id','branch','Mach','alpha')} for n in targets),'REF/C48 geometry mismatch')
    return dict(script_sha256=sha(__file__),c50_sha256=C50SHA,ref_csv_sha256=sha(REF),roots=roots,tasks=geometry(roots,extra,targets),limits=v.LIM,width=WIDTH,batch=BATCH,max_parents=MAX_PARENTS,status='ROOTED_CONTINUATION_PLAN_NO_TARGET_LABELS')
def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'output guard'); p=make_plan(); tmp=Path(tempfile.mkdtemp(prefix='.C51_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',p); tmp.rename(OUT); print('C51_PREPARED',sum(len(t['cases']) for t in p['tasks']),'TASKS',len(p['tasks']),'WAVES',len(set(t['wave'] for t in p['tasks'])),sha(OUT/'PLAN.json'))
def plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['c50_sha256']==C50SHA,'plan provenance'); return p

def bent(x0,x1):
    # Second path from same parent only for bootstrap/fallback; use a different geometry.
    mid=(x0+x1)/2; d=x1-x0; norm=np.linalg.norm(d); need(norm>0,'zero path'); perp=np.array([-d[1],d[0]])/norm; amp=min(.04,float(norm)*.20); w=mid+amp*perp
    if w[0]<0: w=mid-amp*perp
    need(w[0]>=0,'negative Mach'); return w

def run_path(v,m,t,s,variant):
    x0=xy(s); x1=xy(t); b=t['branch']; c0=complex(s['cr'],s['ci']); z0,d0=v.correct(x0,c0,b,trust=1e-5); need(abs(z0-c0)<=v.LIM['endpoint_c'],'source correction'); start=v.mode(m,x0,z0,b); z=z0; x=x0; hist=[]; back=[]
    way=[x1] if variant=='direct' else [bent(x0,x1),x1]
    try:
        for w in way:
            z,vm,_,h,r=v.track(m,x,w,z,b); hist.append(dict(steps=h,rejected=r)); x=w
        zz,diag=v.correct(x1,z,b,H=.10,L=80.,trust=1e-5); need(abs(zz-z)<=v.LIM['endpoint_c'],'target contour drift'); v2=v.mode(m,x1,zz,b,v.LEVELS[1]); ok,e=v.close(m,v2,vm,v.LIM['endpoint_mode']); need(ok,'target domain modes'); z=zz
        for w in list(reversed(way[:-1]))+[x0]:
            z,vr,_,h,r=v.track(m,x,w,z,b); back.append(dict(steps=h,rejected=r)); x=w
        ok,er=v.close(m,vr,start,v.LIM['endpoint_mode']); need(ok and abs(z-z0)<=v.LIM['endpoint_c'],'round trip')
        return dict(parent_key=s['key'],parent_c=[s['cr'],s['ci']],parent_hash=s.get('parent_hash',C50SHA),variant=variant,source_refined=v.cd(z0),source_diagnostic=d0,target=v.cd(zz),contour_delta=float(abs(zz-complex(hist[-1]['steps'][-1]['cr'],hist[-1]['steps'][-1]['ci']))),target_diagnostic=diag,target_mode_error=e,target_real_checks={k:float(v2[k]) for k in ('match','center','robin','kappa_real')},return_delta=float(abs(z-z0)),return_mode_error=er,forward=hist,backward=back),v2
    except Exception as exc:
        # Preserve diagnostics even for late failure.
        raise PathFailure(str(exc),hist,back,getattr(exc,'hist',[]),getattr(exc,'reject',[])) from exc
class PathFailure(RuntimeError):
    def __init__(self,msg,forward,backward,partial,rejected): super().__init__(msg); self.detail=dict(forward=forward,backward=backward,partial=partial,rejected=rejected)

def solve(v,r,m,t,parents):
    # Use C49 V2 on A and V1 on B; retry alternate matching only on numerical failure.
    successes=[]; modes=[]; errors=[]; tried=set(); start=time.perf_counter(); original=v.original_det
    def attempt(s,variant):
        if (s['key'],variant) in tried: return False
        tried.add((s['key'],variant)); configs=[('V2',r.det),('V1',original)] if t['branch']=='A' else [('V1',original),('V2',r.det)]
        for name,det in configs:
            v.det=det
            try:
                rec,mode=run_path(v,m,t,s,variant); rec['matching']=name; successes.append(rec); modes.append(mode); return True
            except Exception as e: errors.append(dict(parent=s['key'],variant=variant,matching=name,error=repr(e),detail=getattr(e,'detail',{})))
        return False
    # Select parents only by geometry and rooted PASS, never by target reference labels.
    for s in parents:
        attempt(s,'direct')
        if len(successes)==2: break
    if len(successes)==1:
        s=next(s for s in parents if s['key']==successes[0]['parent_key']); attempt(s,'bent')
    if len(successes)<2:
        for s in parents[:3]:
            attempt(s,'bent')
            if len(successes)==2: break
    res=dict(target=t,status='REVIEW_REQUIRED',paths=successes,errors=errors,elapsed_s=time.perf_counter()-start); arr={}
    if len(successes)==2:
        c1,c2=[complex(*a['target']) for a in successes]; drift=abs(c1-c2); ok,e=v.close(m,modes[0],modes[1],v.LIM['endpoint_mode']); res.update(path_drift=drift,path_mode_error=e,distinct_parents=successes[0]['parent_key']!=successes[1]['parent_key'])
        if ok and drift<=v.LIM['endpoint_c']:
            res.update(status=PASS,cr=c1.real,ci=c1.imag); arr=dict(p=modes[0]['p'],q=modes[0]['q'],p_second=modes[1]['p'],q_second=modes[1]['q'])
    if not parents: res['errors'].append(dict(error='NO_ROOTED_PARENT'))
    return res,arr

def load_chunk(p,i,ph,cache):
    if i not in cache:
        f=OUT/'chunks'/f'{i:04d}'/'RESULT.json'; need(f.exists(),'missing parent chunk '+str(i)); a=read(f); need(a['task']==i and a['plan_sha256']==ph and [r['target'] for r in a['results']]==[c['target'] for c in p['tasks'][i]['cases']],'chunk identity'); verify(f.parent/'MODES.npz',a['mode_sha256']); cache[i]=(sha(f),{r['target']['key']:r for r in a['results']})
    return cache[i]
def chunk(i):
    p=plan(); ph=sha(OUT/'PLAN.json'); need(0<=i<len(p['tasks']),'task'); dst=OUT/'chunks'/f'{i:04d}'; need(not dst.exists(),'chunk exists'); v,r,m=modules(); v.original_det=v.det; task=p['tasks'][i]; cache={}; rr=[]; arrays={}
    for case in task['cases']:
        t=case['target']; parents=[]
        for par in case['parents']:
            if par['task'] is None:
                s=p['roots'][t['branch']]; need(s['key']==par['key'],'root identity'); parents.append(s)
            else:
                h,by=load_chunk(p,par['task'],ph,cache); z=by[par['key']]
                if z['status']==PASS: parents.append(dict(**z['target'],cr=z['cr'],ci=z['ci'],parent_hash=h))
        z,a=solve(v,r,m,t,parents); rr.append(z); arrays.update({t['key'].replace(':','_')+'_'+k:w for k,w in a.items()}); print('C51_CASE',t['key'],t['branch'],z['status'],len(z['errors']),flush=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{i:04d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',y=m.Y,**arrays); write(tmp/'RESULT.json',dict(task=i,plan_sha256=ph,mode_sha256=sha(tmp/'MODES.npz'),results=rr)); tmp.rename(dst)

def status(final=False):
    p=plan(); ph=sha(OUT/'PLAN.json'); cache={}; missing=[]; allr=[]; hashes={}; by={}; counts=Counter()
    for i,t in enumerate(p['tasks']):
        if not (OUT/'chunks'/f'{i:04d}'/'RESULT.json').exists(): missing.append(i); continue
        h,d=load_chunk(p,i,ph,cache); hashes[str(i)]=h
        for k,r in d.items():
            counts[(r['target']['kind'],r['target']['branch'],r['status'])]+=1; allr.append(r); by[k]=(i,h,r)
    print('C51_CHUNKS',len(hashes),'EXPECTED',len(p['tasks']),'MISSING',missing); print('C51_COUNTS',dict(counts)); print('C51_REVIEW',[(r['target']['key'],r['target']['branch']) for r in allr if r['status']!=PASS])
    if final:
        need(not missing,'incomplete'); need(p==make_plan(),'changed plan/source'); need(not (OUT/'MANIFEST.json').exists() and not (OUT/'SUMMARY.csv').exists(),'final exists')
        # Reconstruct ancestry, check each accepted parent is either C50 root or previously rooted PASS.
        for i,t in enumerate(p['tasks']):
            for case in t['cases']:
                z=by[case['target']['key']][2]; allowed={a['key']:a['task'] for a in case['parents']}
                if z['status']==PASS:
                    need(len(z['paths'])==2 and z['path_drift']<=p['limits']['endpoint_c'] and max(z['path_mode_error'].values())<=p['limits']['endpoint_mode'],'accepted path checks')
                    need([z['cr'],z['ci']]==z['paths'][0]['target'],'accepted root identity')
                    need(len({(q['parent_key'],q['variant']) for q in z['paths']})==2,'duplicate path')
                for path in z['paths']:
                    key=path['parent_key']; need(key in allowed,'unexpected parent'); j=allowed[key]
                    if j is None:
                        parent=p['roots'][z['target']['branch']]; need(key==parent['key'] and path['parent_hash']==C50SHA,'root lineage')
                    else:
                        jj,h,parent_record=by[key]; need(jj==j and p['tasks'][j]['wave']<t['wave'] and parent_record['status']==PASS and path['parent_hash']==h,'parent lineage'); parent=parent_record
                    need(path['parent_c']==[parent['cr'],parent['ci']],'parent root changed')
        # Comparison only after all computations are immutable.
        v,_,_=modules(); audit,_=v.inputs(); real={int(r['sample_id']):r for r in rows(v.REAL/'SUMMARY.csv')}; out=[]
        for z in allr:
            t=z['target']; sid=t['sample_id']; q=dict(**t,status=z['status'],cr=z.get('cr',''),ci=z.get('ci',''),path_drift=z.get('path_drift',''),distinct_parents=z.get('distinct_parents',''),delta_v55='',delta_c48='')
            if t['kind']=='reference' and z['status']==PASS:
                a=audit[sid]; old=complex(float(a['cr']),float(a['ci'])); prior=complex(float(real[sid]['C10_cr']),float(real[sid]['C10_ci'])) if sid in real else complex(float(a['L80_DOP_ref_cr']),float(a['L80_DOP_ref_ci'])); c=complex(z['cr'],z['ci']); q.update(delta_v55=abs(c-old),delta_c48=abs(c-prior))
            out.append(q)
        with (OUT/'SUMMARY.csv').open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        write(OUT/'MANIFEST.json',dict(status='ROOTED_CONTINUATION_EVIDENCE_NOT_UNIQUENESS_PROOF',n_reference=4000,n_waypoint=42,counts={str(k):n for k,n in counts.items()},plan_sha256=ph,summary_sha256=sha(OUT/'SUMMARY.csv'),chunks=hashes,c50_sha256=C50SHA)); print('C51_COMPLETE',len(out))
def waves():
    p=plan(); groups={}
    for i,t in enumerate(p['tasks']): groups.setdefault(t['wave'],[]).append(i)
    for w,g in sorted(groups.items()): print(w,f'{g[0]}-{g[-1]}',len(g))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final','waves']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True),'waves':waves}[a.mode]()
