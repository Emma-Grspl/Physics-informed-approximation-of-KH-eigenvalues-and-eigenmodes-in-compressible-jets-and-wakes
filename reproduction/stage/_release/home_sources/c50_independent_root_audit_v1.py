#!/usr/bin/env python3
"""Validate V9 cold roots and two connections to the analytic M=0 neutral limits."""
import argparse,csv,hashlib,importlib.util,json,math,sqlite3,tempfile
from collections import Counter
from pathlib import Path
import numpy as np
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OUT=BASE/'C50_INDEPENDENT_ROOT_AUDIT_V1'
V9=Path('results/analysis/C31_independent4000_v9')
DB=Path('results/analysis/C31_independent4000_COMPACT_v1/c31_results.sqlite')
V1='be50dbad1c90611d34e1856ca19b418e8d06cea6268811a3cec73b469b92234e'
V2='f2aeac9fc66c787634babf35fb9f02374d9d824233c8cfcc99350e76f7505de1'
ANCHORS={'A':1188,'B':3357}
def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))
def load(p,h):
    need(sha(p)==h,'source hash '+str(p)); s=importlib.util.spec_from_file_location(p.stem,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def modules():
    v=load(Path.home()/'c49_continuation_pilot_v1.py',V1); r=load(Path.home()/'c49_continuation_repair_v2.py',V2); v.original_det=v.det; return v,r,v.module()
def inventory():
    mp=V9/'FROZEN_OFFGRID_MANIFEST_V9.json'; meta=read(mp)
    gp=V9/'FROZEN_OFFGRID_COORDINATES_V9.csv'; rp=V9/'FROZEN_CONTINUATION_ROUTES_V9.csv'
    need(sha(gp)==meta['sample_sha256'] and sha(rp)==meta['route_sha256'],'V9 geometry hashes')
    geom={int(r['sample_id']):r for r in rows(gp)}; route={int(r['sample_id']):r for r in rows(rp)}
    need(len(geom)==len(route)==4000,'V9 size'); con=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True); con.execute('PRAGMA query_only=ON')
    seen=set(); seeds=[]; counts=Counter()
    for sid,b,raw,h in con.execute("SELECT sample_id,branch,report,report_sha256 FROM reports WHERE kind='continuation' ORDER BY sample_id"):
        raw=raw.encode() if isinstance(raw,str) else raw; need(hashlib.sha256(raw).hexdigest()==h,'report hash'); r=json.loads(raw); g=geom[sid]; t=route[sid]
        need(sid not in seen and int(r['sample_id'])==sid and b==r['branch']==g['branch'],'identity'); seen.add(sid)
        need(r['reference_values_accessed'] is False and r['geometry_sha256']==meta['sample_sha256'] and r['route_sha256']==meta['route_sha256'],'V9 provenance')
        need(int(r['route_id'])==int(t['route_id']) and int(r['step'])==int(t['step']),'route'); need(all(abs(float(r[k])-float(g[k]))<1e-12 for k in ('Mach','alpha')),'coords')
        if not r['numeric_qc_success']: continue
        counts[b]+=1; tr=r['trials'][-1]; need(tr['success'],'accepted trial'); idx=int(tr['start_index']); origin=r['seed_origin']
        if origin=='NEW_DETERMINISTIC_BASELINE': cold_idx=idx
        elif origin=='OWN_PREVIOUS_CLASSICAL_SOLUTION' and idx>0: cold_idx=idx-1
        else: continue
        a=float(r['alpha']); M=float(r['Mach']); c=complex(float(r['accepted_cr']),float(r['accepted_ci'])); need(np.isfinite([c.real,c.imag]).all() and c.imag>0,'accepted root'); need(0<=cold_idx<4,'cold index')
        seeds.append(dict(sample_id=sid,branch=b,Mach=M,alpha=a,cr=c.real,ci=c.imag,report_sha256=h,seed_origin=origin,accepted_start_index=idx))
    con.close(); need(seen==set(geom) and dict(counts)=={'A':1980,'B':1866},'V9 counts'); need(dict(Counter(s['branch'] for s in seeds))=={'A':32,'B':12},'cold cohort'); need(all(any(s['sample_id']==i and s['branch']==b for s in seeds) for b,i in ANCHORS.items()),'analytic seeds')
    return seeds,dict(geometry_sha256=meta['sample_sha256'],route_sha256=meta['route_sha256'],manifest_sha256=sha(mp))
def make_plan():
    seeds,provenance=inventory(); tasks=[dict(kind='cold',ids=[s['sample_id'] for s in seeds[i:i+5]]) for i in range(0,len(seeds),5)]; tasks += [dict(kind='neutral',ids=[i]) for b,i in ANCHORS.items()]
    return dict(script_sha256=sha(__file__),v1_sha256=V1,v2_sha256=V2,provenance=provenance,seeds=seeds,tasks=tasks,neutral_fractions=[.9,.99,.999],status='INDEPENDENT_ROOT_REVALIDATION_NOT_GLOBAL_CERTIFICATION')
def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'output guard'); modules(); p=make_plan(); tmp=Path(tempfile.mkdtemp(prefix='.C50_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',p); tmp.rename(OUT); print('C50_PREPARED',len(p['seeds']),'TASKS',len(p['tasks']),sha(OUT/'PLAN.json'))
def plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['v1_sha256']==V1 and p['v2_sha256']==V2 and len(p['seeds'])==44 and len(p['tasks'])==11,'plan'); return p
def cold(v,r,m,s):
    x=v.xy(s); z=complex(s['cr'],s['ci']); b=s['branch']; errors=[]; sol=[]; modes=[]
    v.det=r.det if b=='A' else v.original_det
    for H,L,lev in [(.06,40.,v.LEVELS[0]),(.10,80.,v.LEVELS[1])]:
        try:
            c,d=v.correct(x,z,b,H=H,L=L,trust=1e-5); mode=v.mode(m,x,c,b,lev); sol.append(dict(H=H,L=L,cr=c.real,ci=c.imag,delta_original=abs(c-z),diagnostic=d,checks={k:mode[k] for k in ('match','center','robin','kappa_real')})); modes.append(mode)
        except Exception as e: errors.append(dict(L=L,error=repr(e)))
    result=dict(sample_id=s['sample_id'],branch=b,Mach=s['Mach'],alpha=s['alpha'],cr_original=z.real,ci_original=z.imag,solutions=sol,errors=errors,status='REVIEW_REQUIRED'); arrays={}
    if len(sol)==2:
        c1,c2=[complex(t['cr'],t['ci']) for t in sol]; drift=abs(c1-c2); ok,e=v.close(m,modes[0],modes[1],v.LIM['endpoint_mode']); result.update(path_drift=drift,mode_error=e)
        if ok and drift<=v.LIM['endpoint_c']:
            result.update(status='INDEPENDENT_LOCAL_PASS',cr=c2.real,ci=c2.imag,max_correction=max(t['delta_original'] for t in sol)); arrays=dict(p=modes[1]['p'],q=modes[1]['q'])
    return result,arrays
def neutral(v,r,m,s):
    b=s['branch']; crit=2. if b=='A' else 1.; y=m.Y; U=1/np.cosh(y)**2; t=np.tanh(y); S=1/np.cosh(y)
    p,q=(U*t,U*(3*U-2)) if b=='A' else (S*(2-U),S*t*(3*U-2))
    exact=dict(p=p,q=q); rr=[]; arrays={}; x0=v.xy(s); z0=complex(s['cr'],s['ci']); v.det=r.det if b=='A' else v.original_det
    trajectories=[]; returns=[]
    try:
        z,d=v.correct(x0,z0,b,trust=1e-5); source=z; startmode=v.mode(m,x0,z,b); x=x0.copy()
        way=[np.array([0.,x0[1]])]+[np.array([0.,math.log(crit*f)]) for f in (.9,.99,.999)]
        for k,w in enumerate(way):
            z,vm,_,hist,reject=v.track(m,x,w,z,b); trajectories.append(dict(forward=hist,rejected=reject)); x=w
            if k:
                c2,diag=v.correct(x,z,b,H=.10,L=80.,trust=1e-5); need(abs(c2-z)<=v.LIM['endpoint_c'],'neutral endpoint spectral drift'); mode2=v.mode(m,x,c2,b,v.LEVELS[1]); ok,e=v.close(m,mode2,vm,v.LIM['endpoint_mode']); need(ok,'neutral endpoint modes'); z=c2
                rr.append(dict(alpha=float(np.exp(x[1])),cr=z.real,ci=z.imag,delta_neutral=abs(z-2/3),analytic_mode_error=m.compare(mode2,exact),domain_mode_error=e,diagnostic=diag)); arrays[f'p{k}']=mode2['p']; arrays[f'q{k}']=mode2['q']
        for w in list(reversed(way[:-1]))+[x0]:
            z,vm,_,hist,reject=v.track(m,x,w,z,b); returns.append(dict(backward=hist,rejected=reject)); x=w
        ok,e=v.close(m,vm,startmode,v.LIM['endpoint_mode']); need(ok and abs(z-source)<=v.LIM['endpoint_c'],'neutral round trip')
        trend=all(rr[i]['delta_neutral']<rr[i-1]['delta_neutral'] for i in range(1,len(rr))) and all(rr[i]['analytic_mode_error'][k]<rr[i-1]['analytic_mode_error'][k] for i in range(1,len(rr)) for k in ('p_rel','q_rel'))
        return dict(sample_id=s['sample_id'],branch=b,status='NEUTRAL_LIMIT_TREND_PASS' if trend else 'NEUTRAL_LIMIT_REVIEW',points=rr,return_delta=abs(z-source),return_mode_error=e,trajectories=trajectories,returns=returns,errors=[]),arrays
    except Exception as e:
        return dict(sample_id=s['sample_id'],branch=b,status='NEUTRAL_LIMIT_REVIEW',points=rr,errors=[repr(e)],trajectories=trajectories,returns=returns,partial_steps=getattr(e,'hist',[]),rejected_steps=getattr(e,'reject',[])),arrays
def chunk(i):
    p=plan(); need(0<=i<len(p['tasks']),'task'); dst=OUT/'chunks'/f'{i:03d}'; need(not dst.exists(),'chunk exists'); v,r,m=modules(); task=p['tasks'][i]; by={s['sample_id']:s for s in p['seeds']}; results=[]; arrays={}
    for sid in task['ids']:
        z,a=(cold if task['kind']=='cold' else neutral)(v,r,m,by[sid]); results.append(z); arrays.update({f's{sid}_{k}':w for k,w in a.items()}); print('C50_CASE',task['kind'],sid,z['status'],z.get('errors'),flush=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{i:03d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',y=m.Y,**arrays); write(tmp/'RESULT.json',dict(task=i,kind=task['kind'],plan_sha256=sha(OUT/'PLAN.json'),mode_sha256=sha(tmp/'MODES.npz'),results=results)); tmp.rename(dst)
def status(final=False):
    p=plan(); ph=sha(OUT/'PLAN.json'); allr=[]; hashes={}; missing=[]
    for i,t in enumerate(p['tasks']):
        f=OUT/'chunks'/f'{i:03d}'/'RESULT.json'
        if not f.exists(): missing.append(i); continue
        z=read(f); need(z['task']==i and z['kind']==t['kind'] and z['plan_sha256']==ph and [r['sample_id'] for r in z['results']]==t['ids'],'chunk provenance'); need(sha(f.parent/'MODES.npz')==z['mode_sha256'],'mode hash'); hashes[str(i)]=sha(f); allr += [dict(kind=t['kind'],**r) for r in z['results']]
    counts=Counter((r['kind'],r['branch'],r['status']) for r in allr); print('C50_CHUNKS',len(hashes),'EXPECTED',len(p['tasks']),'MISSING',missing); print('C50_COUNTS',dict(counts))
    for r in allr:
        if r['kind']=='neutral' or r['status']=='REVIEW_REQUIRED': print('C50_DIAGNOSTIC',r['sample_id'],r['status'],r.get('points'),r.get('errors'))
    if final:
        need(not missing and p==make_plan(),'incomplete/changed sources'); need(not (OUT/'MANIFEST.json').exists() and not (OUT/'SUMMARY.json').exists(),'final exists'); write(OUT/'SUMMARY.json',allr); write(OUT/'MANIFEST.json',dict(status='LOCAL_ROOT_AND_NEUTRAL_LIMIT_AUDIT_NOT_GLOBAL_CERTIFICATION',n_cold=44,n_neutral=2,counts={str(k):n for k,n in counts.items()},plan_sha256=ph,chunks=hashes,summary_sha256=sha(OUT/'SUMMARY.json'))); print('C50_COMPLETE',len(allr))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
