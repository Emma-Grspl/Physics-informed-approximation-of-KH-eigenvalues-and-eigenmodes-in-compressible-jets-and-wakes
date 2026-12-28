#!/usr/bin/env python3
import argparse,csv,hashlib,importlib.util,json,math,os,platform,tempfile,time
from pathlib import Path
from collections import Counter
import numpy as np
import scipy
HERE=Path(__file__).resolve().parent
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
BANK=BASE/'C52_NATIVE_REFERENCE_BANK_V1/BANK'
C51=BASE/'C51_ROOTED_CONTINUATION_V1'
GEOM='92b066fc33732aae079a350b50d7b4fca45a5414b6fa68addc53db46cbcd8139'
SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
C51_MAN='4a39613307244606fd66745e1b531edeadd65a3b8687fb38ada1cb68c4bbbb75'
C52_MAN='b17b3c0ab51a7c53c6c5efa1c539b4bf4153b1d66be0994c2cdc5d67f79cc46d'
SOURCES={'c48_pressure_matching_pilot_v2.py':'3b49c59e4ae196f99564cde8c97813863ac7bef7ed7720816f83b55ae3ee13eb','c49_continuation_pilot_v1.py':'be50dbad1c90611d34e1856ca19b418e8d06cea6268811a3cec73b469b92234e','c49_continuation_repair_v2.py':'f2aeac9fc66c787634babf35fb9f02374d9d824233c8cfcc99350e76f7505de1','c51_rooted_continuation_v1.py':'84ca5355b01269a0184e46dc5cddd16d517e012238c7eb85a8b56958840bc182','c52_native_reference_bank_v1.py':'3080404d3cc452f96a9407f2c843d6f14b1626648650f06a21516eaaee23bad3'}
def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h): need(sha(p)==h,'SHA '+str(p))
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,sort_keys=True,allow_nan=False); f.write('\n')
def rows(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))
def csvwrite(p,rr,fields):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def modules():
    mm=[]
    for i,(name,h) in enumerate(SOURCES.items()):
        p=HERE/name;verify(p,h); spec=importlib.util.spec_from_file_location('p2kernel'+str(i),p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);mm.append(m)
    m,v,r,c51,c52=mm;v.original_det=v.det
    return m,v,r,c51,c52
def xy(r): return np.array([r['Mach'],math.log(r['alpha'])])
def coord(r): return dict(sample_id=int(r['sample_id']),branch=r['branch'],Mach=float(r['Mach']),alpha=float(r['alpha']))
def region(t): return ('M0' if t['Mach']<1 else 'M1' if t['Mach']<1.4 else 'M2')+('_LOW' if t['alpha']<=.1 else '_HIGH')
def prepare(stage,geom,out):
    need(not out.exists(),'output exists');verify(stage/'_release/RELEASE.sha256',SEAL); verify(geom/'FROZEN/MANIFEST.json',GEOM)
    # Verify all frozen geometry bytes against the original bundle manifest.
    gm=read(geom/'FROZEN/MANIFEST.json')
    for name,h in gm['artifacts'].items(): verify(geom/'FROZEN'/name,h)
    for name,h in gm['input_sha256'].items(): verify(geom/name,h)
    for line in (geom/'BUNDLE.sha256').read_text().splitlines():
        h,name=line.split('  ',1);verify(geom/name,h)
    verify(stage/BANK/'MANIFEST.json',C52_MAN);verify(stage/C51/'MANIFEST.json',C51_MAN)
    a=read(stage/BANK/'MANIFEST.json');b=read(stage/C51/'MANIFEST.json');need(a['c51_sha256']==C51_MAN and a['n_reference']==4000,'bank provenance')
    verify(stage/BANK/'SPECTRUM.csv',a['artifacts_sha256']['SPECTRUM.csv']);verify(stage/C51/'SUMMARY.csv',b['summary_sha256'])
    for n,h in SOURCES.items(): verify(stage/'_release/home_sources'/n,h);verify(HERE/n,h)
    m,v,r,c51,c52=modules()
    root_rows=rows(stage/BANK/'SPECTRUM.csv'); old={int(z['sample_id']):z for z in rows(stage/C51/'SUMMARY.csv') if z['kind']=='reference'}
    need(len(root_rows)==len(old)==4000,'root count')
    roots={}
    for z in root_rows:
        t=coord(z);sid=t['sample_id'];o=old[sid];need(coord(o)==t and o['status']==c51.PASS and all(float(z[k])==float(o[k]) for k in ('cr','ci')),'C51/C52 source mismatch')
        t.update(cr=float(z['cr']),ci=float(z['ci']),key='C52:'+str(sid),parent_hash=C52_MAN)
        need(t['ci']>0 and t['alpha']>0 and sid not in roots and np.isfinite([t[k] for k in ('Mach','alpha','cr','ci')]).all(),'root validity');roots[sid]=t
    need(set(roots)==set(range(4000)) and Counter(t['branch'] for t in roots.values())=={'A':2000,'B':2000},'roots')
    raw=rows(geom/'FROZEN/PRIMARY.csv'); targets=[dict(**coord(z),key='P2:'+z['sample_id'],kind='primary') for z in raw];need(len(targets)==2000 and len({t['sample_id'] for t in targets})==2000 and Counter(t['branch'] for t in targets)=={'A':1000,'B':1000} and all(z['role']=='PRIMARY' for z in raw),'primary geometry')
    cases=[]
    for branch in ('A','B'):
        pool=[t for t in roots.values() if t['branch']==branch];mat=np.array([xy(s) for s in pool])
        for t in (t for t in targets if t['branch']==branch):
            d=mat-xy(t);norm=np.linalg.norm(d,axis=1); inds=sorted(range(len(pool)),key=lambda j:(float(norm[j]),pool[j]['sample_id']))[:12]; j0=inds[0];need(norm[j0]>0,'coincident parent')
            j1=min(inds[1:],key=lambda j:(float(np.dot(d[j0],d[j])/(norm[j0]*norm[j])),float(norm[j]),pool[j]['sample_id']));inds.remove(j1);inds.insert(1,j1)
            cases.append(dict(target=t,parent_ids=[pool[j]['sample_id'] for j in inds],nearest_distance=float(norm[j0]),region=region(t)))
    # Pick four distance quantiles per occupied region, then fill to 24 per branch deterministically by geometry hash.
    chosen=[]
    for branch in ('A','B'):
        bc=[c for c in cases if c['target']['branch']==branch]; sel=set()
        for rg in sorted({c['region'] for c in bc}):
            grp=sorted((c for c in bc if c['region']==rg),key=lambda c:(c['nearest_distance'],c['target']['sample_id']))
            for k in np.linspace(0,len(grp)-1,min(4,len(grp)),dtype=int):sel.add(grp[int(k)]['target']['sample_id'])
        remaining=sorted((c for c in bc if c['target']['sample_id'] not in sel),key=lambda c:hashlib.sha256(('P2_PILOT_V1:'+str(c['target']['sample_id'])).encode()).hexdigest())
        for c in remaining[:24-len(sel)]:sel.add(c['target']['sample_id'])
        need(len(sel)==24,'pilot selection');chosen+=sorted(sel)
    by={c['target']['sample_id']:c for c in cases}; plan=dict(status='P2_PRIMARY_PLAN_NO_TARGET_LABELS',geometry_sha256=GEOM,primary_sha256=sha(geom/'FROZEN/PRIMARY.csv'),source_bank_sha256=C52_MAN,source_spectrum_sha256=a['artifacts_sha256']['SPECTRUM.csv'],source_c51_sha256=C51_MAN,source_code=SOURCES,worker_sha256=sha(__file__),limits_continuation=v.LIM,limits_modal=c52.LIM,levels_modal=[list(x) for x in c52.LEVELS],roots=list(roots.values()),cases=cases,pilot_ids=chosen,parent_rule='12 closest in M,log(alpha); second selected for angular diversity; C51 fallback',target_labels_present=False,reserve_used=False)
    out.mkdir();(out/'chunks').mkdir();write(out/'PLAN.json',plan);write(out/'PLAN_SHA.json',{'plan_sha256':sha(out/'PLAN.json')});csvwrite(out/'PILOT_COORDINATES.csv',[dict(task=i,**by[sid]['target'],region=by[sid]['region'],nearest_distance=by[sid]['nearest_distance']) for i,sid in enumerate(chosen)],['task','sample_id','branch','Mach','alpha','key','kind','region','nearest_distance'])
    print('P2_PLAN_PASS',len(cases),'PILOT',len(chosen),sha(out/'PLAN.json'),flush=True);print('PILOT_REGIONS',dict(Counter((by[s]['target']['branch'],by[s]['region']) for s in chosen)),flush=True)
def getplan(out):
    ph=read(out/'PLAN_SHA.json')['plan_sha256'];verify(out/'PLAN.json',ph);p=read(out/'PLAN.json');need(p['worker_sha256']==sha(__file__) and p['source_code']==SOURCES and p['geometry_sha256']==GEOM,'plan provenance');return p,ph
def solve_case(case,parents):
    m,v,r,c51,c52=modules(); m.Y=np.linspace(0,12,301)
    t=case['target'];start=time.perf_counter();z,arr=c51.solve(v,r,m,t,parents);mode={};rec=None
    if z['status']==c51.PASS:
        fixed=dict(**t,cr=z['cr'],ci=z['ci']);prior={'C51_first':{'p':arr['p'],'q':arr['q']},'C51_second':{'p':arr['p_second'],'q':arr['q_second']}}
        rec,mode=c52.one(m,fixed,prior)
    status='P2_CERTIFIED' if rec is not None and rec['status']==c52.PASS else 'P2_MODAL_REVIEW' if rec is not None else 'P2_CONTINUATION_REVIEW'
    return dict(target=t,status=status,continuation=z,modal=rec,elapsed_s=time.perf_counter()-start),arr,mode

def worker(out,i):
    p,ph=getplan(out);need(0<=i<len(p['pilot_ids']),'task index'); sid=p['pilot_ids'][i];case=next(c for c in p['cases'] if c['target']['sample_id']==sid);roots={s['sample_id']:s for s in p['roots']};parents=[roots[j] for j in case['parent_ids']];dst=out/'chunks'/f'{i:03d}';need(not dst.exists(),'chunk exists');res,arr,mode=solve_case(case,parents)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{i:03d}_',dir=out/'chunks'));np.savez_compressed(tmp/'CONTINUATION.npz',y=np.linspace(0,12,301),**arr);np.savez_compressed(tmp/'MODE.npz',y=np.r_[-np.linspace(0,15,376)[:0:-1],np.linspace(0,15,376)],**mode)
    res.update(task=i,plan_sha256=ph,worker_sha256=sha(__file__),continuation_sha256=sha(tmp/'CONTINUATION.npz'),mode_sha256=sha(tmp/'MODE.npz'),environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,host=platform.node()));write(tmp/'RESULT.json',res);tmp.rename(dst);print('P2_CASE',i,sid,res['status'],res['elapsed_s'],flush=True)
def report(out):
    p,ph=getplan(out); by={c['target']['sample_id']:c for c in p['cases']};roots={s['key']:s for s in p['roots']};m,v,r,c51,c52=modules(); rr=[]; hashes={}; details=[]
    for i,sid in enumerate(p['pilot_ids']):
        d=out/'chunks'/f'{i:03d}';f=d/'RESULT.json';z=read(f);case=by[sid];need(z['task']==i and z['plan_sha256']==ph and z['worker_sha256']==sha(__file__) and z['target']==case['target'],'chunk identity');verify(d/'CONTINUATION.npz',z['continuation_sha256']);verify(d/'MODE.npz',z['mode_sha256']);s=z['continuation']; need(s['target']==z['target'],'continuation target')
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
        hashes[str(i)]=sha(f);rr.append(dict(task=i,**z['target'],region=case['region'],nearest_distance=case['nearest_distance'],status=z['status'],cr=s.get('cr',''),ci=s.get('ci',''),distinct_parents=s.get('distinct_parents',''),path_drift=s.get('path_drift',''),elapsed_s=z['elapsed_s']));details.append(z)
    csvwrite(out/'PILOT_SUMMARY.csv',rr,list(rr[0]));write(out/'PILOT_DIAGNOSTICS.json',details);counts=Counter((r['branch'],r['status']) for r in rr);man=dict(status='P2_PILOT_COMPLETE_REVIEW' if any(r['status']!='P2_CERTIFIED' for r in rr) else 'P2_PILOT_COMPLETE_ALL_CERTIFIED',n=48,counts={str(k):v for k,v in counts.items()},plan_sha256=ph,chunks=hashes,artifacts={n:sha(out/n) for n in ('PILOT_SUMMARY.csv','PILOT_DIAGNOSTICS.json','PILOT_COORDINATES.csv')},reserve_used=False,neural_inference=0);write(out/'PILOT_MANIFEST.json',man);print(json.dumps(man,indent=2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','worker','report']);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--stage',type=Path);ap.add_argument('--geom',type=Path);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.mode=='prepare':prepare(a.stage,a.geom,a.out)
    elif a.mode=='worker':worker(a.out,a.task)
    else:report(a.out)
