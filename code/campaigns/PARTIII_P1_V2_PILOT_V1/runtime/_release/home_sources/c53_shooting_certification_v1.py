#!/usr/bin/env python3
"""Label-blind retrospective certification of frozen C47/C48 shooting outputs.
No test labels, no training, no new seed search. Never overwrite source outputs.
"""
import argparse, csv, hashlib, importlib.util, json, math, platform, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OUT=BASE/'C53_SHOOTING_CERTIFICATION_V1'
PROTOCOLS={
 'RANDOM':('2800d3d98094779eded32de761610958b5e24f2a48ebb30ae57bb2cc26fa3d77','634e2fbbe8e52e22af4c51e10497c86d3e2897ac3d60d55103925c2be0a4a1aa'),
 'PINN_SEEDED':('d17d68a1064cedc3adc89eff35e66b4fc9e5b8cdbb2650984331c25b826e80db','c4a62ef7d806f2fcd27a1c76dd733dbb2a543389039ef8a38c73bf7abc7a9c84'),
 'RANDOM_LOGUNIFORM_V1':('cf7b4f7647c4ca29afd658f258c6f74322cb42048e1eabaee75015c3d1dcd460','8f0ef3f5ac18d5a980dcbbebed09146e0259254d56a0863d2407599af82b51c2')}
SOURCES={
 'c48_pressure_matching_pilot_v2.py':'3b49c59e4ae196f99564cde8c97813863ac7bef7ed7720816f83b55ae3ee13eb',
 'c49_continuation_pilot_v1.py':'be50dbad1c90611d34e1856ca19b418e8d06cea6268811a3cec73b469b92234e',
 'c49_continuation_repair_v2.py':'f2aeac9fc66c787634babf35fb9f02374d9d824233c8cfcc99350e76f7505de1'}
LEVELS=[('D80',80.,.1,2.5e-14,1e-16,'DOP853',1.),('D40',40.,.1,2.5e-14,1e-16,'DOP853',1.),('R40',40.,.1,2.5e-14,1e-16,'RK45',1.)]
LIMITS=dict(match=1e-8,center=1e-8,robin=1e-5,p_rel=1e-3,q_rel=1e-3,small=1e-7,trust=1e-5,contour_drift=1e-7)
Y=np.linspace(0,15,376); BATCH=2
ROOT_COUNTS={('RANDOM','A'):536,('RANDOM','B'):506,('PINN_SEEDED','A'):5999,('PINN_SEEDED','B'):5969,('RANDOM_LOGUNIFORM_V1','A'):298,('RANDOM_LOGUNIFORM_V1','B'):445}
REQ={'sample_id','Mach','alpha','cr_pred','ci_pred','root_accepted','modal_available','raw_center_error','numeric_qc_pass','total_s'}

def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h): need(sha(p)==h,'SHA '+str(p))
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,sort_keys=True,allow_nan=False); f.write('\n')
def flag(x):
    s=str(x).strip().lower(); need(s in ('true','false','1','0'),'boolean '+repr(x)); return s in ('true','1')
def finite(x):
    try: v=float(x); return v if math.isfinite(v) else None
    except (ValueError,TypeError): return None
def load(name):
    f=Path.home()/name; verify(f,SOURCES[name]); s=importlib.util.spec_from_file_location(name[:-3],f); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def modules():
    m=load('c48_pressure_matching_pilot_v2.py'); v=load('c49_continuation_pilot_v1.py'); r=load('c49_continuation_repair_v2.py'); m.Y=Y.copy(); return m,v,r

def csvrows(p):
    with Path(p).open() as f:
        rd=csv.DictReader(f); need(REQ<=set(rd.fieldnames or []),('CSV schema',str(p),sorted(REQ-set(rd.fieldnames or [])),rd.fieldnames)); return list(rd)
def geom(d,b):
    with np.load(d/'inputs'/f'{b}.npz',allow_pickle=False) as z:
        ids=z['sample_id']; xy=z['xy']; y=z['y']; start=0 if b=='A' else 2000
        need(ids.shape==(2000,) and set(ids.tolist())==set(range(start,start+2000)) and xy.shape==(2000,2) and np.isfinite(xy).all() and np.all(xy[:,1]>0),'geometry'); need(np.allclose(y,Y,rtol=0,atol=1e-12) and y.shape==Y.shape,'grid'); return {int(i):tuple(map(float,x)) for i,x in zip(ids,xy)}

def source_chunk(d,entry,geometry,rawlim):
    f=d/'chunks'/entry['name']; verify(f/'MANIFEST.json',entry['manifest_sha256']); z=read(f/'MANIFEST.json')
    need(z['branch']==entry['branch'] and int(z[entry['seed_field']])==entry['seed'] and z['protocol_sha256']==entry['protocol_sha256'] and z['n']==50,'source identity')
    for n,h in z['artifacts_sha256'].items(): verify(f/n,h)
    need(set(z['artifacts_sha256'])=={'PREDICTIONS.csv','MODES.npz'},'artifact set')
    rr=csvrows(f/'PREDICTIONS.csv'); ids=[int(r['sample_id']) for r in rr]; need(len(ids)==len(set(ids))==50 and ids==list(map(int,z['sample_ids'])),'CSV IDs')
    with np.load(f/'MODES.npz',allow_pickle=False) as a:
        need(np.array_equal(a['sample_id'],ids) and a['y'].shape==Y.shape and np.allclose(a['y'],Y,rtol=0,atol=1e-12),'NPZ identity'); p=a['p_real']+1j*a['p_imag']; need(p.shape==(50,376),'mode shape')
    cases=[]
    for row in rr:
        i=int(row['sample_id']); M,a=float(row['Mach']),float(row['alpha']); need(np.allclose([M,a],geometry[i],rtol=0,atol=1e-12),'coordinate mismatch')
        root=flag(row['root_accepted']); modal=flag(row['modal_available']); qc=flag(row['numeric_qc_pass']); raw=finite(row['raw_center_error']); cr=finite(row['cr_pred']); ci=finite(row['ci_pred']); t=finite(row['total_s']); need(t is not None and t>=0,'historical runtime')
        parity=raw is not None and raw<=rawlim
        if 'raw_parity_pass' in row and row['raw_parity_pass'].strip(): need(flag(row['raw_parity_pass'])==parity,'historical parity rule mismatch')
        if modal: need(np.isfinite(p[len(cases)]).all() and np.linalg.norm(p[len(cases)])>0,'modal available but invalid')
        if root: need(cr is not None and ci is not None,'root flag but nonfinite')
        cases.append(dict(sample_id=i,branch=entry['branch'],Mach=M,alpha=a,cr=cr,ci=ci,root_accepted=root,modal_available=modal,historical_qc=qc,historical_parity=bool(parity),raw_center_error=raw,historical_total_s=t,historical_status=row.get('status','')))
    return cases,p

def make_plan():
    entries=[]; allgeom={}; counts=Counter(); seen=defaultdict(set); input_hashes={}; raw_limits={}
    for name,(ph,gh) in PROTOCOLS.items():
        d=BASE/name; verify(d/'PROTOCOL.json',ph); verify(d/'PILOT_GATE.json',gh); pro=read(d/'PROTOCOL.json'); gate=read(d/'PILOT_GATE.json'); need(gate['protocol_sha256']==ph,'gate protocol');
        for path,h in gate['pilot_manifest_sha256'].items(): verify(d/path,h)
        rawlim=float(pro['modal_qc']['raw_center_limit']); need(math.isfinite(rawlim) and rawlim>0,'raw limit'); raw_limits[name]=rawlim
        if name=='PINN_SEEDED': need(pro['reference_labels_used_for_initialization'] is False,'seed label flag')
        else: need(pro['reference_labels_read'] is False,'seed label flag')
        geos={}
        for b in ('A','B'):
            h=sha(d/'inputs'/f'{b}.npz'); input_hashes[f'{name}/{b}']=h; geos[b]=geom(d,b)
            if b in allgeom: need(geos[b]==allgeom[b],'geometry across methods')
            else: allgeom[b]=geos[b]
        fs=sorted((d/'chunks').glob('*/MANIFEST.json')); need(len(fs)==240,'source chunks '+name)
        for f in fs:
            z=read(f); b=z['branch']; sf='model_seed' if name=='PINN_SEEDED' else 'random_master'; s=int(z[sf]); e=dict(campaign=name,name=f.parent.name,branch=b,seed=s,seed_field=sf,manifest_sha256=sha(f),protocol_sha256=ph); need(b in ('A','B'),'branch')
            cases,_=source_chunk(d,e,geos[b],rawlim); e['sample_ids']=[r['sample_id'] for r in cases]
            for r in cases:
                k=(name,b,s); i=r['sample_id']; need(i not in seen[k],'duplicate attempt'); seen[k].add(i); counts[(name,b)]+=int(r['root_accepted'])
            entries.append(e)
    need(len(entries)==720 and len(seen)==18 and all(len(x)==2000 for x in seen.values()),'coverage'); need(dict(counts)==ROOT_COUNTS,('root count mismatch',dict(counts)))
    return dict(script_sha256=sha(__file__),sources=SOURCES,protocols={k:list(v) for k,v in PROTOCOLS.items()},input_hashes=input_hashes,raw_limits=raw_limits,levels=[list(x) for x in LEVELS],limits=LIMITS,batch=BATCH,entries=entries,reference_labels_read=False,root_counts={':'.join(k):v for k,v in ROOT_COUNTS.items()})
def prepare():
    need(Path.cwd().name=='Part_III' and not OUT.exists(),'output guard'); modules(); p=make_plan(); tmp=Path(tempfile.mkdtemp(prefix='.C53_',dir=BASE)); (tmp/'chunks').mkdir(); write(tmp/'PLAN.json',p); tmp.rename(OUT); print('C53_PREPARED 36000 ROOTS 13753 TASKS 360',sha(OUT/'PLAN.json'),flush=True)
def plan():
    p=read(OUT/'PLAN.json'); need(p['script_sha256']==sha(__file__) and p['sources']==SOURCES and p['protocols']=={k:list(v) for k,v in PROTOCOLS.items()} and p['limits']==LIMITS and p['levels']==[list(x) for x in LEVELS] and p['batch']==BATCH and len(p['entries'])==720 and p['reference_labels_read'] is False,'plan'); return p

def real_checks(m,t,c):
    xs={}; metrics={}; comparisons={}; b=t['branch']; M=t['Mach']; a=t['alpha']
    for lev in LEVELS:
        x=m.matching(M,a,c,b,lev,True); xs[lev[0]]=x
        metrics[lev[0]]={k:float(x[k]) for k in ('match','center','robin','kappa_real','boundary_amplitude')}
        need(all(math.isfinite(w) for w in metrics[lev[0]].values()),'nonfinite diagnostics'); need(all(x[k].shape==Y.shape and np.isfinite(x[k]).all() for k in ('p','q')),'mode shape'); need(abs(x['p'][25]-1)<=1e-12,'gauge')
    for k in ('D40','R40'): comparisons[k]=m.compare(xs[k],xs['D80'])
    ok=all(all(0<=x[k]<=LIMITS[k] for k in ('match','center','robin')) and x['kappa_real']>0 for x in metrics.values()) and all(all(math.isfinite(v) and 0<=v<=LIMITS[k] for k,v in x.items()) for x in comparisons.values())
    return bool(ok),xs['D80'],dict(metrics=metrics,comparisons=comparisons)
def old_error(m,x,p):
    return m.old_error({'p':x['p'][:301]},p[:301])
def reflect(b,x):
    p=x['p'].copy(); q=x['q'].copy()
    if b=='A': p[0]=0j
    else: q[0]=0j
    return p,q

def one(m,v,r,t,p):
    start=time.perf_counter(); result=dict(target=t,status='NO_HISTORICAL_ROOT',original_certified=False,refined_certified=False,certification_s=0.,refinement_extra_s=0.,errors={},diagnostics={}); arrays={}
    if not t['root_accepted']: return result,arrays
    def finish():
        result['certification_s']=time.perf_counter()-start-result['refinement_extra_s']; return result,arrays
    if not t['modal_available']:
        result['status']='NO_HISTORICAL_MODE'; return finish()
    if not t['historical_parity']:
        result['status']='HISTORICAL_PARITY_REJECT'; return finish()
    c=complex(t['cr'],t['ci']); b=t['branch']; M=t['Mach']; a=t['alpha']; xy=np.array([M,math.log(a)])
    if c.imag<=1e-12 or not np.isfinite(c): result['status']='INADMISSIBLE_ROOT'; return finish()
    # Correctors depend only on historical c, coordinates and required parity. Two contour/domain configurations.
    zs=[]; di=[]; original_det=v.det
    try:
        v.det=r.det if b=='A' else original_det
        for H,L in ((.06,40.),(.1,80.)):
            z,d=v.correct(xy,c,b,H,L,trust=LIMITS['trust']); zs.append(z); di.append(d)
        delta=max(abs(z-c) for z in zs); drift=abs(zs[0]-zs[1]); result['diagnostics']['contour']=dict(roots=[[z.real,z.imag] for z in zs],checks=di,max_correction=delta,drift=drift)
        need(drift<=LIMITS['contour_drift'] and delta<.999*LIMITS['trust'],'contour agreement/radius')
    except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
        result['status']='REVIEW_CONTOUR'; result['errors']['contour']=repr(e); return finish()
    finally: v.det=original_det
    try:
        ok,x,d=real_checks(m,t,c); e=old_error(m,x,p); result['diagnostics']['original']=dict(**d,old_p_rel=e if math.isfinite(e) else None,root_correction=delta)
        if ok and math.isfinite(e) and e<=LIMITS['p_rel'] and delta<=LIMITS['small']:
            result['status']='ORIGINAL_CERTIFIED'; result['original_certified']=True; arrays['p'],arrays['q']=reflect(b,x); return finish()
    except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as e: result['errors']['original']=repr(e)
    # The extra reconstruction is a separate pipeline; never substitute it into original metrics.
    st=time.perf_counter()
    try:
        z=zs[1]; ok,x,d=real_checks(m,t,z); e=old_error(m,x,p)
        x2=m.matching(M,a,zs[0],b,LEVELS[0],True); between=m.compare(x2,x)
        ok2=all(0<=x2[k]<=LIMITS[k] for k in ('match','center','robin')) and x2['kappa_real']>0 and all(math.isfinite(val) and val<=LIMITS[k] for k,val in between.items())
        result['diagnostics']['refined']=dict(**d,old_p_rel=e if math.isfinite(e) else None,between_contour_modes=between,second_real_checks={k:float(x2[k]) for k in ('match','center','robin','kappa_real')})
        if ok and ok2 and math.isfinite(e) and e<=LIMITS['p_rel']:
            result['status']='REFINED_CERTIFIED'; result['refined_certified']=True; result['refined_cr']=z.real; result['refined_ci']=z.imag; arrays['p'],arrays['q']=reflect(b,x)
        else: result['status']='REVIEW_REFINED'
    except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as e:
        result['status']='REVIEW_REFINED'; result['errors']['refined']=repr(e)
    result['refinement_extra_s']=time.perf_counter()-st
    return finish()

def cpu():
    for s in Path('/proc/cpuinfo').read_text().splitlines():
        if s.startswith('model name'): return s.split(':',1)[1].strip()
    return platform.processor() or 'unknown'
def chunk(i):
    p=plan(); ph=sha(OUT/'PLAN.json'); need(0<=i<360,'task'); dst=OUT/'chunks'/f'{i:04d}'; need(not dst.exists(),'chunk exists'); m,v,r=modules(); rr=[]; arrays={}; es=p['entries'][i*BATCH:(i+1)*BATCH]
    for e in es:
        d=BASE/e['campaign']; verify(d/'PROTOCOL.json',e['protocol_sha256']); verify(d/'inputs'/f"{e['branch']}.npz",p['input_hashes'][f"{e['campaign']}/{e['branch']}"])
        cases,old=source_chunk(d,e,geom(d,e['branch']),p['raw_limits'][e['campaign']]); need([t['sample_id'] for t in cases]==e['sample_ids'],'plan source IDs')
        for t,op in zip(cases,old):
            j=len(rr); x,a=one(m,v,r,t,op); x.update(campaign=e['campaign'],seed=e['seed'],source_chunk=e['name'],source_manifest_sha256=e['manifest_sha256'],mode_key=f'r{j:03d}' if a else None); rr.append(x); arrays.update({f'r{j:03d}_{k}':w for k,w in a.items()})
            if t['root_accepted']: print('C53_CASE',e['campaign'],e['seed'],t['sample_id'],x['status'],flush=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{i:04d}_',dir=OUT/'chunks')); np.savez_compressed(tmp/'MODES.npz',y=Y,**arrays); write(tmp/'RESULT.json',dict(task=i,plan_sha256=ph,mode_sha256=sha(tmp/'MODES.npz'),cpu_model=cpu(),node=platform.node(),results=rr)); tmp.rename(dst)

def status(final=False):
    p=plan(); ph=sha(OUT/'PLAN.json'); rr=[]; missing=[]; hashes={}; counts=Counter()
    for i in range(360):
        d=OUT/'chunks'/f'{i:04d}'; f=d/'RESULT.json'
        if not f.exists(): missing.append(i); continue
        z=read(f); need(z['task']==i and z['plan_sha256']==ph and len(z['results'])==100,'chunk identity'); verify(d/'MODES.npz',z['mode_sha256']); hashes[str(i)]=sha(f)
        es=p['entries'][i*BATCH:(i+1)*BATCH]; expected=[(e['campaign'],e['branch'],e['seed'],s,e['manifest_sha256']) for e in es for s in e['sample_ids']]
        actual=[(r['campaign'],r['target']['branch'],r['seed'],r['target']['sample_id'],r['source_manifest_sha256']) for r in z['results']]; need(actual==expected,'attempt identity')
        with np.load(d/'MODES.npz',allow_pickle=False) as a:
            need(np.array_equal(a['y'],Y),'grid'); keys={'y'}
            for j,r in enumerate(z['results']):
                t=r['target']; need(not (r['original_certified'] and r['refined_certified']),'exclusive flags'); need(r['original_certified']==(r['status']=='ORIGINAL_CERTIFIED') and r['refined_certified']==(r['status']=='REFINED_CERTIFIED'),'status flags')
                counts[(r['campaign'],t['branch'],r['status'])]+=1
                if r['original_certified'] or r['refined_certified']:
                    need(t['root_accepted'] and t['modal_available'] and t['historical_parity'],'historical gate'); k=f'r{j:03d}'; need(r['mode_key']==k,'mode key'); keys.update([k+'_p',k+'_q']); pp,qq=a[k+'_p'],a[k+'_q']; need(pp.shape==qq.shape==Y.shape and np.isfinite(pp).all() and np.isfinite(qq).all() and abs(pp[25]-1)<=1e-12,'mode array'); need((pp[0] if t['branch']=='A' else qq[0])==0j,'center projection')
                else: need(r['mode_key'] is None,'unexpected mode')
                need(all(math.isfinite(r[k]) and r[k]>=0 for k in ('certification_s','refinement_extra_s')),'timing')
                if final: rr.append(dict(**r,task=i,cpu_model=z['cpu_model']))
            need(set(a.files)==keys,'mode coverage')
    print('C53_CHUNKS',len(hashes),'EXPECTED 360 MISSING',missing); print('C53_COUNTS',dict(sorted(counts.items())))
    if final:
        need(not missing and len(rr)==36000,'incomplete'); need(p==make_plan(),'source changed'); need(not (OUT/'FINAL').exists(),'final exists'); tmp=Path(tempfile.mkdtemp(prefix='.FINAL_',dir=OUT));
        with (tmp/'RESULTS.jsonl').open('x') as f:
            for r in rr: f.write(json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
        with (tmp/'SUMMARY.csv').open('x') as f:
            fields=['campaign','branch','seed','sample_id','Mach','alpha','cr','ci','root_accepted','modal_available','historical_qc','historical_parity','historical_total_s','status','original_certified','refined_certified','refined_cr','refined_ci','certification_s','refinement_extra_s','task','mode_key','cpu_model','source_chunk','source_manifest_sha256']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader();
            for r in rr:
                row=dict(r['target'],**{k:v for k,v in r.items() if k!='target'}); w.writerow({k:row.get(k,'') for k in fields})
        write(tmp/'MANIFEST.json',dict(status='LABEL_BLIND_SHOOTING_CERTIFICATION_NOT_REFERENCE_SCORING',plan_sha256=ph,n_attempts=36000,chunks=hashes,counts={':'.join(k):v for k,v in sorted(counts.items())},artifacts_sha256={k:sha(tmp/k) for k in ('RESULTS.jsonl','SUMMARY.csv')},reference_labels_read=False)); tmp.rename(OUT/'FINAL'); print('C53_COMPLETE 36000',sha(OUT/'FINAL'/'MANIFEST.json'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','chunk','status','final']); ap.add_argument('--task',type=int); a=ap.parse_args(); {'prepare':prepare,'chunk':lambda:chunk(a.task),'status':status,'final':lambda:status(True)}[a.mode]()
