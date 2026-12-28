#!/usr/bin/env python3
"""P2 initialized shooting; all numerical outputs committed before reference scoring."""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
import platform
import sys
import tempfile
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'
HOME=RUNTIME/'_release/home_sources'
SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
REF_SHA='90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922'
HALF=np.linspace(0,15,376)
Y=np.linspace(-15,15,751)
MASTERS=(20261126,20261127,20261128)
BATCH=32
OLD='rng=np.random.default_rng(np.random.SeedSequence([RANDOM_MASTER,int(sid)])); seed=complex(rng.uniform(-.3,1.3),rng.uniform(1e-4,.4))'
NEW='seed=EXTERNAL_SEED'


def need(ok,message):
    if not bool(ok):raise RuntimeError('P2_SHOOT_STOP: '+str(message))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def verify(path,h):need(Path(path).is_file() and sha(path)==h,'SHA '+str(path))
def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write('\n')


def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def csvwrite(path,rr,fields=None):
    if fields is None:
        need(bool(rr),'empty CSV without headers');fields=list(rr[0])
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)


def imp(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def bundle():
    for line in (HERE/'BUNDLE.sha256').read_text().splitlines():
        h,n=line.split('  ',1);verify(HERE/n,h)
    return sha(HERE/'BUNDLE.sha256')


def logical_key(r):return '|'.join(str(r[k]) for k in ('model','method','seed','sample_id'))
def numerical_key(r):return tuple(r[k] for k in ('branch','sample_id','Mach','alpha','seed_cr','seed_ci'))
def region(M,a):return ('M0' if M<1 else 'M1' if M<1.4 else 'M2')+('_LOW' if a<=.1 else '_HIGH')


def random_seed(master,sid,logarithmic=False):
    rng=np.random.default_rng(np.random.SeedSequence([master,int(sid)]))
    cr=rng.uniform(-.3,1.3)
    ci=float(np.exp(rng.uniform(np.log(1e-4),np.log(.4)))) if logarithmic else rng.uniform(1e-4,.4)
    return float(cr),float(ci)


def initialization_rows(neural,baseline,query):
    result=[]
    for x in neural:
        need(x['method']=='PINN_SEEDED' and x['inference_status']=='PREDICTED','neural initialization status')
        result.append(dict(model=x['model'],method='PINN_SEEDED',branch=x['branch'],seed=int(x['seed']),sample_id=int(x['sample_id']),Mach=float(x['Mach']),alpha=float(x['alpha']),seed_cr=float(x['seed_cr']),seed_ci=float(x['seed_ci'])))
    need(len(result)==9000,'neural initialization count')
    for x in baseline:
        need(x['method'] in ('NEAREST','IDW'),'baseline method')
        result.append(dict(model=x['model'],method=x['method'],branch=x['branch'],seed=0,sample_id=int(x['sample_id']),Mach=float(x['Mach']),alpha=float(x['alpha']),seed_cr=float(x['cr_pred']),seed_ci=float(x['ci_pred'])))
    need(len(result)==15000,'deterministic initialization count')
    for method,logarithmic in [('RANDOM',False),('RANDOM_LOGUNIFORM_V1',True)]:
        for master in MASTERS:
            for x in query:
                cr,ci=random_seed(master,x['sample_id'],logarithmic)
                result.append(dict(model=x['branch']+'_COMMON',method=method,branch=x['branch'],seed=master,sample_id=x['sample_id'],Mach=x['Mach'],alpha=x['alpha'],seed_cr=cr,seed_ci=ci))
    result.sort(key=lambda r:(r['branch'],r['method'],r['model'],r['seed'],r['sample_id']))
    need(len(result)==27000 and len({logical_key(r) for r in result})==27000,'logical coverage')
    targets={x['sample_id']:x for x in query}
    for x in result:
        need(x['branch']==targets[x['sample_id']]['branch'] and all(x[k]==targets[x['sample_id']][k] for k in ('Mach','alpha')),'target geometry')
        need(all(math.isfinite(x[k]) for k in ('seed_cr','seed_ci')) and x['seed_ci']>0,'finite positive initialization')
    need(Counter(r['method'] for r in result)==dict(PINN_SEEDED=9000,NEAREST=3000,IDW=3000,RANDOM=6000,RANDOM_LOGUNIFORM_V1=6000),'method counts')
    return result


def task_plan(logical):
    representatives=[];by_numeric={};aliases=defaultdict(list)
    for r in logical:
        key=numerical_key(r)
        if key not in by_numeric:
            by_numeric[key]=len(representatives);representatives.append(r)
        aliases[by_numeric[key]].append(logical_key(r))
    pilot=set();groups=defaultdict(list)
    for r in logical:groups[(r['model'],r['method'],r['seed'])].append(r)
    need(len(groups)==27,'logical group count')
    for group in groups.values():
        for low in (True,False):
            pool=[r for r in group if (r['alpha']<=.1)==low]
            need(bool(pool),'pilot geometry pool')
            pool.sort(key=lambda r:(r['Mach'],r['alpha'],r['sample_id']))
            pilot.add(by_numeric[numerical_key(pool[len(pool)//2])])
    order=sorted(pilot)+[i for i in range(len(representatives)) if i not in pilot]
    remap={old:new for new,old in enumerate(order)}
    physical=[representatives[i] for i in order]
    aliasmap={str(remap[i]):v for i,v in aliases.items()}
    pilot_n=len(pilot)
    tasks=[list(range(i,min(i+BATCH,pilot_n))) for i in range(0,pilot_n,BATCH)]
    pilot_tasks=len(tasks)
    tasks.extend(list(range(i,min(i+BATCH,len(physical)))) for i in range(pilot_n,len(physical),BATCH))
    need([i for g in tasks for i in g]==list(range(len(physical))) and len(tasks)<1000,'task mapping')
    return physical,aliasmap,tasks,pilot_tasks,pilot_n


def prepare(direct,stage,reference,out):
    need(not out.exists(),'output exists')
    bh=bundle();direct=direct.resolve();stage=stage.resolve();reference=reference.resolve()
    for name,h in read(HERE/'DIRECT_INPUT_BINDINGS.json').items():
        verify(direct/name,h)
        local=HERE/'inputs'/Path(name).name
        if local.is_file():verify(local,h)
    verify(stage/'_release/RELEASE.sha256',SEAL)
    sealed={n:h for h,n in (line.split('  ',1) for line in (stage/'_release/RELEASE.sha256').read_text().splitlines())}
    sources=read(HERE/'SOURCE_BINDINGS.json')
    for name,h in sources.items():
        need(sealed.get(name)==h,'source seal '+name);verify(stage/name,h);verify(RUNTIME/name,h)
    verify(reference/'MANIFEST.json',REF_SHA)
    rm=read(reference/'MANIFEST.json')
    need(rm['status']=='P2_PRIMARY_ALL_CERTIFIED' and rm['n_certified']==2000 and not rm['reserve_used'],'reference metadata')
    # Metadata and hash only: no reference eigenvalues, modes or direct scores read.
    q=[dict(sample_id=int(r['sample_id']),branch=r['branch'],Mach=float(r['Mach']),alpha=float(r['alpha'])) for r in rows(HERE/'inputs/QUERY_COORDINATES.csv')]
    need(len(q)==2000 and len({r['sample_id'] for r in q})==2000,'query count')
    need(Counter(r['branch'] for r in q)=={'A':1000,'B':1000},'branch count')
    logical=initialization_rows(rows(HERE/'inputs/NEURAL_INITIALIZATIONS.csv'),rows(HERE/'inputs/INITIALIZATIONS.csv'),q)
    physical,aliases,tasks,pilot_tasks,pilot_n=task_plan(logical)
    out.mkdir();(out/'chunks').mkdir();(out/'logs').mkdir()
    csvwrite(out/'INITIALIZATIONS.csv',logical)
    csvwrite(out/'QUERY_COORDINATES.csv',q)
    plan=dict(status='P2_SHOOTING_INITIALIZATIONS_FROZEN',logical_count=27000,physical_count=len(physical),exact_aliases=27000-len(physical),physical=physical,aliases=aliases,tasks=tasks,pilot_tasks=list(range(pilot_tasks)),pilot_physical_count=pilot_n,full_task_range=[pilot_tasks,len(tasks)-1],source_code=sources,bundle_sha256=bh,worker_sha256=sha(__file__),original_p1_driver_sha256=sha(HERE/'original_p1_driver.py'),metric_kernel_sha256=sha(HERE/'metric_kernel.py'),protocol_sha256=sha(HERE/'PROTOCOL.json'),stage=str(stage),direct=str(direct),reference=str(reference),reference_manifest_sha256=REF_SHA,reference_artifacts=rm['artifacts'],release_sha256=SEAL,inputs={n:sha(out/n) for n in ('INITIALIZATIONS.csv','QUERY_COORDINATES.csv')},random_environment=dict(numpy=np.__version__,python=platform.python_version()),reference_labels_in_worker_inputs=False,reserve_used=False,model_inference=0,training_updates=0)
    write(out/'PLAN.json',plan);write(out/'PLAN_SHA.json',dict(sha256=sha(out/'PLAN.json')))
    counts=dict(logical=27000,physical=len(physical),exact_aliases=27000-len(physical),tasks=len(tasks),pilot_tasks=pilot_tasks,pilot_physical=pilot_n)
    write(out/'COUNTS.json',counts)
    print('P2_SHOOTING_PREPARE_PASS',json.dumps(counts,sort_keys=True),sha(out/'PLAN.json'),flush=True)


def getplan(out):
    ph=read(out/'PLAN_SHA.json')['sha256'];verify(out/'PLAN.json',ph);p=read(out/'PLAN.json')
    need(p['worker_sha256']==sha(__file__) and p['bundle_sha256']==bundle(),'runtime changed')
    need(p['protocol_sha256']==sha(HERE/'PROTOCOL.json') and p['original_p1_driver_sha256']==sha(HERE/'original_p1_driver.py') and p['metric_kernel_sha256']==sha(HERE/'metric_kernel.py'),'source commitments')
    need(not p['reference_labels_in_worker_inputs'] and p['model_inference']==p['training_updates']==0 and not p['reserve_used'],'plan scope')
    for n,h in p['inputs'].items():verify(out/n,h)
    return p,ph


def runtime():
    import code
    code.__path__=[str(RUNTIME/'code')]
    os.chdir(RUNTIME)
    sys.path.insert(0,str(RUNTIME));sys.path.insert(0,str(RUNTIME/'code/src'))
    import scipy,pandas
    original=imp(HERE/'original_p1_driver.py','p2_original_p1_driver')
    k=imp(RUNTIME/'code/scripts/analysis/c31_final_ab_benchmark_fix1.py','p2_p1_numerical_kernel')
    src=textwrap.dedent(inspect.getsource(k.one));need(src.count(OLD)==1,'external seed patch occurrence')
    changed=src.replace(OLD,NEW,1);need(changed.replace(NEW,OLD,1)==src,'external seed patch scope')
    exec(compile(changed,str(k.__file__)+'::external_seed','exec'),k.__dict__)
    cert=imp(HOME/'c53_shooting_certification_v1.py','p2_original_p1_cert')
    modules=[]
    for n in ('c48_pressure_matching_pilot_v2.py','c49_continuation_pilot_v1.py','c49_continuation_repair_v2.py'):
        verify(HOME/n,cert.SOURCES[n]);modules.append(imp(HOME/n,'p2_shoot_'+n[:-3]))
    modules[0].Y=cert.Y.copy()
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize
    ss=k.settings();k.grid_selftest(canonicalize,ss[6])
    h=imp(RUNTIME/'code/scripts/analysis/c31_harmonized_metrics_fix1.py','p2_shoot_fd4')
    c54=imp(HOME/'c54_final_scoring_v2.py','p2_shoot_c54')
    metrics=imp(HERE/'metric_kernel.py','p2_shoot_metrics')
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pandas.__version__,host=platform.node(),cpu=cpu())
    return SimpleNamespace(original=original,k=k,ss=ss,cert=cert,modules=modules,h=h,c54=c54,metrics=metrics,environment=env)


def cpu():
    path=Path('/proc/cpuinfo')
    if path.is_file():
        return next((x.split(':',1)[1].strip() for x in path.read_text().splitlines() if x.startswith('model name')),platform.processor())
    return platform.processor()


def case(ctx,r):
    return ctx.original.case(r,np,ctx.k,ctx.ss,ctx.cert,ctx.modules)


def worker(out,task):
    out=out.resolve();p,ph=getplan(out)
    need(0<=task<len(p['tasks']),'task ID')
    if task not in p['pilot_tasks']:
        gate=read(out/'PILOT_GATE.json');need(gate['plan_sha256']==ph and gate['status']=='P2_SHOOTING_PILOT_EXECUTION_PASS','pilot gate')
    dest=out/'chunks'/f'{task:04d}';need(not dest.exists(),'chunk exists')
    ctx=runtime();records=[];arrays={'y':HALF}
    for j,index in enumerate(p['tasks'][task]):
        r=p['physical'][index]
        row,c,raw,extra=case(ctx,r)
        records.append(dict(physical_id=index,input=r,shoot=row,cert=c))
        arrays[f'r{j}_raw']=raw
        arrays.update({f'r{j}_{n}':v for n,v in extra.items()})
        print('P2_SHOOT_CASE',index,r['model'],r['method'],r['seed'],r['sample_id'],row['status'],c['status'],flush=True)
    temp=Path(tempfile.mkdtemp(prefix=f'.{task:04d}_',dir=out/'chunks'))
    np.savez_compressed(temp/'MODES.npz',**arrays)
    write(temp/'RESULT.json',dict(task=task,plan_sha256=ph,worker_sha256=sha(__file__),mode_sha256=sha(temp/'MODES.npz'),environment=ctx.environment,results=records,reference_labels_read=False,training_updates=0,model_inference=0))
    validate(out,p,ph,task,folder=temp)
    temp.rename(dest)
    print('P2_SHOOT_TASK_COMPLETE',task,len(records),flush=True)


def validate(out,p,ph,task,folder=None):
    d=folder if folder is not None else out/'chunks'/f'{task:04d}';z=read(d/'RESULT.json')
    need(z['task']==task and z['plan_sha256']==ph and z['worker_sha256']==sha(__file__),'chunk identity')
    need(z['reference_labels_read'] is False and z['model_inference']==z['training_updates']==0,'worker scope')
    need([r['physical_id'] for r in z['results']]==p['tasks'][task],'chunk coverage')
    verify(d/'MODES.npz',z['mode_sha256'])
    with np.load(d/'MODES.npz',allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    need(np.array_equal(data['y'],HALF),'half grid');keys={'y'}
    for j,r in enumerate(z['results']):
        index=r['physical_id'];x=r['input'];v=r['shoot'];c=r['cert']
        need(x==p['physical'][index],'frozen initialization identity')
        need(v['seed_cr']==x['seed_cr'] and v['seed_ci']==x['seed_ci'],'effective seed identity')
        need(all(v[k]==x[k] for k in ('sample_id','branch','Mach','alpha')),'shoot target')
        raw=data[f'r{j}_raw'];keys.add(f'r{j}_raw')
        need(raw.shape==(376,) and bool(np.isfinite(raw).all())==v['modal_available'],'raw availability')
        need(not(c['original_certified'] and c['refined_certified']),'exclusive certificate flags')
        need(all(c['target'][k]==x[k] for k in ('sample_id','branch','Mach','alpha')),'certificate target')
        need(c['target']['root_accepted']==v['root_accepted'] and c['target']['modal_available']==v['modal_available'],'certificate invocation')
        if v['root_accepted']:need(v['cr_pred'] is not None and v['ci_pred'] is not None and math.isfinite(v['cr_pred']) and v['ci_pred']>0,'accepted root')
        ok=c['original_certified'] or c['refined_certified']
        if ok:
            need(c['status']==('ORIGINAL_CERTIFIED' if c['original_certified'] else 'REFINED_CERTIFIED'),'certificate status')
            for n in ('p','q'):
                key=f'r{j}_{n}';keys.add(key);need(data[key].shape==(376,) and np.isfinite(data[key]).all(),'certified mode')
            need(abs(data[f'r{j}_p'][25]-1)<=1e-12,'mode gauge')
        if c['refined_certified']:need(math.isfinite(c['refined_cr']) and c['refined_ci']>0,'refined root')
        for n in ('total_s','shoot_s','mode_s','independent_s'):
            need(v[n] is not None and math.isfinite(v[n]) and v[n]>=0,'recorded duration')
        for n in ('certification_s','refinement_extra_s'):
            need(c[n] is not None and math.isfinite(c[n]) and c[n]>=0,'certificate duration')
    need(set(data)==keys,'array inventory')
    return z


def pilot_check(out):
    out=out.resolve();p,ph=getplan(out);need(not (out/'PILOT_GATE.json').exists(),'pilot gate exists')
    hashes={};count=0;statuses=Counter()
    for i in p['pilot_tasks']:
        z=validate(out,p,ph,i);hashes[str(i)]=sha(out/'chunks'/f'{i:04d}'/'RESULT.json');count+=len(z['results'])
        statuses.update(r['cert']['status'] for r in z['results'])
    need(count==p['pilot_physical_count'],'pilot output count')
    write(out/'PILOT_GATE.json',dict(status='P2_SHOOTING_PILOT_EXECUTION_PASS',plan_sha256=ph,chunks=hashes,n_physical=count,certification_counts=dict(statuses),success_rate_gate=False,reference_labels_read=False))
    print('P2_SHOOTING_PILOT_EXECUTION_PASS',count,dict(statuses),flush=True)


def full(v,b,derivative=False):
    sign=-1 if b=='A' else 1
    if derivative:sign=-sign
    return np.r_[sign*v[:0:-1],v]


def result_metrics(ctx,c,p,q,ref,alpha):
    v=ctx.metrics.score_one(c,p,q,ref,alpha,(ctx.h,ctx.c54))
    # Here q is a reconstructed ODE derivative, never a neural AD derivative.
    return {('storedq_'+k[3:] if k.startswith('ad_') else k):x for k,x in v.items()}


def aggregate(rr,keys):
    groups=defaultdict(list)
    for r in rr:groups[tuple(r[k] for k in keys)].append(r)
    output=[]
    for key,g in sorted(groups.items()):
        x=dict(zip(keys,key));x['n']=len(g)
        for n in ('spectral','spectral_pipeline_pass','joint','strict_joint','permissive_joint','common241_joint','storedq_joint'):
            x[n+'_pass']=sum(bool(r[n]) for r in g);x[n+'_rate']=x[n+'_pass']/len(g)
        output.append(x)
    return output


def report(out):
    out=out.resolve();p,ph=getplan(out);need(not (out/'FINAL').exists(),'final exists')
    gate=read(out/'PILOT_GATE.json');need(gate['plan_sha256']==ph,'pilot plan')
    hashes={}
    for i in range(len(p['tasks'])):
        z=validate(out,p,ph,i)
        hashes[str(i)]=dict(result_sha256=sha(out/'chunks'/f'{i:04d}'/'RESULT.json'),mode_sha256=z['mode_sha256'])
        if i in p['pilot_tasks']:need(hashes[str(i)]['result_sha256']==gate['chunks'][str(i)],'pilot reuse identity')
        if (i+1)%100==0:print('P2_SHOOT_VERIFIED',i+1,'/',len(p['tasks']),flush=True)
    frozen=dict(status='ALL_SHOOTING_OUTPUTS_SEALED_BEFORE_SCORING',plan_sha256=ph,worker_sha256=sha(__file__),logical_count=27000,physical_count=p['physical_count'],initializations_sha256=sha(out/'INITIALIZATIONS.csv'),chunks=hashes)
    if (out/'NUMERICAL_FREEZE.json').exists():need(read(out/'NUMERICAL_FREEZE.json')==frozen,'numerical freeze changed')
    else:write(out/'NUMERICAL_FREEZE.json',frozen)
    print('P2_SHOOT_NUMERICAL_FREEZE_PASS',p['physical_count'],flush=True)
    reference=Path(p['reference']);verify(reference/'MANIFEST.json',REF_SHA)
    rm=read(reference/'MANIFEST.json');need(rm['artifacts']==p['reference_artifacts'],'reference artifacts')
    for n,h in rm['artifacts'].items():verify(reference/n,h)
    spectra={int(x['sample_id']):x for x in rows(reference/'SPECTRUM_CERTIFIED.csv')};refs={}
    for b in 'AB':
        with np.load(reference/f'MODES_{b}_1000.npz',allow_pickle=False) as z:
            need(np.allclose(z['y'],Y,rtol=0,atol=1e-12),'reference grid')
            pp=z['p_real']+1j*z['p_imag'];qq=z['q_real']+1j*z['q_imag'];ids=z['sample_id']
        need(pp.shape==qq.shape==(1000,751),'reference shape')
        for j,sid in enumerate(ids):
            x=spectra[int(sid)];need(x['branch']==b,'reference branch')
            refs[int(sid)]=(float(x['cr']),float(x['ci']),pp[j],qq[j])
    need(len(refs)==2000,'reference count')
    logical=rows(out/'INITIALIZATIONS.csv')
    by_key={logical_key(x):dict(model=x['model'],method=x['method'],branch=x['branch'],seed=int(x['seed']),sample_id=int(x['sample_id']),Mach=float(x['Mach']),alpha=float(x['alpha']),seed_cr=float(x['seed_cr']),seed_ci=float(x['seed_ci'])) for x in logical}
    need(len(by_key)==27000,'logical rows')
    ctx=runtime();primary=[];pipelines=[];diagnostics=[];alias_rows=[]
    temp=Path(tempfile.mkdtemp(prefix='.FINAL_',dir=out))
    with (temp/'NUMERICAL_DIAGNOSTICS.jsonl').open('x') as log:
        for i in range(len(p['tasks'])):
            folder=out/'chunks'/f'{i:04d}';z=read(folder/'RESULT.json')
            with np.load(folder/'MODES.npz',allow_pickle=False) as archive:data={k:archive[k] for k in archive.files}
            for j,item in enumerate(z['results']):
                index=item['physical_id'];r=item['input'];v=item['shoot'];c=item['cert'];b=r['branch'];sid=r['sample_id'];ref=refs[sid]
                need(spectra[sid]['branch']==b and all(float(spectra[sid][k])==r[k] for k in ('Mach','alpha')),'reference geometry pairing')
                root=bool(v['root_accepted']);available=root and bool(v['modal_available'])
                raw=full(data[f'r{j}_raw'],b) if available else np.full(Y.shape,np.nan+1j*np.nan)
                initial_c=complex(v['cr_pred'],v['ci_pred']) if root else complex(np.nan,np.nan)
                missing=np.full(Y.shape,np.nan+1j*np.nan)
                original=result_metrics(ctx,initial_c,raw,missing,ref,r['alpha'])
                oc,rc=c['original_certified'],c['refined_certified'];ok=oc or rc
                certified=dict(original)
                for k in list(certified):
                    if k.endswith('_joint') or k=='joint':certified[k]=bool(certified[k] and oc)
                accepted_c=complex(c['refined_cr'],c['refined_ci']) if rc else initial_c if oc else complex(np.nan,np.nan)
                cp=full(data[f'r{j}_p'],b) if ok else missing
                cq=full(data[f'r{j}_q'],b,True) if ok else missing
                augmented=result_metrics(ctx,accepted_c,cp,cq,ref,r['alpha'])
                total_original=v['total_s'];total_cert=total_original+c['certification_s'];total_aug=total_cert+c['refinement_extra_s']
                phase_metrics=[('original',original,total_original,root),('original_certified',certified,total_cert,oc),('augmented',augmented,total_aug,ok)]
                diag=dict(physical_id=index,representative=r,shoot=v,cert=c,task=i,environment=z['environment'])
                log.write(json.dumps(ctx.original.clean(diag),sort_keys=True,allow_nan=False)+'\n')
                diagnostics.append(dict(physical_id=index,model=r['model'],method=r['method'],branch=b,seed=r['seed'],sample_id=sid,raw_root_accepted=root,raw_modal_available=available,cert_status=c['status'],original_certified=oc,refined_certified=rc,numerical_pipeline_s=total_aug,raw_s=total_original,certification_s=c['certification_s'],refinement_extra_s=c['refinement_extra_s'],cpu=z['environment']['cpu'],task=i))
                aliases=p['aliases'][str(index)]
                for number,key in enumerate(aliases):
                    logical_r=by_key[key];need(numerical_key(logical_r)==numerical_key(r),'exact numerical alias')
                    alias_rows.append(dict(**logical_r,physical_id=index,representative_key=logical_key(r),shared_result=len(aliases)>1))
                    common=dict(**logical_r,physical_id=index,shared_numerical_result=len(aliases)>1,region=region(r['Mach'],r['alpha']),raw_root_accepted=root,raw_modal_available=available,cert_status=c['status'])
                    for phase,metrics,duration,cert_root in phase_metrics:
                        current=dict(common,pipeline=phase,spectral_pipeline_pass=bool(metrics['spectral'] and (oc if phase=='original_certified' else True)),numerically_certified=bool(cert_root) if phase!='original' else False,numerical_pipeline_s=duration,**metrics)
                        pipelines.append({k:current[k] for k in ('model','method','branch','seed','sample_id','Mach','alpha','physical_id','shared_numerical_result','pipeline','raw_root_accepted','raw_modal_available','numerically_certified','cert_status','cr_pred','ci_pred','spectral','spectral_pipeline_pass','joint','native_p_rel','native_q_overlap','native_q_rel','common241_joint','storedq_joint','strict_joint','permissive_joint','numerical_pipeline_s')})
                        if phase=='augmented':primary.append(current)
            if (i+1)%100==0:print('P2_SHOOT_SCORED_TASKS',i+1,flush=True)
    need(len(primary)==len(alias_rows)==27000 and len(pipelines)==81000 and len(diagnostics)==p['physical_count'],'final coverage')
    need(len({logical_key(x) for x in primary})==27000 and all(not x['joint'] or x['spectral_pipeline_pass'] for x in primary),'logical identity/joint gate')
    per_seed=aggregate(primary,['model','method','seed'])
    need(len(per_seed)==27 and all(x['n']==1000 for x in per_seed),'group denominator')
    csvwrite(temp/'POINTWISE.csv',primary)
    csvwrite(temp/'PIPELINES.csv',pipelines)
    csvwrite(temp/'SUMMARY.csv',per_seed)
    csvwrite(temp/'POOLED.csv',aggregate(primary,['model','method']))
    csvwrite(temp/'REGIONS.csv',aggregate(primary,['model','method','seed','region']))
    csvwrite(temp/'PHYSICAL_ATTEMPTS.csv',diagnostics)
    csvwrite(temp/'ALIAS_MAP.csv',alias_rows)
    for i,h in hashes.items():verify(out/'chunks'/f'{int(i):04d}'/'RESULT.json',h['result_sha256'])
    artifacts={f.name:sha(f) for f in sorted(temp.iterdir())}
    write(temp/'MANIFEST.json',dict(status='P2_SHOOTING_SCORED_COMPLETE',logical_attempts=27000,physical_attempts=p['physical_count'],exact_aliases=p['exact_aliases'],pilot_physical_reused=p['pilot_physical_count'],primary_rows=27000,pipeline_rows=81000,n_primary_coordinates=2000,plan_sha256=ph,numerical_freeze_sha256=sha(out/'NUMERICAL_FREEZE.json'),reference_manifest_sha256=REF_SHA,worker_sha256=sha(__file__),protocol_sha256=p['protocol_sha256'],reference_labels_in_workers=False,primary_pipeline='augmented',primary_metric='Native FD4 against exact reference ODE derivative; common241 and stored-ODE-derivative controls separately',timing_scope='Numerical solver/modal/certification only; external initialization generation excluded. Exact aliases share one physical timing observation.',training_updates=0,model_inference=0,reserve_used=False,artifacts=artifacts))
    temp.rename(out/'FINAL')
    for r in per_seed:print('P2_SHOOT_RESULT',r['model'],r['method'],r['seed'],r['joint_pass'],'/ 1000',flush=True)
    print('P2_SHOOTING_SCORED_COMPLETE',sha(out/'FINAL/MANIFEST.json'),flush=True)


def selftest():
    bundle()
    ctx=runtime()
    log=imp(HOME/'c48_ab_random_loguniform_v1.py','p2_original_log_seed')
    uniform=imp(HOME/'c47_ab_random_shooting_3seeds_v1.py','p2_original_uniform_seed')
    for master in MASTERS:
        ids=[10000,10029,10501,10999,11200,11563,12199]
        expected=uniform.seed_values(master,np.array(ids))
        for sid,u in zip(ids,expected):
            cr,ci=random_seed(master,sid);need(complex(cr,ci)==u,'uniform RNG parity')
            cr2,ci2=random_seed(master,sid,True);need(complex(cr2,ci2)==log.init_seed(master,sid),'log RNG parity')
            need(cr==cr2 and abs((ci-1e-4)/(.4-1e-4)-np.log(ci2/1e-4)/np.log(.4/1e-4))<2e-15,'paired random quantile')
    query=[dict(sample_id=int(x['sample_id']),branch=x['branch'],Mach=float(x['Mach']),alpha=float(x['alpha'])) for x in rows(HERE/'inputs/QUERY_COORDINATES.csv')]
    rr=initialization_rows(rows(HERE/'inputs/NEURAL_INITIALIZATIONS.csv'),rows(HERE/'inputs/INITIALIZATIONS.csv'),query)
    physical,aliases,tasks,pt,pn=task_plan(rr)
    need(sum(len(v) for v in aliases.values())==27000 and len(physical)+27000-len(physical)==27000,'alias population')
    pilot_keys={numerical_key(x) for x in physical[:pn]}
    selected=[r for r in rr if numerical_key(r) in pilot_keys]
    need(len({(r['model'],r['method'],r['seed']) for r in selected})==27,'pilot group coverage')
    p=np.exp(-.1*Y**2+.2j*Y);q=(-.2*Y+.2j)*p
    x=result_metrics(ctx,.5+.1j,(2-3j)*p,(2-3j)*q,(.5,.1,p,q),.5)
    need(x['joint'] and x['storedq_joint'] and x['common241_joint'] and x['storedq_q_rel']<1e-13,'analytic scoring')
    invalid=np.full(Y.shape,np.nan+1j*np.nan)
    x=result_metrics(ctx,complex(np.nan,np.nan),invalid,invalid,(.5,.1,p,q),.5)
    need(not x['joint'] and not x['spectral'],'failed-attempt scoring')
    print('P2_SHOOTING_SELFTEST_PASS',json.dumps(dict(logical=len(rr),physical=len(physical),tasks=len(tasks),pilot_tasks=pt,pilot_physical=pn)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','worker','pilot-check','report','selftest']);ap.add_argument('--out',type=Path);ap.add_argument('--direct',type=Path);ap.add_argument('--stage',type=Path);ap.add_argument('--reference',type=Path);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.mode=='prepare':
        need(all(x is not None for x in (a.out,a.direct,a.stage,a.reference)),'prepare arguments');prepare(a.direct,a.stage,a.reference,a.out)
    elif a.mode=='selftest':selftest()
    else:
        need(a.out is not None,'output argument')
        {'worker':lambda:worker(a.out,a.task),'pilot-check':lambda:pilot_check(a.out),'report':lambda:report(a.out)}[a.mode]()
