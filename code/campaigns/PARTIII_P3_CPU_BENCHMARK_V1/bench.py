#!/usr/bin/env python3
"""Frozen P3 CPU timings. Never changes P2 results, models or solver parameters."""
import argparse,csv,hashlib,importlib.util,json,math,os,platform,sys,tempfile,time
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
REPS=7;BATCH=4
CONTRACTS=('NATIVE751_FD4','NATIVE751_AD','COMMON241_AD')
CPU='Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz'
GRIDS={'NATIVE751_AD':np.linspace(-15,15,751),'NATIVE751_FD4':np.arange(-377,378,dtype=np.float64)*.04,'COMMON241_AD':np.linspace(-12,12,241)}


def need(ok,msg):
    if not bool(ok):raise RuntimeError('P3_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def verify(p,h):need(Path(p).is_file() and sha(p)==h,'SHA '+str(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,sort_keys=True,allow_nan=False);f.write('\n')
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rr,fields=None):
    fields=list(rr[0]) if fields is None else fields
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def imp(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def bundle():
    for line in (HERE/'BUNDLE.sha256').read_text().splitlines():
        h,n=line.split('  ',1);verify(HERE/n,h)
    return sha(HERE/'BUNDLE.sha256')
def cpu():return next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),platform.processor())
def region(r):return ('M0' if float(r['Mach'])<1 else 'M1' if float(r['Mach'])<1.4 else 'M2')+('_LOW' if float(r['alpha'])<=.1 else '_HIGH')
def logical(r):return '|'.join(str(r[k]) for k in ('model','method','seed','sample_id'))
def typed(r):return dict(model=r['model'],method=r['method'],branch=r['branch'],seed=int(r['seed']),sample_id=int(r['sample_id']),Mach=float(r['Mach']),alpha=float(r['alpha']),seed_cr=float(r['seed_cr']),seed_ci=float(r['seed_ci']))
def model_key(r):return r['model']+'|'+str(r['seed'])
def status(x):return bool(x['cert']['original_certified'] or x['cert']['refined_certified'])


def panel(query,n=32):
    selected=[];allocations=[]
    for branch in 'AB':
        groups=defaultdict(list)
        for x in query:
            if x['branch']==branch:groups[region(x)].append(x)
        alloc={k:min(2,len(g)) for k,g in groups.items()}
        while sum(alloc.values())<n:
            eligible=[k for k,g in groups.items() if alloc[k]<len(g)]
            k=max(eligible,key=lambda k:(n*len(groups[k])/1000-alloc[k],k));alloc[k]+=1
        for k,g in sorted(groups.items()):
            g=sorted(g,key=lambda r:(float(r['Mach']),float(r['alpha']),int(r['sample_id'])))
            indices=[math.floor((j+.5)*len(g)/alloc[k]) for j in range(alloc[k])]
            need(len(set(indices))==alloc[k],'panel ranks')
            selected.extend(dict(x,region=k) for j,x in enumerate(g) if j in indices)
            allocations.append(dict(branch=branch,region=k,population_n=len(g),panel_n=alloc[k]))
    need(len(selected)==2*n and len({x['sample_id'] for x in selected})==2*n,'panel coverage')
    return selected,allocations


def prepare(work,out):
    need(not out.exists(),'output exists');bh=bundle();bindings=read(HERE/'P2_BINDINGS.json')
    direct=work/'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218';shooting=work/'PARTIII_P2_SHOOTING_RUN_V1_20261219';stage=work/'Part_III_FINAL_STAGING_V1'
    for prefix,root in [('direct',direct),('shooting',shooting)]:
        for name in ['PLAN.json','NUMERICAL_FREEZE.json']:verify(root/name,bindings[prefix+'_'+name])
    verify(shooting/'FINAL/MANIFEST.json',bindings['shooting_FINAL_MANIFEST.json'])
    verify(HERE/'shooting/shoot.py',bindings['shooting_worker']);verify(HERE/'direct/predict.py',bindings['direct_worker'])
    dp=read(direct/'PLAN.json');sp=read(shooting/'PLAN.json');sf=read(shooting/'NUMERICAL_FREEZE.json');sm=read(shooting/'FINAL/MANIFEST.json')
    need(sm['status']=='P2_SHOOTING_SCORED_COMPLETE' and sm['logical_attempts']==27000,'P2 completion')
    verify(shooting/'FINAL/POINTWISE.csv',sm['artifacts']['POINTWISE.csv'])
    for name in ['TRAIN.csv','INITIALIZATIONS.csv','QUERY_COORDINATES.csv']:verify(direct/name,dp['inputs'][name])
    for name,h in sp['inputs'].items():verify(shooting/name,h)
    need(sp['reference_labels_in_worker_inputs'] is False,'P2 solver independence')
    need(sp['release_sha256']==dp['release_sha256'],'release identity')
    verify(stage/'_release/RELEASE.sha256',sp['release_sha256'])
    sealed={n:h for h,n in (line.split('  ',1) for line in (stage/'_release/RELEASE.sha256').read_text().splitlines())}
    for source in [sp['source_code'],dp['source_bindings']]:
        for n,h in source.items():need(sealed.get(n)==h,'sealed source');verify(stage/n,h);verify(HERE/'runtime'/n,h)
    for rec in dp['models']:verify(stage/rec['checkpoint'],rec['checkpoint_sha256'])
    q=[dict(sample_id=int(x['sample_id']),branch=x['branch'],Mach=float(x['Mach']),alpha=float(x['alpha'])) for x in rows(shooting/'QUERY_COORDINATES.csv')]
    chosen,allocation=panel(q);chosen_ids={x['sample_id'] for x in chosen}
    initial=[typed(x) for x in rows(shooting/'INITIALIZATIONS.csv')];need(len(initial)==27000,'initializations')
    lookup={logical(x):x for x in initial};selected=[x for x in initial if x['sample_id'] in chosen_ids];need(len(selected)==864,'logical panel')
    physical_lookup={k:int(i) for i,ls in sp['aliases'].items() for k in ls}
    old_for={i:physical_lookup[logical(x)] for i,x in enumerate(selected)}
    old_ids=sorted(set(old_for.values()));old_set=set(old_ids)
    # End-to-end timing includes the actual initializer. Identical numerical
    # seeds from different methods/models are therefore measured separately.
    by_id={i:[logical(x)] for i,x in enumerate(selected)}
    pilot_samples=set()
    for b in 'AB':
        for low in (True,False):
            g=[x for x in chosen if x['branch']==b and (x['alpha']<=.1)==low]
            pilot_samples.add(min(g,key=lambda x:(x['Mach']-.5)**2+(math.log(x['alpha'])-math.log(.05 if low else .5))**2)['sample_id'])
    pilot=[i for i,x in enumerate(selected) if x['sample_id'] in pilot_samples]
    order=pilot+[i for i in range(len(selected)) if i not in set(pilot)]
    tasks=[order[i:min(i+BATCH,len(pilot))] for i in range(0,len(pilot),BATCH)];npilot=len(tasks)
    tasks.extend(order[i:i+BATCH] for i in range(len(pilot),len(order),BATCH))
    need([i for g in tasks for i in g]==order and len(tasks)<1000,'shooting task mapping')
    initgroups=sorted({(x['model'],x['method'],x['seed']) for x in initial if x['method']!='PINN_SEEDED'})
    need(len(initgroups)==18 and len(dp['models'])==9,'benchmark groups')
    out.mkdir();(out/'logs').mkdir();(out/'expected').mkdir();(out/'direct').mkdir();(out/'init').mkdir();(out/'shooting').mkdir()
    for name,src in [('INITIALIZATIONS.csv',shooting/'INITIALIZATIONS.csv'),('QUERY_COORDINATES.csv',shooting/'QUERY_COORDINATES.csv'),('TRAIN.csv',direct/'TRAIN.csv')]:
        (out/name).write_bytes(src.read_bytes())
    csvwrite(out/'PANEL.csv',chosen);csvwrite(out/'PANEL_ALLOCATION.csv',allocation)
    archived={};arrays={};p2_task={i:t for t,g in enumerate(sp['tasks']) for i in g};source_hashes={}
    for oldtask in sorted({p2_task[i] for i in old_ids}):
        folder=shooting/'chunks'/f'{oldtask:04d}';h=sf['chunks'][str(oldtask)];verify(folder/'RESULT.json',h['result_sha256']);verify(folder/'MODES.npz',h['mode_sha256']);z=read(folder/'RESULT.json')
        source_hashes[str(oldtask)]=h
        with np.load(folder/'MODES.npz',allow_pickle=False) as a:data={k:a[k] for k in a.files}
        for j,x in enumerate(z['results']):
            i=x['physical_id']
            if i not in old_set:continue
            need(x['input']==sp['physical'][i],'P2 representative');archived[i]=x
            empty=np.full(376,np.nan+1j*np.nan)
            arrays[i]=(data[f'r{j}_raw'],data.get(f'r{j}_p',empty),data.get(f'r{j}_q',empty))
    old_archived,old_arrays=archived,arrays
    archived={i:dict(old_archived[old_for[i]],input=selected[i],p2_physical_id=old_for[i],p2_representative_input=old_archived[old_for[i]]['input']) for i in range(len(selected))}
    arrays={i:old_arrays[old_for[i]] for i in range(len(selected))}
    expected={}
    for t,ids in enumerate(tasks):
        data=dict(y=np.linspace(0,15,376),raw=np.stack([arrays[i][0] for i in ids]),p=np.stack([arrays[i][1] for i in ids]),q=np.stack([arrays[i][2] for i in ids]))
        f=out/'expected'/f'{t:04d}.npz';np.savez_compressed(f,**data);expected[str(t)]=sha(f)
    # Archived P2 solutions below are validation-only; never used as initial guesses.
    plan=dict(status='P3_PLAN_FROZEN',worker_sha256=sha(__file__),bundle_sha256=bh,protocol_sha256=sha(HERE/'PROTOCOL.json'),stage=str(stage),direct=str(direct),shooting=str(shooting),models=dp['models'],source_bindings=bindings,inputs={n:sha(out/n) for n in ['INITIALIZATIONS.csv','QUERY_COORDINATES.csv','TRAIN.csv','PANEL.csv','PANEL_ALLOCATION.csv']},shooting_tasks=tasks,pilot_tasks=list(range(npilot)),full_task_range=[npilot,len(tasks)-1],physical_ids=order,p2_unique_numerical_inputs=len(old_ids),logical_panel=[logical(x) for x in selected],aliases={str(i):by_id[i] for i in order},archived={str(i):archived[i] for i in order},expected_modes=expected,source_chunk_hashes=source_hashes,init_groups=[dict(model=m,method=method,seed=s) for m,method,s in initgroups],direct_chunks=read(direct/'NUMERICAL_FREEZE.json')['chunks'],repetitions=REPS,contracts=list(CONTRACTS),training_updates=0,new_reference_solves=0,panel_selected_by_geometry_only=True)
    write(out/'PLAN.json',plan);write(out/'PLAN_SHA.json',dict(sha256=sha(out/'PLAN.json')))
    counts=dict(direct_model_groups=9,direct_full_field_calls=9000*REPS*len(CONTRACTS),initialization_calls=27000*REPS,panel_logical=864,panel_physical=len(order),shooting_measured_calls=len(order)*REPS,shooting_untimed_warmups=len(tasks),shooting_tasks=len(tasks),pilot_tasks=npilot,pilot_physical=len(pilot))
    write(out/'COUNTS.json',counts);print('P3_PREPARE_PASS',json.dumps(counts,sort_keys=True),flush=True)


def plan(out):
    ph=read(out/'PLAN_SHA.json')['sha256'];verify(out/'PLAN.json',ph);p=read(out/'PLAN.json')
    need(p['worker_sha256']==sha(__file__) and p['bundle_sha256']==bundle(),'runtime changed')
    need(p['protocol_sha256']==sha(HERE/'PROTOCOL.json') and p['repetitions']==REPS,'protocol')
    for n,h in p['inputs'].items():verify(out/n,h)
    return p,ph


def context(neural=False,shooting=False):
    d=imp(HERE/'direct/predict.py','p3_frozen_direct');s=imp(HERE/'shooting/shoot.py','p3_frozen_shoot')
    d.RUNTIME=HERE/'runtime';s.RUNTIME=HERE/'runtime';s.HOME=s.RUNTIME/'_release/home_sources'
    rt=d.runtime() if neural else None
    sr=s.runtime() if shooting else None
    import scipy,pandas
    environment=dict(cpu=cpu(),host=platform.node(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pandas.__version__,affinity=sorted(os.sched_getaffinity(0)),thread_env={k:os.environ.get(k,'') for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']})
    need(environment['cpu']==CPU,'CPU type differs from canonical P2/P3 hardware: '+environment['cpu'])
    need(np.__version__=='1.24.4' and scipy.__version__=='1.11.4','numerical environment')
    need(all(v=='1' for v in environment['thread_env'].values()),'thread environment')
    if rt:
        environment.update(torch=rt[0].__version__,torch_threads=rt[0].get_num_threads(),torch_interop_threads=rt[0].get_num_interop_threads())
        need(rt[0].__version__.split('+')[0]=='2.1.1' and rt[0].get_num_threads()==rt[0].get_num_interop_threads()==1,'torch environment')
    h=imp(HERE/'runtime/code/scripts/analysis/c31_harmonized_metrics_fix1.py','p3_exact_fd4')
    return SimpleNamespace(d=d,s=s,rt=rt,sr=sr,h=h,environment=environment)


def training(out):
    result=defaultdict(lambda:[[],[]])
    for r in rows(out/'TRAIN.csv'):
        t=(int(r['anchor_id']),float(r['Mach']),float(r['alpha']),float(r['cr']),float(r['ci']))
        for e in (0,1):
            if r[f'local_{e}']=='True':result[r['model']][e].append(t)
    for m in result:
        for g in result[m]:g.sort()
    return result


def baseline_seed(r,train):
    b=r['branch'];M=r['Mach'];a=r['alpha'];e=int(b=='B' and a>.1);g=train[r['model']][e]
    dm,da=(1.9,1.997) if b=='A' else (1.493,.998)
    distances=[((M-t[1])/dm)**2+((a-t[2])/da)**2 for t in g]
    j=min(range(len(g)),key=lambda k:(distances[k],g[k][0]))
    if r['method']=='NEAREST' or distances[j]<1e-20:return complex(*g[j][3:5]),e
    w=[max(v,1e-18)**-2 for v in distances];sw=math.fsum(w)
    return complex(math.fsum(v*t[3] for v,t in zip(w,g))/sw,math.fsum(v*t[4] for v,t in zip(w,g))/sw),e


def neural_seed(models,r,rt):
    torch,audit,_,_=rt;e=int(r['branch']=='B' and r['alpha']>.1)
    with torch.no_grad():cr,ci=models[e].eigenvalue(audit.T([[r['Mach']]]),audit.T([[r['alpha']]]))
    return complex(cr.item(),ci.item()),e


def seed(r,train,models,ctx):
    if r['method']=='PINN_SEEDED':return neural_seed(models[model_key(r)],r,ctx.rt)
    if r['method'] in ('NEAREST','IDW'):return baseline_seed(r,train)
    cr,ci=ctx.s.random_seed(r['seed'],r['sample_id'],r['method']=='RANDOM_LOGUNIFORM_V1')
    return complex(cr,ci),-1


def full_query(models,r,variant,ctx):
    start=time.perf_counter_ns();c,e=neural_seed(models,r,ctx.rt);middle=time.perf_counter_ns()
    torch,audit,_,_=ctx.rt
    y=GRIDS[variant];dy=.1 if variant=='COMMON241_AD' else .04
    yy=audit.T(y[:,None]);M=torch.full_like(yy,r['Mach']);a=torch.full_like(yy,r['alpha'])
    if variant.endswith('_FD4'):
        with torch.no_grad():pr,pi=models[e].mode(M,a,yy)
        p=pr.detach().numpy().ravel()+1j*pi.detach().numpy().ravel();p=p/p[np.argmin(abs(y-1))]
        q=ctx.h.deriv(p,dy);p=p[2:-2];q=q[2:-2]
    else:
        yy.requires_grad_(True);pr,pi=models[e].mode(M,a,yy)
        qr=torch.autograd.grad(pr.sum(),yy,retain_graph=True)[0];qi=torch.autograd.grad(pi.sum(),yy)[0]
        p=pr.detach().numpy().ravel()+1j*pi.detach().numpy().ravel();q=qr.detach().numpy().ravel()+1j*qi.detach().numpy().ravel();g=p[np.argmin(abs(y-1))];p=p/g;q=q/g
    end=time.perf_counter_ns()
    return c,p,q,e,(middle-start)*1e-9,(end-middle)*1e-9,(end-start)*1e-9


def load(rec,p,ctx):
    start=time.perf_counter();models=ctx.d.load_models(rec,Path(p['stage']),ctx.rt);elapsed=time.perf_counter()-start
    return models,elapsed,ctx.d.state_digest(models)


def direct_snapshot(p,task):
    folder=Path(p['direct'])/'chunks'/f'{task:03d}';h=p['direct_chunks'][str(task)]
    verify(folder/'RESULT.json',h['result_sha256']);verify(folder/'PREDICTIONS.npz',h['predictions_sha256'])
    with np.load(folder/'PREDICTIONS.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
    return data


def compare_direct(c,u,q,e,variant,r,snapshot,j):
    need(abs(c-complex(snapshot['cr'][j],snapshot['ci'][j]))<=1e-12 and e==int(snapshot['expert'][j]),'P2 direct spectrum/route')
    oldp=snapshot['p_real'][j]+1j*snapshot['p_imag'][j];oldq=snapshot['q_real'][j]+1j*snapshot['q_imag'][j]
    need(np.isfinite(u).all() and np.isfinite(q).all() and abs(u[(130 if variant=='COMMON241_AD' else 400)]-1)<1e-10,'direct shape/gauge/finite')
    if variant=='COMMON241_AD':
        y=np.linspace(-12,12,241);oldy=snapshot['y'];pairs=[(a,int(np.argmin(abs(oldy-x)))) for a,x in enumerate(y) if abs(oldy[int(np.argmin(abs(oldy-x)))]-x)<1e-12]
        i,jj=map(np.asarray,zip(*pairs));need(len(i)==121,'common/native intersection');up,uq,op,oq=u[i],q[i],oldp[jj],oldq[jj]
    else:
        up,op=u,oldp
        if variant.endswith('_FD4'):
            # Exact P2 FD4 comparison is evaluated by the worker outside timers.
            uq=oq=None
        else:uq,oq=q,oldq
    need(np.linalg.norm(up-op)<=1e-10*max(1.,np.linalg.norm(op)),'pressure replay')
    if uq is not None:need(np.linalg.norm(uq-oq)<=1e-10*max(1.,np.linalg.norm(oq)),'AD derivative replay')


def warm_direct(models,query,ctx):
    selected=[]
    for e in range(len(models)):
        g=[r for r in query if int(r['branch']=='B' and r['alpha']>.1)==e];need(g,'warmup expert coverage');selected.append(g[0])
    for r in selected:
        for variant in CONTRACTS:
            for _ in range(5):full_query(models,r,variant,ctx)


def commit(out,folder,records,meta):
    dest=out/folder;need(not dest.exists(),'committed output exists '+str(dest));dest.parent.mkdir(exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.P3_',dir=dest.parent));csvwrite(tmp/'TIMINGS.csv',records)
    write(tmp/'RESULT.json',dict(meta,rows=len(records),timings_sha256=sha(tmp/'TIMINGS.csv')));tmp.rename(dest)


def smoke(out):
    p,ph=plan(out);need(not (out/'SMOKE_PASS.json').exists(),'smoke exists');ctx=context(neural=True);q=rows(out/'QUERY_COORDINATES.csv');checks=[]
    for rec in p['models']:
        models,load_s,before=load(rec,p,ctx);ss=direct_snapshot(p,rec['task']);g=[dict(sample_id=int(x['sample_id']),branch=x['branch'],Mach=float(x['Mach']),alpha=float(x['alpha'])) for x in q if x['branch']==rec['branch']]
        for low in (True,False):
            r=next(x for x in g if (x['alpha']<=.1)==low);j=int(np.flatnonzero(ss['sample_id']==r['sample_id'])[0])
            for variant in CONTRACTS:
                c,u,v,e,*_=full_query(models,r,variant,ctx);compare_direct(c,u,v,e,variant,r,ss,j)
                if variant=='NATIVE751_FD4':
                    old=ss['p_real'][j]+1j*ss['p_imag'][j];fd=ctx.h.deriv(old,.04);need(np.allclose(v[2:-2],fd[2:-2],rtol=1e-8,atol=1e-10),'FD4 replay')
        need(ctx.d.state_digest(models)==before,'smoke model mutation');checks.append(dict(model=rec['model'],seed=rec['seed'],load_s=load_s));print('P3_MODEL_CANARY_PASS',rec['model'],rec['seed'],flush=True)
    write(out/'SMOKE_PASS.json',dict(status='P3_NINE_MODEL_REPLAY_PASS',plan_sha256=ph,worker_sha256=sha(__file__),checks=checks,environment=ctx.environment))


def check_smoke(out,ph):
    x=read(out/'SMOKE_PASS.json');need(x['status']=='P3_NINE_MODEL_REPLAY_PASS' and x['plan_sha256']==ph,'smoke gate')


def direct_worker(out,task):
    p,ph=plan(out);check_smoke(out,ph);rec=p['models'][task];ctx=context(neural=True);models,load_s,before=load(rec,p,ctx);ss=direct_snapshot(p,task)
    g=[x for x in [typed(r) for r in rows(out/'INITIALIZATIONS.csv')] if x['model']==rec['model'] and x['method']=='PINN_SEEDED' and x['seed']==rec['seed']];g.sort(key=lambda r:r['sample_id']);need(len(g)==1000,'direct group')
    warm_direct(models,g,ctx);output=[]
    variants=['SPECTRAL_ONLY',*CONTRACTS]
    for rep in range(REPS):
        for jj in range(1000):
            j=(jj+137*rep)%1000;r=g[j]
            for kk in range(4):
                variant=variants[(kk+rep+jj)%4]
                if variant=='SPECTRAL_ONLY':
                    start=time.perf_counter_ns();c,e=neural_seed(models,r,ctx.rt);elapsed=(time.perf_counter_ns()-start)*1e-9;spec=elapsed;modal=None
                    need(abs(c-complex(r['seed_cr'],r['seed_ci']))<=1e-12,'spectral-only frozen seed')
                else:
                    c,u,q,e,spec,modal,elapsed=full_query(models,r,variant,ctx)
                    if rep==0:
                        compare_direct(c,u,q,e,variant,r,ss,j)
                        if variant=='NATIVE751_FD4':
                            old=ss['p_real'][j]+1j*ss['p_imag'][j];fd=ctx.h.deriv(old,.04);need(np.allclose(q[2:-2],fd[2:-2],rtol=1e-8,atol=1e-10),'FD4 full population replay')
                output.append(dict(model=r['model'],method='PINN_SEEDED',branch=r['branch'],seed=r['seed'],sample_id=r['sample_id'],Mach=r['Mach'],alpha=r['alpha'],expert=e,repeat=rep,contract=variant,spectral_s=spec,modal_s=modal,total_s=elapsed,cr=c.real,ci=c.imag))
        print('P3_DIRECT_REPEAT',task,rep+1,'/ 7',flush=True)
    need(ctx.d.state_digest(models)==before,'model mutation')
    commit(out,f'direct/{task:03d}',output,dict(status='P3_DIRECT_TIMED',task=task,plan_sha256=ph,worker_sha256=sha(__file__),model=rec,environment=ctx.environment,model_load_s=load_s,state_before_sha256=before,state_after_sha256=ctx.d.state_digest(models),warmups_per_expert_contract=5))


def init_worker(out,task):
    p,ph=plan(out);check_smoke(out,ph);target=p['init_groups'][task];ctx=context();train=training(out)
    g=[x for x in [typed(r) for r in rows(out/'INITIALIZATIONS.csv')] if all(x[k]==v for k,v in target.items())];g.sort(key=lambda r:r['sample_id']);need(len(g)==1000,'init group');output=[]
    for r in (g[0],g[-1]):
        for _ in range(5):seed(r,train,{},ctx)
    for rep in range(REPS):
        for jj in range(1000):
            r=g[(jj+137*rep)%1000];start=time.perf_counter_ns();c,e=seed(r,train,{},ctx);elapsed=(time.perf_counter_ns()-start)*1e-9
            need(c==complex(r['seed_cr'],r['seed_ci']),'baseline/random frozen initialization replay')
            output.append(dict(**r,repeat=rep,expert=e,total_s=elapsed))
    commit(out,f'init/{task:03d}',output,dict(status='P3_INITIALIZATION_TIMED',task=task,group=target,plan_sha256=ph,worker_sha256=sha(__file__),environment=ctx.environment))


def compare_shooting(result,expected,arrays,j):
    row,c,raw,extra=result;s=expected['shoot'];oc=expected['cert'];ok=c['original_certified'] or c['refined_certified'];oldok=oc['original_certified'] or oc['refined_certified']
    need(row['root_accepted']==s['root_accepted'] and row['modal_available']==s['modal_available'] and ok==oldok,'P2 numerical availability/certification changed')
    if row['root_accepted']:need(abs(complex(row['cr_pred'],row['ci_pred'])-complex(s['cr_pred'],s['ci_pred']))<=1e-7,'raw root replay')
    if row['modal_available']:need(np.linalg.norm(raw-arrays['raw'][j])<=1e-6*max(1e-30,np.linalg.norm(arrays['raw'][j])),'raw pressure replay')
    if ok:
        cr=complex(c['refined_cr'],c['refined_ci']) if c['refined_certified'] else complex(row['cr_pred'],row['ci_pred'])
        oldcr=complex(oc['refined_cr'],oc['refined_ci']) if oc['refined_certified'] else complex(s['cr_pred'],s['ci_pred']);need(abs(cr-oldcr)<=1e-7,'certified root replay')
        for name in ('p','q'):need(np.linalg.norm(extra[name]-arrays[name][j])<=1e-6*max(1e-30,np.linalg.norm(arrays[name][j])),'certified mode replay '+name)
    else:need(c['status']==oc['status'],'numerical rejection class changed')


def shooting_worker(out,task):
    p,ph=plan(out);check_smoke(out,ph)
    if task not in p['pilot_tasks']:
        gate=read(out/'PILOT_GATE.json');need(gate['plan_sha256']==ph and gate['status']=='P3_PILOT_REPLAY_PASS','pilot gate')
    ids=p['shooting_tasks'][task];expected=[p['archived'][str(i)] for i in ids];ctx=context(neural=any(x['input']['method']=='PINN_SEEDED' for x in expected),shooting=True);train=training(out);models={};states={};load_times={}
    for x in expected:
        r=x['input'];k=model_key(r)
        if r['method']=='PINN_SEEDED' and k not in models:
            rec=next(z for z in p['models'] if z['model']==r['model'] and z['seed']==r['seed']);models[k],load_times[k],states[k]=load(rec,p,ctx)
            for e in range(len(models[k])):
                g=[typed(t) for t in rows(out/'INITIALIZATIONS.csv') if t['model']==r['model'] and t['method']=='PINN_SEEDED' and int(t['seed'])==r['seed'] and int(t['branch']=='B' and float(t['alpha'])>.1)==e]
                need(g,'seed warmup route');
                for _ in range(5):neural_seed(models[k],g[0],ctx.rt)
    verify(out/'expected'/f'{task:04d}.npz',p['expected_modes'][str(task)])
    with np.load(out/'expected'/f'{task:04d}.npz',allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
    # One untimed full numerical warmup per task; recorded separately.
    wr=dict(expected[0]['input']);wc,_=seed(wr,train,models,ctx);wr.update(seed_cr=wc.real,seed_ci=wc.imag);warm_start=time.perf_counter();warm=ctx.s.case(ctx.sr,wr);warm_s=time.perf_counter()-warm_start;compare_shooting(warm,expected[0],arrays,0)
    output=[];signatures=[]
    for rep in range(REPS):
        for jj in range(len(ids)):
            j=(jj+rep)%len(ids);x=expected[j];r=x['input'];start=time.perf_counter_ns();c,e=seed(r,train,models,ctx);seed_end=time.perf_counter_ns();actual=dict(r,seed_cr=c.real,seed_ci=c.imag);result=ctx.s.case(ctx.sr,actual);row,cert,raw,extra=result
            ok=cert['original_certified'] or cert['refined_certified']
            if ok:
                pp=ctx.s.full(extra['p'],r['branch']);qq=ctx.s.full(extra['q'],r['branch'],True)
            stop=time.perf_counter_ns()
            need(c==complex(r['seed_cr'],r['seed_ci']) or abs(c-complex(r['seed_cr'],r['seed_ci']))<=1e-12,'actual shooting initialization')
            compare_shooting(result,x,arrays,j)
            output.append(dict(physical_id=ids[j],p2_physical_id=x['p2_physical_id'],**r,repeat=rep,expert=e,initialization_s=(seed_end-start)*1e-9,end_to_end_s=(stop-start)*1e-9,raw_kernel_s=row['total_s'],root_search_s=row['shoot_s'],independent_check_s=row['independent_s'],raw_modal_s=row['mode_s'] if row['modal_available'] else None,certification_s=cert['certification_s'],refinement_s=cert['refinement_extra_s'],root_accepted=row['root_accepted'],raw_mode_available=row['modal_available'],certified=ok,cert_status=cert['status'],raw_cr=row['cr_pred'],raw_ci=row['ci_pred']))
            signatures.append(dict(physical_id=ids[j],repeat=rep,root_accepted=row['root_accepted'],modal_available=row['modal_available'],cert_status=cert['status']))
        print('P3_SHOOT_REPEAT',task,rep+1,'/ 7',flush=True)
    for k,mm in models.items():need(ctx.d.state_digest(mm)==states[k],'shoot seed model mutation')
    commit(out,f'shooting/{task:04d}',output,dict(status='P3_SHOOTING_TIMED',task=task,physical_ids=ids,plan_sha256=ph,worker_sha256=sha(__file__),environment=ctx.environment,warmup_s=warm_s,model_load_seconds=load_times,state_digests=states,validation=signatures))


def validate_result(out,folder,p,ph,expected_rows):
    d=out/folder;z=read(d/'RESULT.json');need(z['plan_sha256']==ph and z['worker_sha256']==sha(__file__) and z['rows']==expected_rows,'timing output provenance');verify(d/'TIMINGS.csv',z['timings_sha256']);need(len(rows(d/'TIMINGS.csv'))==expected_rows,'timing rows')
    need(z['environment']['cpu']==CPU,'timing CPU');return z


def pilot_check(out):
    p,ph=plan(out);check_smoke(out,ph);need(not (out/'PILOT_GATE.json').exists(),'pilot gate exists');hashes={}
    for t in p['pilot_tasks']:
        validate_result(out,f'shooting/{t:04d}',p,ph,len(p['shooting_tasks'][t])*REPS);hashes[str(t)]=sha(out/'shooting'/f'{t:04d}'/'RESULT.json')
    write(out/'PILOT_GATE.json',dict(status='P3_PILOT_REPLAY_PASS',plan_sha256=ph,chunks=hashes,success_rate_gate=False));print('P3_PILOT_REPLAY_PASS',len(p['pilot_tasks']),flush=True)


def report(out):
    import pandas as pd
    p,ph=plan(out);check_smoke(out,ph);gate=read(out/'PILOT_GATE.json');need(gate['plan_sha256']==ph,'pilot plan');need(not (out/'FINAL').exists(),'FINAL exists')
    files={};direct=[];initial=[];physical=[]
    for family,n in [('direct',9),('init',18),('shooting',len(p['shooting_tasks']))]:
        for task in range(n):
            folder=f'{family}/{task:03d}' if family!='shooting' else f'{family}/{task:04d}';nr=28000 if family=='direct' else 7000 if family=='init' else len(p['shooting_tasks'][task])*REPS
            z=validate_result(out,folder,p,ph,nr);files[folder]=dict(result_sha256=sha(out/folder/'RESULT.json'),timings_sha256=z['timings_sha256'])
            if family=='shooting' and task in p['pilot_tasks']:need(files[folder]['result_sha256']==gate['chunks'][str(task)],'pilot reuse')
            df=pd.read_csv(out/folder/'TIMINGS.csv',float_precision='round_trip')
            if family=='direct':
                need(not df.duplicated(['sample_id','repeat','contract']).any() and len(df)==28000,'direct repetitions');direct.append(df)
                q=df[df.contract=='SPECTRAL_ONLY'].copy();q['initialization_s']=q.total_s;initial.append(q)
            elif family=='init':q=df.copy();q['initialization_s']=q.total_s;initial.append(q)
            else:need(not df.duplicated(['physical_id','repeat']).any(),'shoot repetitions');physical.append(df)
    dr=pd.concat(direct,ignore_index=True);ini=pd.concat(initial,ignore_index=True);phys=pd.concat(physical,ignore_index=True)
    need(len(dr)==252000 and len(ini)==189000 and len(phys)==len(p['physical_ids'])*7,'benchmark totals')
    for df,key in [(dr,['model','seed','sample_id','contract']),(ini,['model','method','seed','sample_id']),(phys,['physical_id'])]:need(df.groupby(key).size().eq(7).all(),'seven repetitions per observation')
    need(np.isfinite(dr.total_s).all() and (dr.total_s>0).all() and np.isfinite(ini.initialization_s).all() and (ini.initialization_s>0).all() and np.isfinite(phys.end_to_end_s).all() and (phys.end_to_end_s>0).all(),'finite positive timings')
    # Median across repeats first. Pooling raw repeats is not 7 independent queries.
    dm=dr.groupby(['model','branch','seed','sample_id','contract']).agg(total_s=('total_s','median'),spectral_s=('spectral_s','median'),modal_s=('modal_s','median')).reset_index()
    im=ini.groupby(['model','method','branch','seed','sample_id']).initialization_s.median().reset_index()
    pm=phys.groupby(['physical_id','p2_physical_id','model','method','branch','seed','sample_id']).agg(end_to_end_s=('end_to_end_s','median'),initialization_s=('initialization_s','median'),raw_kernel_s=('raw_kernel_s','median'),root_search_s=('root_search_s','median'),raw_modal_s=('raw_modal_s','median'),certification_s=('certification_s','median'),refinement_s=('refinement_s','median'),certified=('certified','all')).reset_index()
    logical_rows=[]
    lookup={logical(typed(r)):typed(r) for r in rows(out/'INITIALIZATIONS.csv')}
    for r in pm.to_dict('records'):
        for k in p['aliases'][str(r['physical_id'])]:logical_rows.append(dict(r,**{n:lookup[k][n] for n in ['model','method','branch','seed','sample_id']}))
    lp=pd.DataFrame(logical_rows);need(len(lp)==864,'logical panel medians')
    root=Path(tempfile.mkdtemp(prefix='.FINAL_',dir=out))
    dm.to_csv(root/'DIRECT_POINT_MEDIANS.csv',index=False);im.to_csv(root/'INITIALIZATION_POINT_MEDIANS.csv',index=False);pm.to_csv(root/'SHOOTING_PHYSICAL_MEDIANS.csv',index=False);lp.to_csv(root/'SHOOTING_LOGICAL_MEDIANS.csv',index=False)
    def summary(df,keys,col):return df.groupby(keys).agg(n=(col,'size'),median_s=(col,'median'),p95_s=(col,lambda x:x.quantile(.95)),mean_s=(col,'mean')).reset_index()
    ds=summary(dm,['model','seed','contract'],'total_s');ds.to_csv(root/'DIRECT_SUMMARY.csv',index=False)
    ins=summary(im,['model','method','seed'],'initialization_s');ins.to_csv(root/'INITIALIZATION_SUMMARY.csv',index=False)
    ss=summary(lp,['model','method','seed'],'end_to_end_s');ss.to_csv(root/'SHOOTING_PANEL_SUMMARY.csv',index=False)
    # Composition on all P2 rows is explicitly distinct from observed panel E2E.
    oldmanifest=read(Path(p['shooting'])/'FINAL/MANIFEST.json');verify(Path(p['shooting'])/'FINAL/POINTWISE.csv',oldmanifest['artifacts']['POINTWISE.csv'])
    old=pd.read_csv(Path(p['shooting'])/'FINAL/POINTWISE.csv',float_precision='round_trip');combined=old.merge(im,on=['model','method','branch','seed','sample_id'],validate='one_to_one');need(len(combined)==27000,'full P2 cost composition')
    combined['composed_s']=combined.numerical_pipeline_s+combined.initialization_s
    summary(combined,['model','method','seed'],'composed_s').to_csv(root/'FULL_POPULATION_COMPOSED_COST.csv',index=False)
    (root/'TIMING_SCOPE.txt').write_text('DIRECT and INITIALIZATION: full P2 populations, median of seven repeats per point.\nSHOOTING_PANEL: observed end-to-end wall latencies on a geometry-selected matched 32-coordinate-per-branch panel, median of seven repeats. No success filtering.\nFULL_POPULATION_COMPOSED_COST: archived P2 numerical duration plus new median initialization latency, composed across runs; NOT a jointly observed full-population end-to-end benchmark.\nLoading, warmup, I/O, validation and scientific scoring excluded. Native751 FD4 uses two halo points per edge; Common241 AD is a distinct common-grid output contract.\nNo speedup factor is computed from unmatched populations or output contracts.\n')
    artifacts={f.name:sha(f) for f in root.iterdir()}
    write(root/'MANIFEST.json',dict(status='P3_CPU_BENCHMARK_COMPLETE',plan_sha256=ph,worker_sha256=sha(__file__),protocol_sha256=p['protocol_sha256'],repetitions=7,direct_full_field_calls=189000,initialization_calls=189000,panel_logical_attempts=864,panel_physical_attempts=len(p['physical_ids']),p2_unique_numerical_inputs=p['p2_unique_numerical_inputs'],measured_shooting_calls=len(p['physical_ids'])*7,untimed_shooting_warmups=len(p['shooting_tasks']),cpu_required=CPU,p2_scientific_results_modified=False,training_updates=0,new_reference_solves=0,chunks=files,artifacts=artifacts))
    root.rename(out/'FINAL');print(ds.to_string(index=False),flush=True);print(ss.to_string(index=False),flush=True);print('P3_CPU_BENCHMARK_COMPLETE',sha(out/'FINAL/MANIFEST.json'),flush=True)


def selftest():
    bundle();query=[dict(sample_id=int(r['sample_id']),branch=r['branch'],Mach=float(r['Mach']),alpha=float(r['alpha'])) for r in rows(HERE/'shooting/inputs/QUERY_COORDINATES.csv')];chosen,a=panel(query);need(Counter(x['branch'] for x in chosen)=={'A':32,'B':32},'panel branches')
    train=training(HERE/'direct_test_inputs');original=imp(HERE/'direct/predict.py','p3_baseline_replay');base=imp(HERE/'direct/baseline_original.py','p3_original_baseline');pred=original.baseline_predictions(train,query,base)
    for x in pred:
        r=dict(model=x['model'],method=x['method'],branch=x['branch'],Mach=x['Mach'],alpha=x['alpha']);c,e=baseline_seed(r,train);need(c==complex(x['cr_pred'],x['ci_pred']) and e==x['expert'],'canonical nearest/IDW arithmetic')
    shoot=imp(HERE/'shooting/shoot.py','p3_random_replay')
    rr=shoot.initialization_rows(shoot.rows(HERE/'shooting/inputs/NEURAL_INITIALIZATIONS.csv'),shoot.rows(HERE/'shooting/inputs/INITIALIZATIONS.csv'),query)
    for r in rr:
        if r['method'].startswith('RANDOM'):
            cr,ci=shoot.random_seed(r['seed'],r['sample_id'],r['method']=='RANDOM_LOGUNIFORM_V1');need(complex(cr,ci)==complex(r['seed_cr'],r['seed_ci']),'random replay')
    h=imp(HERE/'runtime/code/scripts/analysis/c31_harmonized_metrics_fix1.py','p3_fd4_test');yy=np.arange(-377,378)*.04;pp=np.exp(-.1*yy**2+.2j*yy);qq=(-.2*yy+.2j)*pp;fd=h.deriv(pp,.04)[2:-2];need(np.isfinite(fd).all() and np.max(abs(fd-qq[2:-2]))<1e-7,'FD4 halo')
    print('P3_LOCAL_SELFTEST_PASS',json.dumps(dict(panel_by_region=a,baseline_values_checked=len(pred),random_values_checked=12000)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','smoke','direct','init','shooting','pilot-check','report','selftest']);ap.add_argument('--work',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.mode=='selftest':selftest()
    elif a.mode=='prepare':need(a.work is not None and a.out is not None,'prepare arguments');prepare(a.work.resolve(),a.out.resolve())
    else:
        need(a.out is not None,'output');o=a.out.resolve()
        {'smoke':lambda:smoke(o),'direct':lambda:direct_worker(o,a.task),'init':lambda:init_worker(o,a.task),'shooting':lambda:shooting_worker(o,a.task),'pilot-check':lambda:pilot_check(o),'report':lambda:report(o)}[a.mode]()
