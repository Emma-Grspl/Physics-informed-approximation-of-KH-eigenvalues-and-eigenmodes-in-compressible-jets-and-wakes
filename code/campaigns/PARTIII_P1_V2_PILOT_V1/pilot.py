#!/usr/bin/env python3
"""Frozen external seeds; exact C47 numerical kernel + C53; C54 posthoc only."""
import argparse, csv, hashlib, importlib.util, inspect, json, math, os, pathlib, platform, sys, tempfile, textwrap, time
from collections import Counter, defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'runtime'
HOME=RUNTIME/'_release/home_sources'
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
GEOS={'A':'7d25b7ade96c6ed84605030bc0d090548303360a7b805b900e338da945e45fbc','B':'e2b3cafc3b7d566ed84a471f13c222c93338f0b1551d08eefd54a6ba15ba3441'}
C54_SHA='bb709fdd4faca3c5f034c22ded99896acec4098372f930cafc45c428c9f9223b'
BANK_SHA='b17b3c0ab51a7c53c6c5efa1c539b4bf4153b1d66be0994c2cdc5d67f79cc46d'
OLD='rng=np.random.default_rng(np.random.SeedSequence([RANDOM_MASTER,int(sid)])); seed=complex(rng.uniform(-.3,1.3),rng.uniform(1e-4,.4))'
NEW='seed=EXTERNAL_SEED'
def need(ok,msg):
    if not ok: raise RuntimeError('P1_V2_STOP: '+str(msg))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def verify(p,h):need(Path(p).is_file() and sha(p)==h,'SHA '+str(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def imp(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    if hasattr(x,'item'):return clean(x.item())
    return x
def setup():
    os.chdir(RUNTIME);sys.path.insert(0,str(RUNTIME));sys.path.insert(0,str(RUNTIME/'code/src'))
    import numpy as np
    import pandas as pd
    import scipy
    p=read(HERE/'PLAN.json')
    for path,h in p['source_sha256'].items():verify(RUNTIME/path,h)
    need(len(p['tasks'])==108 and sum(map(len,p['tasks']))==900,'plan cardinality')
    need(len({(r['model'],r['method'],r['seed'],r['sample_id']) for t in p['tasks'] for r in t})==900,'duplicate plan')
    k=imp(RUNTIME/'code/scripts/analysis/c31_final_ab_benchmark_fix1.py','p1_kernel')
    # One textual substitution only, as in C48 loguniform. The numerical branch is unchanged.
    src=textwrap.dedent(inspect.getsource(k.one));need(src.count(OLD)==1,'seed replacement count')
    changed=src.replace(OLD,NEW,1);need(changed.replace(NEW,OLD,1)==src,'patch reversibility')
    exec(compile(changed,str(k.__file__)+'::external_seed','exec'),k.__dict__)
    cert=imp(HOME/'c53_shooting_certification_v1.py','p1_cert')
    modules=[]
    for n in ('c48_pressure_matching_pilot_v2.py','c49_continuation_pilot_v1.py','c49_continuation_repair_v2.py'):
        verify(HOME/n,cert.SOURCES[n]);modules.append(imp(HOME/n,'p1_'+n[:-3]))
    modules[0].Y=cert.Y.copy()
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize
    ss=k.settings();k.grid_selftest(canonicalize,ss[6])
    h=imp(RUNTIME/'code/scripts/analysis/c31_harmonized_metrics_fix1.py','p1_har');har=imp(HOME/'c48_ab_harmonization_v1.py','p1_grid');score=imp(HOME/'c54_final_scoring_v2.py','p1_score');score.selftest(h,har)
    env=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__)
    return p,np,k,ss,cert,modules,h,har,score,env
def check_geometry(stage,p,np):
    verify(stage/'_release/RELEASE.sha256',SEAL)
    sealed={name:h for h,name in (line.split('  ',1) for line in (stage/'_release/RELEASE.sha256').read_text().splitlines())}
    for name,h in p['source_sha256'].items():need(sealed.get(name)==h,'runtime seal '+name)
    protocols={'PINN_SEEDED':'d17d68a1064cedc3adc89eff35e66b4fc9e5b8cdbb2650984331c25b826e80db','RANDOM':'2800d3d98094779eded32de761610958b5e24f2a48ebb30ae57bb2cc26fa3d77','RANDOM_LOGUNIFORM_V1':'cf7b4f7647c4ca29afd658f258c6f74322cb42048e1eabaee75015c3d1dcd460'}
    pp={}
    for name,h in protocols.items():
        f=stage/BASE/name/'PROTOCOL.json';verify(f,h);pp[name]=read(f)
    need(all(pp[name]['root_config']==pp['PINN_SEEDED']['root_config'] and pp[name]['modal_qc']==pp['PINN_SEEDED']['modal_qc'] for name in pp),'historical protocol mismatch')
    checks=p['historical_seed_checks'];need(len(checks)==600,'historical seed checks')
    for b,seed in sorted({(x['branch'],x['seed']) for x in checks}):
        name=f'inputs/{b}_{seed}_SPECTRUM.npz';f=stage/BASE/'PINN_SEEDED'/name;verify(f,pp['PINN_SEEDED']['spectrum_sha256'][name])
        with np.load(f,allow_pickle=False) as z:
            vals=dict(zip(z['sample_id'].tolist(),(z['cr']+1j*z['ci']).tolist()))
        for x in checks:
            if x['branch']==b and x['seed']==seed:need(abs(vals[x['sample_id']]-complex(x['cr'],x['ci']))<=1e-12,'historical PINN seed mismatch '+str(x))
    for b in 'AB':
        f=stage/BASE/'PINN_SEEDED/inputs'/f'{b}.npz';verify(f,GEOS[b])
        with np.load(f,allow_pickle=False) as z:
            need(set(z.files)=={'sample_id','xy','y'},'geometry schema');ids=z['sample_id'];xy=z['xy'];y=z['y'];need(np.allclose(y,np.linspace(0,15,376),rtol=0,atol=1e-12),'grid')
            lookup=dict(zip(ids.tolist(),xy.tolist()))
        for task in p['tasks']:
            for r in task:
                if r['branch']==b:need(np.allclose(lookup[r['sample_id']],[r['Mach'],r['alpha']],rtol=0,atol=1e-12),'coordinate mismatch '+str(r))
def cpu():
    try:return next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
    except (OSError,StopIteration):return platform.processor() or 'unknown'
def case(r,np,k,ss,cert,modules):
    k.EXTERNAL_SEED=complex(r['seed_cr'],r['seed_ci']);b=r['branch'];y=cert.Y
    row,mode=k.one(b,'random',r['sample_id'],r['Mach'],r['alpha'],y,None,ss)
    need(complex(row['seed_cr'],row['seed_ci'])==k.EXTERNAL_SEED,'seed identity')
    need(row['modal_available']==bool(np.isfinite(mode).all()),'mode availability')
    raw=clean(row['raw_center_error']); cr=clean(row['cr_pred']);ci=clean(row['ci_pred'])
    t=dict(sample_id=r['sample_id'],branch=b,Mach=r['Mach'],alpha=r['alpha'],cr=cr,ci=ci,root_accepted=bool(row['root_accepted']),modal_available=bool(row['modal_available']),historical_qc=bool(row['numeric_qc_pass']),historical_parity=bool(raw is not None and raw<=.02),raw_center_error=raw,historical_total_s=float(row['total_s']),historical_status=row['status'])
    if math.isfinite(row['raw_center_error']):need(bool(row['raw_parity_pass'])==t['historical_parity'],'C53 parity convention mismatch')
    c,arrays=cert.one(*modules,t,mode)
    need(not(c['original_certified'] and c['refined_certified']),'cert flags')
    return clean(row),clean(c),mode,arrays
def worker(task,out,context):
    p,np,k,ss,cert,modules,h,har,score,env=context
    need(0<=task<len(p['tasks']),'task ID');dst=out/'chunks'/f'{task:03d}';need(not dst.exists(),'task exists')
    if task>=9:check_gate(out,p,np)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{task:03d}_',dir=out/'chunks')); results=[]; arrays={'y':cert.Y}
    for j,r in enumerate(p['tasks'][task]):
        row,c,mode,a=case(r,np,k,ss,cert,modules);results.append(dict(input=r,shoot=row,cert=c)); arrays[f'r{j}_raw']=mode;arrays.update({f'r{j}_{n}':v for n,v in a.items()})
        print('POINT',r['model'],r['method'],r['seed'],r['sample_id'],row['status'],c['status'],flush=True)
    np.savez_compressed(tmp/'MODES.npz',**arrays)
    write(tmp/'RESULT.json',dict(task=task,plan_sha256=sha(HERE/'PLAN.json'),worker_sha256=sha(__file__),mode_sha256=sha(tmp/'MODES.npz'),environment=env,cpu=cpu(),results=results));tmp.rename(dst)
    validate(task,out,p,np);print('TASK_PASS',task,len(results),flush=True)
def validate(i,out,p,np):
    d=out/'chunks'/f'{i:03d}';z=read(d/'RESULT.json');need(z['task']==i and z['plan_sha256']==sha(HERE/'PLAN.json') and z['worker_sha256']==sha(__file__),'task provenance');verify(d/'MODES.npz',z['mode_sha256']);need([r['input'] for r in z['results']]==p['tasks'][i],'task input pairing')
    with np.load(d/'MODES.npz',allow_pickle=False) as m:
        need(np.array_equal(m['y'],np.linspace(0,15,376)),'grid');keys={'y'}
        for j,r in enumerate(z['results']):
            c=r['cert'];row=r['shoot'];raw=m[f'r{j}_raw'];keys.add(f'r{j}_raw');need(raw.shape==(376,) and bool(np.isfinite(raw).all())==row['modal_available'],'raw availability');ok=c['original_certified'] or c['refined_certified'];need(not(c['original_certified'] and c['refined_certified']),'cert flags')
            if ok:
                for n in ('p','q'):
                    name=f'r{j}_{n}';keys.add(name);need(m[name].shape==(376,) and np.isfinite(m[name]).all(),'cert mode')
            need(row['seed_cr']==r['input']['seed_cr'] and row['seed_ci']==r['input']['seed_ci'],'seed mismatch')
        need(set(m.files)==keys,'mode inventory')
    return z
def check_gate(out,p,np):
    g=read(out/'SMOKE_GATE.json');need(g['plan_sha256']==sha(HERE/'PLAN.json') and g['worker_sha256']==sha(__file__),'gate provenance');need(len(g['hashes'])==9,'gate coverage')
    for i in range(9):verify(out/'chunks'/f'{i:03d}'/'RESULT.json',g['hashes'][str(i)])
def score_all(stage,out,ctx):
    p,np,k,ss,cert,modules,h,har,score,env=ctx;import pandas as pd
    check_gate(out,p,np);check_geometry(stage,p,np);need(not (out/'FINAL').exists(),'final exists')
    # Complete and seal all numerical outputs BEFORE opening C52 or C54.
    results=[validate(i,out,p,np) for i in range(108)];hashes={str(i):sha(out/'chunks'/f'{i:03d}'/'RESULT.json') for i in range(108)}
    freeze=out/'NUMERICAL_FREEZE.json'
    expected=dict(plan_sha256=sha(HERE/'PLAN.json'),worker_sha256=sha(__file__),chunks=hashes,n=900)
    if freeze.exists():need(read(freeze)==expected,'freeze changed')
    else:write(freeze,expected)
    bank=stage/BASE/'C52_NATIVE_REFERENCE_BANK_V1/BANK';verify(bank/'MANIFEST.json',BANK_SHA);bm=read(bank/'MANIFEST.json')
    for n,d in bm['artifacts_sha256'].items():verify(bank/n,d)
    df=pd.read_csv(bank/'SPECTRUM.csv',float_precision='round_trip');need(list(df.sample_id)==list(range(4000)),'reference IDs');refs={}
    for b,start in [('A',0),('B',2000)]:
        with np.load(bank/f'MODES_{b}_2000.npz',allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],np.arange(start,start+2000)) and np.allclose(z['y'],score.Y,rtol=0,atol=1e-12),'reference grid');pp=z['p_real']+1j*z['p_imag'];qq=z['q_real']+1j*z['q_imag'];need(pp.shape==qq.shape==(2000,751),'reference modes')
        for sid in p['selected_ids'][b]:refs[sid]=(next(df.iloc[[sid]].itertuples(index=False)),pp[sid-start],qq[sid-start])
    rows=[]; diag=[]
    for i,z in enumerate(results):
        with np.load(out/'chunks'/f'{i:03d}'/'MODES.npz',allow_pickle=False) as arr:
            for j,item in enumerate(z['results']):
                r=item['input'];row=item['shoot'];c=item['cert'];ref=refs[r['sample_id']];b=r['branch'];need(ref[0].branch==b and np.allclose([ref[0].Mach,ref[0].alpha],[r['Mach'],r['alpha']],rtol=0,atol=1e-12),'ref pairing')
                root=row['root_accepted'];vm=root and row['modal_available'];raw=arr[f'r{j}_raw'];raw=h.reflect(raw,cert.Y,b)[0] if vm else score.full(raw,b);cr=complex(row['cr_pred'],row['ci_pred']) if root else complex(np.nan,np.nan)
                original=score.score(h,har,cr,raw,None,ref,root,vm);oc=c['original_certified'];rc=c['refined_certified'];ok=oc or rc
                certified=dict(original)
                for key in list(certified):
                    if key.endswith('_joint') and certified[key] is not None:certified[key]=bool(certified[key] and oc)
                cc=complex(c['refined_cr'],c['refined_ci']) if rc else cr
                pp=score.full(arr[f'r{j}_p'],b) if ok else np.full(score.Y.shape,np.nan+1j*np.nan);qq=score.full(arr[f'r{j}_q'],b,True) if ok else None
                aug=score.score(h,har,cc,pp,qq,ref,ok,ok);aug['storedq_exactref_joint']=bool(aug['storedq_exactref_joint'])
                for name,val in [('original',original),('original_certified',certified),('augmented',aug)]:
                    rows.append(dict(r,source='NEW',pipeline=name,spectral=val['spectral'],joint=bool(val['fd4_exactref_joint']),cert_status=c['status'],cpu=z['cpu'],total_s=row['total_s']+(c['certification_s'] if name!='original' else 0)+(c['refinement_extra_s'] if name=='augmented' else 0)))
                diag.append(dict(r,**{x:row[x] for x in ('status','root_accepted','modal_available','numeric_qc_pass','shoot_s','independent_s','mode_s','total_s')},cert_status=c['status'],certification_s=c['certification_s'],refinement_extra_s=c['refinement_extra_s'],cpu=z['cpu']))
    # Historical C54 rows: never use them to change a seed, root, or selection.
    hf=stage/BASE/'C54_FINAL_SCORING_V2/POINTWISE.csv';verify(hf,C54_SHA)
    old=pd.read_csv(hf,low_memory=False,float_precision='round_trip');selected=set(refs);old=old[old.sample_id.isin(selected)]
    for row in old.itertuples(index=False):
        if row.method not in ('PINN_SEEDED','RANDOM','RANDOM_LOGUNIFORM_V1','DIRECT'):continue
        model=('A27' if row.branch=='A' else f'B{int(row.budget)}') if row.method in ('PINN_SEEDED','DIRECT') else row.branch+'_COMMON'
        need(row.branch==refs[int(row.sample_id)][0].branch,'historical branch')
        rows.append(dict(model=model,method=row.method,branch=row.branch,seed=int(row.seed),sample_id=int(row.sample_id),Mach=float(row.Mach),alpha=float(row.alpha),source='C54_REUSED',pipeline=row.pipeline,spectral=bool(row.spectral),joint=bool(row.fd4_exactref_joint),cert_status=getattr(row,'cert_status',''),cpu=getattr(row,'original_cpu',''),total_s=row.total_s))
    table=pd.DataFrame(rows);keys=['model','method','seed','pipeline','source'];need(not table.duplicated(keys+['sample_id']).any(),'duplicate rows');g=table.groupby(keys,dropna=False);need((g.size()==100).all(),'group coverage');need(len(table)==900*3+1800*3+900,'total score rows '+str(len(table)))
    summary=g.agg(n=('joint','size'),joint_pass=('joint','sum'),spectral_pass=('spectral','sum'),median_s=('total_s','median')).reset_index();summary['joint_rate']=summary.joint_pass/summary.n
    tmp=Path(tempfile.mkdtemp(prefix='.FINAL_',dir=out));table.to_csv(tmp/'POINTWISE.csv',index=False);summary.to_csv(tmp/'SUMMARY.csv',index=False);pd.DataFrame(diag).to_csv(tmp/'NEW_DIAGNOSTICS.csv',index=False);write(tmp/'MANIFEST.json',dict(status='PILOT_COMPLETE',new_attempts=900,reference='C52 historical development',freeze_sha256=sha(freeze),historical_C54_sha256=C54_SHA,artifacts={f.name:sha(f) for f in tmp.iterdir()}));tmp.rename(out/'FINAL');print(summary.to_string(index=False));print('PILOT_COMPLETE')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['selftest','preflight','worker','gate','status','score']);ap.add_argument('--out',type=Path);ap.add_argument('--stage',type=Path);ap.add_argument('--task',type=int);a=ap.parse_args();ctx=setup();p,np=ctx[:2]
    if a.mode=='selftest':print('PILOT_SELFTEST_PASS',ctx[-1]);return
    need(a.out is not None,'--out required');out=a.out.resolve()
    if a.mode=='preflight':
        need(a.stage is not None,'stage');check_geometry(a.stage.resolve(),p,np);out.mkdir(parents=True,exist_ok=False);(out/'chunks').mkdir();print('PILOT_PREFLIGHT_PASS 900 108');return
    if a.mode=='worker':worker(a.task,out,ctx);return
    if a.mode=='gate':
        for i in range(9):validate(i,out,p,np)
        write(out/'SMOKE_GATE.json',dict(plan_sha256=sha(HERE/'PLAN.json'),worker_sha256=sha(__file__),hashes={str(i):sha(out/'chunks'/f'{i:03d}'/'RESULT.json') for i in range(9)}));print('SMOKE_GATE_PASS 9');return
    if a.mode=='status':
        done=[i for i in range(108) if (out/'chunks'/f'{i:03d}'/'RESULT.json').exists()];print('COMPLETE',len(done),'OF 108');print('MISSING',','.join(str(i) for i in range(108) if i not in done));return
    need(a.stage is not None,'stage');score_all(a.stage.resolve(),out,ctx)
if __name__=='__main__':main()
