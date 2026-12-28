#!/usr/bin/env python3
"""Read-only neural canaries and C54 scoring replay from the sealed staging tree."""
import argparse, csv, hashlib, importlib.util, inspect, json, os, sys, tempfile, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch

SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
C54SHA='8b40f0dde1909acdfcb1e98b52d4969615b16517c0ba052b9c59d8dac639a9ac'
C54MAN='db4346af3150748976ed90cf79fefe4f4178ceeaa5f74ad6ab93f3638575951f'
REPLAYMAN='d2073915dfd909da5d9d679f4261aa61ec25ec9858136a16ccc2edbf53591d13'
HIST_HOME=Path('/lustre/fshomisc/home/rech/gencph01/usv13rn')
HIST_ROOT=Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III')

def need(ok,msg):
    if not bool(ok): raise RuntimeError('VALIDATION_STOP: '+str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text())
def inside(p,r): return p==r or r in p.parents

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--mode',choices=['canary','score','all'],default='all'); args=ap.parse_args()
    stage=args.stage.resolve(); out=args.out.resolve(); home=Path.home().resolve(); work=Path(os.environ['WORK']).resolve()
    need(stage==work/'Part_III_FINAL_STAGING_V1','wrong staging root'); need(inside(out,home) and not inside(out,stage) and out.is_dir(),'report root'); need(not (out/'SUMMARY.json').exists(),'report already finished')
    os.chdir(stage); manifest=stage/'_release/RELEASE.sha256'; need(sha(manifest)==SEAL,'release seal')
    sealed={}
    for line in manifest.read_text().splitlines():
        digest,name=line.split(None,1); name=name.lstrip(' *'); path=(stage/name).resolve(); need(inside(path,stage),'manifest path escape'); sealed[path]=digest
    need(len(sealed)==14073,'release manifest count')
    hs=stage/'_release/home_sources'; sources={p.name:p for p in hs.glob('*.py')}; need(len(sources)==22,'home source inventory')
    # Audit hooks reject Python-mediated accesses to non-release project paths.
    # This is not a native syscall sandbox; record that limitation in the report.
    restricted=[home,work,HIST_HOME,HIST_ROOT]
    if os.environ.get('STORE'): restricted.append(Path(os.environ['STORE']).resolve())
    envroots=[Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()]
    blocked=[]; project_reads=set()
    def guardpath(raw,write=False):
        if isinstance(raw,int) or raw is None: return
        if not isinstance(raw,(str,bytes,os.PathLike)): return
        p=Path(os.fsdecode(raw)).resolve()
        if inside(p,stage):
            if not write: project_reads.add(str(p.relative_to(stage))); return
            msg='write to sealed staging: '+str(p)
        elif inside(p,out): return
        elif any(inside(p,r) for r in restricted):
            if not write and any(inside(p,r) and r not in restricted for r in envroots): return
            msg='external project path: '+str(p)
        else: return
        blocked.append(msg); print('BLOCKED_ACCESS',msg,flush=True); raise PermissionError(msg)
    def audit(event,a):
        if event=='open':
            raw,mode,flags=a; wr=bool((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)) or bool(mode and any(c in mode for c in 'wax+')); guardpath(raw,wr)
        elif event in ('os.remove','os.rmdir','os.mkdir','os.chmod','os.truncate'): guardpath(a[0],True)
        elif event in ('os.rename','os.link','os.symlink'): guardpath(a[0],True); guardpath(a[1],True)
        elif event in ('subprocess.Popen','os.system','os.exec','os.posix_spawn'): raise PermissionError('subprocess forbidden: '+event)
        elif event in ('os.listdir','os.scandir'): guardpath(a[0],False)
    sys.addaudithook(audit)
    def check(p,digest=None):
        p=Path(p).resolve(); need(inside(p,stage),'not in staging '+str(p)); need(p in sealed,'not sealed '+str(p)); h=sha(p); need(h==sealed[p] and (digest is None or h==digest),'SHA '+str(p)); return h
    def imp(p,name,digest=None):
        check(p,digest); spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
    def mapped(p):
        p=Path(p)
        if not p.is_absolute(): return p
        if inside(p,stage): return p
        if p.parent==HIST_HOME and p.name in sources: return sources[p.name]
        if inside(p,HIST_ROOT): return stage/p.relative_to(HIST_ROOT)
        raise RuntimeError('unmapped absolute reference: '+str(p))
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    c=imp(hs/'c54_final_scoring_v2.py','c54_release',C54SHA)
    # Keep code bytes and all original manifest identities intact. Map only
    # known historical absolute references at the SHA verification boundary.
    orig_verify=c.verify; remaps={}
    def verify(p,h):
        dest=mapped(p); check(dest,h)
        if Path(p)!=dest: remaps[str(p)]=str(dest.relative_to(stage))
        orig_verify(dest,h)
    c.verify=verify
    for p,h in c.HASHES.items(): verify(p,h)
    check(c.REPLAY/'MANIFEST.json',REPLAYMAN); check(c.OUT/'MANIFEST.json',C54MAN)
    h=imp(c.HAR,'release_harmonized',c.HASHES[c.HAR]); har=imp(hs/'c48_ab_harmonization_v1.py','release_c48',c.HASHES[hs/'c48_ab_harmonization_v1.py']); c.selftest(h,har)
    p=imp(hs/'c47_ab_pinn_shooting_3seeds_v1.py','release_pinn',c.HASHES[hs/'c47_ab_pinn_shooting_3seeds_v1.py'])
    # The sealed historical source requires the literal old directory basename.
    # Adapt exactly this one guard in memory, replacing it by the verified staging
    # root; leave all scientific checks and original file SHA identities unchanged.
    check(hs/'c47_ab_random_shooting_3seeds_v1.py',c.HASHES[hs/'c47_ab_random_shooting_3seeds_v1.py'])
    src=inspect.getsource(p.r.sources)
    old="REPO.name=='Part_III' and Path.cwd().resolve()==REPO"
    new="REPO==_release_stage_root and Path.cwd().resolve()==REPO"
    need(src.count(old)==1,'historical root guard changed')
    p.r._release_stage_root=stage
    exec(compile(src.replace(old,new,1),p.r.__file__+' [root guard adapter]','exec'),p.r.__dict__)
    print('ROOT_GUARD_ADAPTED_IN_MEMORY',flush=True)
    # Contract validates geometry, classes, frozen spectra and historical runtime sources.
    protocol,ph=p.locked(); print('C47_LOCK_PASS',ph,flush=True)
    predictor=imp(c.AUD,'release_predictor',c.AUD_SHA)
    report={'release_manifest_sha256':SEAL,'mode':args.mode,'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'canaries':[],'score_tables':{},'training_updates':0,'new_shooting':0,'closure_proved':False,'deletion_authorized':False,'isolation':'Python audit hook, not OS-level sandbox'}
    def b50models(seed):
        from code.models.global_kh_pinn import GlobalKHPINN
        em=c.B50/f'N050_seed{seed}'/'MANIFEST.json'; check(em,c.B50HASH[seed]); rp=em.parent.with_name(em.parent.name+'_REPORT.json'); check(rp); r=read(rp); need(r['checkpoint_sha256']==c.B50CP[seed] and r['seed']==seed and r['eval_manifest_sha256']==c.B50HASH[seed],'B50 report identity')
        cp=mapped(r['checkpoint']); check(cp,c.B50CP[seed]); ck=torch.load(cp,map_location='cpu',weights_only=False)
        need(ck['seed']==seed and ck['branch']=='B' and ck['atlas']=='C2' and ck['b0_kind']==ck['arm']=='LINEAR' and ck['budget']==dict(spectral=50,modal=50,unique_coordinates=50,spectral_only=0),'B50 checkpoint contract')
        q=imp(p.C41,'release_b50_b0',p.EXTRA[str(p.C41)]); local=imp(p.LOCAL,'release_b50_local',p.EXTRA[str(p.LOCAL)])
        vv=[q.new_model('LINEAR'),GlobalKHPINN(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999).double()]
        for e,v in enumerate(vv): v.load_state_dict(ck['models'][f'expert_{e}'],strict=True)
        local.attach_local_ci(vv[1],ck['local_ci'])
        for v in vv: v.eval().requires_grad_(False)
        return vv
    def indices(xy,b):
        route=((xy[:,1]>.1)&(b=='B')).astype(int); chosen=set()
        for e in np.unique(route):
            ix=np.flatnonzero(route==e); v=xy[ix]
            for k in (0,1): chosen.update([int(ix[np.argmin(v[:,k])]),int(ix[np.argmax(v[:,k])])])
            for frac in (0,.25,.5,.75,1): chosen.add(int(ix[round(frac*(len(ix)-1))]))
            if b=='B':
                chosen.add(int(ix[np.argmin(abs(v[:,1]-.1))]));
                for target in (1.,1.25): chosen.add(int(ix[np.argmin(abs(v[:,0]-target))]))
        return sorted(chosen),route
    if args.mode in ('canary','all'):
        raw=[]
        for entry in c.direct_entries(p):
            b,s,budget,em,hsum=entry; ids,xy,y=p.r.geometry(p.RUN/'inputs'/f'{b}.npz',b); ix,route=indices(xy,b)
            if budget!=50:
                rec=p.RECORDS[b][s]; check(rec['cp'],rec['cp_sha']); vv=p.models(b,s)
            else: vv=b50models(s)
            before=[{k:v.detach().clone() for k,v in m.state_dict().items()} for m in vv]
            pred=[predictor.predict(vv[int(route[i])],float(xy[i,0]),float(xy[i,1])) for i in ix]
            for m,old in zip(vv,before): need(all(torch.equal(v,old[k]) for k,v in m.state_dict().items()),'model changed')
            raw.append((entry,ids,xy,ix,route,pred)); print('CANARY_INFERRED',b,budget,s,len(ix),flush=True)
        # Only now open sealed raw predictions/reference geometry.
        refs=c.load_bank()
        for entry,ids,xy,ix,route,pred in raw:
            b,s,budget,em,hsum=entry; d,cc,pp,qq=c.load_direct(entry,refs); need(qq is not None,'missing q'); need(np.array_equal(d.sample_id,ids),'canary IDs')
            need(np.allclose(d[['Mach','alpha']],xy,rtol=0,atol=1e-12),'canary geometry')
            values=np.array([v[0] for v in pred]); modes=np.stack([v[1] for v in pred]); deriv=np.stack([v[2] for v in pred]); errors={}
            for name,a,z,atol,rtol in [('c',values,cc[ix],1e-12,0),('p',modes,pp[ix],1e-10,1e-9),('q',deriv,qq[ix],1e-10,1e-9)]:
                need(a.shape==z.shape and np.isfinite(a).all() and np.isfinite(z).all(),name+' shape/finite'); errors[name]=float(np.max(abs(a-z))); need(np.allclose(a,z,rtol=rtol,atol=atol),('canary mismatch',b,budget,s,name,errors[name]))
            item=dict(branch=b,budget=budget,seed=s,n=len(ix),sample_ids=[int(ids[i]) for i in ix],experts=sorted(set(int(route[i]) for i in ix)),max_abs=errors); report['canaries'].append(item); print('CANARY_PASS',json.dumps(item),flush=True)
        need(len(report['canaries'])==9,'nine models'); print('NINE_MODELS_CANARY_PASS',flush=True)
    if args.mode in ('score','all'):
        cert=imp(hs/'c53_shooting_certification_v1.py','release_c53',c.HASHES[hs/'c53_shooting_certification_v1.py']); refs=c.load_bank(); need(not c.preflight(p,refs),'C54 preflight failed'); print('C54_PREFLIGHT_PASS',flush=True)
        original=c.OUT; frozen=c.manifest(original/'MANIFEST.json',C54MAN)
        c.OUT=out/'C54_REPRODUCED'; need(not c.OUT.exists(),'output exists')
        # C54.run only uses mkdtemp in this module to publish scoring CSVs.
        c.tempfile=types.SimpleNamespace(mkdtemp=lambda **kw: tempfile.mkdtemp(prefix=kw.get('prefix','C54_'),dir=out))
        c.run(h,har,cert,p,refs)
        generated=read(c.OUT/'MANIFEST.json'); need(generated['n_rows']==126000 and generated['training_updates']==generated['new_shooting']==0,'replay manifest')
        for name,n in [('POINTWISE.csv',126000),('PER_SEED.csv',63),('POOLED.csv',21),('SHOOTING_DIAGNOSTICS.csv',36000)]:
            check(original/name,frozen['artifacts_sha256'][name]); need(sha(c.OUT/name)==generated['artifacts_sha256'][name],'new hash mismatch')
            old=pd.read_csv(original/name,float_precision='round_trip',low_memory=False); new=pd.read_csv(c.OUT/name,float_precision='round_trip',low_memory=False)
            # pooled has 21 groups: 3 direct plus 3 methods x 2 branches x 3 pipelines.
            need(len(old)==len(new)==n and list(old.columns)==list(new.columns),('table shape',name,len(old),len(new)))
            maxerr=0.
            for col in old:
                a=old[col]; z=new[col]; need(a.isna().equals(z.isna()),('null pattern',name,col)); valid=~a.isna()
                if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(z) and not pd.api.types.is_bool_dtype(a) and not pd.api.types.is_bool_dtype(z):
                    if pd.api.types.is_integer_dtype(a) and pd.api.types.is_integer_dtype(z): need(np.array_equal(a[valid],z[valid]),('integer',name,col))
                    else:
                        av=a[valid].to_numpy(float); zv=z[valid].to_numpy(float); need(np.allclose(av,zv,rtol=1e-10,atol=1e-12),('numeric',name,col)); finite=np.isfinite(av)&np.isfinite(zv); maxerr=max(maxerr,float(np.max(abs(av[finite]-zv[finite]))) if finite.any() else 0.)
                else: need(np.array_equal(a[valid].astype(str),z[valid].astype(str)),('categorical',name,col))
            report['score_tables'][name]=dict(rows=n,max_abs_numeric_difference=maxerr,byte_identical=sha(original/name)==sha(c.OUT/name)); print('C54_TABLE_PASS',name,n,maxerr,flush=True)
        print('C54_REPRODUCTION_PASS',flush=True)
    need(not blocked,'blocked path access'); need(sha(manifest)==SEAL,'release seal changed')
    # Seal every regular staging file actually accessed through the audit hook.
    accessed=sorted(project_reads)
    for rel in accessed:
        f=stage/rel
        if f.is_file() and f!=manifest: check(f)
    print('ACCESSED_FILE_SHA_PASS',len(accessed),flush=True)
    report['status']='VALIDATION_PASS'; report['remapped_paths']=remaps; report['project_reads_count']=len(project_reads); report['blocked_accesses']=blocked
    (out/'READ_PATHS.txt').write_text('\n'.join(sorted(project_reads))+'\n'); (out/'SUMMARY.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2,sort_keys=True),flush=True); print('VALIDATION_PASS NO_TRAINING NO_SHOOTING NO_DELETION',flush=True)
if __name__=='__main__': main()
