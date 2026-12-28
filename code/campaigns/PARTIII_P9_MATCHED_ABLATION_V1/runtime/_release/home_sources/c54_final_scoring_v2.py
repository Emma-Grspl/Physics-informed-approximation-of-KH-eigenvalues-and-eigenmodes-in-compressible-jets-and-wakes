#!/usr/bin/env python3
"""Read-only C52 scoring of frozen C53 and direct evaluations. No solver/training.
Primary common FD4 prediction vs exact C52 q, plus native/grid241 legacy FD4
and exact/AD predicted q where stored. All attempts retained; no selection by REF.
"""
import argparse, csv, hashlib, importlib.util, json, math, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
BASE=Path('results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1')
OUT=BASE/'C54_FINAL_SCORING_V2'
REPLAY=BASE/'C54_A27_DIRECT_REPLAY_V1'
AUD=Path('code/scripts/analysis/c32_anchor_audit_v1.py')
AUD_SHA='22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820'
SCORE=BASE/'FINAL_SCORE_V1'
SCORE_SHA='07e2a66ff41e1804cdb604017865edf0184a38c8037b9bba80046541b0b4ad54'
BANK=BASE/'C52_NATIVE_REFERENCE_BANK_V1/BANK'
CERT=BASE/'C53_SHOOTING_CERTIFICATION_V1'
HOME=Path(__file__).resolve().parent
HAR=Path('code/scripts/analysis/c31_harmonized_metrics_fix1.py')
B50=Path('results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1')
Y=np.linspace(-15,15,751); HALF=np.linspace(0,15,376)
HASHES={HAR:'0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049',HOME/'c48_ab_harmonization_v1.py':'f915c71e091125a6a12d394721c9a2a7de295db81d7724de2a81fe251308b638',HOME/'c53_shooting_certification_v1.py':'9a4c2f993b3448c60ef9a2638fec266f45bd4fceb44f123addda648fc03ff1d2',HOME/'c47_ab_pinn_shooting_3seeds_v1.py':'005485d3145443977c99b54096e362fbe1d188ded61875a95beab074af3f58c1',HOME/'c47_ab_random_shooting_3seeds_v1.py':'9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf',BANK/'MANIFEST.json':'b17b3c0ab51a7c53c6c5efa1c539b4bf4153b1d66be0994c2cdc5d67f79cc46d',CERT/'FINAL/MANIFEST.json':'67eb757f516d9af1497f8356e08af4e335dbfac94c99a113ef9b8534291c90b9',BASE/'DIRECT_TIMING_V1/MANIFEST.json':'91ac84b1f8c8c06df1a51a43c2ba90195b54cdb05daad2f12d91853418032b09'}
B50HASH={12345:'c80d7f7b3d000ede67503ee9fe07277d8756527b99856983407dc5c890fd76a4',34567:'c92faa4bcc303f06080c2bfd849ff9de632a71936be9be8acf04e66659dd51c5',54321:'06565a12b9a3b0421e57f1aa19c4b8d628a5695c26ff2f1c12982165daee0f7f'}
B50CP={12345:'852bc1e5b330365eef4022b014dc99dfa959e252199641d550bb50d205e0379b',34567:'37b38f432c31adff9d1b0b7e26cc99d3accb5d1ac9159d2572b071ee73a70ef1',54321:'7135192e666ccd16db7db02a31d6eb99a5f833c50e882a45a7c2cdbae76e4a13'}
SOURCES={}
def need(ok,msg):
    if not bool(ok): raise RuntimeError('C54_STOP: '+str(msg))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,s):
    p=Path(p); need(p.is_file(),'missing '+str(p)); need(sha(p)==s,'SHA '+str(p)); SOURCES[str(p)]=s
def read(p): return json.loads(Path(p).read_text())
def imp(p,name):
    s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def manifest(p,hs):
    verify(p,hs); m=read(p)
    for n,s in m['artifacts_sha256'].items(): verify(p.parent/n,s)
    return m
def same(x,y,msg,tol=1e-12): need(np.allclose(x,y,rtol=0,atol=tol,equal_nan=False),msg)
def full(a,b,derivative=False):
    s=-1 if b=='A' else 1
    if derivative: s=-s
    return np.concatenate((s*a[:0:-1],a))
def overlap(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(abs(np.vdot(a,b))/den,0,1)) if den>0 and np.isfinite(den) else np.nan

def modal_exact(p,q,r,t,min_n=32):
    mask=(abs(Y)<=12+1e-12)&(abs(r)>.02*np.max(abs(r)))
    o=dict(mask_n=int(mask.sum()),p_rel=np.nan,p_overlap=np.nan,q_overlap=np.nan,q_rel=np.nan,modal=False)
    if mask.sum()<min_n or not np.isfinite(p).all() or not np.isfinite(q[mask]).all(): return o
    u,v=p[mask],r[mask]; a,b=q[mask],t[mask]
    if min(np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(a),np.linalg.norm(b))<=0:return o
    scale=np.vdot(u,v)/np.vdot(u,u)
    o.update(p_rel=float(np.linalg.norm(scale*u-v)/np.linalg.norm(v)),p_overlap=overlap(u,v),q_overlap=overlap(a,b),q_rel=float(np.linalg.norm(scale*a-b)/np.linalg.norm(b)))
    o['modal']=bool(o['p_rel']<=.35 and o['p_overlap']>=.90 and o['q_overlap']>=.80)
    return o

def score(h,har,c,p,q,ref,valid_root,valid_mode):
    row,r,t=ref; cr=complex(row.cr,row.ci); a=float(row.alpha)
    valid=bool(valid_root and np.isfinite(c)); dc=abs(c-cr) if valid else np.nan; di=abs(c.imag-cr.imag) if valid else np.nan; dr=abs(c.real-cr.real) if valid else np.nan
    common=bool(valid and c.imag>0 and di<=.01 and di/max(abs(cr.imag),.05)<=.1 and a*di<=.002)
    sp=bool(common and dr<=.01 and dr/max(abs(cr.real),.05)<=.1); hist=bool(common and dc/max(abs(cr),1e-12)<.02)
    out=dict(cr_pred=c.real if valid else np.nan,ci_pred=c.imag if valid else np.nan,cr_ref=cr.real,ci_ref=cr.imag,ci_abs=di,ci_reg=di/max(abs(cr.imag),.05),omega_i_abs=a*di,cr_abs=dr,cr_reg=dr/max(abs(cr.real),.05),c_complex_rel=dc/max(abs(cr),1e-12),spectral=sp,historical_spectral=hist,valid_root=valid,valid_mode=bool(valid_mode))
    # The historical metric is run on C52 pressure (not V55); preserve exact mask/FD4 code.
    if not valid_mode: p=np.full(Y.shape,np.nan+1j*np.nan)
    fd=h.deriv(p,.04); legacy=h.modal(p,r,Y); coarse=har.grid241(p,r,Y,h)
    def mp(d,pr,po,qo): return bool(d[pr]<=.35 and d[po]>=.9 and d[qo]>=.8)
    lm=mp(legacy,'p_rel','p_overlap','q_overlap_fd4'); cm=bool(mp(coarse,'grid241_p_rel','grid241_p_overlap','grid241_q_overlap') and coarse['grid241_mask_n']>=32)
    out.update(legacy,**coarse,historical_joint=bool(hist and lm and valid_mode),native_fd4_joint=bool(sp and lm and valid_mode),native32_fd4_joint=bool(sp and lm and legacy['mask_n']>=32 and valid_mode),grid241_fd4_joint=bool(sp and cm and valid_mode))
    for label,der in [('fd4_exactref',fd),('storedq_exactref',q)]:
        x=modal_exact(p,der,r,t) if der is not None and valid_mode else dict(mask_n=legacy['mask_n'],p_rel=np.nan,p_overlap=np.nan,q_overlap=np.nan,q_rel=np.nan,modal=False)
        out.update({label+'_'+k:v for k,v in x.items()}); out[label+'_joint']=bool(sp and valid_mode and x['modal']) if der is not None else None
    out['available_stored_q']=bool(q is not None and valid_mode)
    return out

def selftest(h,har):
    h.selftest(); har.selftest(h)
    from types import SimpleNamespace
    r=np.exp(-.1*Y**2+.2j*Y); q=(-.2*Y+.2j)*r; ref=(SimpleNamespace(cr=.5,ci=.1,alpha=.5),r,q)
    d=score(h,har,.5+.1j,(2-3j)*r,(2-3j)*q,ref,True,True)
    need(d['fd4_exactref_joint'] and d['storedq_exactref_joint'] and d['grid241_fd4_joint'],'exact gauge test')
    d=score(h,har,.5+.106j,r,q,ref,True,True); need(not d['fd4_exactref_joint'],'spectral fail')
    d=score(h,har,complex(np.nan,np.nan),r,None,ref,False,False); need(not d['fd4_exactref_joint'] and d['storedq_exactref_joint'] is None,'missing test')
    print('C54_SELFTEST_PASS',flush=True)

def load_bank():
    m=manifest(BANK/'MANIFEST.json',HASHES[BANK/'MANIFEST.json']); need(m['n_reference']==4000 and m['no_root_search'] is True,'C52 manifest')
    df=pd.read_csv(BANK/'SPECTRUM.csv',float_precision='round_trip'); need(np.array_equal(df.sample_id,np.arange(4000)),'C52 IDs'); refs={}
    for b,start in [('A',0),('B',2000)]:
        with np.load(BANK/f'MODES_{b}_2000.npz',allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],np.arange(start,start+2000)),'C52 mode IDs'); same(z['y'],Y,'C52 grid'); p=z['p_real']+1j*z['p_imag']; q=z['q_real']+1j*z['q_imag']
        need(p.shape==q.shape==(2000,751) and np.isfinite(p).all() and np.isfinite(q).all(),'C52 modes')
        for row,u,v in zip(df.iloc[start:start+2000].itertuples(index=False),p,q):
            need(row.branch==b and row.ci>0,'C52 branch'); refs[int(row.sample_id)]=(row,u,v)
    return refs

def direct_entries(p):
    entries=[]
    for b,s in p.GROUPS:
        rec=p.RECORDS[b][s]; em=Path(rec['em']); entries.append((b,int(s),27 if b=='A' else 46,em,rec['em_sha']))
    for s,hs in B50HASH.items():entries.append(('B',s,50,B50/f'N050_seed{s}'/'MANIFEST.json',hs))
    return entries

def load_direct_original(e,refs):
    b,s,budget,em,hs=e; m=manifest(em,hs); f=em.parent/'PREDICTIONS.npz'
    need('PREDICTIONS.npz' in m['artifacts_sha256'],'NO_SEALED_RAW_DIRECT_MODE '+str(f))
    d=pd.read_csv(em.parent/'POINTWISE.csv',float_precision='round_trip'); need('POINTWISE.csv' in m['artifacts_sha256'],'unsealed pointwise'); d=d.sort_values('sample_id').reset_index(drop=True)
    with np.load(f,allow_pickle=False) as z:
        ids=z['sample_id']; y=z['y']; c=z['cr']+1j*z['ci']; pp=z['p_real']+1j*z['p_imag']; qq=z['q_real']+1j*z['q_imag'] if 'q_real' in z.files and 'q_imag' in z.files else None
    want=np.arange(0,2000) if b=='A' else np.arange(2000,4000); need(np.array_equal(ids,want) and np.array_equal(d.sample_id,ids),'direct IDs'); need(c.shape==(2000,) and np.isfinite(c).all() and np.isfinite(pp).all(),'direct finite')
    need(np.array_equal(d.expert.to_numpy(),((d.alpha.to_numpy()>.1)&(b=='B')).astype(int)),'direct route'); same(d[['Mach','alpha']],[[refs[int(i)][0].Mach,refs[int(i)][0].alpha] for i in ids],'direct geometry'); same(c,d.cr_pred.to_numpy()+1j*d.ci_pred.to_numpy(),'direct spectral replay')
    if len(y)==376:
        same(y,HALF,'direct half grid'); pp=np.stack([full(v,b) for v in pp]); qq=np.stack([full(v,b,True) for v in qq]) if qq is not None else None
    else:same(y,Y,'direct full grid')
    need(pp.shape==(2000,751) and (qq is None or qq.shape==pp.shape and np.isfinite(qq).all()),'direct shape')
    if budget==50:
        report=read(em.parent.with_name(em.parent.name+'_REPORT.json')); need(report['eval_manifest_sha256']==hs and report['checkpoint_sha256']==B50CP[s] and report['seed']==s and report['reference_scope']=='DEVELOPMENT_NOT_BLIND','B50 report identity')
        verify(Path(report['checkpoint']),B50CP[s]); SOURCES[str(em.parent.with_name(em.parent.name+'_REPORT.json'))]=sha(em.parent.with_name(em.parent.name+'_REPORT.json'))
    return d,c,pp,qq

def replay_a(p,h):
    need(not REPLAY.exists(),'replay exists')
    verify(AUD,AUD_SHA); a=imp(AUD,'c54_audit_predictor')
    sm=manifest(SCORE/'MANIFEST.json',SCORE_SHA)
    tm=manifest(BASE/'DIRECT_TIMING_V1/MANIFEST.json',HASHES[BASE/'DIRECT_TIMING_V1/MANIFEST.json'])
    protocol,ph=p.locked()
    need(sm['source_sha256'][str(p.RUN/'PROTOCOL.json')]==ph and tm['protocol_sha256']==ph,'C47 protocol identity')
    verify(p.RUN/'PROTOCOL.json',ph)
    for name,digest in protocol['runtime_sources_sha256'].items(): verify(name,digest)
    k=p.r.load_kernel(); k.torch_setup()
    td=pd.read_csv(BASE/'DIRECT_TIMING_V1/POINTWISE.csv',float_precision='round_trip')
    inp=p.RUN/'inputs/A.npz'; verify(inp,protocol['input_sha256']['A'])
    ids,xy,y=p.r.geometry(inp,'A'); need(np.array_equal(ids,np.arange(2000)),'A IDs'); same(y,HALF,'A geometry grid')
    tmp=Path(tempfile.mkdtemp(prefix='.C54_A27_REPLAY_',dir=BASE))
    groups={}
    # First generate predictions only from geometry and frozen model; labels used only afterwards for replay audit.
    for seed in (12345,23456,34567):
        p.expected('A',seed); rec=p.RECORDS['A'][seed]; em=Path(rec['em']); m=manifest(em,rec['em_sha'])
        f=p.RUN/'inputs'/f'A_{seed}_SPECTRUM.npz'; verify(f,protocol['spectrum_sha256'][str(f.relative_to(p.RUN))])
        with np.load(f,allow_pickle=False) as z:
            need(np.array_equal(z['sample_id'],ids) and np.all(z['expert']==0),'sealed spectrum IDs/route'); sealed=z['cr']+1j*z['ci']
        models=p.models('A',seed); need(len(models)==1,'A model count'); model=models[0]; model.eval().requires_grad_(False)
        c=[]; pp=[]; qq=[]
        for i,(M,alpha) in enumerate(xy):
            v,u,w=a.predict(model,float(M),float(alpha)); c.append(v); pp.append(u); qq.append(w)
            if (i+1)%500==0: print('A27_REPLAY_PROGRESS',seed,i+1,flush=True)
        c=np.asarray(c); pp=np.asarray(pp); qq=np.asarray(qq)
        same(c,sealed,'sealed spectral replay'); need(pp.shape==qq.shape==(2000,751) and np.isfinite(pp).all() and np.isfinite(qq).all(),'A replay modes')
        same(pp[:,400],1.,'A replay gauge'); need(np.max(abs(pp[:,375]))<=1e-8,'A raw center')
        t=td[(td.branch=='A')&(td.seed==seed)].sort_values('sample_id'); need(np.array_equal(t.sample_id,ids),'timing IDs'); same(t.cr_pred.to_numpy()+1j*t.ci_pred.to_numpy(),c,'timing spectrum'); same(t[['Mach','alpha']],xy,'timing geometry')
        d=pd.read_csv(em.parent/'POINTWISE.csv',float_precision='round_trip').sort_values('sample_id').reset_index(drop=True); need(np.array_equal(d.sample_id,ids),'historic IDs'); same(d[['Mach','alpha']],xy,'historic geometry'); same(d.cr_pred.to_numpy()+1j*d.ci_pred.to_numpy(),c,'historic spectrum')
        f=tmp/f'A_{seed}_PREDICTIONS.npz'; np.savez_compressed(f,sample_id=ids,y=Y,cr=c.real,ci=c.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag)
        groups[str(seed)]={'evaluation_manifest':str(em),'evaluation_sha256':rec['em_sha'],'n':2000,'file':f.name,'sha256':sha(f)}
    # Independent comparison to the historical frozen pointwise modal metrics. No predictions modified.
    vpath=h.V55/'MANIFEST_V55_QC_PROVISIONAL.json'; verify(vpath,sm['source_sha256'][str(vpath)]); v=read(vpath)
    mp=h.V55/'MODES_A_2000_QC_PROVISIONAL.npz'; verify(mp,v['output_sha256'][mp.name]); verify(mp,sm['source_sha256'][str(mp)])
    with np.load(mp,allow_pickle=False) as z:
        need(np.array_equal(z['sample_id'],ids),'V55 replay audit IDs'); same(z['y'],y,'V55 replay audit grid'); rr,yy=h.reflect(z['p_real']+1j*z['p_imag'],z['y'],'A')
    for seed,g in groups.items():
        d=pd.read_csv(Path(g['evaluation_manifest']).parent/'POINTWISE.csv',float_precision='round_trip').sort_values('sample_id').reset_index(drop=True)
        with np.load(tmp/g['file'],allow_pickle=False) as z: pp=z['p_real']+1j*z['p_imag']; qq=z['q_real']+1j*z['q_imag']
        rows=[]
        for u,w,r in zip(pp,qq,rr):
            x=h.modal(u,r,yy); ad=a.modal(u,r,w,a.fd(r)); x.update(q_overlap_ad=ad['q_overlap'],q_rel_ad=ad['q_rel']); rows.append(x)
        x=pd.DataFrame(rows); errors={}
        for col in ('p_rel','p_overlap','q_overlap_fd4','q_overlap_ad','q_rel_ad'):
            need(col in d,'missing historical metric '+col); same(x[col],d[col],'historical modal replay '+seed+' '+col,tol=1e-8); errors[col]=float(np.max(abs(x[col]-d[col])))
        flags=(x.p_rel<=.35)&(x.p_overlap>=.9)&(x.q_overlap_fd4>=.8)
        need(np.array_equal(flags,h.flags(d,'modal_pass_fd4')),'historical FD4 classification '+seed)
        adflags=(x.p_rel<=.35)&(x.p_overlap>=.9)&(x.q_overlap_ad>=.8)
        need(np.array_equal(adflags,h.flags(d,'modal_pass_ad')),'historical AD classification '+seed)
        g['historical_metric_max_abs_differences']=errors; g['historical_modal_flags_exact']=True
        print('A27_HISTORICAL_REPLAY_PASS',seed,errors,flush=True)
    # Explicitly record the frozen C47 protocol, including its checkpoint commitments; p.models/expected verifies them.
    man=dict(status='A27_FROZEN_DIRECT_REPLAY_COMPLETE',n=6000,groups=groups,protocol_sha256=ph,source_sha256=dict(SOURCES),predictor_sha256=AUD_SHA,script_sha256=sha(__file__),new_training=0,new_shooting=0,reference_labels_used_for_inference=False,historical_reference_used_only_for_posthoc_replay_audit=True,artifacts_sha256={f.name:sha(f) for f in tmp.iterdir()})
    for path,hs in SOURCES.items(): need(sha(path)==hs,'source changed '+path)
    (tmp/'MANIFEST.json').write_text(json.dumps(man,indent=2,sort_keys=True,allow_nan=False)+'\n'); need(not REPLAY.exists(),'replay output appeared'); tmp.rename(REPLAY)
    print('A27_REPLAY_COMPLETE',6000,sha(REPLAY/'MANIFEST.json'),flush=True)

def load_direct(e,refs):
    b,s,budget,em,hs=e
    if b!='A': return load_direct_original(e,refs)
    m=manifest(em,hs)
    need('POINTWISE.csv' in m['artifacts_sha256'],'unsealed A pointwise')
    rp=REPLAY/'MANIFEST.json'; rm=read(rp); verify(rp,sha(rp)); need(rm['status']=='A27_FROZEN_DIRECT_REPLAY_COMPLETE' and rm['n']==6000 and rm['script_sha256']==sha(__file__) and rm['predictor_sha256']==AUD_SHA,'replay manifest')
    need(rm['new_training']==rm['new_shooting']==0 and rm['reference_labels_used_for_inference'] is False,'replay scope')
    for name,digest in rm['source_sha256'].items(): verify(name,digest)
    for name,digest in rm['artifacts_sha256'].items(): verify(REPLAY/name,digest)
    g=rm['groups'][str(s)]; need(g['evaluation_manifest']==str(em) and g['evaluation_sha256']==hs and g['historical_modal_flags_exact'],'replay identity')
    f=REPLAY/g['file']; verify(f,g['sha256'])
    d=pd.read_csv(em.parent/'POINTWISE.csv',float_precision='round_trip').sort_values('sample_id').reset_index(drop=True)
    with np.load(f,allow_pickle=False) as z:
        ids=z['sample_id']; same(z['y'],Y,'A replay grid'); c=z['cr']+1j*z['ci']; pp=z['p_real']+1j*z['p_imag']; qq=z['q_real']+1j*z['q_imag']
    need(np.array_equal(ids,np.arange(2000)) and np.array_equal(d.sample_id,ids),'A replay IDs'); same(d[['Mach','alpha']],[[refs[int(i)][0].Mach,refs[int(i)][0].alpha] for i in ids],'A geometry'); same(c,d.cr_pred.to_numpy()+1j*d.ci_pred.to_numpy(),'A replay spectrum'); need(pp.shape==qq.shape==(2000,751) and np.isfinite(pp).all() and np.isfinite(qq).all(),'A replay modes')
    if 'expert' in d: need(np.all(d.expert==0),'A expert')
    return d,c,pp,qq

def preflight(p,refs):
    missing=[]
    for e in direct_entries(p):
        try: d,c,pp,qq=load_direct(e,refs); print('DIRECT_RAW_PASS',*e[:3],len(d),'STORED_Q',qq is not None,flush=True)
        except Exception as ex: missing.append((e[:3],str(ex))); print('DIRECT_RAW_BLOCKED',e[:3],repr(ex),flush=True)
    return missing

def run(h,har,cert,p,refs,shoot_only=False):
    need(not OUT.exists(),'output exists'); cm=manifest(CERT/'FINAL/MANIFEST.json',HASHES[CERT/'FINAL/MANIFEST.json']); need(cm['reference_labels_read'] is False and cm['n_attempts']==36000,'cert manifest')
    verify(CERT/'PLAN.json',cm['plan_sha256']); plan=read(CERT/'PLAN.json'); need(plan==cert.make_plan(),'certification input provenance changed')
    final=[json.loads(line) for line in (CERT/'FINAL/RESULTS.jsonl').open()]; need(len(final)==36000,'cert final rows'); counts=Counter(); rows=[]; timing=[]; n=0
    geo={(name,b):cert.geom(BASE/name,b) for name in cert.PROTOCOLS for b in ('A','B')}
    for i in range(360):
        d=CERT/'chunks'/f'{i:04d}'; verify(d/'RESULT.json',cm['chunks'][str(i)]); obj=read(d/'RESULT.json'); need(obj['task']==i and obj['plan_sha256']==cm['plan_sha256'],'cert chunk'); verify(d/'MODES.npz',obj['mode_sha256'])
        with np.load(d/'MODES.npz',allow_pickle=False) as z:
            same(z['y'],HALF,'cert grid'); j=0
            for e in plan['entries'][2*i:2*i+2]:
                name,b,s=e['campaign'],e['branch'],e['seed']; cases,old=cert.source_chunk(BASE/name,e,geo[name,b],plan['raw_limits'][name]); mf=read(BASE/name/'chunks'/e['name']/'MANIFEST.json')
                for t,op in zip(cases,old):
                    r=obj['results'][j]; need(dict(r,task=i,cpu_model=obj['cpu_model'])==final[n] and r['target']==t and r['campaign']==name and r['seed']==s and r['source_manifest_sha256']==e['manifest_sha256'],'cert row identity'); j+=1;n+=1
                    sid=t['sample_id']; ref=refs[sid]; same([t['Mach'],t['alpha']],[ref[0].Mach,ref[0].alpha],'shoot coords'); need(ref[0].branch==b,'shoot branch'); counts[f'{name}:{b}:{r["status"]}']+=1
                    root=t['root_accepted']; vm=t['modal_available'] and root; c=complex(t['cr'],t['ci']) if root else complex(np.nan,np.nan); raw=h.reflect(op,HALF,b)[0] if vm else full(op,b); orig=r['original_certified']; refined=r['refined_certified']; eligible=orig or refined
                    meta=dict(method=name,branch=b,seed=s,budget=27 if name=='PINN_SEEDED' and b=='A' else 46 if name=='PINN_SEEDED' else 0,sample_id=sid,Mach=t['Mach'],alpha=t['alpha'],cert_status=r['status'],historical_qc=t['historical_qc'],original_certified=orig,refined_certified=refined,original_cpu=mf['cpu_model'],cert_cpu=obj['cpu_model'])
                    a=score(h,har,c,raw,None,ref,root,vm); a.update(meta,pipeline='original',total_s=t['historical_total_s']); rows.append(a)
                    # Original-certified gate without substituting reconstructed output.
                    ac=dict(a,pipeline='original_certified',total_s=t['historical_total_s']+r['certification_s']);
                    for key in list(ac):
                        if key.endswith('_joint'): ac[key]=bool(ac[key] and orig) if ac[key] is not None else None
                    rows.append(ac)
                    cc=complex(r['refined_cr'],r['refined_ci']) if refined else c; pp=full(z[r['mode_key']+'_p'],b) if eligible else np.full(Y.shape,np.nan+1j*np.nan); qq=full(z[r['mode_key']+'_q'],b,True) if eligible else None
                    aa=score(h,har,cc,pp,qq,ref,eligible,eligible); aa.update(meta,pipeline='augmented',total_s=t['historical_total_s']+r['certification_s']+r['refinement_extra_s']); aa['storedq_exactref_joint']=bool(aa['storedq_exactref_joint']); rows.append(aa)
                    delta=abs(cc-c) if eligible else np.nan; timing.append(dict(meta,historical_total_s=t['historical_total_s'],certification_s=r['certification_s'],refinement_extra_s=r['refinement_extra_s'],root_delta=delta,contour_max_correction=r['diagnostics'].get('contour',{}).get('max_correction'),errors=json.dumps(r['errors'],sort_keys=True)))
        need(j==100,'chunk coverage')
        if i%60==59:print('C54_SHOOTING_PROGRESS',n,flush=True)
    need(n==36000 and dict(counts)==cm['counts'],'cert counts');
    if not shoot_only:
        tm=manifest(BASE/'DIRECT_TIMING_V1/MANIFEST.json',HASHES[BASE/'DIRECT_TIMING_V1/MANIFEST.json']); td=pd.read_csv(BASE/'DIRECT_TIMING_V1/POINTWISE.csv',float_precision='round_trip')
        for e in direct_entries(p):
            b,s,budget,_,_=e; d,c,pp,qq=load_direct(e,refs); tt=td[(td.branch==b)&(td.seed==s)].sort_values('sample_id').reset_index(drop=True) if budget!=50 else None
            if tt is not None:
                need(np.array_equal(tt.sample_id,d.sample_id),'timing IDs'); same(tt.cr_pred.to_numpy()+1j*tt.ci_pred.to_numpy(),c,'timing spectral alignment')
            for j,row in enumerate(d.itertuples(index=False)):
                a=score(h,har,c[j],pp[j],None if qq is None else qq[j],refs[int(row.sample_id)],True,True); a.update(method='DIRECT',branch=b,seed=s,budget=budget,sample_id=int(row.sample_id),Mach=row.Mach,alpha=row.alpha,pipeline='direct',total_s=np.nan if tt is None else float(tt.total_s.iloc[j]),original_cpu=None if tt is None else tm['cpu_model']); rows.append(a)
            print('C54_DIRECT_COMPLETE',b,s,budget,flush=True)
    df=pd.DataFrame(rows); keys=['method','branch','budget','seed','pipeline']; need(not df.duplicated(keys+['sample_id']).any(),'duplicate score'); groups=df.groupby(keys,dropna=False); need((groups.size()==2000).all(),'group coverage'); need(len(df)==108000+(0 if shoot_only else 18000),'row count')
    cols=[x for x in df.columns if x.endswith('_joint')]; summary=[]
    for k,g in groups:
        r=dict(zip(keys,k),n=len(g));
        for col in cols:
            available=g[col].notna(); r[col+'_available']=int(available.sum()); r[col+'_pass']=int(g.loc[available,col].astype(bool).sum()); r[col+'_pct_all']=100*r[col+'_pass']/len(g) if available.any() else np.nan
        t=g.total_s.dropna(); r.update(mean_s=t.mean(),median_s=t.median(),p95_s=t.quantile(.95),timing_n=len(t)); summary.append(r)
    sm=pd.DataFrame(summary); pooled=sm.groupby(['method','branch','budget','pipeline'],dropna=False)[[x+'_pct_all' for x in cols]].agg(['mean','std']); pooled.columns=['_'.join(x) for x in pooled.columns]; pooled=pooled.reset_index()
    tmp=Path(tempfile.mkdtemp(prefix='.C54_',dir=BASE)); df.to_csv(tmp/'POINTWISE.csv',index=False); sm.to_csv(tmp/'PER_SEED.csv',index=False); pooled.to_csv(tmp/'POOLED.csv',index=False); pd.DataFrame(timing).to_csv(tmp/'SHOOTING_DIAGNOSTICS.csv',index=False)
    for path,hs in SOURCES.items(): need(sha(path)==hs,'source changed '+path)
    man=dict(status='C54_SCORING_COMPLETE' if not shoot_only else 'C54_SHOOTING_ONLY_COMPLETE',n_rows=len(df),n_original_attempts=36000,script_sha256=sha(__file__),sources=SOURCES,reference='C52',training_updates=0,new_shooting=0,A27_scope='frozen model replay audited against historical pointwise metrics; original timing retained',primary_common='native mask >2% max pressure, |y|<=12, min32; FD4 predicted q versus exact reference q; harmonized spectral + positivity',storedq='native stored derivative versus exact reference; unavailable originals not evaluated for this metric; augmented failures counted in denominator and explicitly marked false',legacy='C52 pressure with unchanged historical FD4 and grid241 proxy',timing='separate historical/certification/refinement CPU identities; no hardware equivalence assumed; no B50 timing',B50_scope='DEVELOPMENT_NOT_BLIND',artifacts_sha256={f.name:sha(f) for f in tmp.iterdir()})
    (tmp/'MANIFEST.json').write_text(json.dumps(man,indent=2,sort_keys=True,allow_nan=False)+'\n'); need(not OUT.exists(),'output exists');tmp.rename(OUT);print('C54_COMPLETE',len(df),sha(OUT/'MANIFEST.json'),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--mode',choices=['selftest','replay-a','preflight','run'],required=True);args=a.parse_args();
    for f in (HAR,HOME/'c48_ab_harmonization_v1.py'):verify(f,HASHES[f])
    h=imp(HAR,'c54_h');har=imp(HOME/'c48_ab_harmonization_v1.py','c54_har');selftest(h,har)
    if args.mode=='selftest':return
    need(Path.cwd().name=='Part_III','repo cwd')
    for f,hs in HASHES.items():verify(f,hs)
    p=imp(HOME/'c47_ab_pinn_shooting_3seeds_v1.py','c54_pinn')
    if args.mode=='replay-a': replay_a(p,h); return
    c=imp(HOME/'c53_shooting_certification_v1.py','c54_cert');refs=load_bank(); missing=preflight(p,refs); need(not missing,('direct preflight',missing));print('C54_PREFLIGHT_PASS',flush=True)
    if args.mode=='run':run(h,har,c,p,refs)
if __name__=='__main__':main()
