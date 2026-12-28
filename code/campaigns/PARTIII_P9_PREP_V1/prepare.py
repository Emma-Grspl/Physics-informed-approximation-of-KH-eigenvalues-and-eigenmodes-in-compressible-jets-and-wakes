#!/usr/bin/env python3
"""P9 preparation only: seal the already-existing supervised anchors and C11 geometry."""
import argparse, csv, hashlib, json, os, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

RELEASE_SHA='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
PLAN_SHA='a940ab2e7d42749d974c28ad1c7e4ef2c5dad2fbb10100a2667ed23787bc60ec'
TRAIN_SHA='06c4c6c3eb59e385f2d0191f6b182b2c3d90d076c488a2ba29fb873039dbbb5f'
QUERY_SHA='b710c866888bf2314d92120079c12b4260a0f948ea85552b217a43a19644bba8'
REF_SHA='90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922'
A_TABLE='assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv'
C11='classical_ref/spectral/C11/reference_jet_all_full.csv'
Y=np.linspace(-15.,15.,751)
EXPECT={'A27':(27,27,0),'B46':(46,25,28),'B50':(50,29,30)}

def need(ok,msg):
    if not bool(ok): raise RuntimeError('P9_PREP_STOP: '+str(msg))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def verified(p,h):
    need(Path(p).is_file() and sha(p)==h,'SHA '+str(p))
    return Path(p)

def grid(z):
    need(z['y'].shape==Y.shape and np.allclose(z['y'],Y,rtol=0,atol=1e-10),'native grid')

def text(x):
    v=np.asarray(x)
    need(v.size==1,'scalar text')
    x=v.reshape(-1)[0]
    return x.decode() if isinstance(x,bytes) else str(x)

def check_labels(vals,expected,context):
    x=np.array(vals,float);r=np.array(expected,float)
    need(np.isfinite(x).all() and np.allclose(x,r,atol=1e-10,rtol=0),'label mismatch '+str(context))

def canon(p,branch):
    p=np.asarray(p,dtype=np.complex128)
    need(p.shape==Y.shape and np.isfinite(p).all(),'finite mode')
    need(abs(p[400])>1e-12,'gauge at y=1')
    p=p/p[400]
    s=-1 if branch=='A' else 1
    reflected=np.concatenate((s*p[750:375:-1],p[375:]))
    if branch=='A':need(abs(p[375])<=1e-8*max(1.,np.max(abs(p))),'odd center')
    return reflected,float(np.linalg.norm(reflected-p)/np.linalg.norm(p))

def coordkeys(a):
    return set(map(tuple,np.round(np.asarray(a,float),12)))

def prepare(stage,direct,out):
    need(not out.exists(),'output exists')
    need(out.parent.is_dir(),'output parent missing')
    release=verified(stage/'_release/RELEASE.sha256',RELEASE_SHA)
    index={}
    for line in release.read_text().splitlines():
        h,s=line.split('  ',1)
        need(s not in index,'duplicate release path '+s)
        index[s]=h
    access={}
    def source(s):
        s=str(s);p=Path(s)
        need(not p.is_absolute() and '..' not in p.parts,'unexpected source path '+s)
        need(s in index,'source not sealed '+s)
        f=stage/p
        if s not in access:
            verified(f,index[s]);access[s]=index[s]
        return f

    plan=json.loads(verified(direct/'PLAN.json',PLAN_SHA).read_text())
    need(plan['release_sha256']==RELEASE_SHA and plan['reference_manifest_sha256']==REF_SHA,'reference or release binding')
    need(plan['inputs']['TRAIN.csv']==TRAIN_SHA and plan['inputs']['QUERY_COORDINATES.csv']==QUERY_SHA,'input binding')
    train=pd.read_csv(verified(direct/'TRAIN.csv',TRAIN_SHA),float_precision='round_trip')
    query=pd.read_csv(verified(direct/'QUERY_COORDINATES.csv',QUERY_SHA),float_precision='round_trip')
    need(len(query)==2000 and query.sample_id.nunique()==2000,'P2 query count')
    need(query.groupby('branch').size().to_dict()=={'A':1000,'B':1000},'P2 branch counts')
    need(set(train.model)==set(EXPECT),'model names')
    need(len(train)==123,'logical anchor rows')
    need(np.isfinite(train[['Mach','alpha','cr','ci']]).all().all() and (train.ci>0).all(),'valid anchor spectrum')
    querykeys={b:coordkeys(query.loc[query.branch==b,['Mach','alpha']]) for b in ('A','B')}
    table=pd.read_csv(source(A_TABLE),float_precision='round_trip')
    need(len(table)==42,'A source parent size')
    support=pd.read_csv(source(C11),usecols=['branch','Mach','alpha'],float_precision='round_trip')
    need(set(support.branch)=={'A','B'},'C11 branches')
    support_arrays={}
    for b in ('A','B'):
        q=support.loc[support.branch==b,['Mach','alpha']].drop_duplicates().to_numpy(float)
        need(len(q)>=1000 and np.isfinite(q).all(),'C11 support '+b)
        need(not (coordkeys(q)&querykeys[b]),'C11/P2 overlap '+b)
        support_arrays[b]=q
    # Match the historical C2 physics assignment; shared overlap is intentional.
    support_arrays['B0']=support_arrays['B'][support_arrays['B'][:,1]<=.15+1e-12]
    support_arrays['B1']=support_arrays['B'][support_arrays['B'][:,1]>=.1/1.5-1e-12]
    need(len(support_arrays['B0']) and len(support_arrays['B1']),'expert support')
    tmp=Path(tempfile.mkdtemp(prefix='.P9_PREP_',dir=out.parent))
    summary={};provenance=[];all_fields={}
    try:
        for name,(n,n0,n1) in EXPECT.items():
            b=name[0]
            d=train.loc[train.model==name].reset_index(drop=True)
            need(len(d)==n and d.anchor_id.nunique()==n and len(coordkeys(d[['Mach','alpha']]))==n,'anchor uniqueness '+name)
            need((d.branch==b).all() and int(d.local_0.sum())==n0 and int(d.local_1.sum())==n1,'assignment '+name)
            need((d.local_0|d.local_1).all(),'unassigned anchor '+name)
            need(not (coordkeys(d[['Mach','alpha']])&querykeys[b]),'anchor/P2 overlap '+name)
            P=[]
            if b=='B':
                root=f'assets/anchors/C34_B_PAIRED_RELEASE_V1/N{n:03d}'
                data=source(f'{root}/TRAIN_B_{n}_MODES.npz')
                bt=pd.read_csv(source(f'{root}/TRAIN_B_{n}.csv'),float_precision='round_trip')
                need(len(bt)==n and bt.global_index.nunique()==n,'B CSV count')
                blob=np.load(data,allow_pickle=False)
            try:
                for r in d.itertuples(index=False):
                    expected=[r.Mach,r.alpha,r.cr,r.ci]
                    if b=='A':
                        row=table.iloc[int(r.anchor_id)]
                        need(str(row.branch)=='A','A table branch')
                        check_labels([row.Mach,row.alpha,row.cr_ref,row.ci_ref],expected,'A table')
                        historical=row.source=='C11_historical'
                        need(historical or row.source=='C30J42_new','A source type')
                        rel=str(Path('classical_ref/modal/C11/slices')/str(row.modal_slice_file)) if historical else str(row.modal_slice_file)
                        with np.load(source(rel),allow_pickle=False) as z:
                            grid(z);need(text(z['branch'])=='A','A modal branch')
                            if historical:
                                ix=np.flatnonzero(np.asarray(z['global_index']).reshape(-1)==int(row.global_index))
                                need(len(ix)==1,'A historical modal ID')
                                i=int(ix[0])
                                raw=np.atleast_2d(z['p_real'])[i]+1j*np.atleast_2d(z['p_imag'])[i]
                                val=lambda k:float(np.asarray(z[k]).reshape(-1)[0 if z[k].size==1 else i])
                            else:
                                need(int(np.asarray(z['candidate_id']).reshape(-1)[0])==int(row.candidate_id),'A candidate ID')
                                raw=np.asarray(z['p_real']).reshape(-1)+1j*np.asarray(z['p_imag']).reshape(-1)
                                val=lambda k:float(np.asarray(z[k]).reshape(-1)[0])
                            check_labels([val(k) for k in ('Mach','alpha','cr','ci')],expected,rel)
                    else:
                        z=blob;grid(z);need(text(z['branch'])=='B','B modal branch')
                        need(np.array_equal(bt.global_index.to_numpy(),np.asarray(z['global_index']).reshape(-1)),'B CSV/NPZ order')
                        ii=np.flatnonzero(np.asarray(z['global_index']).reshape(-1)==int(r.anchor_id))
                        need(len(ii)==1,'B global anchor ID');i=int(ii[0]);row=bt.iloc[i]
                        check_labels([row.Mach,row.alpha,row.cr_ref,row.ci_ref],expected,'B CSV')
                        check_labels([np.asarray(z[k]).reshape(-1)[i] for k in ('Mach','alpha','cr','ci')],expected,'B NPZ')
                        raw=z['p_real'][i]+1j*z['p_imag'][i]
                        rel=str(data.relative_to(stage))
                    p,err=canon(raw,b);P.append(p)
                    provenance.append(dict(model=name,anchor_id=int(r.anchor_id),source=rel,source_sha256=access[rel],raw_parity_relative_delta=err))
            finally:
                if b=='B':blob.close()
            P=np.asarray(P,dtype=np.complex128)
            need(P.shape==(n,751),'pressure shape '+name)
            all_fields[name]={int(i):p for i,p in zip(d.anchor_id,P)}
            np.savez_compressed(tmp/f'{name}.npz',y=Y,anchor_id=d.anchor_id.to_numpy(np.int64),Mach=d.Mach.to_numpy(float),alpha=d.alpha.to_numpy(float),cr=d.cr.to_numpy(float),ci=d.ci.to_numpy(float),local_0=d.local_0.to_numpy(bool),local_1=d.local_1.to_numpy(bool),p_real=P.real,p_imag=P.imag)
            summary[name]=dict(unique_anchors=n,expert0=n0,expert1=n1,shared=n0+n1-n,native_grid_points=751,anchor_overlap_p2=0)
            print('P9_ANCHORS_PASS',name,n,n0,n1,flush=True)
        a,b=all_fields['B46'],all_fields['B50']
        need(set(a)<=set(b),'B46 prefix membership')
        for k in a:need(np.array_equal(a[k],b[k]),'shared B pressure differs '+str(k))
        np.savez_compressed(tmp/'PHYSICS_COORDINATES.npz',**support_arrays)
        pd.DataFrame(provenance).to_csv(tmp/'SOURCE_PROVENANCE.csv',index=False)
        # No P2 labels, checkpoints or model output loaded; query coords used solely for exclusion check.
        info=dict(status='P9_PREP_INPUTS_PASS',models=summary,physics_coordinates={k:len(v) for k,v in support_arrays.items()},shared_B46_B50=46,logical_anchor_rows=123,branch_qualified_union=77,p2_geometry_overlap_rounded12=0,p2_plan_sha256=PLAN_SHA,p2_train_sha256=TRAIN_SHA,p2_query_sha256=QUERY_SHA,release_sha256=RELEASE_SHA,reference_manifest_sha256=REF_SHA,source_sha256=access,training_updates=0,new_shooting=0,new_inference=0,p2_reference_labels_read=False,historical_weights_loaded=False,scope='PREPARATION_ONLY; not yet P9 ablation results')
        info['artifacts']={p.name:sha(p) for p in tmp.iterdir()}
        (tmp/'MANIFEST.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
        items=sorted(tmp.iterdir())
        (tmp/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in items))
        with zipfile.ZipFile(tmp/'P9_PREP_REVIEW.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(tmp.iterdir()):
                if p.name!='P9_PREP_REVIEW.zip':z.write(p,p.name)
        need(not out.exists(),'output race');tmp.rename(out)
        print('P9_PREP_INPUTS_PASS',out,sha(out/'MANIFEST.json'),flush=True)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    x=a.parse_args()
    prepare(x.work/'Part_III_FINAL_STAGING_V1',x.work/'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218',x.out.resolve())
