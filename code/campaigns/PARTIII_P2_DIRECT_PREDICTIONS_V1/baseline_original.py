#!/usr/bin/env python3
"""Frozen TRAIN-only spectral interpolation and posthoc C52 scoring. Stdlib only."""
import argparse,csv,hashlib,io,json,math,statistics,zipfile
from pathlib import Path
from collections import defaultdict
SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
AUDIT_SHA='30c04120ea13093cb7b939e5c83672cff4827c557c4597bdf1540fd2de0a4e63'
BASE='results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1/'
REF=BASE+'C52_NATIVE_REFERENCE_BANK_V1/BANK/SPECTRUM.csv'
POINT=BASE+'C54_FINAL_SCORING_V2/POINTWISE.csv'
SPECS={'A27':('A',27,(12345,23456,34567),1.9,1.997), 'B46':('B',46,(12345,34567,54321),1.493,.998), 'B50':('B',50,(12345,34567,54321),1.493,.998)}
COUNTS={'A27':(27,), 'B46':(25,28), 'B50':(29,30)}

def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def rows(b): return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def write_csv(p,rr):
    need(bool(rr),p)
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def write_json(p,obj): p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def flag(s):
    need(s in ('True','False'),s);return s=='True'
def finite(*v):return all(math.isfinite(x) for x in v)
def read_verified(p,h):
    need(p.is_file() and not p.is_symlink(),p); b=p.read_bytes();need(sha_bytes(b)==h,'SHA '+str(p));return b

def training(audit,assignments):
    groups=defaultdict(list)
    for r in rows(audit):
        m=r['model'];need(m in SPECS,m);b,n,seeds,_,_=SPECS[m];s=int(r['seed']);need(r['branch']==b and s in seeds,'TRAIN metadata')
        i=int(r['anchor_id'] if b=='A' else r['global_index']);x,y,cr,ci=map(float,(r['Mach'],r['alpha'],r['cr_ref'],r['ci_ref']))
        need(finite(x,y,cr,ci) and y>0 and ci>0,'TRAIN finite');groups[m,s].append((i,x,y,cr,ci))
    train={};table=[]
    for m,(b,n,seeds,_,_) in SPECS.items():
        g=sorted(groups[m,seeds[0]]);need(len(g)==n and len({r[0] for r in g})==n and len({r[1:3] for r in g})==n,'unique TRAIN '+m)
        for s in seeds:need(sorted(groups[m,s])==g,'seed-dependent TRAIN '+m)
        if b=='A': local={i:(True,False) for i,*_ in g}
        else:
            local={}
            for s in seeds:
                current={}; amap={r[0]:r[1:3] for r in g}
                for r in rows(assignments[m,s]):
                    i=int(r['anchor_id']); xy=(float(r['Mach']),float(r['alpha']));need(i in amap and i not in current and all(abs(x-y)<=1e-12 for x,y in zip(xy,amap[i])),'assignment ID/coordinate '+m)
                    f=(flag(r['local_0']),flag(r['local_1']));need(any(f),'unassigned');current[i]=f
                need(set(current)==set(amap),'assignment coverage')
                if local:need(current==local,'seed-dependent assignments')
                local=current
        train[m]=[[r for r in g if local[r[0]][e]] for e in range(len(COUNTS[m]))]
        need(tuple(map(len,train[m]))==COUNTS[m],'local counts '+m)
        for i,x,y,cr,ci in g:table.append(dict(model=m,branch=b,anchor_id=i,Mach=x,alpha=y,cr=cr,ci=ci,local_0=local[i][0],local_1=local[i][1]))
    need(set(groups)=={(m,s) for m,v in SPECS.items() for s in v[2]},'TRAIN groups');return train,table

def query_coords(refbytes):
    q=[];seen=set()
    for r in rows(refbytes):
        b=r['branch'];i=int(r['sample_id']);x=float(r['Mach']);y=float(r['alpha']);need(b in ('A','B') and finite(x,y) and y>0 and i not in seen,'query invalid');seen.add(i);q.append(dict(branch=b,sample_id=i,Mach=x,alpha=y))
    need({r['sample_id'] for r in q if r['branch']=='A'}==set(range(2000)) and {r['sample_id'] for r in q if r['branch']=='B'}==set(range(2000,4000)),'C52 ids');return sorted(q,key=lambda r:r['sample_id'])

def predict(train,q):
    # This function only receives TRAIN labels and query coordinates, never C52 labels.
    output=[]
    for m,(b,n,seeds,dm,da) in SPECS.items():
        for r in q:
            if r['branch']!=b:continue
            x,y=r['Mach'],r['alpha'];e=int(b=='B' and y>.1);g=train[m][e]
            d=[((x-t[1])/dm)**2+((y-t[2])/da)**2 for t in g];j=min(range(len(g)),key=lambda k:(d[k],g[k][0]));near=g[j]
            if d[j]<1e-20:cr,ci=near[3:5]
            else:
                w=[max(v,1e-18)**-2 for v in d];sw=math.fsum(w);cr=math.fsum(v*t[3] for v,t in zip(w,g))/sw;ci=math.fsum(v*t[4] for v,t in zip(w,g))/sw
            for method,c1,c2 in [('NEAREST',near[3],near[4]),('IDW',cr,ci)]:
                need(finite(c1,c2) and c2>0,'interpolation');output.append(dict(model=m,method=method,**r,expert=e,n_local=len(g),nearest_anchor_id=near[0],nearest_d2=d[j],cr_pred=c1,ci_pred=c2))
    need(len(output)==12000,'prediction count');return output

def metrics(cr,ci,rr,ri,a):
    dr=abs(cr-rr);di=abs(ci-ri);reg_r=dr/max(abs(rr),.05);reg_i=di/max(abs(ri),.05);om=a*di
    ok=finite(cr,ci,dr,di,reg_r,reg_i,om) and ci>0 and dr<=.01 and reg_r<=.1 and di<=.01 and reg_i<=.1 and om<=.002
    return dict(cr_abs=dr,ci_abs=di,cr_reg=reg_r,ci_reg=reg_i,omega_i_abs=om,spectral=ok)
def quant(v,p):
    a=sorted(v);i=(len(a)-1)*p;j=int(i);return a[j]+(i-j)*(a[min(j+1,len(a)-1)]-a[j])
def score(pred,refbytes,pointbytes):
    refs={int(r['sample_id']):r for r in rows(refbytes)};scored=[];direct=[];lookup={};seen=set()
    for r in pred:
        t=refs[r['sample_id']];need(t['branch']==r['branch'] and float(t['Mach'])==r['Mach'] and float(t['alpha'])==r['alpha'],'scoring geometry');rr,ri=float(t['cr']),float(t['ci']);mm=metrics(r['cr_pred'],r['ci_pred'],rr,ri,r['alpha']);scored.append(dict(r,cr_ref=rr,ci_ref=ri,**mm));lookup[r['model'],r['method'],r['sample_id']]=mm['spectral']
    for r in csv.DictReader(io.StringIO(pointbytes.decode('utf-8-sig'))):
        if r['method']!='DIRECT' or r['pipeline']!='direct':continue
        b=r['branch'];m=b+r['budget'];s=int(r['seed']);i=int(r['sample_id']);need(m in SPECS and s in SPECS[m][2] and (m,s,i) not in seen,'direct identity');seen.add((m,s,i));t=refs[i];need(t['branch']==b and all(abs(float(r[k])-float(t[k]))<=1e-12 for k in ('Mach','alpha')),'direct geometry');rr,ri=float(t['cr']),float(t['ci']);need(abs(rr-float(r['cr_ref']))<=1e-12 and abs(ri-float(r['ci_ref']))<=1e-12,'direct reference');cr,ci=float(r['cr_pred']),float(r['ci_pred']);need(finite(cr,ci),'direct nonfinite');mm=metrics(cr,ci,rr,ri,float(t['alpha']));need(mm['spectral']==flag(r['spectral']),'C54 spectral parity');direct.append(dict(model=m,method='DIRECT',branch=b,seed=s,sample_id=i,Mach=float(t['Mach']),alpha=float(t['alpha']),cr_pred=cr,ci_pred=ci,cr_ref=rr,ci_ref=ri,**mm))
    need(len(direct)==18000 and seen=={(m,s,i) for m,v in SPECS.items() for s in v[2] for i,t in refs.items() if t['branch']==v[0]},'C54 coverage');summary=[];paired=[]
    for m in SPECS:
        for method in ('NEAREST','IDW','DIRECT'):
            rr=[r for r in (direct if method=='DIRECT' else scored) if r['model']==m and r['method']==method];n=len(rr);need(n==(6000 if method=='DIRECT' else 2000),'score count');g=dict(model=m,method=method,n=n,passed=sum(r['spectral'] for r in rr));g['rate']=g['passed']/n
            for k in ('cr_abs','ci_abs','cr_reg','ci_reg','omega_i_abs'):
                v=[r[k] for r in rr];g[k+'_median']=quant(v,.5);g[k+'_p95']=quant(v,.95)
            summary.append(g)
        for method in ('NEAREST','IDW'):
            for s in SPECS[m][2]:
                c=[0,0,0,0]
                for r in direct:
                    if r['model']==m and r['seed']==s:
                        a=r['spectral'];b=lookup[m,method,r['sample_id']];c[0 if a and b else 1 if a else 2 if b else 3]+=1
                need(sum(c)==2000,'pairing');paired.append(dict(model=m,baseline=method,seed=s,both=c[0],direct_only=c[1],baseline_only=c[2],neither=c[3]))
    return scored,direct,summary,paired

def run(root,out):
    stage=root/'release/Part_III_FINAL_STAGING_V1';audit=root/'documentation/PARTIII_TARGETED_AUDIT_V1_20261215_144607/TARGETED_REVIEW.zip';protocol=json.loads(Path(__file__).with_name('PROTOCOL.json').read_text());need(sha(stage/'_release/RELEASE.sha256')==SEAL,'release seal');need(sha(audit)==AUDIT_SHA,'targeted audit archive');need(not out.exists(),'output exists')
    with zipfile.ZipFile(audit) as z: trainbytes=z.read('FINAL_TRAIN_COORDINATES.csv')
    a={};paths=protocol['sources'];manifest={}
    for line in (stage/'_release/RELEASE.sha256').read_text().splitlines():
        h,p=line.split('  ',1);manifest[p]=h
    for k,v in paths.items():need(manifest.get(v['path'])==v['sha256'],'not sealed '+k)
    for k in ('ROUTER','SCORER'):
        v=paths[k];read_verified(stage/v['path'],v['sha256'])
    for m in ('B46','B50'):
        for s in SPECS[m][2]:
            v=paths[f'{m}_{s}'];a[m,s]=read_verified(stage/v['path'],v['sha256'])
    train,table=training(trainbytes,a);v=paths['C52'];refbytes=read_verified(stage/v['path'],v['sha256']);q=query_coords(refbytes)
    out.mkdir(parents=False);write_json(out/'PROTOCOL.json',protocol);write_csv(out/'TRAIN.csv',table);write_csv(out/'QUERY_COORDINATES.csv',q)
    # C52 values are not inputs to predict; only the projected coordinate records are passed.
    pred=predict(train,q);write_csv(out/'INITIALIZATIONS.csv',pred)
    freeze={p.name:sha(p) for p in (out/'PROTOCOL.json',out/'TRAIN.csv',out/'QUERY_COORDINATES.csv',out/'INITIALIZATIONS.csv')};write_json(out/'INITIALIZATION_FREEZE.json',freeze);print('INITIALIZATION_FREEZE_PASS',len(pred),flush=True)
    v=paths['C54'];pointbytes=read_verified(stage/v['path'],v['sha256']);scored,direct,summary,paired=score(pred,refbytes,pointbytes)
    for n,r in [('BASELINE_POINTWISE.csv',scored),('DIRECT_POINTWISE.csv',direct),('SUMMARY.csv',summary),('PAIRED.csv',paired)]:write_csv(out/n,r)
    write_json(out/'SUMMARY.json',dict(status='P1_RAW_SPECTRAL_COMPLETE',reference='C52 historical development, NOT blind',raw_baselines=12000,direct_reused=18000,training_updates=0,new_shooting=0,model_execution=0,summary=summary,protocol_sha256=freeze['PROTOCOL.json'],initializations_sha256=freeze['INITIALIZATIONS.csv']))
    for n,h in freeze.items():need(sha(out/n)==h,'freeze changed')
    files=sorted(p for p in out.iterdir() if p.is_file());(out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
    with zipfile.ZipFile(out/'P1_REVIEW.zip','x',zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/'SHA256SUMS']:z.write(p,p.name)
    print('C54_DIRECT_SPECTRAL_REPLAY_PASS',len(direct));print('P1_RAW_SPECTRAL_COMPLETE');print(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();run(args.root,args.out)
