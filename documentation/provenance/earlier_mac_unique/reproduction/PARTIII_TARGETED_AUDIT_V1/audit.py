#!/usr/bin/env python3
"""Read-only targeted audit, no model imports, no pickle, no numerical solver."""
import argparse, ast, csv, hashlib, io, json, math, os, re, tarfile, zipfile
from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter
import numpy as np

HERE=Path(__file__).resolve().parent
SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
TAR_SHA='54a4045326adbc834611d0c37c9758dbdad6180b165abca5533b9a1502bfb445'
A42='assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv'
B34='assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv'
EVAL=B34.replace('ANCHORS','EVAL')
SPECTRUM='classical_ref/spectral/C11/reference_jet_all_full.csv'
V55='results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
C52='results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1/C52_NATIVE_REFERENCE_BANK_V1/BANK/SPECTRUM.csv'
B42='assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1/TRAIN_B_42.csv'
B46='assets/anchors/C34_B_PAIRED_RELEASE_V1/N046/TRAIN_B_46.csv'
B50='assets/anchors/C34_B_PAIRED_RELEASE_V1/N050/TRAIN_B_50.csv'
A_PREFIX='results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed{}'
B_PREFIX={'B46':'results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed{}','B50':'results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed{}'}
FP={'validation':'636dfc6cdf94f2c4f1955682c2c64aca26ed4eb7fdb39f3710b6f6372bea620a','spectral_extra':'a3d1d40cf8e551fce203f1ac7365918134a3fba0210f907a646cb522a7c672e3','phys':'308ab0cfbf6be0ca44bd210f99fb6dbeaf603f659c8472b7288d632f0f3d8a72'}

def need(ok,msg):
 if not ok: raise RuntimeError('STOP: '+str(msg))
def sha(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def rel(s):
 p=PurePosixPath(s);need(not p.is_absolute() and '..' not in p.parts and str(p) not in ('','.','..'),'unsafe path '+s);return str(p)
def clean(o):
 if isinstance(o,float) and not math.isfinite(o):return str(o)
 if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
 if isinstance(o,(list,tuple)):return [clean(v) for v in o]
 return o
def jdump(p,o):p.write_text(json.dumps(clean(o),indent=2,sort_keys=True,allow_nan=False)+'\n')
def csvrows(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def csvout(p,rows,fields):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def jl(p,rows):
 with p.open('w',encoding='utf-8') as f:
  for r in rows:f.write(json.dumps(clean(r),allow_nan=False)+'\n')
def xy(rows):return np.array([[float(r['Mach']),float(r['alpha'])] for r in rows],dtype=float).reshape(-1,2)
def keys(a):return {(round(float(x[0]),10),round(float(x[1]),10)) for x in a}
def fp(rows):return sha('\n'.join(f'{r["global_index"]}|{float(r["Mach"]):.12g}|{float(r["alpha"]):.12g}' for r in rows).encode())
def split(anchors,ev,spec,test):
 # Reimplementation of the historical pure-data build_split in c31_b35_joint_compare_v1.py.
 need(len(anchors)==34 and len(ev)==5369,'B34 split lengths')
 ka,ke=keys(xy(anchors)),keys(xy(ev));need(len(ka)==34 and len(ke)==5369 and not ka&ke,'B34 overlap')
 need(len({r['global_index'] for r in anchors+ev})==5403,'C11 global IDs')
 kt=keys(xy(test));need(len(test)==4000 and len(keys(xy([r for r in test if r['branch']=='B'])))==2000,'V55 count')
 need(not ((ka|ke)&kt),'C11 vs V55 overlap')
 def stratum(r):return int(np.searchsorted((.005,.01,.05,.15),float(r['alpha']),side='right'))
 def hkey(r,salt):return sha(f'20261121|{salt}|{r["global_index"]}|{float(r["Mach"]):.12g}|{float(r["alpha"]):.12g}'.encode('ascii'))
 g=defaultdict(list)
 for r in ev:g[stratum(r)].append(r)
 val=[];pool=[];extra=[]
 for k in range(5):
  v=sorted(g[k],key=lambda r:hkey(r,'validation'));n=max(1,round(.2*len(v)));val+=v[:n];pool+=v[n:]
 for k,n in enumerate((24,24,32,24,24)):
  sub=sorted([r for r in pool if stratum(r)==k],key=lambda r:hkey(r,'spectral_extra'))
  x=np.array([[float(r['Mach'])/1.493,math.log10(float(r['alpha']))] for r in sub]);ax=np.array([[float(r['Mach'])/1.493,math.log10(float(r['alpha']))] for r in anchors]);x[:,1]=(x[:,1]-x[:,1].min())/max(float(np.ptp(x[:,1])),1e-12);lo=math.log10(min(float(r['alpha']) for r in sub));hi=math.log10(max(float(r['alpha']) for r in sub));ax[:,1]=(ax[:,1]-lo)/max(hi-lo,1e-12)
  d=((x[:,None,:]-ax[None,:,:])**2).sum(2).min(1)
  for _ in range(n):
   j=int(np.argmax(d));extra.append(sub[j]);d=np.minimum(d,((x-x[j])**2).sum(1));d[j]=-1.
 kv=keys(xy(val));phys=[r for r in spec if r['branch']=='B' and (round(float(r['Mach']),10),round(float(r['alpha']),10)) not in kv|kt]
 return {'validation':val,'spectral_extra':extra,'phys':phys}

class Sources:
 def __init__(self,root):
  self.root=root;self.stage=(root/'release/Part_III_FINAL_STAGING_V1').resolve();self.tar=root/'historical/HISTORICAL_SUPPLEMENT_V1.tar';self.index={(r['source'],r['path']):r for r in json.loads((HERE/'SOURCE_INDEX.json').read_text())};self.bysha=defaultdict(list)
  for k,r in self.index.items():self.bysha[r['sha256']].append(k)
  need(sha_file(self.stage/'_release/RELEASE.sha256')==SEAL,'release seal')
  self.sealed={p:h for h,p in [l.split('  ',1) for l in (self.stage/'_release/RELEASE.sha256').read_text().splitlines()]}
  proof=json.loads((root/'documentation/cleanup/PHASE3_LOCAL_PROOF.json').read_text());need(proof['status']=='LOCAL_SUPPLEMENT_PASS' and proof['regular_members']==7710 and proof['release_manifest_sha256']==SEAL and proof['archive_sha256']==TAR_SHA and self.tar.stat().st_size==proof['archive_bytes'],'historical proof/size')
  plan=root/'documentation/cleanup/PARTIII_CLEANUP_PHASE3_V1/PLAN.csv';need(sha_file(plan)==proof['plan_sha256']=='d82c39b5d6beb618e3f5b013d3f6cc7e4b2a78042bdaa22f5f082cd1c00e9ca7','historic plan')
  historical={r['path']:r['sha256'] for r in csvrows(plan.read_bytes()) if r['action']=='KEEP_SUPPLEMENT'}
  need(len(self.sealed)==14073 and len(historical)==7710,'source counts')
  need({p:r['sha256'] for (src,p),r in self.index.items() if src=='release'}==self.sealed,'release index mismatch')
  need({p:r['sha256'] for (src,p),r in self.index.items() if src=='historical'}==historical,'historical index mismatch')
  self.t=tarfile.open(self.tar,'r:');self.members={rel(m.name):m for m in self.t.getmembers() if m.isfile()};need(set(self.members)==set(historical),'historical member set');self.verified=set()
 def read(self,s,p):
  p=rel(p);r=self.index[(s,p)]
  if s=='release':
   q=self.stage/p;need(q.is_file() and not q.is_symlink() and q.resolve()==q,'unsafe release path '+p);need(self.sealed.get(p)==r['sha256'],'sealed index mismatch '+p);b=q.read_bytes()
  else:
   m=self.members[p];need(m.size==int(r['bytes']),'tar size '+p)
   with self.t.extractfile(m) as f:b=f.read()
  need(len(b)==int(r['bytes']) and sha(b)==r['sha256'],'content SHA '+s+':'+p);self.verified.add((s,p));return b
 def rows(self,p):return csvrows(self.read('release',p))
 def json(self,p):return json.loads(self.read('release',p))
 def npz(self,p,s='release'):return np.load(io.BytesIO(self.read(s,p)),allow_pickle=False)

def branch_hint(p):
 # Only a hint; no ID namespace or branch attribution from a bare integer.
 parts=re.findall(r'(?:^|[/_.-])(?:branch|branche)?([AB])(?:[/_.-]|$)',p,re.I)
 vals={x.upper() for x in parts};return next(iter(vals)) if len(vals)==1 else '?'
def branch_array(z,n,p):
 if 'branch' not in z.files:return np.full(n,branch_hint(p)), 'PATH_HINT' if branch_hint(p)!='?' else 'UNRESOLVED'
 a=np.asarray(z['branch']).reshape(-1);need(a.size in (1,n),'branch length')
 def norm(x):
  if isinstance(x,bytes):x=x.decode('ascii')
  return str(x).strip().upper()
 a=np.array([norm(v) for v in a]);a=np.repeat(a,n) if a.size==1 else a
 return a,'EXPLICIT_ARRAY'
def role_hint(p,k):
 p=p.lower();k=k.lower()
 if 'physics' in k or re.search(r'phys(?:ics)?[_/]|colloc',p):return 'PHYSICS_CANDIDATE'
 if re.search(r'validation|holdout|eval_',p):return 'VALIDATION_OR_EVAL_CANDIDATE'
 if 'ref2000' in p or 'test' in p or 'c52_native_reference_bank' in p:return 'TEST_OR_REFERENCE_CANDIDATE'
 if 'anchor' in k or re.search(r'train|anchor',p):return 'SUPERVISION_CANDIDATE'
 return 'UNCLASSIFIED'
def npz_sets(z,p):
 files=set(z.files);out=[]
 def add(k,x,certainty):
  x=np.asarray(x);need(x.ndim==2 and x.shape[1]==2 and x.dtype.kind in 'fiu','invalid coordinate matrix '+k)
  x=x.astype(float);need(np.isfinite(x).all(),'nonfinite coordinates '+k)
  br,bs=branch_array(z,len(x),p);out.append((k,x,br,bs,certainty))
 lower={k.lower():k for k in files};m=next((lower[k] for k in ('mach','mach_number') if k in lower),None);a=lower.get('alpha')
 if m and a:
  aa=np.asarray(z[a]).reshape(-1);mm=np.asarray(z[m]).reshape(-1);n=max(len(aa),len(mm));need(len(aa) in (1,n) and len(mm) in (1,n),'Mach/alpha length');add('Mach_alpha',np.column_stack((np.broadcast_to(mm,(n,)),np.broadcast_to(aa,(n,)))),'EXPLICIT_PHYSICAL')
 for k in ('xy','anchor_xy','physics_xy','X','coords','coordinates'):
  if k in files:
   a=np.asarray(z[k]);
   if a.ndim==2 and a.shape[1]==2 and a.dtype.kind in 'fiu':
    # X is also used for unlabelled feature matrices: do not infer coordinate system.
    add(k,a,'MATRIX_REQUIRES_SOURCE_CONFIRMATION')
 return out

def nearest(a,b,scale):
 if not len(a) or not len(b):return np.array([])
 a=np.asarray(a)/scale;b=np.asarray(b)/scale;out=[]
 for i in range(0,len(a),128):
  v=np.full(len(a[i:i+128]),np.inf)
  for j in range(0,len(b),4096):v=np.minimum(v,((a[i:i+128,None,:]-b[None,j:j+4096,:])**2).sum(2).min(1))
  out.append(np.sqrt(v))
 return np.concatenate(out)
def pair_table(s,table,n):
 r=s.rows(table);need(len(r)==n and len(keys(xy(r)))==n,'paired CSV size '+table);p=table.replace('.csv','_MODES.npz')
 with s.npz(p) as z:
  need(np.array_equal(z['global_index'],np.array([int(t['global_index']) for t in r])),'paired IDs '+p)
  diffs={k:float(np.max(np.abs(np.asarray(z[k]).reshape(-1)-np.array([float(t[c]) for t in r])))) for k,c in [('Mach','Mach'),('alpha','alpha'),('cr','cr_ref'),('ci','ci_ref')]}
  need(max(diffs.values())<=1e-10,'paired values '+p);need(str(z['branch'])=='B','B branch')
  pr,pi=z['p_real'],z['p_imag'];need(pr.shape==pi.shape==(n,751) and np.isfinite(pr).all() and np.isfinite(pi).all(),'paired mode shape '+p)
 return r,{'table':table,'modal':p,'n':n,'max_differences':diffs,'status':'PAIRED_DATA_PASS'}
def scalar_at(z,k,i,n):
 a=np.asarray(z[k]).reshape(-1);need(len(a) in (1,n),'array length '+k);return float(a[0 if len(a)==1 else i])
def a_pair(s,row):
 hist=row['source']=='C11_historical';p=('classical_ref/modal/C11/slices/'+row['modal_slice_file']) if hist else row['modal_slice_file'];key='global_index' if hist else 'candidate_id';ref=int(row[key]);
 with s.npz(p) as z:
  ids=np.asarray(z[key]).reshape(-1);ix=np.flatnonzero(ids==ref);need(len(ix)==1,'A modal ID '+p);i=int(ix[0]);need(str(z['branch'])=='A','A branch')
  diffs={k:abs(scalar_at(z,k,i,len(ids))-float(row[c])) for k,c in [('Mach','Mach'),('alpha','alpha'),('cr','cr_ref'),('ci','ci_ref')]};need(max(diffs.values())<=1e-10,'A modal values '+p);pr=np.atleast_2d(z['p_real'])[i];pi=np.atleast_2d(z['p_imag'])[i];need(pr.shape==pi.shape==(751,) and np.isfinite(pr).all() and np.isfinite(pi).all(),'A mode')
 return p,max(diffs.values())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();root=a.root.resolve(strict=True);out=a.out.resolve();need(root/'documentation' in out.parents and not out.exists(),'output must be new under documentation');out.mkdir();s=Sources(root);print('TARGETED_PREFLIGHT_PASS',flush=True)
 # 1. Reconstruct the exact historic split, including fingerprints and actual coordinates.
 source='code/scripts/learning/c31_b35_joint_compare_v1.py';(out/'HISTORICAL_SPLIT_SOURCE.py.txt').write_bytes(s.read('release',source))
 rows=split(s.rows(B34),s.rows(EVAL),s.rows(SPECTRUM),s.rows(V55));part={}
 for k,v in rows.items():
  f=fp(v);need(f==FP[k],f'{k} fingerprint mismatch: {f}');part[k]={'n':len(v),'sha256':f};csvout(out/(k.upper()+'.csv'),v,['global_index','branch','Mach','alpha','cr_ref','ci_ref']);print('HISTORICAL_SPLIT_PASS',k,len(v),flush=True)
 # 2. Actual final training data, per phase and per seed. A row mapping is explicitly 0-based.
 pair=[];training={};train_records=[];phases=[];chains=[];a42=s.rows(A42);need(len(a42)==42,'A42 parent table')
 for seed in (12345,23456,34567):
  p=A_PREFIX.format(seed);m=s.json(p+'/MANIFEST.json');r=s.rows(p+'/TRAIN_ANCHORS.csv');ids=[int(x['anchor_id']) for x in r];need(len(ids)==len(set(ids))==27 and set(ids)==set(m['anchor_rows']),'A27 IDs')
  for x,i in zip(r,ids):
   rr=a42[i];need(max(abs(float(x[k])-float(rr[k])) for k in ('Mach','alpha','cr_ref','ci_ref'))<=1e-10,'A row mapping');f,e=a_pair(s,rr);pair.append({'model':'A27','seed':seed,'anchor_id':i,'modal_path':f,'max_error':e,'status':'PAIRED_DATA_PASS'})
  union=set()
  for name,is_ in m['phase_anchor_rows'].items():
   need(set(is_)<=set(ids),'A phase out-of-budget');union.update(is_);phases.append({'model':'A27','seed':seed,'stage':name,'declared_anchor_ids':is_,'n':len(set(is_)),'manifest':p+'/MANIFEST.json'})
  need(union==set(ids),'A union');training['A27:'+str(seed)]=xy(r);train_records.extend(dict(x,model='A27',seed=seed,branch='A',global_index=a42[int(x['anchor_id'])]['global_index']) for x in r);chains.append({'model':'A27','seed':seed,'initialization':m.get('initialization'),'union_rows':len(union),'reference_test_labels_read':m.get('reference_test_labels_read')})
 b34=s.rows(B34);bdata={'B34':b34}
 for name,p,n in [('B42',B42,42),('B46',B46,46),('B50',B50,50)]:
  rr,res=pair_table(s,p,n);pair.append(dict(res,model=name));bdata[name]=rr
 for x,y in [('B34','B42'),('B42','B46'),('B46','B50')]:need(keys(xy(bdata[x]))<=keys(xy(bdata[y])),x+' not subset of '+y)
 role_rows=csvrows((HERE/'SELECTED_MODEL_ROLES.csv').read_bytes());roles=[]
 need(len(role_rows)==60,'selected role count')
 target_rows=csvrows((HERE/'CHECKPOINT_TARGETS.csv').read_bytes());need(len(target_rows)==172,'selected target count')
 # Cross-check the tables themselves against the sealed original, not only the review copy.
 for rows_,name in [(role_rows,'SELECTED_CHECKPOINT_ROLES.csv'),(target_rows,'CHECKPOINT_TARGETS.csv')]:
  orig=s.rows('_release/evidence/PARTIII_LINEAGE_V2/'+name);need({(r['path'],r['sha256']) for r in rows_}=={(r['path'],r['sha256']) for r in orig},'lineage table differs '+name)
 for r in target_rows:need(s.sealed.get(r['path'])==r['sha256'],'selected target seal mismatch')
 for r in role_rows:
  b=s.read('release',r['path']);need(sha(b)==r['sha256'],'role SHA '+r['path']);roles.append({k:r[k] for k in ('model','seed','role','path','sha256','manifest')})
 for model,prefix in B_PREFIX.items():
  for seed in (12345,34567,54321):
   p=prefix.format(seed);pre=[k[1] for k in s.index if k[0]=='release' and k[1].startswith(p+'/01_') and k[1].endswith('/PRETRAIN_MANIFEST.json')];need(len(pre)==1,'B pretrain manifest '+p)
   m1=s.json(pre[0]);m2=s.json(p+'/02_B42_ISOLATED/STAGE02_MANIFEST.json');n=int(model[1:]);m3=s.json(p+f'/03_N{n}_ISOLATED/Part_III/STAGE03_MANIFEST.json');pr={r['role']:r['sha256'] for r in roles if r['model']==model and r['seed']==str(seed)}
   need(m1['checkpoint_sha256']==m3['parent34_sha256']==pr['B34'],'B34 chain');need(m2['checkpoint_sha256']==m3['parent42_sha256']==pr['B42'],'B42 chain');need(set(map(int,m1['anchor_ids']))=={int(r['global_index']) for r in b34},'B34 IDs')
   for m,k in [(m2,42),(m3,n)]:need(m['budget']=={'modal':k,'spectral':k,'spectral_only':0,'unique_coordinates':k},'B declared budget')
   training[model+':'+str(seed)]=xy(bdata[model]);train_records.extend(dict(x,model=model,seed=seed,branch='B') for x in bdata[model]);chains.append({'model':model,'seed':seed,'parent34':pr['B34'],'parent42':pr['B42'],'initialization':m1.get('initialization'),'off_anchor_spectral_labels_read':m1.get('off_anchor_spectral_labels_read'),'stage02_historical_physics_gate_pass':m2.get('historical_physics_gate_pass'),'stage03_local_guard':m3.get('local_guard'),'stage03_rule':m3.get('rule'),'stage02_manifest':p+'/02_B42_ISOLATED/STAGE02_MANIFEST.json','stage03_manifest':p+f'/03_N{n}_ISOLATED/Part_III/STAGE03_MANIFEST.json'})
 csvout(out/'FINAL_TRAIN_COORDINATES.csv',train_records,['model','seed','branch','anchor_id','global_index','Mach','alpha','cr_ref','ci_ref','source']);
 shared=[]
 for x,y in [('B34','B42'),('B42','B46'),('B46','B50')]:
  for r in bdata[x]:
   k=(round(float(r['Mach']),10),round(float(r['alpha']),10));m=[q for q in bdata[y] if (round(float(q['Mach']),10),round(float(q['alpha']),10))==k];need(len(m)==1,'shared anchor multiplicity');q=m[0];shared.append({'parent':x,'child':y,'Mach':r['Mach'],'alpha':r['alpha'],'parent_gid':r['global_index'],'child_gid':q['global_index'],'same_id':r['global_index']==q['global_index'],'abs_delta_cr':abs(float(r['cr_ref'])-float(q['cr_ref'])),'abs_delta_ci':abs(float(r['ci_ref'])-float(q['ci_ref']))})
 csvout(out/'B_SHARED_ANCHORS.csv',shared,['parent','child','Mach','alpha','parent_gid','child_gid','same_id','abs_delta_cr','abs_delta_ci']);
 jdump(out/'PAIRED_DATA.json',pair);jdump(out/'A_PHASES.json',phases);jdump(out/'SELECTED_CHAINS.json',chains);csvout(out/'SELECTED_ROLES.csv',roles,['model','seed','role','path','sha256','manifest']);print('SELECTED_CHAIN_AND_PAIRED_DATA_PASS',len(chains),len(roles),flush=True)
 # B34 modal slice subsets actually visible in the six isolated stage-I snapshots.
 snapshots=[]
 for model,prefix in B_PREFIX.items():
  for seed in (12345,34567,54321):
   p=prefix.format(seed);rr=[k[1] for k in s.index if k[0]=='release' and k[1].startswith(p+'/01_') and '/classical_ref/modal/C11/slices/' in k[1] and k[1].endswith('.npz')];union=[]
   for f in rr:
    with s.npz(f) as z:
     ids=np.asarray(z['global_index']).reshape(-1);pr=z['p_real'];pi=z['p_imag'];need(pr.shape==pi.shape==(len(ids),751) and np.isfinite(pr).all() and np.isfinite(pi).all(),'B34 modal slice '+f);union.extend(map(int,ids))
     original='classical_ref/modal/C11/slices/'+PurePosixPath(f).name
     with s.npz(original) as o:
      oid=np.asarray(o['global_index']).reshape(-1);need(np.array_equal(z['y'],o['y']),'B34 y mismatch')
      for i,gid in enumerate(ids):
       ix=np.flatnonzero(oid==gid);need(len(ix)==1,'B34 ID missing in original')
       j=int(ix[0]);need(np.array_equal(pr[i],np.atleast_2d(o['p_real'])[j]) and np.array_equal(pi[i],np.atleast_2d(o['p_imag'])[j]),'B34 modal payload mismatch '+f)
   cpaths=[k[1] for k in s.index if k[0]=='release' and k[1].startswith(p+'/01_') and k[1].endswith('/'+B34)]
   need(len(cpaths)==1,'B34 snapshot anchors absent '+p);snapshot_table=s.rows(cpaths[0]);need([int(r['global_index']) for r in snapshot_table]==[int(r['global_index']) for r in b34] and np.allclose([[float(r[k]) for k in ('Mach','alpha','cr_ref','ci_ref')] for r in snapshot_table],[[float(r[k]) for k in ('Mach','alpha','cr_ref','ci_ref')] for r in b34],rtol=0,atol=1e-10),'B34 snapshot label mismatch')
   physfiles=[k[1] for k in s.index if k[0]=='release' and k[1].startswith(p+'/01_') and k[1].endswith('/inputs/PHYS_SUPPORT.npy')]
   need(len(physfiles)==1,'missing B34 PHYS_SUPPORT '+p);support=np.load(io.BytesIO(s.read('release',physfiles[0])),allow_pickle=False);source_support=xy([r for r in s.rows(SPECTRUM) if r['branch']=='B']);need(support.shape==source_support.shape==(5403,2) and np.allclose(support,source_support,rtol=0,atol=1e-12),'B34 support coordinates mismatch')
   expected={int(r['global_index']) for r in b34};snapshots.append({'model':model,'seed':seed,'npz_files':len(rr),'coordinate_only_support_rows':len(support),'coordinate_only_support_path':physfiles[0],'ids':sorted(set(union)),'duplicate_ids':len(union)-len(set(union)),'missing_ids':sorted(expected-set(union)),'extra_ids':sorted(set(union)-expected),'status':'PAIRED_IDS_PASS' if set(union)==expected and len(union)==len(expected) else 'REVIEW_REQUIRED'})
 jdump(out/'B34_SNAPSHOT_MODAL_IDS.json',snapshots)
 # Confirm actual stage-II/III copies, atlas assignments, coordinate-only physics split.
 assignment=[];copied_pairs=[]
 for model,prefix in B_PREFIX.items():
  n=int(model[1:]);final_table={'B46':B46,'B50':B50}[model]
  for seed in (12345,34567,54321):
   p=prefix.format(seed);p2=p+'/02_B42_ISOLATED/';p3=p+f'/03_N{n}_ISOLATED/Part_III/'
   for pre,table in [(p2,B42),(p3,final_table)]:
    for q in (table,table.replace('.csv','_MODES.npz')):
     data=s.read('release',pre+q);need(sha(data)==s.sealed[q],'stage data not canonical '+pre+q);copied_pairs.append({'model':model,'seed':seed,'path':pre+q,'canonical_path':q,'sha256':sha(data),'status':'EXACT_BYTES_PASS'})
   for (src,q),meta in s.index.items():
    if src!='release' or not q.startswith((p2,p3)) or not q.endswith('/ANCHOR_ASSIGNMENT.csv'):continue
    rr=s.rows(q);expected=bdata['B42' if q.startswith(p2) else model];k0=keys(xy(rr));k1=keys(xy(expected));cols=set(rr[0]) if rr else set();fields=('expert0','expert1') if {'expert0','expert1'}<=cols else ('local_0','local_1') if {'local_0','local_1'}<=cols else ()
    counts={}
    if fields:
     f=lambda row,key: str(row[key]).lower() in ('true','1')
     counts={'expert0':sum(f(r,fields[0]) for r in rr),'expert1':sum(f(r,fields[1]) for r in rr),'shared':sum(f(r,fields[0]) and f(r,fields[1]) for r in rr),'unassigned':sum(not(f(r,fields[0]) or f(r,fields[1])) for r in rr)}
    assignment.append({'model':model,'seed':seed,'path':q,'rows':len(rr),'unique_coords':len(k0),'missing_expected':len(k1-k0),'out_of_budget':len(k0-k1),'local_counts':counts,'status':'ASSIGNMENT_COORDINATES_PASS' if k0==k1 and len(rr)==len(k0) and counts.get('unassigned',0)==0 else 'REVIEW_REQUIRED'})
 jdump(out/'B_STAGE_PAIRED_COPIES.json',copied_pairs);jdump(out/'B_LOCAL_ASSIGNMENTS.json',assignment);print('B_STAGE_COPIES_PASS',len(copied_pairs),'ASSIGNMENT_TABLES',len(assignment),flush=True)
 # 3. Dataset inventory. One representative per byte-identical NPZ, aliases retained.
 headers=defaultdict(list)
 for l in (HERE/'NPZ_HEADERS.jsonl').read_text().splitlines():
  r=json.loads(l);headers[r['sha256']].append(r)
 coord=[];idsets=[];npzstat=[];issues=[]
 for j,(h,rs) in enumerate(headers.items(),1):
  r=rs[0];p=r['path'];sour=r['source'];aliases=[x['source']+':'+x['path'] for x in rs];arr=r['metadata'].get('arrays',{});names=set(k.removesuffix('.npy') for k in arr);status={'sha256':h,'aliases':aliases,'array_names':sorted(names),'status':'HEADER_ONLY_NO_COORD_OR_ID'}
  if names&{'Mach','mach','MACH','mach_number','alpha','xy','anchor_xy','physics_xy','X','coords','coordinates','global_index','sample_id','test_id','candidate_id','anchor_id'}:
   try:
    with s.npz(p,sour) as z:
     for k,x,br,bs,certainty in npz_sets(z,p):
      coord.append({'sha256':h,'array':k,'aliases':aliases,'branch_basis':bs,'coordinate_basis':certainty,'role_hint':role_hint(p,k),'coordinates':[[str(b),float(v[0]),float(v[1])] for b,v in zip(br,x)]})
     for k in ('global_index','sample_id','test_id','candidate_id','anchor_id'):
      if k in z.files:
       ids=np.asarray(z[k]).reshape(-1);need(ids.dtype.kind in 'iuUS','unsafe ID type');idsets.append({'sha256':h,'aliases':aliases,'id_field':k,'ids':[str(v) for v in ids],'namespace_status':'NOT_JOINED_WITHOUT_PROVENANCE'})
    status['status']='NPZ_READ_PASS'
   except Exception as e:
    issues.append({'source':sour,'path':p,'issue':str(e)});status['status']='REVIEW_REQUIRED'
  npzstat.append(status)
  if j%250==0:print('NPZ_TARGETED',j,'/',len(headers),flush=True)
 jl(out/'NPZ_COORDINATE_SETS.jsonl',coord);jl(out/'NPZ_ID_SETS.jsonl',idsets);jl(out/'NPZ_STATUS.jsonl',npzstat)
 # 4. Proximity to historical test and extra/validation sets. Do not mix branch identity or unknown coordinate systems.
 ref=s.rows(C52);refxy={b:xy([r for r in ref if r['branch']==b]) for b in ('A','B')};need(all(len(v)==2000 for v in refxy.values()),'C52 shape')
 scales={'A':np.array([1.9,1.997]),'B':np.array([1.493,.998])};comparisons=[];known=[]
 for key,v in training.items():known.append((key,key[0],v,'FINAL_TRAIN'))
 known.append(('B34_COORDINATE_ONLY_SUPPORT','B',source_support,'PHYSICS_COORDINATES_ONLY'))
 for k,v in rows.items():known.append((k,'B',xy(v),'HISTORICAL_'+k.upper()))
 # Use previous CSV coordinate extraction (not a second full audit); retain its exact alias list.
 prior=[]
 for l in (HERE/'CSV_COORDINATE_SETS.jsonl').read_text().splitlines():
  r=json.loads(l);aliases=[x for x in r['aliases'] if x.startswith(('release:','historical:'))]
  if not aliases:continue
  prior.append(dict(r,aliases=aliases))
 jl(out/'PRIOR_CSV_COORDINATE_SETS.jsonl',prior)
 def compare(key,b,x,role,target,y):
  x=np.unique(np.asarray(x,float).reshape(-1,2),axis=0);y=np.unique(np.asarray(y,float).reshape(-1,2),axis=0)
  if not len(x) or not len(y):return
  d=nearest(y,x,scales[b]);comparisons.append({'dataset':key,'branch':b,'role':role,'target':target,'dataset_n':len(x),'target_n':len(y),'rounded_10dp_intersection':len(keys(x)&keys(y)),'min_normalized_distance':float(d.min()),'target_lt_1e-3':int((d<1e-3).sum()),'target_le_1e-10':int((d<=1e-10).sum())})
 for key,b,x,role in known:compare(key,b,x,role,'C52_'+b,refxy[b])
 for key,v in training.items():
  if key.startswith('B'):
   for k in ('spectral_extra','validation'):compare(key,'B',v,'FINAL_TRAIN',k,xy(rows[k]))
 # Deduplicate coordinate sets by actual bytes of sorted numeric coordinates and branch basis, not by file name.
 seen=set();candidate_overlap=[]
 for r in coord+prior:
  if r.get('coordinate_basis')=='MATRIX_REQUIRES_SOURCE_CONFIRMATION':continue
  c=r['coordinates']
  for b in ('A','B'):
   x=np.array([[float(v[1]),float(v[2])] for v in c if str(v[0]).upper()==b],float).reshape(-1,2)
   if not len(x):continue
   x=np.unique(x,axis=0);hh=sha(x.tobytes());key=(b,hh,r.get('branch_basis','PRIOR_CSV'))
   candidate_overlap.append({'dataset_sha':r['sha256'],'array':r.get('array','CSV'),'branch':b,'coordinate_sha':hh,'n':len(x),'aliases':r['aliases'],'branch_basis':r.get('branch_basis','PRIOR_CSV')})
   if key in seen:continue
   seen.add(key);compare(hh,b,x,'CANDIDATE_NOT_PROOF_OF_USE','C52_'+b,refxy[b])
 jl(out/'COORDINATE_ALIAS_MAP.jsonl',candidate_overlap);csvout(out/'COORDINATE_COMPARISONS.csv',comparisons,['dataset','branch','role','target','dataset_n','target_n','rounded_10dp_intersection','min_normalized_distance','target_lt_1e-3','target_le_1e-10'])
 print('COORDINATE_COMPARISONS_PASS',len(comparisons),flush=True)
 # 5. Manifest and access-log evidence of actual selected campaigns (not just filenames).
 access=[];decl=[];sourcehits=[];refs=[];pattern=re.compile(r'anchor|spectral_extra|extra_spectral|extra128|holdout|validation|ref2000|development|guard|parent|checkpoint|budget|physics|colloc|label|trainable|requires_grad|freeze|frozen',re.I)
 def walk(obj,k=''):
  if isinstance(obj,dict):
   for q,v in obj.items():yield from walk(v,k+'/'+str(q))
  elif isinstance(obj,list):
   for i,v in enumerate(obj):yield from walk(v,k+'/'+str(i))
  else:yield k,obj
 # Scope only final campaigns, selected source code and historical C31 B35/B36 provenance.
 def relevant(p):return any(p.startswith(A_PREFIX.format(t)+'/') for t in (12345,23456,34567)) or any(p.startswith(pr.format(t)+'/') for pr in B_PREFIX.values() for t in (12345,34567,54321)) or bool(re.search(r'C31_B3[56]|C31_B42|C42_B_STRICT|C33_A_STRICT',p,re.I))
 for (src,p),meta in s.index.items():
  if not relevant(p) and not (p.startswith(('code/scripts/learning/','_release/home_sources/')) and re.search(r'c2[6-9]|c3[0-9]|c4[0-6]|canonical_b',p,re.I)):continue
  base=PurePosixPath(p).name
  if p.endswith('.json') and (re.search(r'manifest|prepared|audit|status|file_access|config',p,re.I)) and int(meta['bytes'])<=4*1024*1024:
   try:
    d=json.loads(s.read(src,p));is_access=isinstance(d,dict) and ('stage_files' in d or 'blocked_accesses' in d or 'denied' in d)
    if is_access:access.append({'source':src,'path':p,'sha256':meta['sha256'],'record':d})
    # Preserve exact pointers and values, including declared hashes and reference-use assertions.
    for key,v in walk(d):
     if not pattern.search(key):continue
     if isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v):
      refs.append({'source':src,'manifest':p,'pointer':key,'sha256':v,'match_count':len(s.bysha.get(v,[])),'matches':s.bysha.get(v,[])[:20],'status':'SHA_PRESENT_NOT_PROOF_OF_USE' if v in s.bysha else 'UNRESOLVED_LOCAL'})
     elif isinstance(v,(bool,int,float)) or (isinstance(v,str) and len(v)<=1000):decl.append({'source':src,'path':p,'pointer':key,'value':v})
   except Exception as e:issues.append({'source':src,'path':p,'issue':str(e)})
  elif p.endswith('.py') and int(meta['bytes'])<=1024*1024:
   try:
    txt=s.read(src,p).decode('utf-8');lines=[{'line':i,'text':v} for i,v in enumerate(txt.splitlines(),1) if pattern.search(v)];
    if lines:sourcehits.append({'source':src,'path':p,'sha256':meta['sha256'],'lines':lines})
   except Exception as e:issues.append({'source':src,'path':p,'issue':str(e)})

 # Correlate stage-files evidence with real dataset content. File-open audit logs do not distinguish read/write or rows used.
 open_links=[];dataset_cache={};extra_keys=keys(xy(rows['spectral_extra']));extra_ids={int(r['global_index']) for r in rows['spectral_extra']};val_keys=keys(xy(rows['validation']));
 def resolve_access(rec,raw):
  raw=str(raw);c=[];p=rec['path'];src=rec['source']
  if '/Part_III/' in raw and raw.startswith('/'):
   c.append(raw.split('/Part_III/',1)[1])
  elif not raw.startswith('/') and '..' not in PurePosixPath(raw).parts:
   if '/audit/' in p:c.append(p.rsplit('/audit/',1)[0]+'/'+raw)
   if '/01_' in p:
    parts=p.split('/');i=next((i for i,v in enumerate(parts) if v.startswith('01_')),None)
    if i is not None:c.append('/'.join(parts[:i+1])+'/'+raw)
   c.append(raw)
  for q in c:
   if (src,q) in s.index:return src,q
  return None
 def dataset_info(src,p):
  h=s.index[(src,p)]['sha256'];key=(h,'C11_MODAL_B' if '/modal/C11/' in p and branch_hint(p)=='B' else branch_hint(p));
  if key in dataset_cache:return dataset_cache[key]
  info={'dataset_sha':h,'branch_basis':'UNRESOLVED','label_fields':[],'coordinate_n':0,'extra128_coordinate_overlap':None,'validation_coordinate_overlap':None,'extra128_c11_modal_id_overlap':None}
  if p.endswith('.csv') and int(s.index[(src,p)]['bytes'])<=32*1024*1024:
   data=csvrows(s.read(src,p));cols={k.lower():k for k in (data[0] if data else {})};m=cols.get('mach');aa=cols.get('alpha');br=cols.get('branch');info['label_fields']=[cols[k] for k in ('cr','ci','cr_ref','ci_ref','c_r','c_i') if k in cols]
   if m and aa:
    selected=[]
    for r in data:
     b=str(r[br]).upper() if br else branch_hint(p)
     if b=='B':
      try:selected.append((float(r[m]),float(r[aa])))
      except (ValueError,TypeError):pass
    info['branch_basis']='EXPLICIT_COLUMN' if br else 'PATH_HINT';kk=keys(selected);info['coordinate_n']=len(kk);info['extra128_coordinate_overlap']=len(kk&extra_keys);info['validation_coordinate_overlap']=len(kk&val_keys)
  elif p.endswith('.npz'):
   with s.npz(p,src) as z:
    info['label_fields']=sorted(set(z.files)&{'cr','ci','cr_ref','ci_ref','p_real','p_imag','q_real','q_imag'})
    for k,x,br,bs,certainty in npz_sets(z,p):
     if certainty!='EXPLICIT_PHYSICAL':continue
     kk=keys(x[br=='B']);info['branch_basis']=bs;info['coordinate_n']=len(kk);info['extra128_coordinate_overlap']=len(kk&extra_keys);info['validation_coordinate_overlap']=len(kk&val_keys)
    if '/modal/C11/' in p and branch_hint(p)=='B' and 'global_index' in z.files:
     info['extra128_c11_modal_id_overlap']=len(set(map(int,np.asarray(z['global_index']).reshape(-1)))&extra_ids)
  dataset_cache[key]=info;return info
 for rec in access:
  for raw in rec['record'].get('stage_files',[]):
   if not isinstance(raw,str) or not raw.endswith(('.npz','.csv')):continue
   if not re.search(r'anchor|train|valid|test|ref2000|classical_ref|phys|split|support|modal',raw,re.I):continue
   loc=resolve_access(rec,raw);entry={'audit_path':rec['path'],'reported_path':raw,'resolved':None,'interpretation':'OPEN_EVENT_NOT_GRADIENT_OR_ROW_USE'}
   if loc:
    entry['resolved']=':'.join(loc)
    try:entry.update(dataset_info(*loc))
    except Exception as e:entry['inspection_issue']=str(e)
   open_links.append(entry)
 jl(out/'ACCESS_DATASET_LINKS.jsonl',open_links)
 jl(out/'ACCESS_LOG_EVIDENCE.jsonl',access);jl(out/'MANIFEST_ASSERTIONS.jsonl',decl);jl(out/'MANIFEST_HASH_REFERENCES.jsonl',refs);jl(out/'SOURCE_LOCATORS.jsonl',sourcehits);jl(out/'LIMITATIONS.jsonl',issues)
 summary={'status':'TARGETED_COLLECTION_COMPLETE' if not issues else 'TARGETED_COLLECTION_COMPLETE_WITH_REVIEW_ITEMS','release_manifest_sha256':SEAL,'historical_archive_sha256_declared':TAR_SHA,'verified_files_read':len(s.verified),'historical_partitions':part,'selected_models':len(chains),'selected_roles_verified':len(roles),'selected_targets_seal_verified':len(target_rows),'B34_snapshot_pairing':snapshots,'B_stage_paired_copies_verified':len(copied_pairs),'B_assignment_tables':len(assignment),'B_assignment_review_items':sum(r['status']!='ASSIGNMENT_COORDINATES_PASS' for r in assignment),'npz_paths':sum(len(v) for v in headers.values()),'npz_unique_sha':len(headers),'npz_sets':len(coord),'npz_id_sets':len(idsets),'coordinate_comparisons':len(comparisons),'access_records':len(access),'access_dataset_links':len(open_links),'manifest_assertions':len(decl),'manifest_hash_refs':len(refs),'source_files_with_locators':len(sourcehits),'inspection_issues':len(issues),'model_execution':0,'training_updates':0,'new_shooting':0,'closure_proved':False,'limitations':['Presence and read-access records do not alone prove gradient use or checkpoint selection causality.','Unknown matrices and ID namespaces are exported but not silently treated as physical coordinates.','Previously extracted CSV coordinates are reused; nested and STORE-only data not newly inspected.','No pickle deserialization or architecture execution; trainable parameter counts not certified.','NPZ matrices of unknown coordinate convention and ID-only files remain unresolved; stage-file logs do not establish read/write mode.','Historical archive whole hash not recomputed; every accessed member is checked against previous index.']}
 jdump(out/'SUMMARY.json',summary);s.t.close();need(sha_file(s.stage/'_release/RELEASE.sha256')==SEAL,'release seal changed')
 files=sorted(p for p in out.iterdir() if p.is_file());(out/'SHA256SUMS').write_text(''.join(f'{sha_file(p)}  {p.name}\n' for p in files))
 with zipfile.ZipFile(out/'TARGETED_REVIEW.zip','x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in files+[out/'SHA256SUMS']:z.write(p,p.name)
 print(json.dumps(summary,indent=2));print('TARGETED_AUDIT_COMPLETE',flush=True)

if __name__=='__main__':main()
