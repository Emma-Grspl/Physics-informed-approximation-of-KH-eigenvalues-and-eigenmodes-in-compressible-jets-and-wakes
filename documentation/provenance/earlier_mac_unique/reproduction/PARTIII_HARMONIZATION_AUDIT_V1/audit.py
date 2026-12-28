#!/usr/bin/env python3
"""Read-only evidence extraction. Python 3.9+, no third-party dependency."""
import argparse, ast, pickletools, collections as C, csv, datetime, decimal, hashlib, io, json, math, os, re, stat, struct, tarfile, zipfile
from pathlib import Path, PurePosixPath
csv.field_size_limit(16*1024*1024)
try:
 import numpy as np
except ImportError:
 np=None
SEAL='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
PLAN_SHA='d82c39b5d6beb618e3f5b013d3f6cc7e4b2a78042bdaa22f5f082cd1c00e9ca7'
TAR_SHA='54a4045326adbc834611d0c37c9758dbdad6180b165abca5533b9a1502bfb445'
VALIDATOR_SHA='0a65506587393cf06ff3562756b9913783e927ab53d2da01bcddd2da1a2c3ac1'
TOPICS={
 'A_PHYSICS':r'\b(?:tanh|sech|velocity_profile|base_flow|mach|alpha|riccati|parity|robin|asymptot\w*|critical_layer|normalization|gauge)\b',
 'B_REFERENCES':r'\b(?:solve_ivp|DOP853|RK45|least_squares|root|root_scalar|brentq|rtol|atol|max_step|continuation|certif\w*|mismatch|residual|witness|neutral)\b',
 'C_BUDGET':r'anchor|spectral_only|extra128|spectral_extra|colloc|budget|train_.*(?:csv|npz)|guard|supervis',
 'D_ARCHITECTURE':r'\b(?:Linear|ModuleList|Sequential|Tanh|SiLU|Softplus|Sigmoid|Fourier|Embedding|hidden|width|depth|features|gate|expert|state_dict)\b',
 'E_TRAINING':r'\b(?:AdamW?|LBFGS|closure|optimizer|scheduler|learning_rate|lr|weight_decay|clip_grad_norm_|requires_grad_|loss|epoch|steps|batch_size|seed|checkpoint|prefit|pretrain)\b',
 'F_ROUTING':r'router|routing|route\b|overlap|partition|shared|owned|expert|smoothstep|extrapol',
 'G_EVALUATION':r'holdout|blind|leak|split|test|validation|development|mask|align|vdot|overlap|fd4|grid241|p_rel|q_rel|joint|threshold|denominator',
 'H_BASELINES':r'nearest.anchor|\bIDW\b|inverse.distance|random.seed|pinn.seed|shooting|data.only|physics.only',
 'I_COST':r'perf_counter|wall.time|elapsed|timing|runtime|cpu|gpu|warmup|fallback|speedup|nfev|closure',
 'J_PROVENANCE':r'sha256|manifest|parent|checkpoint|source|provenance|freeze|replay|certif',
}
RX={k:re.compile(v,re.I) for k,v in TOPICS.items()}
TEXT={'.py','.sh','.slurm','.sbatch','.md','.txt','.json','.jsonl','.yaml','.yml','.toml','.ini','.cfg','.tex','.sha256','.tsv','.log','.out','.err','.csv'}
CODE={'.py','.sh','.slurm','.sbatch','.md','.tex','.yaml','.yml','.toml','.ini','.cfg'}
META=re.compile(r'manifest|summary|report|config|protocol|policy|plan|audit|history|lineage|retention|checkpoint|provenance|freeze|contract|readme|source|threshold|timing|budget|partition|train|anchor|test|valid|split|reference|spectrum|per_seed|pooled|diagnostic',re.I)
KEY=re.compile(r'C54_FINAL_SCORING_V2|C52_NATIVE_REFERENCE_BANK_V1/BANK|C53_SHOOTING_CERTIFICATION_V1/FINAL|DIRECT_TIMING_V1|C33_A_STRICT|C46_B_CANONICAL_BUDGET|B_CANONICAL_N050|C30J42|C31_B42',re.I)
ROLE=re.compile(r'(?:^|[/_\-.])(TRAIN|ANCHORS?|TEST|REF2000|VALIDATION|HOLDOUT|PHYS|COLLOCATIONS?|SPECTRAL_EXTRA|EXTRA128)(?=$|[/_\-.0-9])',re.I)
HASH=re.compile(r'^[0-9a-f]{64}$')
CP=re.compile(r'checkpoint|parent|pretrain|prefit|candidate|state_dict|model_best|\.pt\b',re.I)

def need(ok,msg):
 if not ok: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
 with p.open('rb') as f: return digest(f)
def digest(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def rel(s):
 p=PurePosixPath(s); need(not p.is_absolute() and '..' not in p.parts and str(p) not in ('','.','..'),'unsafe path '+s); return str(p)
def jdump(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def csvwrite(p,fields,rows):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def rows(p):
 with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def safe_regular(p,root):
 need(p.is_file() and not p.is_symlink() and p.resolve()==p and root in p.parents,'missing/unsafe file '+str(p))
def manifest(p):
 d={}
 for l in p.read_text().splitlines():
  h,s=l.split('  ',1); s=rel(s); need(HASH.fullmatch(h) and s not in d,'bad manifest line '+l); d[s]=h
 return d

def norm(x):
 try:
  d=decimal.Decimal(str(x).strip()); return str(d.normalize()) if d.is_finite() and d!=0 else ('0' if d==0 else None)
 except (decimal.InvalidOperation,ValueError): return None

def coords_cols(fields):
 low={x.lower().strip():x for x in fields}
 m=next((low[k] for k in ('mach','m','mach_number') if k in low),None)
 a=next((low[k] for k in ('alpha','wavenumber','wave_number') if k in low),None)
 return m,a,low.get('branch')

def flatten(x,p=''):
 if isinstance(x,dict):
  for k,v in x.items(): yield from flatten(v,p+'/'+str(k).replace('~','~0').replace('/','~1'))
 elif isinstance(x,list):
  for i,v in enumerate(x): yield from flatten(v,p+'/'+str(i))
 else: yield p,x

def npy_header(f):
 need(f.read(6)==b'\x93NUMPY','not NPY'); v=f.read(2); n=struct.unpack('<H' if v[0]==1 else '<I',f.read(2 if v[0]==1 else 4))[0]; need(n<=1024*1024,'oversized NPY header'); return ast.literal_eval(f.read(n).decode('utf-8' if v[0]>=3 else 'latin1'))

def archive_meta(f,suffix):
 if suffix=='.npy': return {'arrays':{'array':npy_header(f)}}
 if not zipfile.is_zipfile(f): return {'format':'non-ZIP checkpoint; not deserialized'}
 with zipfile.ZipFile(f) as z:
  if suffix=='.npz':
   out={}
   for x in z.infolist():
    if x.filename.endswith('.npy'):
     with z.open(x) as q: out[x.filename]=npy_header(q)
   return {'arrays':out}
  pickles=[i for i in z.infolist() if i.filename.endswith('/data.pkl') and i.file_size<=16*1024*1024]; strings=[]
  for i in pickles:
   try:
    for op,arg,pos in pickletools.genops(z.read(i)):
     if isinstance(arg,str) and op.name in ('UNICODE','BINUNICODE','SHORT_BINUNICODE','BINUNICODE8','STRING','SHORT_BINSTRING','BINSTRING') and len(arg)<=400: strings.append(arg)
   except Exception as e: strings.append('STATIC_PICKLE_PARSE_ERROR:'+str(e))
  return {'format':'ZIP container; no pickle execution','pickle_string_literals':list(dict.fromkeys(strings)), 'members':[{'name':i.filename,'bytes':i.file_size} for i in z.infolist() if not re.search(r'/data/\d+$',i.filename)],'tensor_storage_members':sum(bool(re.search(r'/data/\d+$',i.filename)) for i in z.infolist())}

class Collector:
 def __init__(self,out,z,idx):
  self.out=out; self.z=z; self.idx=idx; self.blobs=set(); self.catalog=[]; self.profiles=[]; self.coords={}; self.refs=[]; self.arch=[]; self.errors=[]; self.hits=[]; self.c54=[]; self.logfacts=[]; self.nested=[]; self.npz_coords=[]; self.count=C.Counter(); self.json_hashes=set(); self.missing=[]
 def err(self,source,path,issue): self.errors.append(dict(source=source,path=path,issue=str(issue)))
 def blob(self,data,h,suffix):
  if h not in self.blobs:
   self.z.writestr('evidence/'+h+suffix,data); self.blobs.add(h)
  return next((s for s in (suffix,) if s),'.txt')
 def record(self,source,path,size,h,opener):
  suffix=Path(path).suffix.lower(); base=Path(path).name; key=bool(KEY.search(path)); self.count[source]+=1
  row=dict(source=source,path=path,bytes=size,sha256=h,evidence='',status='INDEXED')
  self.catalog.append(row)
  if suffix not in TEXT and suffix not in ('.npz','.npy','.pt','.pth','.ckpt') and not path.endswith(('.tar.gz','.tgz','.zip','.tar')): return
  try:
   if path.endswith(('.tar.gz','.tgz','.zip','.tar')):
    if size>128*1024*1024 or '!' in path: row['status']='NESTED_ARCHIVE_NOT_EXPANDED'; return
    with opener() as f: data=f.read()
    need(sha(data)==h,'nested archive bytes changed')
    if path.endswith('.zip'):
     with zipfile.ZipFile(io.BytesIO(data)) as a:
      for m in a.infolist():
       if m.is_dir(): continue
       if m.file_size>32*1024*1024: self.nested.append(dict(source=source,path=path,member=m.filename,bytes=m.file_size,status='SIZE_LIMIT')); continue
       b=a.read(m); name=path+'!'+m.filename; hh=sha(b); self.nested.append(dict(source=source,path=path,member=m.filename,bytes=len(b),sha256=hh,status='READ')); self.record(source+'_nested',name,len(b),hh,lambda b=b:io.BytesIO(b))
    else:
     with tarfile.open(fileobj=io.BytesIO(data),mode='r:*') as a:
      for m in a:
       if not m.isreg(): continue
       if m.size>32*1024*1024: self.nested.append(dict(source=source,path=path,member=m.name,bytes=m.size,status='SIZE_LIMIT')); continue
       with a.extractfile(m) as f: b=f.read()
       hh=sha(b); self.nested.append(dict(source=source,path=path,member=m.name,bytes=len(b),sha256=hh,status='READ')); self.record(source+'_nested',path+'!'+m.name,len(b),hh,lambda b=b:io.BytesIO(b))
    row['status']='NESTED_ARCHIVE_INDEXED'; return
   if suffix in ('.npz','.npy','.pt','.pth','.ckpt'):
    # Headers only; no model/solver import or pickle execution. Historical streams buffered only when needed.
    if size>128*1024*1024: row['status']='BINARY_HEADER_SKIPPED_SIZE'; return
    with opener() as f:
     if not f.seekable(): f=io.BytesIO(f.read())
     info=archive_meta(f,suffix)
    self.arch.append(dict(source=source,path=path,sha256=h,metadata=info)); row['status']='BINARY_HEADER_READ'
    # Coordinate arrays are read only when they have explicit named Mach/alpha axes.
    # A matrix named X/coords is not automatically assumed to use a given axis order.
    if np is not None and suffix=='.npz' and ROLE.search(path):
     with opener() as f:
      if not f.seekable(): f=io.BytesIO(f.read())
      with np.load(f,allow_pickle=False) as a:
       lower={k.lower():k for k in a.files}; m=next((lower[k] for k in ('mach','m','mach_number') if k in lower),None); al=next((lower[k] for k in ('alpha','wavenumber','wave_number') if k in lower),None)
       if m and al:
        x,y=a[m],a[al]
        if x.ndim==y.ndim==1 and x.shape==y.shape and x.size<=20000 and x.dtype.kind in 'fiu' and y.dtype.kind in 'fiu':
         co={('',norm(v),norm(w)) for v,w in zip(x,y) if math.isfinite(float(v)) and math.isfinite(float(w))}; hco=sha(json.dumps(sorted(co),separators=(',',':')).encode()); roles=sorted({k.upper() for k in ROLE.findall(path)})
         self.npz_coords.append(dict(source=source,path=path,sha256=h,keys=[m,al],rows=int(x.size),unique_coordinates=len(co),coordinate_sha256=hco,roles=roles)); self.coords[(source,path)]=(co,roles,hco)
    return
   # CSVs are streamed, including pointwise. Full evidence for coordinate/summary tables and final C54.
   if suffix=='.csv':
    with opener() as f: self.csv_profile(source,path,h,f)
    if not (size<=2*1024*1024 and (META.search(base) or ROLE.search(path)) or base in ('LINEAGE_REFERENCES.csv','RETENTION_V2.csv','CHECKPOINT_TARGETS.csv','SELECTED_CHECKPOINT_ROLES.csv','ABLATION_CHECKPOINT_REFERENCES.csv','CORE_CONTEXT_MAPPING.csv','DEFERRED_LINKS.csv','COPY_PLAN.csv','EVIDENCE_PLAN.csv','RETENTION_PLAN.csv') or key and base in ('POINTWISE.csv','SHOOTING_DIAGNOSTICS.csv','SUMMARY.csv','SPECTRUM.csv','PER_SEED.csv','POOLED.csv','SHOOTING_TO_DIRECT_RATIOS.csv')):
     row['status']='CSV_PROFILE_ONLY'; return
   elif suffix in ('.out','.err','.log'):
    with opener() as f:
     text=io.TextIOWrapper(f,encoding='utf-8',errors='replace'); n=0; found=[]; first=[]; tail=C.deque(maxlen=12)
     for line in text:
      n+=1; s=line.rstrip()[:2000]
      if n<=8: first.append(s)
      tail.append(s)
      if len(found)<40 and re.search(r'PASS|FAIL|ERROR|Traceback|Elapsed|timing|wall.?time|epoch|steps|seed|checkpoint|budget|SBATCH|CUDA|CPU',s,re.I): found.append([n,s])
    self.logfacts.append(dict(source=source,path=path,lines=n,head=first,tail=list(tail),selected=found)); row['status']='LOG_EXCERPTS'; return
   elif size>16*1024*1024:
    # large JSONL: count lines and retain first/last records, not all prediction arrays
    with opener() as f:
     n=0; first=[]; tail=C.deque(maxlen=4)
     for l in f:
      n+=1; s=l.decode('utf-8','replace')[:4000];
      if n<=4: first.append(s)
      tail.append(s)
    self.logfacts.append(dict(source=source,path=path,lines=n,head=first,tail=list(tail),selected=[])); row['status']='LARGE_TEXT_EXCERPTS'; return
   with opener() as f: data=f.read()
   need(sha(data)==h,'evidence bytes changed')
   # use one stable name per content hash regardless of extension
   if h not in self.blobs: self.z.writestr('evidence/'+h,data); self.blobs.add(h)
   row['evidence']='evidence/'+h; row['status']='FULL_BYTES'
   if suffix in CODE:
    text=data.decode('utf-8','replace'); lines=text.splitlines()
    for topic,rx in RX.items():
     found=[(i,l.strip()[:600]) for i,l in enumerate(lines,1) if rx.search(l)]
     if found: self.hits.append(dict(source=source,path=path,sha256=h,topic=topic,count=len(found),lines=';'.join(str(i) for i,l in found),examples='\n'.join(f'{i}: {l}' for i,l in found[:6])))
   if suffix=='.json' and h not in self.json_hashes:
    self.json_hashes.add(h)
    try: obj=json.loads(data)
    except (ValueError,UnicodeError) as e: self.err(source,path,'JSON parse: '+str(e)); return
    for k,v in flatten(obj):
     if isinstance(v,str) and (HASH.fullmatch(v) or CP.search(v) and len(v)<1200):
      matches=self.idx.get(v,[]) if HASH.fullmatch(v) else []
      self.refs.append(dict(source=source,path=path,sha256=h,json_pointer=k,value=v,match_count=len(matches),matches=';'.join(matches[:12]),status='SHA_PRESENT_IN_LOCAL_INVENTORY' if matches else 'UNRESOLVED_OR_NON_SHA_REFERENCE'))
  except Exception as e: row['status']='INSPECTION_ERROR'; self.err(source,path,type(e).__name__+': '+str(e))
 def csv_profile(self,source,path,h,f):
  text=io.TextIOWrapper(f,encoding='utf-8-sig',errors='replace',newline=''); r=csv.DictReader(text); fields=r.fieldnames or []; m,a,b=coords_cols(fields); n=0; co=set(); invalid=0; branch=C.Counter(); groups={}; role=sorted({x.upper() for x in ROLE.findall(path)}); is_c54=path.endswith('C54_FINAL_SCORING_V2/POINTWISE.csv'); selected_cols=[x for x in fields if re.search(r'^(?:branch|method|budget|seed|pipeline|status|success|.*joint|.*certified)$',x,re.I)] if is_c54 else []
  for item in r:
   n+=1
   if m and a:
    u,v=norm(item.get(m)),norm(item.get(a)); br=(item.get(b) or '').strip() if b else ''; branch[br]+=1
    if u is None or v is None: invalid+=1
    else: co.add((br,u,v))
   if is_c54:
    keys=tuple(item.get(x,'') for x in ('method','branch','budget','seed','pipeline'))
    g=groups.setdefault(keys,{'rows':0,'ids':set(),'duplicates':0,'flags':{},'numeric':{}}); g['rows']+=1
    sid=item.get('sample_id');
    if sid is not None:
     if sid in g['ids']: g['duplicates']+=1
     g['ids'].add(sid)
    for k in fields:
     if re.search(r'joint|pass|certified|status|success|failure|reason',k,re.I):
      g['flags'].setdefault(k,C.Counter())[str(item.get(k,''))]+=1
     elif re.search(r'^(?:e_|err|p_rel|q_rel|p_overlap|q_overlap|.*_abs|.*_reg|.*seconds|.*_s$)',k,re.I):
      try: v=float(item.get(k,''))
      except (ValueError,TypeError): continue
      if math.isfinite(v): g['numeric'].setdefault(k,[]).append(v)
  coord_sha=sha(json.dumps(sorted(co),separators=(',',':')).encode()) if m and a else ''
  self.profiles.append(dict(source=source,path=path,sha256=h,rows=n,columns=json.dumps(fields),coord_columns=json.dumps([m,a,b]),coordinate_candidates=len(co),invalid_coordinates=invalid,coordinate_sha256=coord_sha,role_path_hints=';'.join(role),branch_values=json.dumps(branch)))
  if co and role and len(co)<=20000 and (ROLE.search(Path(path).name) or '/assets/anchors/' in '/'+path): self.coords[(source,path)]=(co,role,coord_sha)
  for key,g in groups.items():
   def stats(v):
    v.sort(); z=len(v); return {'n':z,'min':v[0],'median':(v[(z-1)//2]+v[z//2])/2,'p95_nearest_rank':v[math.ceil(.95*z)-1],'max':v[-1]}
   self.c54.append(dict(zip(('method','branch','budget','seed','pipeline'),key),rows=g['rows'],distinct_ids=len(g['ids']),duplicate_ids=g['duplicates'],flags=g['flags'],numeric={k:stats(v) for k,v in g['numeric'].items()}))

 def finish(self):
  out=self.out
  csvwrite(out/'FILE_EVIDENCE_INDEX.csv',['source','path','bytes','sha256','evidence','status'],self.catalog)
  csvwrite(out/'CSV_PROFILES.csv',['source','path','sha256','rows','columns','coord_columns','coordinate_candidates','invalid_coordinates','coordinate_sha256','role_path_hints','branch_values'],self.profiles)
  csvwrite(out/'SOURCE_LOCATORS.csv',['source','path','sha256','topic','count','lines','examples'],self.hits)
  csvwrite(out/'MANIFEST_REFERENCES.csv',['source','path','sha256','json_pointer','value','match_count','matches','status'],self.refs)
  csvwrite(out/'INSPECTION_LIMITS.csv',['source','path','issue'],self.errors)
  for name,records in [('BINARY_HEADERS',self.arch),('LOG_EXCERPTS',self.logfacts),('NESTED_ARCHIVE_MEMBERS',self.nested),('NPZ_COORDINATE_ARRAYS',self.npz_coords)]:
   with (out/(name+'.jsonl')).open('w',encoding='utf-8') as f:
    for v in records: f.write(json.dumps(v,ensure_ascii=False,default=str)+'\n')
  jdump(out/'C54_GROUPS.json',self.c54)
  # Deduplicate coordinate sets by exact content. Roles are filename hints, not proof of actual model use.
  unique={}
  for (s,p),(co,role,h) in self.coords.items():
   rec=unique.setdefault(h,{'coords':co,'aliases':[],'roles':set()}); rec['aliases'].append(s+':'+p); rec['roles'].update(role)
  with (out/'COORDINATE_SETS.jsonl').open('w',encoding='utf-8') as f:
   for h,v in unique.items(): f.write(json.dumps(dict(sha256=h,aliases=v['aliases'],roles=sorted(v['roles']),coordinates=sorted(v['coords'])),ensure_ascii=False)+'\n')
  # Exact physical coordinate intersection, ignoring branch column only for geometric comparison; no inference of leakage.
  train=[(h,v) for h,v in unique.items() if v['roles']&{'TRAIN','ANCHOR','ANCHORS','SPECTRAL_EXTRA','EXTRA128'}]; test=[(h,v) for h,v in unique.items() if v['roles']&{'TEST','REF2000','VALIDATION','HOLDOUT'}]
  def xy(v): return {(a,b) for _,a,b in v['coords']}
  result=[]
  # cache projected coordinate sets once, then compare exactly
  projected={h:xy(v) for h,v in unique.items()}
  for h,v in train:
   x=projected[h]
   for k,w in test:
    y=projected[k]; inter=len(x&y)
    result.append(dict(train_set=h,test_set=k,n_train=len(x),n_test=len(y),exact_intersection=inter,interpretation='PATH_HINT_ONLY; branch ignored for geometry'))
  csvwrite(out/'COORDINATE_OVERLAPS.csv',['train_set','test_set','n_train','n_test','exact_intersection','interpretation'],result)
  return dict(files_by_source=dict(self.count),evidence_blobs=len(self.blobs),csv_profiles=len(self.profiles),source_locator_rows=len(self.hits),manifest_reference_rows=len(self.refs),coordinate_sets=len(unique),coordinate_comparisons=len(result),binary_headers=len(self.arch),inspection_errors=len(self.errors),c54_groups=len(self.c54))

def check_local_report(root):
 p=root/'documentation/validation/VALIDATION_EVIDENCE'; m=manifest(p/'REPORT.sha256')
 for name,h in m.items(): safe_regular(p/name,p); need(sha_file(p/name)==h,'validation report SHA '+name)
 s=json.loads((p/'SUMMARY.json').read_text()); need(s.get('status')=='VALIDATION_PASS' and s.get('release_manifest_sha256')==SEAL,'validation summary identity'); return s

def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path.home()/'Documents/Part_III'); ap.add_argument('--out',type=Path); ap.add_argument('--article-root',type=Path,default=Path.home()/'Documents/ARTICLE_KH'); a=ap.parse_args()
 root=a.root.resolve(strict=True); stage=root/'release/Part_III_FINAL_STAGING_V1'; history=root/'historical/HISTORICAL_SUPPLEMENT_V1.tar'; cleanup=root/'documentation/cleanup'; plan=cleanup/'PARTIII_CLEANUP_PHASE3_V1/PLAN.csv'; proof=cleanup/'PHASE3_LOCAL_PROOF.json'; validator=root/'reproduction/partiii_validate_stage_v1.py'
 out=(a.out or root/'documentation'/('HARMONIZATION_AUDIT_V1_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve(); need(out!=root and stage not in out.parents and (root/'historical') not in out.parents and not out.exists(),'unsafe/existing output'); need(out.parent.is_dir(),'output parent missing')
 print('PREFLIGHT',root,flush=True); need(stage.is_dir() and stage.resolve()==stage,'unsafe release root')
 for p in (history,plan,proof,validator,stage/'_release/RELEASE.sha256'): safe_regular(p,root)
 need(sha_file(stage/'_release/RELEASE.sha256')==SEAL,'release seal differs'); need(sha_file(plan)==PLAN_SHA,'historical plan differs'); need(sha_file(validator)==VALIDATOR_SHA,'validator differs'); pr=json.loads(proof.read_text()); need(pr['archive_sha256']==TAR_SHA and pr['regular_members']==7710 and pr['release_manifest_sha256']==SEAL and pr['plan_sha256']==PLAN_SHA and pr['status']=='LOCAL_SUPPLEMENT_PASS' and history.stat().st_size==pr['archive_bytes'],'historical proof differs')
 sealed=manifest(stage/'_release/RELEASE.sha256'); need(len(sealed)==14073,'sealed count differs'); historical={rel(r['path']):r for r in rows(plan) if r['action']=='KEEP_SUPPLEMENT'}; need(len(historical)==7710,'historical count differs')
 validation=check_local_report(root)
 # Actual stage tree: check all regular files and 35 links, no following links during traversal.
 actual=set(); links={}; dirs=set()
 for d,ds,fs in os.walk(stage,followlinks=False):
  for n in ds+fs:
   p=Path(d)/n; q=str(p.relative_to(stage)); mode=p.lstat().st_mode
   if stat.S_ISLNK(mode): links[q]=p
   elif stat.S_ISREG(mode): actual.add(q)
   elif stat.S_ISDIR(mode): dirs.add(q)
   else: raise RuntimeError('unexpected special file '+q)
 need(actual==set(sealed)|{'_release/RELEASE.sha256'},'unexpected/missing regular release files: '+str(sorted(actual^(set(sealed)|{'_release/RELEASE.sha256'}))[:20])); need(len(actual)+len(links)+len(dirs)==17463,'tree count differs'); expected_dirs={str(p) for q in actual|set(links) for p in PurePosixPath(q).parents if str(p)!='.'}; need(dirs==expected_dirs,'directory tree differs')
 lp=stage/'_release/plan/LINK_PLAN.csv'; need(sha_file(lp)==sealed[str(lp.relative_to(stage))],'link plan differs'); expected_links={rel(r['path']):r for r in rows(lp)}; need(set(links)==set(expected_links) and len(links)==35,'link set differs')
 for q,p in links.items():
  t=rel(expected_links[q]['target']); need(not os.path.isabs(os.readlink(p)) and p.resolve(strict=True)==stage/t and sealed.get(t)==expected_links[q]['sha256'],'link mismatch '+q)
 print('STRUCTURE_AND_LINKS_PASS',len(actual),len(links),flush=True)
 idx=C.defaultdict(list)
 for p,h in sealed.items(): idx[h].append('release:'+p)
 for p,r in historical.items(): idx[r['sha256']].append('historical:'+p)
 out.mkdir(); report=out/'REVIEW'; report.mkdir()
 reference=Path(__file__).with_name('MIXING_LAYER_REFERENCE.md'); need(reference.is_file(),'reference prompt missing from bundle'); (report/'MIXING_LAYER_REFERENCE.md').write_bytes(reference.read_bytes())
 with zipfile.ZipFile(out/'EVIDENCE.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
  c=Collector(report,z,idx)
  for i,(name,h) in enumerate(sorted(sealed.items()),1):
   p=stage/name; safe_regular(p,stage); need(sha_file(p)==h,'release SHA mismatch '+name); c.record('release',name,p.stat().st_size,h,lambda p=p:p.open('rb'))
   if i%1000==0 or i==len(sealed): print('RELEASE_AUDIT',i,'/',len(sealed),flush=True)
  need(sha_file(stage/'_release/RELEASE.sha256')==SEAL,'seal changed'); print('RELEASE_SHA_PASS',len(sealed),flush=True)
  # Verify entire archive and each retained member; never extract to disk.
  need(sha_file(history)==TAR_SHA,'historical archive SHA differs'); seen=set()
  with tarfile.open(history,'r:') as t:
   for i,m in enumerate(t,1):
    p=rel(m.name); need(m.isreg() and p in historical and p not in seen,'unexpected historical member '+p); r=historical[p]; need(m.size==int(r['bytes']),'historical size mismatch '+p)
    with t.extractfile(m) as f: need(digest(f)==r['sha256'],'historical SHA mismatch '+p)
    c.record('historical',p,m.size,r['sha256'],lambda m=m:t.extractfile(m)); seen.add(p)
    if i%1000==0 or i==len(historical): print('HISTORICAL_AUDIT',i,'/',len(historical),flush=True)
  need(seen==set(historical),'historical member set differs'); print('HISTORICAL_SHA_PASS',len(seen),flush=True)
  # Local documentation provides execution evidence, not merely source candidates.
  for q in sorted((root/'documentation/validation/VALIDATION_EVIDENCE').rglob('*')):
   if q.is_file() and not q.is_symlink():
    safe_regular(q,root); h=sha_file(q); c.record('validation',str(q.relative_to(root)),q.stat().st_size,h,lambda q=q:q.open('rb'))
  for q in (proof,validator,plan,cleanup/'PARTIII_CLEANUP_PHASE3_V1/ORIGINAL_LINKS.csv',cleanup/'PARTIII_CLEANUP_PHASE3_V1/ORIGINAL_DIRECTORIES.csv'):
   safe_regular(q,root); c.record('local_documentation',str(q.relative_to(root)),q.stat().st_size,sha_file(q),lambda q=q:q.open('rb'))
  # Checkpoint roles from the sealed lineage table: exact SHA, not names alone.
  lineage=stage/'_release/evidence/PARTIII_LINEAGE_V2'; targets=[]; roles=[]
  for filename,destination in [('CHECKPOINT_TARGETS.csv',targets),('SELECTED_CHECKPOINT_ROLES.csv',roles)]:
   p=lineage/filename; need(p.is_file(),'missing lineage table '+filename)
   for r in rows(p):
    q=rel(r['path']); h=r['sha256']; destination.append(dict(r,release_sha_status='EXACT_PATH_SHA_PASS' if sealed.get(q)==h else 'PATH_OR_SHA_NOT_IN_RELEASE',other_sha_matches=';'.join(idx.get(h,[])[:12])))
  if targets: csvwrite(report/'CHECKPOINT_TARGET_VERIFICATION.csv',list(targets[0]),targets)
  if roles: csvwrite(report/'SELECTED_MODEL_ROLES.csv',list(roles[0]),roles)
  # Optional limited mixing-layer corroboration. No recursion through binary/model stores.
  ar=a.article_root.expanduser(); article_selected=[]; article_skipped=[]
  if ar.is_dir():
   ar=ar.resolve(); docs=ar/'documentation'; candidates=[]
   for p in ar.iterdir():
    if p.is_file() and not p.is_symlink() and p.suffix.lower() in CODE|{'.pdf','.json','.csv'}: candidates.append(p)
   if docs.is_dir() and not docs.is_symlink():
    for d,ds,fs in os.walk(docs,followlinks=False):
     ds[:]=[n for n in ds if not (Path(d)/n).is_symlink() and not re.search(r'(^\.|checkpoints?|venv|cache)',n,re.I)]
     for n in fs:
      q=Path(d)/n
      if q.suffix.lower() in CODE|{'.json','.csv','.txt','.sha256'} and META.search(str(q.relative_to(ar))): candidates.append(q)
   for p in sorted(set(candidates)):
    if p.is_symlink() or p.resolve()!=p or p.stat().st_size>4*1024*1024 or len(article_selected)>=500:
     article_skipped.append(str(p.relative_to(ar))); continue
    if p.suffix.lower()=='.pdf': article_skipped.append(str(p.relative_to(ar))); continue
    h=sha_file(p); c.record('mixing_layer_candidate',str(p.relative_to(ar)),p.stat().st_size,h,lambda p=p:p.open('rb')); article_selected.append(str(p.relative_to(ar)))
  jdump(report/'MIXING_LAYER_SCOPE.json',dict(root=str(ar),exists=ar.is_dir(),selected=article_selected,skipped=article_skipped,qualification='The supplied prompt is the comparison baseline. Selected ARTICLE_KH documents are supplementary candidates; no mixing-layer release identity or complete coverage is asserted.'))
  summary=c.finish()
 canonical_groups=[g for g in c.c54 if g['rows']==2000 and g['distinct_ids']==2000 and g['duplicate_ids']==0]; summary['c54_release_coverage_candidate_pass']=len(c.c54)==63 and len(canonical_groups)==63
 summary.update(status='EVIDENCE_COLLECTION_COMPLETE_NOT_SCIENTIFIC_VERDICT',release_seal=SEAL,release_sha_verified=len(sealed),historical_archive_sha=TAR_SHA,historical_members_verified=len(seen),links_verified=len(links),checkpoint_targets=len(targets),checkpoint_target_exact_path_sha_pass=sum(r['release_sha_status']=='EXACT_PATH_SHA_PASS' for r in targets),selected_roles=len(roles),selected_role_exact_path_sha_pass=sum(r['release_sha_status']=='EXACT_PATH_SHA_PASS' for r in roles),validation_status=validation['status'],validation_canaries=validation.get('canaries'),validation_score_tables=validation.get('score_tables'),training_updates=0,new_shooting=0,model_execution=0,source_modifications=0,store_access=0,article_candidates=len(article_selected),numpy_available=np is not None,explicit_npz_coordinate_arrays=len(c.npz_coords),limitations=['No scientific verdict from keyword hits.','Checkpoint containers inspected without unpickling; exact architecture and trainable parameter counts require source/config review or later authorized safe metadata inspection.','Coordinate roles are candidate hints, not proof of actual use; exact CSV equality only, not proximity or full inherited label closure.','NPZ headers are inspected; explicit 1D Mach/alpha arrays are read if NumPy is available. Unlabelled coordinate matrices, floating-point near matches, and role-specific modal pairing require follow-up.','Small nested archives inspected one level, with explicit size limits; unique STORE archives are outside local scope.','Large logs and some tables are summarized, not exported byte-for-byte; source paths and hashes retained.','Absence of evidence is not evidence that an experiment never occurred.'])
 # A compact review subset to avoid requiring the full evidence ZIP at first pass.
 # Content IDs and aliases are unchanged; nothing is inferred from filenames.
 priority=[]
 for r in c.catalog:
  if not r['evidence']: continue
  path=r['path']; base=Path(path).name; suffix=Path(path).suffix.lower(); source=r['source']; size=int(r['bytes'])
  rank=None
  if source=='release' and (path.startswith('code/') or path.startswith('_release/home_sources/')) and suffix in CODE: rank=0
  elif source=='release' and re.search(r'C54_FINAL_SCORING_V2|C52_NATIVE_REFERENCE_BANK_V1/BANK|C53_SHOOTING_CERTIFICATION_V1/FINAL|DIRECT_TIMING_V1',path) and base in ('MANIFEST.json','PER_SEED.csv','POOLED.csv','SPECTRUM.csv','SHOOTING_TO_DIRECT_RATIOS.csv'): rank=0
  elif source=='release' and base in ('SELECTED_CHECKPOINT_ROLES.csv','CHECKPOINT_TARGETS.csv','ABLATION_CHECKPOINT_REFERENCES.csv','CORE_CONTEXT_MAPPING.csv','DEFERRED_LINKS.csv','PASSATION_COMPLETE.md','SUMMARY.json') and (path.startswith('_release/') or KEY.search(path)): rank=1
  elif source in ('release','historical','historical_nested','release_nested') and suffix in CODE: rank=2
  elif source=='release' and KEY.search(path) and suffix in ('.json','.csv') and size<=512*1024 and META.search(base): rank=3
  elif source=='release' and path.startswith('assets/anchors/') and suffix=='.csv': rank=3
  elif source=='mixing_layer_candidate' and suffix in CODE|{'.json','.csv'} and size<=256*1024: rank=4
  if rank is not None: priority.append((rank,path,r))
 chosen=set(); included=[]; skipped=[]; used=0; limit=48*1024*1024
 with zipfile.ZipFile(out/'EVIDENCE.zip') as srczip, zipfile.ZipFile(out/'PRIORITY_EVIDENCE.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as zz:
  for rank,path,r in sorted(priority,key=lambda x:(x[0],x[1],x[2]['source'])):
   eid=r['evidence']; size=int(r['bytes'])
   if eid not in chosen:
    if used+size>limit: skipped.append(dict(r,priority=rank,reason='UNCOMPRESSED_REVIEW_LIMIT')); continue
    zz.writestr(eid,srczip.read(eid)); chosen.add(eid); used+=size
   included.append(dict(r,priority=rank))
  csvwrite(report/'PRIORITY_EVIDENCE_INDEX.csv',['priority','source','path','bytes','sha256','evidence','status'],included)
  zz.write(report/'PRIORITY_EVIDENCE_INDEX.csv','PRIORITY_EVIDENCE_INDEX.csv')
 csvwrite(report/'PRIORITY_EVIDENCE_EXCLUSIONS.csv',['priority','source','path','bytes','sha256','evidence','reason'],skipped)
 summary.update(priority_evidence_unique_blobs=len(chosen),priority_evidence_logical_bytes=used,priority_evidence_exclusions=len(skipped))
 jdump(report/'SUMMARY.json',summary)
 # Explicitly open questions: never turn unreviewed findings into COHERENT/INCOHERENT labels.
 matrix=Path(__file__).with_name('HARMONIZATION_MATRIX.csv'); (report/matrix.name).write_bytes(matrix.read_bytes())
 road=Path(__file__).with_name('ROADMAP_TEMPLATE.csv'); (report/road.name).write_bytes(road.read_bytes())
 (report/'README.md').write_text('''# Review pack\n\nRead SUMMARY.json first. FILE_EVIDENCE_INDEX maps actual paths to SHA256-addressed exact bytes in EVIDENCE.zip. SOURCE_LOCATORS gives original line numbers, not conclusions. CSV_PROFILES, COORDINATE_SETS and COORDINATE_OVERLAPS are discovery tables, not verified training-budget or leakage conclusions. MANIFEST_REFERENCES lists SHA matches to local inventory, which does not establish semantic dependency roles. BINARY_HEADERS does not deserialize checkpoints. C54_GROUPS preserves observed denominators, duplicate sample IDs, flag distributions and numeric summaries; consult the actual scorer before treating a flag as the canonical metric. HARMONIZATION_MATRIX and ROADMAP_TEMPLATE are explicitly provisional review forms. The archive is local-only; no STORE history has been reopened.\n\nFor the next analysis, provide REVIEW.zip and PRIORITY_EVIDENCE.zip first; EVIDENCE.zip contains the larger set of exact source/config bytes and selected numerical tables, accessible via the index.\n''',encoding='utf-8')
 with zipfile.ZipFile(out/'REVIEW.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(report.iterdir()): z.write(p,p.name)
 with (out/'SHA256SUMS').open('x') as f:
  for n in ('REVIEW.zip','PRIORITY_EVIDENCE.zip','EVIDENCE.zip'): f.write(sha_file(out/n)+'  '+n+'\n')
 print(json.dumps({k:v for k,v in summary.items() if k not in ('validation_canaries','validation_score_tables')},ensure_ascii=False,indent=2),flush=True)
 print('AUDIT_COLLECTION_COMPLETE',out,flush=True)

if __name__=='__main__': main()
