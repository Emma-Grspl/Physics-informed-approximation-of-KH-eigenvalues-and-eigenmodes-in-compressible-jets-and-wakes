#!/usr/bin/env python3
"""Targeted read-only exception review. No model or solver code is executed."""
import argparse, csv, io, json, hashlib, re, math, collections, tempfile, tarfile, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
import collector as c
KIT=Path(__file__).resolve().parent
LIMIT=64*1024**2
NEST_LIMIT=512*1024**2
ID_KEYS=('sample_id','global_index','gid','id')
ARCH=c.ARCH_EXT

def canonical_id(x):
 if isinstance(x,(bool,np.bool_)): return None
 try:
  s=str(x).strip(); i=int(s) if re.fullmatch(r'[+-]?\d+',s) else int(float(s))
  return i if float(s)==i else None
 except (ValueError,TypeError,OverflowError):return None

def num(x):
 try:
  f=float(x);return f if math.isfinite(f) else None
 except (TypeError,ValueError,OverflowError):return None

def pairs_row(row):
 d={str(k).strip().lower():v for k,v in row.items()}; ans=[]
 for m,a in [('mach','alpha'),('old_mach','old_alpha'),('new_mach','new_alpha'),('mach','worst_alpha'),('mach','alpha_min'),('mach','alpha_max')]:
  x,y=num(d.get(m)),num(d.get(a))
  if x is not None and y is not None:ans.append((x,y))
 return d,ans

# Repair only known non-standard bare floating-point tokens, never strings.
TOKEN=re.compile(r'"(?:\\.|[^"\\])*"|(?<![\w.])(?:-?inf(?:inity)?|nan)(?![\w.])',re.I)
def parse_json(data):
 t=data.decode('utf-8-sig')
 try:return json.loads(t),'STRICT'
 except json.JSONDecodeError:
  def fix(m):
   x=m.group();return x if x.startswith('"') else ('NaN' if x.lower()=='nan' else '-Infinity' if x.startswith('-') else 'Infinity')
  return json.loads(TOKEN.sub(fix,t)),'NONSTANDARD_FLOAT_REPAIR'

def map_records(obj):
 """Only explicit ID/coordinate associations in the same record; no positional inference."""
 out=[]
 def walk(o):
  if isinstance(o,dict):
   d,xy=pairs_row(o)
   if 'mach' in d and 'alpha' in d:
    m,a=num(d['mach']),num(d['alpha'])
    if m is not None and a is not None:
     for key in ID_KEYS:
      i=canonical_id(d.get(key))
      if i is not None:out.append((key,i,m,a))
    elif isinstance(d['mach'],list) and isinstance(d['alpha'],list):
     for key in ID_KEYS:
      v=d.get(key)
      if isinstance(v,list) and len(v)==len(d['mach'])==len(d['alpha']):
       for i,m,a in zip(v,d['mach'],d['alpha']):
        i,m,a=canonical_id(i),num(m),num(a)
        if None not in (i,m,a):out.append((key,i,m,a))
   for v in o.values():
    if isinstance(v,(dict,list)):walk(v)
  elif isinstance(o,list):
   for v in o:
    if isinstance(v,(dict,list)):walk(v)
 walk(obj);return out

def all_pairs(obj):
 out=set()
 def walk(o):
  if isinstance(o,dict):
   d,xy=pairs_row(o);out.update(xy)
   if isinstance(d.get('mach'),list) and isinstance(d.get('alpha'),list) and len(d['mach'])==len(d['alpha']):
    for m,a in zip(d['mach'],d['alpha']):
     m,a=num(m),num(a)
     if None not in (m,a):out.add((m,a))
   for v in o.values():
    if isinstance(v,(dict,list)):walk(v)
  elif isinstance(o,list):
   for v in o:
    if isinstance(v,(dict,list)):walk(v)
 walk(obj);return out

class Review:
 def __init__(self,plan,out):
  self.plan=plan;self.out=out;self.idsets={};self.maps={};self.coords=set();self.sources=[];self.issues=[];self.seen=set();self.nested_seen={};self.nested_rows=[];self.extra=c.Collector(out);self.id_keys=collections.defaultdict(set)
  for x in plan['ids']:self.id_keys[x['source']].add(x['key'])
 def issue(self,source,detail):self.issues.append({'source':source,'detail':str(detail)})
 def parse(self,source,data):
  h=c.sha(data);ext=Path(source).suffix.lower();xy=set();maps=[];status='READ'
  if ext=='.npz':
   with np.load(io.BytesIO(data),allow_pickle=False) as z:
    for key in self.id_keys[source]:
     a=z[key];c.need(a.ndim<=1 and a.dtype.kind in 'iu','ID array not integer scalar/vector')
     self.idsets[(source,key)]=set(int(x) for x in a.reshape(-1))
    # Existing explicit coordinate collection is retained, no inferred column layouts.
  elif ext=='.csv':
   for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
    d,p=pairs_row(row);xy.update(p)
    if num(d.get('mach')) is not None and num(d.get('alpha')) is not None:
     for key in ID_KEYS:
      i=canonical_id(d.get(key))
      if i is not None:maps.append((key,i,num(d['mach']),num(d['alpha'])))
   status='EXPLICIT_PAIRS' if xy else 'NO_EXPLICIT_PAIR'
  elif ext in ('.json','.jsonl'):
   if ext=='.json':obj,status=parse_json(data)
   else:obj=[parse_json(l)[0] for l in data.splitlines() if l.strip()];status='JSONL'
   xy=all_pairs(obj);maps=map_records(obj)
  self.coords.update(xy);self.maps[source]=collections.defaultdict(set)
  for k,i,m,a in maps:self.maps[source][(k,i)].add((m,a))
  self.sources.append([source,h,status,len(xy),len(maps)])
 def consume_target(self,source,size,reader):
  c.need(source not in self.seen,'duplicate targeted member '+source);self.seen.add(source)
  if source in self.plan['nested']:
   self.nested(source,size,reader,0);return
  if size>LIMIT:self.issue(source,'target exceeds 64 MiB');return
  data=reader().read();c.need(len(data)==size,'size mismatch '+source)
  expected=self.plan['stage_sha'].get(source) or self.plan['targets'].get(source)
  if expected:c.need(c.sha(data)==expected,'source SHA mismatch '+source)
  try:self.parse(source,data)
  except Exception as e:self.issue(source,'target parse failure '+repr(e))
 def nested(self,source,size,reader,depth):
  if size>NEST_LIMIT or depth>3:self.issue(source,'nested archive size/depth cap '+str(size));return
  # Spool archive bytes; do not extract paths or load checkpoints.
  with tempfile.TemporaryFile(dir=self.out) as tmp:
   h=hashlib.sha256();n=0
   with reader() as f:
    for b in iter(lambda:f.read(1024**2),b''):tmp.write(b);h.update(b);n+=len(b)
   c.need(n==size,'nested size mismatch '+source);digest=h.hexdigest()
   if digest in self.nested_seen:self.nested_rows.append([source,digest,'BYTE_ALIAS',self.nested_seen[digest],0]);return
   self.nested_seen[digest]=source;tmp.seek(0);count=0
   def handle(name,sz,op):
    nonlocal count
    count+=1;src=source+'!'+name
    if name.lower().endswith(ARCH):self.nested(src,sz,op,depth+1)
    elif Path(name).suffix.lower() in c.DATA_EXT:
     # Use the same explicit coordinate collector as P2.1, with separate unresolved log.
     self.extra.consume(src,name,sz,lambda:op().read())
   try:
    if source.lower().endswith('.zip'):
     with zipfile.ZipFile(tmp) as z:
      for m in z.infolist():
       if not m.is_dir():handle(m.filename,m.file_size,lambda m=m:z.open(m))
    else:
     with tarfile.open(fileobj=tmp,mode='r:*') as t:
      for m in t:
       if m.isfile():handle(m.name,m.size,lambda m=m:t.extractfile(m))
    self.nested_rows.append([source,digest,'SCANNED','',count])
   except Exception as e:self.issue(source,'nested parse failure '+repr(e));self.nested_rows.append([source,digest,'FAILED','',count])
 def scan(self,store,stage):
  grouped=collections.defaultdict(set)
  for src in self.plan['targets']:
   a,m=src.split('!',1);grouped[a].add(m)
  for a,targets in sorted(grouped.items()):
   print('TARGETED_ARCHIVE',a,len(targets),flush=True)
   if a=='STAGE':
    for m in sorted(targets):
     p=stage/m;self.consume_target(a+'!'+m,p.stat().st_size,lambda p=p:p.open('rb'))
    continue
   p=store/a;c.need(p.is_file() and not p.is_symlink(),'archive missing '+a)
   if a.endswith('.zip'):
    with zipfile.ZipFile(p) as z:
     for m in z.infolist():
      if m.filename in targets:self.consume_target(a+'!'+m.filename,m.file_size,lambda m=m:z.open(m))
   else:
    with tarfile.open(p,'r:*') as t:
     for m in t:
      if m.name in targets and m.isfile():self.consume_target(a+'!'+m.name,m.size,lambda m=m:t.extractfile(m))
   missing={a+'!'+m for m in targets}-self.seen
   for src in sorted(missing):self.issue(src,'target member missing')
  for xy in self.extra.sets.values():self.coords.update(map(tuple,xy))
 def coverage(self):
  rows=[]
  for x in self.plan['ids']:
   q,k=x['source'],x['key']; ids=self.idsets.get((q,k));matched=[];fallback=[];local_union=set();fallback_union=set()
   if ids is not None:
    for s in x['local']:
     m=self.maps.get(s,{})
     hit={i for i in ids if (k,i) in m};local_union.update(hit)
     if ids and hit==ids:matched.append(s)
    for s in x['fallback']:
     m=self.maps.get(s,{})
     hit={i for i in ids if (k,i) in m};fallback_union.update(hit)
     if ids and hit==ids:fallback.append(s)
   if ids is None:status='ID_READ_UNRESOLVED'
   elif x['explicit']:status='EXPLICIT_COORDINATES_ALREADY_COLLECTED'
   elif ids and local_union==ids:status='LOCAL_ID_COVERAGE_CANDIDATE'
   elif ids and fallback_union==ids:status='HISTORICAL_ID_COVERAGE_CANDIDATE'
   elif not ids:status='EMPTY_ID_ARRAY'
   else:status='UNRESOLVED_ID_NAMESPACE_OR_MAPPING'
   rows.append([q,k,len(ids) if ids is not None else -1,len(local_union),len(fallback_union),status,';'.join(matched),';'.join(fallback)])
  return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--store',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);p.add_argument('--prep',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();plan=json.loads((KIT/'PLAN.json').read_text())
 c.need(c.file_sha(a.prep)==plan['input_sha256'],'P2.1 report SHA mismatch');c.need(c.file_sha(a.stage/'_release/RELEASE.sha256')=='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1','release seal mismatch')
 a.out.mkdir(exist_ok=False);r=Review(plan,a.out);r.scan(a.store,a.stage);rows=r.coverage()
 c.write_csv(a.out/'ID_COVERAGE.csv',['source','key','ids','local_ids_found','historical_ids_found','status','complete_local_candidates','complete_historical_candidates'],rows)
 c.write_csv(a.out/'TARGET_SOURCES.csv',['source','sha256','status','coordinate_count','id_coordinate_records'],r.sources)
 c.write_csv(a.out/'NESTED_ARCHIVES.csv',['source','sha256','status','alias_of','regular_members'],r.nested_rows)
 c.write_csv(a.out/'NESTED_SOURCES.csv',['source','kind','sha256_or_set','rows','unique'],r.extra.rows)
 c.write_csv(a.out/'ADDITIONAL_COORDINATES.csv',['Mach','alpha'],sorted(r.coords))
 base={(float(x['Mach']),float(x['alpha'])) for x in csv.DictReader((KIT/'BASE_COORDINATES.csv').open())};union=base|r.coords
 c.write_csv(a.out/'CANDIDATE_EXCLUSION_UNION.csv',['Mach','alpha'],sorted(union))
 with (a.out/'REVIEW.jsonl').open('w') as f:
  for x in r.issues+r.extra.issues:f.write(json.dumps(x,ensure_ascii=False)+'\n')
 c.write_json(a.out/'SUMMARY.json',{'status':'TARGETED_EXCEPTION_REVIEW_COMPLETE_NOT_FROZEN','input_sha256':plan['input_sha256'],'targets':len(plan['targets']),'targets_seen':len(r.seen),'checkpoint_symlinks_excluded':len(plan['checkpoint_symlinks']),'id_status':dict(collections.Counter(x[5] for x in rows)),'nested_status':dict(collections.Counter(x[2] for x in r.nested_rows)),'base_unique':len(base),'additional_unique':len(r.coords),'new_to_base':len(r.coords-base),'candidate_union':len(union),'target_issues':len(r.issues),'nested_issues':len(r.extra.issues),'closure_proved':False,'limitations':['ID coverage is candidate evidence, not proof of shared namespace.','All coordinate candidates excluded conservatively from both branches.','No code execution, checkpoint read or solve.','Unresolved nested formats, source-code literals and ID mappings not claimed exhaustive.']})
 files=sorted(a.out.iterdir());(a.out/'SHA256SUMS').write_text(''.join(f'{c.file_sha(p)}  {p.name}\n' for p in files))
 with zipfile.ZipFile(a.out/'P2_EXCEPTION_REVIEW.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
  for p in files+[a.out/'SHA256SUMS']:z.write(p,p.name)
 print((a.out/'SUMMARY.json').read_text());print('P2_EXCEPTION_REVIEW_COMPLETE',flush=True)
if __name__=='__main__':main()
