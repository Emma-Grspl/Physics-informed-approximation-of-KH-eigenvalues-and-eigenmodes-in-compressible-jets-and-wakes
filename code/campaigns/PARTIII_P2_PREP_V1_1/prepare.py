#!/usr/bin/env python3
"""Read-only P2 coordinate collection, no solver or model import."""
import argparse,csv,hashlib,io,json,math,os,tarfile,zipfile,collections,sys
from pathlib import Path
import numpy as np
KIT=Path(__file__).resolve().parent
MAX_BYTES=64*1024**2
DATA_EXT={'.csv','.npz','.npy','.json','.jsonl','.parquet','.h5','.hdf5','.mat','.pkl','.pickle'}
ARCH_EXT=('.tar','.tar.gz','.tgz','.tar.bz2','.tar.xz','.zip')
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''): h.update(b)
 return h.hexdigest()
def need(ok,msg):
 if not ok: raise RuntimeError(msg)
def write_json(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def write_csv(p,fields,rows):
 with p.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def finite_xy(a):
 a=np.asarray(a)
 need(a.ndim==2 and a.shape[1]==2 and a.dtype.kind in 'fiu','not real Nx2')
 a=a.astype(np.float64)
 need(np.isfinite(a).all(),'nonfinite coordinates')
 return a

def matrices(stage,out):
 plan=json.loads((KIT/'MATRIX_PLAN.json').read_text()); rows=[]; sets=collections.defaultdict(set); cache={}
 need(file_sha(stage/'_release/RELEASE.sha256')=='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1','release seal mismatch')
 for name,s in plan['sources'].items():
  need(file_sha(stage/s['path'])==s['sha256'],'source SHA mismatch: '+name)
 for d in plan['matrices']:
  p=stage/d['path']; h=d['sha256'];
  if h not in cache:
   data=p.read_bytes();need(sha(data)==h,'matrix SHA mismatch: '+str(p));cache[h]=data
  with np.load(io.BytesIO(cache[h]),allow_pickle=False) as z:
   a=finite_xy(z[d['array']]);expected=finite_xy([x[1:] for x in d['coordinates']])
   need(np.array_equal(a,expected),'matrix extraction differs '+str(p)+' '+d['array'])
   sets[d['branch']].update(map(tuple,a.tolist()))
   if d['array']=='X' and 'old' in z.files:
    old=finite_xy(z['old'])
    exact_old=set(map(tuple,old.tolist()))
    exact_new=set(map(tuple,a.tolist()))
    key_old=set(map(tuple,np.round(old,12).tolist()))
    key_new=set(map(tuple,np.round(a,12).tolist()))

    need(
     a.shape==(5403,2)
     and len(key_new)==5403
     and old.shape==(4201,2),
     'historical geometry shape mismatch'
    )

    need(
     key_old<=key_new,
     'old geometry not subset at historical precision: '
     +str(sorted(key_old-key_new)[:10])
    )

    sets[d['branch']].update(exact_old)

    write_json(
     out/'OLD_GEOMETRY_CHECK.json',
     {
      'path':d['path'],
      'sha256':h,
      'branch':d['branch'],
      'old_rows':len(old),
      'new_rows':len(a),
      'exact_old_not_in_new':len(exact_old-exact_new),
      'rounded_old_not_in_new':len(key_old-key_new),
      'round_decimals':12,
      'raw_old_included_in_exclusion':True
     }
    )

    print(
     'OLD_GEOMETRY_PASS',len(old),
     'EXACT_DIFFERENCES',len(exact_old-exact_new),
     flush=True
    )
  rows.append([d['branch'],d['path'],h,d['array'],len(a),len(set(map(tuple,a.tolist()))),';'.join(d['sources'])])
 write_csv(out/'MATRIX_RESOLUTION.csv',['branch','path','sha256','array','rows','unique','source_keys'],rows)
 write_csv(out/'MATRIX_COORDINATES.csv',['branch','Mach','alpha'],[(b,m,a) for b in sorted(sets) for m,a in sorted(sets[b])])
 write_json(out/'MATRIX_SUMMARY.json',{'status':'MATRIX_RESOLUTION_PASS','matrices':len(rows),'distinct_files':len(cache),'sources_verified':len(plan['sources']),'unique_coordinates':{b:len(s) for b,s in sets.items()},'source_evidence':plan['sources']})
 print('MATRIX_RESOLUTION_PASS',len(rows),len(cache),flush=True)

class Collector:
 def __init__(self,out):
  self.out=out;self.known=set((KIT/'P0_KNOWN_SHA.txt').read_text().split());self.seen={};self.sets={};self.rows=[];self.issues=[];self.stats=collections.Counter();self.archive_rows=[]
 def issue(self,source,detail):self.issues.append({'source':source,'detail':str(detail)})
 def add(self,source,kind,coords):
  a=finite_xy(coords); u=np.unique(a,axis=0);h=sha(u.astype('<f8').tobytes()); self.sets.setdefault(h,u.tolist());self.rows.append([source,kind,h,len(a),len(u)])
 def pairs(self,source,kind,m,a):
  m=np.asarray(m);a=np.asarray(a)
  if m.ndim<=1 and a.ndim<=1:
   m,a=np.broadcast_arrays(m,a);m=m.reshape(-1);a=a.reshape(-1)
  if m.shape!=a.shape or m.ndim!=1: raise ValueError('coordinate shapes not matched 1D')
  self.add(source,kind,np.column_stack([m.astype(float),a.astype(float)]))
 def csv(self,data,source):
  f=io.StringIO(data.decode('utf-8-sig')); r=csv.DictReader(f); cols={k.strip().lower():k for k in (r.fieldnames or []) if k}
  if 'mach' in cols and 'alpha' in cols:
   pairs=[]
   for row in r:
    try:
     m=float(row[cols['mach']]);a=float(row[cols['alpha']]);need(math.isfinite(m) and math.isfinite(a),'nonfinite');pairs.append((m,a))
    except (ValueError,TypeError,RuntimeError,KeyError):self.issue(source,'invalid/missing coordinate row '+str(r.line_num))
   if pairs:self.add(source,'CSV_MACH_ALPHA',pairs)
   return 'COORDINATES' if pairs else 'EMPTY_COORDINATES'
  if any(k in cols for k in ('mach','alpha','m','a','m0','alpha0','mach_ref','alpha_ref','global_index','sample_id','gid')):self.issue(source,'CSV noncanonical coordinate or ID columns: '+str(list(cols)))
  return 'NO_EXPLICIT_PAIR'
 def npz(self,data,source,path):
  with np.load(io.BytesIO(data),allow_pickle=False) as z:
   keys={k.lower():k for k in z.files};found=False
   mk=keys.get('mach',keys.get('mach_number'))
   if mk and 'alpha' in keys:
    self.pairs(source,'NPZ_MACH_ALPHA',z[mk],z[keys['alpha']]);found=True
   for k in z.files:
    low=k.lower(); name=Path(path).name.lower()
    if low in ('mach','alpha'):continue
    recognized=(name=='atlas_partition.npz' and low in ('anchor_xy','physics_xy')) or (name=='fixed_physics.npz' and low=='xy') or (name=='physics.npz' and low in ('x','old')) or (name in ('a.npz','b.npz') and low=='xy' and set(z.files)=={'sample_id','xy','y'})
    if recognized:
     self.add(source+'#'+k,'NPZ_SOURCE_CONVENTION',z[k]);found=True
    elif low in ('xy','x','coords','coordinates','points','params','parameters','anchor_xy','physics_xy','old','m','a','machs','alphas','mach_grid','alpha_grid') or 'coord' in low or (not found and low in ('global_index','sample_id','gid','ids')):
     try: arr=z[k];self.issue(source,'NPZ unqualified key '+k+' shape='+str(arr.shape)+' dtype='+str(arr.dtype))
     except Exception as e:self.issue(source,'NPZ key '+k+': '+str(e))
   return 'COORDINATES' if found else 'NO_EXPLICIT_PAIR'
 def json_obj(self,obj,source):
  pairs=[];unknown=set()
  def walk(v):
   if isinstance(v,dict):
    keys={str(k).lower():k for k in v}
    if 'mach' in keys and 'alpha' in keys:
     m=v[keys['mach']];a=v[keys['alpha']]
     try:
      x=np.asarray(m,dtype=float);y=np.asarray(a,dtype=float)
      if x.ndim==y.ndim==0 and np.isfinite(x) and np.isfinite(y):pairs.append((float(x),float(y)))
      elif x.ndim==y.ndim==1 and x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all():pairs.extend(zip(x.tolist(),y.tolist()))
      else:unknown.add('Mach/alpha shape or type')
     except (ValueError,TypeError):unknown.add('Mach/alpha shape or type')
    for k,item in v.items():
     if str(k).lower() in ('xy','coords','coordinates','anchor_xy','physics_xy','params','points','x') and isinstance(item,list) and item and isinstance(item[0],(list,tuple)):unknown.add(str(k)+' matrix')
     if isinstance(item,(dict,list)):walk(item)
   elif isinstance(v,list):
    for item in v:
     if isinstance(item,(dict,list)):walk(item)
  walk(obj)
  for s in sorted(unknown):self.issue(source,'JSON unqualified '+s)
  if pairs:self.add(source,'JSON_MACH_ALPHA',pairs)
  return bool(pairs)
 def consume(self,source,path,size,reader,expected=None):
  ext=Path(path).suffix.lower(); self.stats['data_candidates']+=1
  if size>MAX_BYTES:
   self.issue(source,'candidate exceeds 64 MiB: '+str(size));self.stats['size_skipped']+=1;return
  if ext not in {'.csv','.npz','.npy','.json','.jsonl'}:
   self.issue(source,'unsupported candidate format '+ext);self.stats['unsupported']+=1;return
  data=reader();need(len(data)==size,'member size mismatch '+source);h=sha(data)
  if expected is not None:
   need(h==expected,'historical member SHA mismatch '+source);self.stats['prior_member_sha_verified']+=1
  key=(h,ext,Path(path).name.lower() if ext in ('.npz','.npy') else '')
  if key in self.seen:
   self.rows.append([source,'BYTE_ALIAS:'+self.seen[key],h,0,0]);self.stats['byte_alias']+=1;return
  self.seen[key]=source
  # only CSV with known coordinates can be skipped: NPZ may have other arrays.
  if ext=='.csv' and h in self.known:
   self.rows.append([source,'P0_ALREADY_INDEXED_CSV',h,0,0]);self.stats['known_csv']+=1;return
  self.stats['unique_parsed']+=1
  try:
   if ext=='.csv':status=self.csv(data,source)
   elif ext=='.npz':status=self.npz(data,source,path)
   elif ext=='.npy':
    a=np.load(io.BytesIO(data),allow_pickle=False)
    if Path(path).name.lower()=='phys_support.npy':self.add(source,'NPY_PHYS_SUPPORT',a);status='COORDINATES'
    else:self.issue(source,'NPY unqualified shape='+str(a.shape)+' dtype='+str(a.dtype));status='UNQUALIFIED'
   elif ext=='.json':status='COORDINATES' if self.json_obj(json.loads(data),source) else 'NO_EXPLICIT_PAIR'
   else:
    # one JSON object per line; preserve every line, aggregate by set hash
    objects=[json.loads(line) for line in data.splitlines() if line.strip()];status='COORDINATES' if self.json_obj(objects,source) else 'NO_EXPLICIT_PAIR'
   self.stats[status]+=1;self.rows.append([source,'FILE_'+status,h,0,0])
  except Exception as e:
   self.issue(source,'parse failure '+repr(e));self.stats['parse_failure']+=1;self.rows.append([source,'PARSE_FAILURE',h,0,0])
 def scan(self,store):
  prior=json.loads((KIT/'SUMMARY.json').read_text()); indexes={}
  for i,r in enumerate(prior['archive_reports']):
   p=Path(r['archive']); rel=p.relative_to('/lustre/fsstor/projects/rech/fdb/usv13rn/Part_III_ARCHIVES').as_posix()
   with (KIT/f'ARCHIVE_{i:02d}_MEMBERS.csv').open() as f:indexes[rel]={x['member']:x for x in csv.DictReader(f)}
  files=[]
  for root,dirs,names in os.walk(store,followlinks=False,onerror=lambda e:self.issue(str(store),e)):
   dirs[:]=sorted(d for d in dirs if not (Path(root)/d).is_symlink())
   for name in sorted(names):
    p=Path(root)/name
    if p.is_symlink():self.issue(str(p),'symlink not followed');continue
    if p.is_file():files.append(p)
  existing={p.relative_to(store).as_posix() for p in files};need(set(indexes)<=existing,'one of three known archives is missing')
  for p in sorted(files):
   rel=p.relative_to(store).as_posix(); name=p.name.lower()
   if name.endswith(ARCH_EXT):
    print('STORE_ARCHIVE',rel,flush=True);count=0;seen_members=set();idx=indexes.get(rel);before=self.stats.copy()
    try:
     if name.endswith('.zip'):
      with zipfile.ZipFile(p) as z:
       for m in z.infolist():
        if m.is_dir():continue
        count+=1;src=rel+'!'+m.filename;ext=Path(m.filename).suffix.lower()
        if m.filename.lower().endswith(ARCH_EXT):self.issue(src,'nested archive not inspected')
        elif ext in DATA_EXT:self.consume(src,m.filename,m.file_size,lambda:z.read(m))
     else:
      with tarfile.open(p,'r:*') as t:
       for m in t:
        if not m.isfile():continue
        count+=1;src=rel+'!'+m.name;ext=Path(m.name).suffix.lower()
        if m.name in seen_members:self.issue(src,'duplicate member name')
        seen_members.add(m.name)
        expected=None
        if idx is not None:
         need(m.name in idx and int(idx[m.name]['bytes'])==m.size,'archive index mismatch '+src);expected=idx[m.name]['sha256']
        if m.name.lower().endswith(ARCH_EXT):self.issue(src,'nested archive not inspected')
        elif ext in DATA_EXT:self.consume(src,m.name,m.size,lambda:t.extractfile(m).read(),expected)
       if idx is not None:need(set(idx)==seen_members,'prior archive member set mismatch '+rel)
     self.archive_rows.append([rel,p.stat().st_size,count,self.stats['data_candidates']-before['data_candidates'],'SCANNED',bool(idx)])
    except Exception as e:
     self.issue(rel,'ARCHIVE_SCAN_FAILED '+repr(e));self.archive_rows.append([rel,p.stat().st_size,count,self.stats['data_candidates']-before['data_candidates'],'FAILED',bool(idx)])
   elif p.suffix.lower() in DATA_EXT:self.consume(rel,rel,p.stat().st_size,p.read_bytes)
  write_csv(self.out/'STORE_ARCHIVES.csv',['path','bytes','regular_members','data_candidates','status','prior_member_index'],self.archive_rows)
  write_csv(self.out/'STORE_SOURCES.csv',['source','kind','sha256_or_set','rows','unique'],self.rows)
  with (self.out/'STORE_COORDINATE_SETS.jsonl').open('w') as f:
   for h,xy in sorted(self.sets.items()):f.write(json.dumps({'sha256':h,'branch':'UNASSIGNED','coordinates':xy},separators=(',',':'),allow_nan=False)+'\n')
  with (self.out/'STORE_REVIEW.jsonl').open('w') as f:
   for x in self.issues:f.write(json.dumps(x,ensure_ascii=False)+'\n')
  write_json(self.out/'STORE_SUMMARY.json',{'status':'STORE_COLLECTION_COMPLETE_REVIEW_REQUIRED','archives':len(self.archive_rows),'archives_failed':sum(r[4]!='SCANNED' for r in self.archive_rows),'prior_archive_indices':len(indexes),'loose_and_archive_files_catalogued':len(files),'stats':dict(self.stats),'unique_coordinate_sets':len(self.sets),'review_items':len(self.issues),'limitations':['All STORE coordinates are conservatively unassigned; branch qualification later.','No whole-archive rehash; read candidate members of three known archives verified against prior index. P0-indexed CSV coordinates must be included conservatively in the eventual exclusion union across both branches.','Nested archives, oversized, ID-only, unknown schemas, unsupported formats remain review items.','No checkpoint/model loading. No new solve.']})
  print('STORE_COLLECTION_COMPLETE',len(self.archive_rows),len(self.sets),len(self.issues),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--store',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();need(a.stage.is_dir() and a.store.is_dir(),'stage/store missing');a.out.mkdir(parents=False,exist_ok=False)
 matrices(a.stage,a.out);Collector(a.out).scan(a.store)
 files=sorted(x for x in a.out.iterdir() if x.is_file());(a.out/'SHA256SUMS').write_text(''.join(f'{file_sha(x)}  {x.name}\n' for x in files))
 with zipfile.ZipFile(a.out/'P2_PREP_REVIEW.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for x in files+[a.out/'SHA256SUMS']:z.write(x,x.name)
 print('P2_PREP_COLLECTION_COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
