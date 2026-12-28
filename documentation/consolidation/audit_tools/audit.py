import os,sys,json,hashlib,tarfile,zipfile,gzip,bz2,lzma,io,tempfile,sqlite3,pathlib,time,stat
BASE=pathlib.Path('/private/tmp/jet_sillage_audit'); CACHE=BASE/'evidence';CACHE.mkdir(exist_ok=True)
NEW=pathlib.Path('/Users/emma.grospellier/Documents/Part_III_JEAN_ZAY_20261223');OLD=NEW.parent/'Part_III'
db=sqlite3.connect(BASE/'inventory.sqlite');db.execute('pragma journal_mode=WAL')
db.execute('create table if not exists files(id integer primary key, source text, path text, parent text, kind text,size integer,sha256 text,target text,mtime real,expected text,status text,cache text)')
db.execute('create table if not exists archives(path text,format text,status text,detail text)')
db.execute('create table if not exists errors(path text,detail text)')
count=0
class HR:
 def __init__(self,f):self.f=f;self.h=hashlib.sha256();self.n=0
 def read(self,n=-1):
  b=self.f.read(n);self.h.update(b);self.n+=len(b);return b
 def tell(self):return self.n
def drain(f):
 while f.read(1024*1024):pass
def err(p,e):
 db.execute('insert into errors values(?,?)',(p,str(e)));print('ERROR',p,str(e),flush=True)
def archive_kind(n):
 n=n.lower()
 if n.endswith(('.tar.gz','.tgz')):return 'tgz'
 if n.endswith('.tar.bz2'):return 'tbz'
 if n.endswith('.tar.xz'):return 'txz'
 if n.endswith('.tar'):return 'tar'
 if n.endswith(('.zip','.npz')):return 'zip'
 if n.endswith('.gz'):return 'gz'
 return ''
def insert(src,p,parent,kind,size,sha='',target='',mtime=0,expected='',status='READ',cache=''):
 global count
 db.execute('insert into files(source,path,parent,kind,size,sha256,target,mtime,expected,status,cache) values(?,?,?,?,?,?,?,?,?,?,?)',(src,p,parent,kind,size,sha,target,mtime,expected,status,cache));count+=1
 if count%2000==0:db.commit();print('entries',count,p[:150],flush=True)
def regular(src,p,parent,f,size,mtime=0,ex=None):
 h=HR(f); ak=archive_kind(p);data=None; cache='';status='HASHED'
 try:
  if ak in ('tar','tgz','tbz','txz'):
   stream={'tgz':gzip.GzipFile,'tbz':bz2.BZ2File,'txz':lzma.LZMAFile}.get(ak)
   u=stream(fileobj=h) if ak=='tgz' else stream(h) if stream else h
   with tarfile.open(fileobj=u,mode='r|') as t:
    seen=set()
    for m in t:
     n=m.name.rstrip('/');q=p+'!/'+n;seen.add(n)
     me=manifests.get(p,{}).get(n)
     typ='file' if m.isfile() else 'dir' if m.isdir() else 'symlink' if m.issym() else 'hardlink' if m.islnk() else 'special'
     if m.isfile():regular(src,q,p,t.extractfile(m),m.size,m.mtime,me)
     else:
      st='MATCH' if me and me.get('type')==typ and (typ!='symlink' or me.get('target')==m.linkname) else 'UNMANIFESTED' if me is None else 'MISMATCH'
      insert(src,q,p,typ,m.size,target=m.linkname,mtime=m.mtime,status=st)
      if me and st=='MISMATCH':err(q,'type or link target mismatch')
    expected_names=set(manifests.get(p,{}))
    for missing in expected_names-seen:err(p+'!/'+missing,'manifest member missing')
    if expected_names:
     for extra in seen-expected_names:err(p+'!/'+extra,'unexpected archive member')
   drain(u);drain(h);db.execute('insert into archives values(?,?,?,?)',(p,ak,'PASS',str(len(seen))+' direct members; all regular bytes read'))
  elif ak=='zip':
   with tempfile.SpooledTemporaryFile(max_size=16*1024*1024,dir=BASE) as zf:
    while True:
     b=h.read(1024*1024)
     if not b:break
     zf.write(b)
    zf.seek(0)
    with zipfile.ZipFile(zf) as z:
     for zi in z.infolist():
      q=p+'!/'+zi.filename
      if zi.is_dir():insert(src,q,p,'dir',0)
      else:
       with z.open(zi) as fz:regular(src,q,p,fz,zi.file_size)
    db.execute('insert into archives values(?,?,?,?)',(p,ak,'PASS','all members read; ZIP CRC verified'))
  elif ak=='gz':
   with gzip.GzipFile(fileobj=h) as g:regular(src,p+'!/'+pathlib.PurePosixPath(p).name[:-3],p,g,-1)
   drain(h);db.execute('insert into archives values(?,?,?,?)',(p,ak,'PASS','gzip CRC verified'))
  elif size<=8*1024*1024 and pathlib.PurePosixPath(p).suffix.lower() in ('.md','.txt','.json','.jsonl','.py','.sh','.sbatch','.slurm','.yaml','.yml','.toml','.cfg','.ini','.csv','.sha256'):
   data=h.read()
  else:drain(h)
 except Exception as e:
  status='ERROR';err(p,e);db.execute('insert into archives values(?,?,?,?)',(p,ak,'ERROR',str(e)))
  try:drain(h)
  except Exception as e:err(p,e)
 sha=h.h.hexdigest();actual=h.n
 if size>=0 and size!=actual:status='MISMATCH';err(p,f'size {actual} expected {size}')
 if ex:
  expected=ex.get('sha256','')
  if expected and sha!=expected:status='MISMATCH';err(p,'sha256 mismatch')
  elif status=='HASHED':status='MATCH'
 else:expected=''
 if data is not None:
  cp=CACHE/sha
  if not cp.exists():cp.write_bytes(data)
  cache=sha
 insert(src,p,parent,'file',actual,sha,mtime=mtime,expected=expected,status=status,cache=cache)
manifests={}
em=json.loads((NEW/'EXPORT_MANIFEST.json').read_text())
for group,v in em['groups'].items():manifests[str(NEW/v['archive'])]=json.loads((NEW/v['manifest']).read_text())
checks=dict(em['artifacts']);checks['EXPORT_MANIFEST.json']='0984b5eea556e05521f6c2dc9143b2b482100c76a2111d95c33e23b9724c1839'
for line in (NEW/'SHA256SUMS').read_text().splitlines():
 h,n=line.split(None,1);n=n.lstrip('*')
 if n in checks and checks[n]!=h:err(str(NEW/n),'SHA256SUMS contradicts EXPORT_MANIFEST')
 checks[n]=h
snapshots={}
for src,root in [('NEW',NEW),('OLD',OLD)]:
 print('START',src,flush=True);snapshots[src]=[]
 for dr,ds,fs in os.walk(root,followlinks=False):
  for n in sorted(ds+fs):
   p=pathlib.Path(dr)/n;s=p.lstat();snapshots[src].append([str(p),s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino,s.st_blocks])
   if p.is_symlink():insert(src,str(p),'','symlink',s.st_size,target=os.readlink(p),mtime=s.st_mtime)
   elif p.is_dir():insert(src,str(p),'','dir',0,mtime=s.st_mtime)
   elif p.is_file():
    with p.open('rb') as f:regular(src,str(p),'',f,s.st_size,s.st_mtime,{'sha256':checks[p.name]} if src=='NEW' and p.name in checks else None)
 db.commit()
(BASE/'source_snapshot.json').write_text(json.dumps(snapshots))
db.execute('create index if not exists hash_idx on files(sha256)');db.execute('create index if not exists path_idx on files(path)');db.commit()
print('COMPLETE',count,'errors',db.execute('select count(*) from errors').fetchone()[0],flush=True)
