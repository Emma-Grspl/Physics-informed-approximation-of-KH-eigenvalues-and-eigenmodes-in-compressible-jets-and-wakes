import sqlite3,pathlib,json,hashlib,posixpath,collections,os,csv
B=pathlib.Path('/private/tmp/jet_sillage_audit');OUT=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');NEW=pathlib.Path('/Users/emma.grospellier/Documents/Part_III_JEAN_ZAY_20261223')
d=sqlite3.connect(B/'inventory.sqlite');d.row_factory=sqlite3.Row
rows={r['path']:dict(r) for r in d.execute('select * from files')};res={'scan_errors':[dict(r) for r in d.execute('select * from errors')],'top_files':[],'archive_manifests':[],'aliases':[],'stage_release':{},'publication_manifests':[],'source_changes':[],'output_mismatches':[],'links':[],'core_context':[]}
for p,r in rows.items():
 if r['source']=='NEW' and r['parent']=='':res['top_files'].append({k:r[k] for k in ('path','size','sha256','expected','status')})
for p,r in rows.items():
 if not p.endswith('.manifest.json'):continue
 try:j=json.loads((B/'evidence'/r['cache']).read_text())
 except Exception:continue
 if not isinstance(j,dict) or not j or not all(isinstance(v,dict) and 'type' in v for v in j.values()):continue
 stem=p[:-len('.manifest.json')];ars=[x for x in (stem+'.tar.gz',stem+'.tar',stem+'.zip') if x in rows]
 if not ars:res['archive_manifests'].append(dict(manifest_id=r['id'],status='NO_SIBLING_ARCHIVE_BINDING'));continue
 for a in ars:
  failures=[];seen=0
  for n,e in j.items():
   rr=rows.get(a+'!/'+n.rstrip('/'))
   if not rr:failures.append([n,'MISSING']);continue
   seen+=1
   if rr['kind']!=e['type']:failures.append([n,'TYPE'])
   if e.get('sha256') and rr['sha256']!=e['sha256']:failures.append([n,'SHA256'])
   if e.get('size') is not None and rr['size']!=e['size']:failures.append([n,'SIZE'])
   if e.get('target') is not None and rr['target']!=e['target']:failures.append([n,'LINK'])
  actual={x[len(a)+2:] for x,rr in rows.items() if rr['parent']==a}
  extra=actual-set(j)
  res['archive_manifests'].append(dict(manifest_id=r['id'],archive_id=rows[a]['id'],expected_entries=len(j),checked=seen,extra_count=len(extra),failures=failures,status='PASS' if not failures and not extra else 'FAIL'))
virtual={p.split('!/',1)[1]:r for p,r in rows.items() if r['source']=='NEW' and p.count('!/')==1}
for name,v in json.loads((NEW/'ALIASES.json').read_text()).items():
 rr=virtual.get(v['target']);e=v['original'];ok=rr and rr['kind']==e['type'] and (not e.get('sha256') or rr['sha256']==e['sha256']) and (e.get('size') is None or rr['size']==e['size'])
 res['aliases'].append(dict(alias=name,target=v['target'],status='PASS' if ok else 'FAIL'))
roots=json.loads((NEW/'SOURCE_ROOTS.json').read_text());res['source_roots']=dict(values=roots,status='PASS' if set(roots)=={'WORK','HOME','STORE'} and all(v.startswith('/lustre/') for v in roots.values()) else 'FAIL',remote_availability='NOT_QUERIED')
snapshot=json.loads((B/'source_snapshot.json').read_text())
for src,ss in snapshot.items():
 for p,size,mt,mode,ino,blocks in ss:
  try:s=pathlib.Path(p).lstat();now=[s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino,s.st_blocks]
  except Exception as e:res['source_changes'].append([p,str(e)]);continue
  if now!=[size,mt,mode,ino,blocks]:res['source_changes'].append([p,'stat changed'])
selected=json.loads((B/'selected.json').read_text());local={x['destination']:x for x in selected};hashed={}
for i,r in enumerate(selected):
 p=OUT/r['destination']
 if r['kind']=='file':
  try:
   st=p.stat();key=(st.st_dev,st.st_ino)
   if key not in hashed:
    h=hashlib.sha256()
    with p.open('rb') as f:
     for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    hashed[key]=h.hexdigest()
   if hashed[key]!=r['sha256']:res['output_mismatches'].append([r['destination'],'SHA256'])
  except Exception as e:res['output_mismatches'].append([r['destination'],str(e)])
 if i%5000==0:print('VERIFY',i,flush=True)
for root,ds,fs in os.walk(OUT):
 for n in ds+fs:
  p=pathlib.Path(root)/n
  if p.is_symlink():
   dest=p.resolve();ok=dest.is_relative_to(OUT) and dest.exists();res['links'].append(dict(path=str(p.relative_to(OUT)),target=os.readlink(p),status='PASS' if ok else 'FAIL'))
stage=OUT/'reproduction/stage';bad=[];n=0
for l in (stage/'_release/RELEASE.sha256').read_text().splitlines():
 h,name=l.split(None,1);name=name.lstrip('*');n+=1;rr=local.get('reproduction/stage/'+name)
 if rr and rr['sha256']==h:continue
 p=stage/name
 if not p.is_file():bad.append([name,'MISSING'])
 elif hashlib.sha256(p.read_bytes()).hexdigest()!=h:bad.append([name,'MISMATCH'])
res['stage_release']=dict(entries=n,failures=bad,status='PASS' if not bad else 'FAIL')
for r in selected:
 p=OUT/r['destination']
 if p.name!='MANIFEST.json' or p.parent.name!='FINAL' or not r['destination'].startswith('results/'):continue
 try:j=json.loads(p.read_text())
 except Exception:continue
 bad=[];n=0
 for name,h in j.get('artifacts',{}).items():
  if not isinstance(h,str):continue
  n+=1;rr=local.get(str((p.parent/name).relative_to(OUT)))
  if not rr:bad.append([name,'MISSING'])
  elif rr['sha256']!=h:bad.append([name,'MISMATCH'])
 res['publication_manifests'].append(dict(path=r['destination'],source_status=j.get('status'),artifacts=n,failures=bad,status='PASS' if not bad else 'FAIL'))
for r in csv.DictReader((stage/'_release/plan/CORE_CONTEXT_MAPPING.csv').open()):
 p=stage/r['candidate'];rr=local.get(str(p.relative_to(OUT)));ok=rr and rr['sha256']==r['sha256']
 res['core_context'].append(dict(owner=r['owner'],original_path=r['original_path'],candidate=r['candidate'],sha256=r['sha256'],status='PASS' if ok else 'FAIL'))
(B/'verification.json').write_text(json.dumps(res,indent=2));print('DONE',{k:len(v) if isinstance(v,list) else v for k,v in res.items() if k not in ('top_files','source_roots','stage_release')},flush=True)
