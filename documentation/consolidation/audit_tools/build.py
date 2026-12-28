import os,sys,pathlib,sqlite3,json,hashlib,tarfile,shutil,collections,posixpath,re,csv
B=pathlib.Path('/private/tmp/jet_sillage_audit');OUT=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');NEW=pathlib.Path('/Users/emma.grospellier/Documents/Part_III_JEAN_ZAY_20261223');OLD=NEW.parent/'Part_III'
db=sqlite3.connect(B/'inventory.sqlite');db.row_factory=sqlite3.Row
selected={};destinations={};links=[];byhash={};written=[]
def add(r,d,cat,reason):
 d=str(d)
 if '..' in pathlib.PurePosixPath(d).parts or d.startswith('/'):raise ValueError(d)
 if d in destinations:
  other=destinations[d]
  if r['sha256']!=other['sha256'] or r['target']!=other['target']:raise RuntimeError('conflict '+d)
  return
 rec=dict(r);rec.update(destination=d,category=cat,reason=reason);selected[r['path']]=rec;destinations[d]=rec
def group(n):
 if 'P1_' in n or 'P1_V' in n:return 'historical_baselines'
 if 'P2_CLASSICAL' in n:return 'classical_references'
 if 'P2_DIRECT' in n:return 'direct_predictions'
 if 'P2_SHOOTING' in n:return 'shooting'
 if 'P3_' in n:return 'benchmarks'
 if 'P4_P5_P6' in n:return 'robustness'
 if 'P9_' in n:return 'ablations'
 if 'P10_' in n:return 'interface'
 if 'P11_' in n:return 'computational_cost'
 return 'protocol'
def getrows(parent):return db.execute('select * from files where parent=? and kind in ("file","symlink","hardlink")',(str(parent),)).fetchall()
stage=NEW/'01_CANONICAL_STAGE.tar.gz'
for r in getrows(stage):
 rel=r['path'].split('!/WORK/Part_III_FINAL_STAGING_V1/',1)[-1]
 if rel==r['path']:continue
 cat='D' if rel.startswith('_release/') else 'C' if rel.startswith(('code/','assets/','classical_ref/','results/learning/','operations/')) else 'B'
 add(r,'reproduction/stage/'+rel,cat,'Sealed publication stage: selected model lineage, budget ablations, classical validation C48–C54 and historical P1; PASSATION_COMPLETE.md §§3–12, RELEASE.sha256. Whole sealed dependency unit retained, without historical STORE archives.')
# Required by both C48 reference audits; expected SHA is literal CONT_SHA in the sealed sources.
for r in db.execute('select * from files where sha256=? and kind="file" order by id limit 1',('e95663eb7ebea632c3a2fa2e9d7f8670c313f11a1d397e0ca8a6558c191aaaae',)):
 add(r,'reproduction/stage/results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/CONTINUITY_ALL_4000.csv','C','Recovered OLD-only dependency of c48_reference_matching_audit_v1.py and c48_independent_pressure_pilot_v1.py; exact CONT_SHA verified, no filename-only substitution.')
campaign=NEW/'02_CAMPAIGNS_AND_DOCUMENTATION.tar.gz'
for r in getrows(campaign):
 rel=r['path'].split('!/WORK/',1)[-1];parts=rel.split('/');name=parts[0]
 if len(parts)<2 or not name.startswith('PARTIII_P') or 'STORE_CACHE' in name:continue
 suffix='/'.join(parts[1:]);role=group(name)
 if '_RUN_' in name:
  cat='D' if role=='computational_cost' else 'A' if role in ('direct_predictions','shooting','classical_references') else 'B'
  if pathlib.PurePosixPath(suffix).suffix in ('.json','.txt','.out','.err') or 'logs/' in suffix:cat='D'
  add(r,f'results/{role}/{name}/{suffix}',cat,'Frozen harmonization run; retained all outcomes, failed attempts, raw arrays and receipts. Protocol and FINAL/MANIFEST.json define role; no selection by performance.')
 else:add(r,f'code/campaigns/{name}/{suffix}','C','Exact frozen reproduction kit for retained harmonization campaign; original checksums preserved.')
# The four cold bundles contain reproducibility inputs for retained P1/P2/P3, not obsolete historical campaigns.
for a in db.execute('select path from archives where path like ? and format="tgz"',(str(NEW/'04_COLD_CAMPAIGNS.tar')+'!/%',)).fetchall():
 for r in getrows(a['path']):
  rel=r['path'][len(a['path'])+2:];name,sep,suffix=rel.partition('/')
  if not sep:continue
  role=group(name);cat='C' if '/inputs/' in rel else 'D' if pathlib.PurePosixPath(suffix).suffix in ('.json','.txt','.out','.err') else 'B' if role in ('historical_baselines','benchmarks') else 'A'
  add(r,f'results/{role}/{name}/{suffix}',cat,'Cold P1/P2/P3 data required to replay frozen reporting, certification and timing; retained selectively from four named bundles; no whole STORE copy.')
# Export metadata and source recovery receipts.
for r in db.execute('select * from files where source="NEW" and parent="" and kind="file"'):
 if not r['path'].endswith(('.tar','.tar.gz')):add(r,'documentation/provenance/transfer/'+pathlib.Path(r['path']).name,'D','Transfer identity, archive manifests, source roots and aliases.')
# Select documentary historical evidence; raw model/output campaigns remain indexed remotely.
for r in db.execute('select * from files where source="NEW" and cache!="" and (path like ? or path like ?)',('%05_HISTORICAL_STORE.tar!/%','%03_HOME_PROVENANCE.tar.gz!/%')):
 p=r['path'];base=pathlib.PurePosixPath(p).name;lo=base.lower();suffix=pathlib.PurePosixPath(base).suffix
 semantic=any(x in lo for x in ('readme','summary','protocol','selection','freeze','report','config','manifest','receipt'))
 granular=any(x in p.lower() for x in ('/chunks/','/diagnostics/','/audit_pids/','/per_point/'))
 if semantic and not granular and suffix in ('.md','.txt','.json','.csv','.yaml','.yml'):
  add(r,'documentation/provenance/historical_evidence/'+r['sha256'][:16]+'/'+base,'D','Named historical protocol/summary/manifest retained as evidence of decisions and unsuccessful candidates. Locator retained in PATH_MAPPING; bulk historical payload not copied.')
# P0, geometry and methodological audits exist only in the older Mac source.
old_prefixes=['documentation/PARTIII_P0_EXCLUSION_REGISTRY_V1/','documentation/PARTIII_P2_GEOMETRY_FREEZE_V1/','documentation/PARTIII_TARGETED_AUDIT_V1_20261215_144607/','documentation/PARTIII_HARMONIZATION_AUDIT_V1_20261215_141810/']
for pre in old_prefixes:
 for r in db.execute('select * from files where source="OLD" and parent="" and kind="file" and path like ?',(str(OLD/pre)+'%',)):
  rel=str(pathlib.Path(r['path']).relative_to(OLD))
  if rel.endswith(('.zip','.tar','.tar.gz')):continue
  add(r,'documentation/provenance/earlier_mac/'+rel.split('/',1)[1],'D','P0 exclusion, sealed geometry and targeted supervision/lineage evidence; content-specific OLD source, not assumed present by name.')
# Older transfer-only evidence and manuscript/figure sources are retained with historical status.
for r in db.execute('select * from files o where source="OLD" and kind="file" and not exists(select 1 from files n where n.source="NEW" and n.sha256=o.sha256)'):
 p=r['path'];rel=p.split('/Documents/Part_III/',1)[1]
 if '.venv' in rel or '.DS_Store' in rel or p.endswith(('.zip','.tar','.tar.gz')) or '.npz!/' in p:continue
 if r['parent']=='':
  if rel.startswith(('documentation/','reproduction/','Part_III_article/article/')):
   add(r,'documentation/provenance/earlier_mac_unique/'+rel,'D','Content absent from new transfer: preserve prior protocol, audit, generation script or draft as historical evidence, not current scientific authority.')
 elif 'HISTORICAL_SUPPLEMENT_V1.tar!/' in p and r['cache']:
  lo=pathlib.PurePosixPath(p).name.lower()
  if any(k in lo for k in ('readme','manifest','summary','report','protocol','config','loss_history','selected','failure','anchors_final')) and '/chunks/' not in p:
   add(r,'documentation/provenance/earlier_historical_evidence/'+r['sha256'][:16]+'/'+pathlib.PurePosixPath(p).name,'D','Older-only historical decision evidence recovered by content; unavailable bulk remains UNRESOLVED for remote custody.')
(B/'selected.json').write_text(json.dumps(list(selected.values())))
def materialize(rec,stream=None):
 p=OUT/rec['destination'];p.parent.mkdir(parents=True,exist_ok=True)
 if rec['kind'] in ('symlink','hardlink'):
  links.append(rec);return
 if p.exists():
  if hashlib.sha256(p.read_bytes()).hexdigest()!=rec['sha256']:raise RuntimeError('existing output conflict '+str(p))
 elif rec['sha256'] in byhash:os.link(byhash[rec['sha256']],p)
 else:
  if stream is None:
   cp=B/'evidence'/rec['cache'] if rec['cache'] else pathlib.Path(rec['path'])
   with cp.open('rb') as f,p.open('xb') as o:shutil.copyfileobj(f,o,1024*1024)
  else:
   with p.open('xb') as o:shutil.copyfileobj(stream,o,1024*1024)
  if hashlib.sha256(p.read_bytes()).hexdigest()!=rec['sha256']:raise RuntimeError('copied hash mismatch '+str(p))
 byhash[rec['sha256']]=p;written.append(rec)
for rec in selected.values():
 if rec['cache'] or '!/' not in rec['path']:materialize(rec)
todo={k:v for k,v in selected.items() if not (OUT/v['destination']).exists()}
parents=set()
for p in todo:
 bits=p.split('!/')
 for i in range(1,len(bits)):parents.add('!/'.join(bits[:i]))
def extract_tar(path,f=None):
 with tarfile.open(name=str(path) if f is None else None,fileobj=f,mode='r|*') as t:
  for m in t:
   p=str(path)+'!/'+m.name.rstrip('/')
   if p in todo:
    rec=todo[p]
    if rec['kind']=='file':materialize(rec,t.extractfile(m))
    else:links.append(rec)
   if p in parents and m.isfile() and p.endswith(('.tar','.tar.gz','.tgz')):extract_tar(p,t.extractfile(m))
for p in sorted(parents):
 if '!/' not in p:print('EXTRACT',p,flush=True);extract_tar(p)
for rec in links:
 p=OUT/rec['destination'];p.parent.mkdir(parents=True,exist_ok=True)
 if p.is_symlink():continue
 if p.exists():raise RuntimeError('link collision '+str(p))
 # Stage symlinks are relative, all targets were verified in source manifests.
 target=rec['target'];resolved=pathlib.Path(os.path.normpath(p.parent/target))
 if not resolved.is_relative_to(OUT):raise RuntimeError('external symlink '+str(p))
 p.symlink_to(target);written.append(rec)
def link(p,target):
 p=OUT/p;t=OUT/target;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() and not p.is_symlink():p.symlink_to(os.path.relpath(t,p.parent))
link('reproduction/work/Part_III_FINAL_STAGING_V1','reproduction/stage');link('reproduction/work/Part_III','reproduction/stage')
for name in sorted(set(pathlib.PurePosixPath(x['destination']).parts[2] for x in selected.values() if x['destination'].startswith(('code/campaigns/','results/')))):
 options=list((OUT/'code/campaigns').glob(name))+list((OUT/'results').glob('*/'+name))
 if len(options)==1:link('reproduction/work/'+name,str(options[0].relative_to(OUT)))
link('code/historical','reproduction/stage/code');link('data/classical_references','reproduction/stage/classical_ref');link('data/training','reproduction/stage/assets')
link('data/development','reproduction/stage/results/analysis');link('documentation/scientific_protocol/sealed_release','reproduction/stage/_release')
cp=OUT/'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json'
for m in json.loads(cp.read_text()):link(f"models/canonical/{m['model']}/seed{m['seed']}.pt",'reproduction/stage/'+m['checkpoint'])
link('models/training_lineage_and_budget_ablations','reproduction/stage/results/learning/global_pinn')
p9=OUT/'results/ablations/PARTIII_P9_MATCHED_ABLATION_RUN_V1_20261223/train'
if p9.exists():link('models/matched_ablations',str(p9.relative_to(OUT)))
print('BUILT',len(selected),'selected source entries;',len(byhash),'unique physical hashes',flush=True)
