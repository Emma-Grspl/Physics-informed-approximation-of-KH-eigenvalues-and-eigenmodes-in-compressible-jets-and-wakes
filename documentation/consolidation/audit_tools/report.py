import pathlib,json,sqlite3,csv,collections,os,re,hashlib,datetime
B=pathlib.Path('/private/tmp/jet_sillage_audit');O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');C=O/'documentation/consolidation';C.mkdir(parents=True,exist_ok=True)
d=sqlite3.connect(B/'inventory.sqlite');d.row_factory=sqlite3.Row
rows=[dict(r) for r in d.execute('select * from files order by id')];by_path={r['path']:r for r in rows};byid={r['id']:r for r in rows};sel=json.loads((B/'selected.json').read_text());selected={r['path']:r for r in sel};selected_hash={r['sha256']:r for r in sel if r['sha256']};new_hash={r['sha256'] for r in rows if r['source']=='NEW' and r['sha256']};firsthash={};classifications={};stats=collections.Counter();sizecats=collections.Counter()
def write(name,fields,rs):
 with (C/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rs)
def locator(r):
 if r['parent']:return 'A'+str(by_path[r['parent']]['id']),r['path'][len(r['parent'])+2:]
 root='/Users/emma.grospellier/Documents/'+('Part_III_JEAN_ZAY_20261223' if r['source']=='NEW' else 'Part_III')
 return r['source'],r['path'][len(root)+1:]
sources=[dict(source_id=x,parent_source_id='',path='/Users/emma.grospellier/Documents/'+n,kind='directory',sha256='',remote_locator='',availability='LOCAL_READ_ONLY') for x,n in [('NEW','Part_III_JEAN_ZAY_20261223'),('OLD','Part_III')]]
rootmap=json.loads((O/'documentation/provenance/transfer/SOURCE_ROOTS.json').read_text())
def remote(p):
 if '/Part_III_JEAN_ZAY_20261223/' not in p or '!/' not in p:return ''
 first=p.split('!/',1)[1];prefix,sep,suffix=first.partition('/')
 if prefix in rootmap:return rootmap[prefix]+'/'+suffix
 return ''
archives=[]
for a in d.execute('select * from archives'):
 rr=by_path[a['path']];sid,member=locator(rr);rem=remote(a['path']);sources.append(dict(source_id='A'+str(rr['id']),parent_source_id=sid,path=member,kind=a['format'],sha256=rr['sha256'],remote_locator=rem,availability='CONTENT_VERIFIED_LOCAL;REMOTE_NOT_QUERIED'))
 archives.append(dict(source_id='A'+str(rr['id']),file_id=rr['id'],format=a['format'],size=rr['size'],sha256=rr['sha256'],status=a['status'],detail=a['detail'],remote_locator=rem))
write('SOURCE_REGISTRY.csv',['source_id','parent_source_id','path','kind','sha256','remote_locator','availability'],sources)
write('ARCHIVE_REGISTRY.csv',['source_id','file_id','format','size','sha256','status','detail','remote_locator'],archives)
def invent():
 for r in rows:
  sid,member=locator(r);yield dict(file_id=r['id'],source_id=sid,member_path=member,type=r['kind'],bytes=r['size'],sha256=r['sha256'],link_target=r['target'],mtime_epoch=r['mtime'],integrity=r['status'])
write('INVENTORY_FULL.csv',['file_id','source_id','member_path','type','bytes','sha256','link_target','mtime_epoch','integrity'],invent())
for r in rows:
 p=r['path'];rec=selected.get(p);ancestor=r['parent'];container=None
 while ancestor:
  if ancestor in selected:container=selected[ancestor];break
  ancestor=by_path[ancestor]['parent'] if ancestor in by_path else ''
 if rec:cat,why,target=rec['category'],'SELECTED_EVIDENCE_UNIT',rec['destination']
 elif container:cat,why,target=container['category'],'RETAINED_INSIDE_CONTAINER',container['destination']
 elif r['sha256'] in selected_hash:cat,why,target='F','EXACT_SHA256_RETAINED_ELSEWHERE',selected_hash[r['sha256']]['destination']
 elif '.venv' in p or '.DS_Store' in p or '/__pycache__/' in p:cat,why,target='F','REGENERABLE_LOCAL_ENVIRONMENT_OR_CACHE',''
 elif r['sha256'] and r['sha256'] in firsthash:cat,why,target='F','EXACT_DUPLICATE_SOURCE_FILE_ID',str(firsthash[r['sha256']])
 elif '05_HISTORICAL_STORE.tar!/' in p:cat,why,target='E','HISTORICAL_STORE_OUTSIDE_RETAINED_EXPERIMENTS',''
 elif '/historical/HISTORICAL_SUPPLEMENT_V1.tar' in p and r['sha256'] not in new_hash:cat,why,target='G','OLD_ONLY_REMOTE_CUSTODY_UNCONFIRMED',''
 elif r['kind']=='dir':cat,why,target='F','STRUCTURE_RECORDED_IN_INVENTORY',''
 elif r['source']=='NEW' and r['parent']=='':cat,why,target='F','TRANSFER_CONTAINER_INDEXED_PAYLOAD_SELECTED',''
 else:cat,why,target='G','ROLE_OR_RECOVERY_NOT_FULLY_ESTABLISHED',''
 classifications[r['id']]=(cat,why,target);stats[cat]+=1
 if r['sha256']:firsthash.setdefault(r['sha256'],r['id'])
write('RETENTION_MATRIX.csv',['file_id','category','reason_code','retained_path_or_equivalent_file_id'],(dict(file_id=i,category=v[0],reason_code=v[1],retained_path_or_equivalent_file_id=v[2]) for i,v in classifications.items()))
write('PATH_MAPPING.csv',['file_id','source_id','source_member','destination','sha256','category','reason'],(dict(file_id=r['id'],source_id=locator(r)[0],source_member=locator(r)[1],destination=r['destination'],sha256=r['sha256'],category=r['category'],reason=r['reason']) for r in sel))
def coldindex():
 for r in rows:
  cat,why,target=classifications[r['id']]
  if cat not in 'EFG' or r['kind']=='dir':continue
  sid,member=locator(r)
  # Registry parent links reconstruct every nested archive and original path without duplicating long locators.
  yield dict(file_id=r['id'],source_id=sid,internal_path=member,sha256=r['sha256'],category=cat,reason=why,equivalent=target,remote_locator=remote(r['path']).split('!/',1)[0],remote_status='TRANSFER_SNAPSHOT_ONLY' if remote(r['path']) else 'UNCONFIRMED_KEEP_SOURCE')
write('HISTORICAL_REMOTE_ARCHIVE_INDEX.csv',['file_id','source_id','internal_path','sha256','category','reason','equivalent','remote_locator','remote_status'],coldindex())
first={};conflicts=collections.defaultdict(dict);duplicates=[]
for r in rows:
 if r['kind']!='file':continue
 h=r['sha256'];name=pathlib.PurePosixPath(r['path']).name
 if h in first:duplicates.append(dict(kind='EXACT_CONTENT_DUPLICATE',file_id=r['id'],other_file_id=first[h],name=name,sha256=h,note='Identity by bytes, not name'))
 else:first[h]=r['id']
 conflicts[name].setdefault(h,r['id'])
for name,variants in conflicts.items():
 if len(variants)>1:
  for h,i in variants.items():duplicates.append(dict(kind='SAME_BASENAME_DIFFERENT_CONTENT',file_id=i,other_file_id='',name=name,sha256=h,note=f'{len(variants)} distinct contents; contextual versions kept separate'))
write('DUPLICATES_AND_CONFLICTS.csv',['kind','file_id','other_file_id','name','sha256','note'],duplicates)
oldonly=[dict(file_id=r['id'],source_id=locator(r)[0],member_path=locator(r)[1],size=r['size'],sha256=r['sha256'],category=classifications[r['id']][0],retained=selected_hash.get(r['sha256'],{}).get('destination','')) for r in rows if r['source']=='OLD' and r['kind']=='file' and r['sha256'] not in new_hash]
write('OLD_ONLY_CONTENT.csv',['file_id','source_id','member_path','size','sha256','category','retained'],oldonly)
models=[];cp=O/'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json';canonical=json.loads(cp.read_text());canonhash={x['checkpoint_sha256']:x for x in canonical}
for r in sel:
 if not r['path'].endswith(('.pt','.pth','.ckpt')):continue
 m=canonhash.get(r['sha256'],{});p9='/PARTIII_P9_MATCHED_ABLATION_RUN_' in r['destination'];scope='CANONICAL' if m else 'MATCHED_ABLATION_P9' if p9 else 'PARENT_OR_BUDGET_ABLATION'
 model=m.get('model','');seed=m.get('seed','');arm=''
 if p9:
  jp=(O/r['destination']).parent/'RESULT.json'
  if jp.exists():j=json.loads(jp.read_text());model=j.get('record',{}).get('model','');seed=j.get('record',{}).get('seed','');arm=pathlib.PurePosixPath(r['path']).name.split('_E')[0]
 models.append(dict(file_id=r['id'],model=model,seed=seed,role=scope,arm=arm,path=r['destination'],sha256=r['sha256'],bytes=r['size'],identity_evidence='code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json' if m else str(pathlib.PurePosixPath(r['destination']).parent/'RESULT.json') if p9 else 'reproduction/stage/_release/evidence/PARTIII_LINEAGE_V2/CHECKPOINT_TARGETS.csv',validation='BYTE_IDENTITY_VERIFIED_NO_TENSOR_EXECUTION'))
write('MODEL_REGISTRY.csv',['file_id','model','seed','role','arm','path','sha256','bytes','identity_evidence','validation'],models)
# Campaign discovery is structural; scientific role comes from retained evidence, not the name.
camp=collections.defaultdict(list)
for r in rows:
 if '.venv' in r['path']:continue
 parts=r['path'].replace('!/','/').split('/')[:-1]
 names=[x for x in parts if re.match(r'^(?:PARTIII_|PartIII_|C\d{1,2}[A-Za-z]?_|B_CANONICAL_)',x) and not x.endswith(('.zip','.tar','.gz'))]
 for name in set(names):camp[name].append(r)
crecs=[]
for name,rr in sorted(camp.items()):
 def own_doc(r):
  parts=r['path'].replace('!/','/').split('/')[:-1]
  names=[x for x in parts if re.match(r'^(?:PARTIII_|PartIII_|C\d{1,2}[A-Za-z]?_|B_CANONICAL_)',x) and not x.endswith(('.zip','.tar','.gz'))]
  base=pathlib.PurePosixPath(r['path']).name.upper()
  return r['cache'] and names and names[-1]==name and (base in ('README.MD','README.TXT','PROTOCOL.JSON','MANIFEST.JSON','SUMMARY.JSON','PLAN.JSON','NUMERICAL_FREEZE.JSON') or base.endswith(('_MANIFEST.JSON','_REPORT.JSON')))
 docs=[r for r in rr if own_doc(r)]
 docs.sort(key=lambda r:(0 if r['path'] in selected else 1,r['path'].count('/'),r['id']))
 objectives=[];statuses=[];evidence=[];configs=[];seeds=set();modelnames=set();reference=[]
 for r in docs[:30]:
  try:text=(B/'evidence'/r['cache']).read_text();j=json.loads(text) if r['path'].endswith('.json') else None
  except Exception:continue
  evidence.append(r['id'])
  if isinstance(j,dict):
   for key in ('objective','scope','description','purpose'):
    if key in j:objectives.append(json.dumps(j[key],ensure_ascii=False)[:900])
   if 'status' in j:statuses.append(str(j['status']))
   if 'seed' in j:seeds.add(str(j['seed']))
   if 'model' in j and isinstance(j['model'],str):modelnames.add(j['model'])
   if 'models' in j and isinstance(j['models'],list):
    for m in j['models']:
     if isinstance(m,dict):
      if 'seed' in m:seeds.add(str(m['seed']))
      if 'model' in m:modelnames.add(str(m['model']))
   for k,v in j.items():
    if any(w in k.lower() for w in ('reference','source_manifest','upstream','geometry')) and isinstance(v,(str,dict)):reference.append(k+'='+str(v)[:400])
  elif text:objectives.append(' '.join(text.splitlines()[1:8])[:900])
  if pathlib.PurePosixPath(r['path']).name.upper() in ('PROTOCOL.JSON','PLAN.JSON'):configs.append(r['id'])
 retained={classifications[r['id']][0] for r in rr if r['path'] in selected};role='/'.join(sorted(retained)) if retained else 'G_ROLE_NOT_REVIEWED'
 crecs.append(dict(campaign=name,objective_evidence=' | '.join(dict.fromkeys(objectives))[:1800] or 'UNRESOLVED — no explicit objective parsed; consult source evidence',config_file_ids=';'.join(map(str,configs)),models=';'.join(sorted(modelnames)) or 'UNRESOLVED',seeds=';'.join(sorted(seeds)) or 'UNRESOLVED',reference_bindings=' | '.join(dict.fromkeys(reference))[:1800],evidence_file_ids=';'.join(map(str,evidence)),source_entries=len(rr),retained_entries=sum(r['path'] in selected for r in rr),role_categories=role,reported_validation=';'.join(dict.fromkeys(statuses))[:1600] or 'NOT_ESTABLISHED',replacement='UNRESOLVED unless explicitly described in SCIENTIFIC_CHRONOLOGY.md',chronology_basis='Use explicit protocol/manifest dates; filesystem mtime in INVENTORY is archival metadata, not proof of run date',dependency_index='DEPENDENCY_MATRIX.csv; resolve file IDs with INVENTORY_FULL.csv'))
for name in ['P7','P8']:
 crecs.append(dict(campaign=name,objective_evidence='No distinct jet/wake campaign identified under this designation. Do not import mixing-layer P7/P8 status or infer completion.',role_categories='G',reported_validation='NOT_ESTABLISHED'))
write('CAMPAIGN_REGISTRY.csv',['campaign','objective_evidence','config_file_ids','models','seeds','reference_bindings','evidence_file_ids','source_entries','retained_entries','role_categories','reported_validation','replacement','chronology_basis','dependency_index'],crecs)
deps=json.loads((B/'dependencies.json').read_text());missing=json.loads((B/'missing.json').read_text());vers=json.loads((B/'versions.json').read_text())
write('DEPENDENCY_MATRIX.csv',['owner','line','kind','reference','status','target','scope'],deps)
write('MISSING_DEPENDENCIES.csv',['owner','kind','reference','scope','status'],missing)
write('SOFTWARE_VERSION_EVIDENCE.csv',['owner','field','value'],vers)
ver=json.loads((B/'verification.json').read_text());alloc=json.loads((B/'allocation_recheck.json').read_text());ver['allocation_change_recheck']=alloc
if alloc['sha256']==alloc['expected']:ver['source_changes']=[x for x in ver['source_changes'] if x[0]!=alloc['path']]
ver['inventory_entries']=len(rows);ver['archive_count']=len(archives);ver['retention_entry_counts']=dict(stats);ver['canonical_models']=canonical;ver['source_mutations_by_consolidation']=0;ver['scientific_executions']=0;ver['remote_access']=0
ver['status']='INTEGRITY_PASS_DEPENDENCY_CLOSURE_UNRESOLVED';ver['completion_allowed']=False;ver['limitations']=['Static collection and evidence preservation do not prove all dynamic execution dependencies. No scientific computation was run.','Campaign registry explicitly exposes unresolved roles, seeds and historical replacement relationships.','OLD-only historical contents have no verified remote custody; source deletion is not authorized.','The exact historical software versions are reported from evidence; binary/runtime equivalence was not executed.']
(C/'INTEGRITY_REPORT.json').write_text(json.dumps(ver,indent=2,ensure_ascii=False)+'\n')
summary={'inventory':len(rows),'archives':len(archives),'selected':len(sel),'campaigns':len(crecs),'retention':dict(stats),'models':len(models),'old_only':len(oldonly),'missing_candidates':len(missing),'dependencies':len(deps)}
(B/'report_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
