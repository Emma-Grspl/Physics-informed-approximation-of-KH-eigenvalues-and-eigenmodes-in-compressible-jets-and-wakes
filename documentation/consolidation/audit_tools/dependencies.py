import ast,json,pathlib,collections,csv,sys,re,os
B=pathlib.Path('/private/tmp/jet_sillage_audit');O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');S=O/'reproduction/stage';selected=json.loads((B/'selected.json').read_text());deps=[];missing=[];versions=[];absolutes=[]
mods=collections.defaultdict(list);hashes=collections.defaultdict(list);paths={}
for r in selected:
 paths[r['destination']]=r;hashes[r['sha256']].append(r['destination'])
 if r['destination'].endswith('.py'):mods[pathlib.PurePosixPath(r['destination']).stem].append(r['destination'])
 if r['destination'].endswith('/__init__.py'):mods[pathlib.PurePosixPath(r['destination']).parent.name].append(r['destination'])
roots=json.loads((O/'documentation/provenance/transfer/SOURCE_ROOTS.json').read_text())
def rebase(v):
 mapping=[(roots['WORK']+'/Part_III_FINAL_STAGING_V1',S),(roots['WORK']+'/Part_III',S),(roots['HOME']+'/Part_III',S),(roots['HOME'],S/'_release/home_sources'),(roots['WORK'],O/'reproduction/work'),(roots['STORE'],O/'reproduction/remote_store_not_materialized')]
 for old,new in mapping:
  if v==old or v.startswith(old+'/'):return pathlib.Path(str(new)+v[len(old):])
 return pathlib.Path(v)
def context(r):
 dest=r['destination']
 if dest.startswith('documentation/') or '/_release/evidence/' in dest:return 'HISTORICAL_EVIDENCE'
 if dest.startswith('code/campaigns/') and not any(k in dest for k in ('P1_V2','P2_CLASSICAL_PILOT','P2_SHOOTING_REVIEW_TOOLS')):return 'RETAINED_CAMPAIGN'
 if '/results/learning/' in dest:return 'MODEL_LINEAGE'
 if '/_release/home_sources/' in dest:return 'FROZEN_CLASSICAL_SCORING'
 return 'SEALED_SOURCE_COLLECTION'
def emit(owner,line,kind,value,status,target='',scope=''):
 deps.append(dict(owner=owner,line=line,kind=kind,reference=value,status=status,target=target,scope=scope))
for r in selected:
 p=O/r['destination'];scope=context(r)
 if p.suffix=='.py':
  try:tree=ast.parse(p.read_text())
  except Exception as e:missing.append(dict(owner=r['destination'],kind='SYNTAX',reference=str(e),scope=scope,status='BLOCKER'));continue
  for node in ast.walk(tree):
   names=[]
   if isinstance(node,ast.Import):names=[a.name.split('.')[0] for a in node.names]
   elif isinstance(node,ast.ImportFrom) and node.module:names=[node.module.split('.')[0]]
   for name in names:
    st='STDLIB' if name in sys.stdlib_module_names else 'LOCAL_CANDIDATES' if name in mods else 'DECLARED_EXTERNAL' if name in ('numpy','scipy','torch','pandas','matplotlib') else 'UNRESOLVED_IMPORT'
    emit(r['destination'],node.lineno,'import',name,st,';'.join(mods.get(name,[])[:4]),scope)
    if st=='UNRESOLVED_IMPORT':missing.append(dict(owner=r['destination'],kind='import',reference=name,scope=scope,status='REVIEW_NOT_PROVEN_REQUIRED'))
   if isinstance(node,ast.Constant) and isinstance(node.value,str):
    v=node.value
    if v.startswith(('/lustre/','/home/','/Users/')) and '\n' not in v:
     q=rebase(v);st='CONFIGURABLE_MAPPING_PRESENT' if q.exists() else 'UNRESOLVED_ABSOLUTE_OR_OUTPUT'
     emit(r['destination'],node.lineno,'absolute_literal',v,st,str(q.relative_to(O)) if q.is_relative_to(O) else str(q),scope);absolutes.append(dict(owner=r['destination'],line=node.lineno,original=v,mapped=str(q),status=st))
     if not q.exists():missing.append(dict(owner=r['destination'],kind='absolute_literal',reference=v,scope=scope,status='REVIEW_INPUT_OR_OUTPUT'))
    elif re.match(r'^(code|assets|classical_ref|results)/[^\n]+\.(py|pt|npz|npy|csv|json)$',v):
     candidates=[S/v,p.parent/v]
     # Isolated training roots are intentionally preserved as distinct contexts.
     for par in p.parents:
      if par.name=='Part_III' or par.name.endswith('_ISOLATED'):candidates.append(par/v)
     hit=next((x for x in candidates if x.exists()),None)
     emit(r['destination'],node.lineno,'relative_literal',v,'LOCAL_PRESENT' if hit else 'UNRESOLVED_INPUT_OR_OUTPUT',str(hit.relative_to(O)) if hit else '',scope)
 elif p.suffix in ('.sh','.sbatch','.slurm'):
  s=p.read_text(errors='replace')
  for i,l in enumerate(s.splitlines(),1):
   if any(x in l for x in ('$WORK','$HOME','$STORE','/lustre/','module load','--account','--partition')):emit(r['destination'],i,'slurm_or_shell_binding',l.strip(),'HISTORICAL_LAUNCHER_REQUIRES_SITE_CONFIGURATION','',scope)
 elif p.suffix=='.json' and p.stat().st_size<10*1024*1024:
  try:j=json.loads(p.read_text())
  except Exception:continue
  def walk(x,loc=''):
   if isinstance(x,dict):
    for k,v in x.items():
     if k.lower() in ('python','python_version','numpy','numpy_version','scipy','scipy_version','torch','pytorch','torch_version','pandas','cuda') and isinstance(v,(str,float,int)):
      sv=str(v)
      if len(sv)<180:versions.append(dict(owner=r['destination'],field=loc+'/'+k,value=sv))
     if isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) and ('/' in k or k.endswith(('.py','.pt','.csv','.npz','.json','.npy'))):
      candidates=[p.parent/k,S/k]
      hit=next((q for q in candidates if q.is_relative_to(O) and str(q.relative_to(O)) in paths and paths[str(q.relative_to(O))]['sha256']==v),None)
      matches=hashes.get(v,[])
      emit(r['destination'],loc+'/'+k,'path_sha256_binding',k,'PATH_AND_HASH_PRESENT' if hit else 'EXACT_CONTENT_PRESENT_CONTEXT_REVIEW' if matches else 'HASH_NOT_RETAINED',str(hit.relative_to(O)) if hit else ';'.join(matches[:2]),scope)
     walk(v,loc+'/'+k)
   elif isinstance(x,list):
    for i,v in enumerate(x):walk(v,loc+'/'+str(i))
  walk(j)
(B/'dependencies.json').write_text(json.dumps(deps));(B/'missing.json').write_text(json.dumps(missing));(B/'versions.json').write_text(json.dumps(versions));(B/'absolute_paths.json').write_text(json.dumps(absolutes))
print('dependencies',len(deps),'missing candidates',len(missing),'version evidence',len(versions),'absolute bindings',len(absolutes));print('missing counts',collections.Counter((x['kind'],x['scope']) for x in missing))
print('external versions',collections.Counter((x['field'].split('/')[-1],x['value']) for x in versions).most_common(25))
