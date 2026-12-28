import ast,collections,csv,hashlib,importlib.util,json,os,pathlib,zipfile
B=pathlib.Path('/private/tmp/jet_sillage_audit');O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE')
spec=importlib.util.spec_from_file_location('portable_adapter',O/'code/portable/run.py');adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
sel=json.loads((B/'selected.json').read_text());paths={r['destination']:r for r in sel};pairs=adapter.mappings();result={'python_compilation':0,'path_changes':[],'json_plans_checked':0,'json_key_collisions':[],'checkpoint_zip_crc':[],'artifact_checks':0,'artifact_failures':[],'canonical_checkpoints':[],'missing_hashes_in_retained_results':[],'source_hash_mismatches':[]}
home=os.environ.get('HOME');old=pairs[0][0];new=pairs[0][1]
assert adapter.relocate_string(old+'/a',pairs)==new+'/a'
assert adapter.relocate_string('prefix '+old+'/a',pairs)=='prefix '+old+'/a'
assert adapter.relocate_json({'x':[1,.1,False,None,'abc',old+'/a']},pairs)=={'x':[1,.1,False,None,'abc',new+'/a']}
co,ch=adapter.transformed('from pathlib import Path\nx=Path.home()\ny=2*3+0.125\n','c48_fixture.py',pairs);namespace={};exec(co,namespace)
assert namespace['x']==O/'reproduction/stage/_release/home_sources' and namespace['y']==6.125 and os.environ.get('HOME')==home
seen_cp=set()
for i,r in enumerate(sel):
 if r['kind']!='file':continue
 p=O/r['destination']
 if p.suffix=='.py':
  raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
  _,changes=adapter.transformed(raw,str(p),pairs);result['python_compilation']+=1
  for c in changes:result['path_changes'].append({'owner':r['destination'],**c})
 if p.suffix in ('.pt','.pth','.ckpt') and r['sha256'] not in seen_cp:
  seen_cp.add(r['sha256']);iszip=zipfile.is_zipfile(p)
  if iszip:
   with zipfile.ZipFile(p) as z:bad=z.testzip()
   result['checkpoint_zip_crc'].append({'path':r['destination'],'status':'PASS' if bad is None else 'FAIL','bad_member':bad})
  else:result['checkpoint_zip_crc'].append({'path':r['destination'],'status':'WHOLE_FILE_SHA_ONLY_LEGACY_SERIALIZATION','bad_member':None})
 if p.suffix=='.json' and (r['destination'].startswith(('code/campaigns/','results/')) or '/results/learning/' in r['destination']) and p.stat().st_size<10*1024*1024:
  try:j=json.loads(p.read_text())
  except Exception:continue
  if p.name in ('PLAN.json','FULL_PLAN.json','PROTOCOL.json','CHECKPOINTS.json','SOURCE_BINDINGS.json','RUN_BINDINGS.json'):
   try:adapter.relocate_json(j,pairs);result['json_plans_checked']+=1
   except ValueError as e:result['json_key_collisions'].append([r['destination'],str(e)])
  if isinstance(j,dict) and r['destination'].startswith('results/'):
   for name,h in j.get('artifacts',{}).items():
    if not isinstance(h,str) or len(h)!=64:continue
    result['artifact_checks']+=1;q=p.parent/name;rr=paths.get(str(q.relative_to(O)))
    if not rr or rr['sha256']!=h:result['artifact_failures'].append({'owner':r['destination'],'reference':name,'sha256':h,'reason':'NOT_AT_DECLARED_RELATIVE_PATH' if rr is None else 'HASH_MISMATCH'})
 if i%10000==0:print('STATIC',i,flush=True)
cp=json.loads((O/'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json').read_text())
for rec in cp:
 p=O/'models/canonical'/rec['model']/f"seed{rec['seed']}.pt";h=hashlib.sha256(p.read_bytes()).hexdigest()
 result['canonical_checkpoints'].append({'model':rec['model'],'seed':rec['seed'],'sha256':h,'status':'PASS' if h==rec['checkpoint_sha256'] else 'FAIL'})
result['constraints']={'scientific_code_imported':False,'torch_imported':False,'checkpoint_deserialization':False,'training':0,'classical_solves':0,'shooting':0,'benchmarks':0,'HOME_unchanged':os.environ.get('HOME')==home}
result['status']='PASS' if not result['json_key_collisions'] and not result['artifact_failures'] and all(x['status']!='FAIL' for x in result['checkpoint_zip_crc']+result['canonical_checkpoints']) else 'REVIEW_REQUIRED'
(B/'static_gate.json').write_text(json.dumps(result,indent=2));print('DONE',result['status'],'compiled',result['python_compilation'],'path adaptations',len(result['path_changes']),'artifact checks',result['artifact_checks'],'artifact failures',len(result['artifact_failures']),flush=True)
