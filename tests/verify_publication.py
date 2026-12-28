#!/usr/bin/env python3
"""Read-only publication checks. Standard library only; no scientific execution."""
import ast, csv, hashlib, importlib.util, json, os, re, sys, zipfile
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
CON = ROOT / 'documentation/consolidation'
STAGE = ROOT / 'reproduction/stage'
errors = []
counts = Counter()
cache = {}
def digest(p):
    p = Path(p)
    st = p.stat()
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in cache:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
        cache[key] = h.hexdigest()
    return cache[key]
def check(p, expected, group):
    counts[group] += 1
    try:
        if digest(p) != expected: errors.append([group, str(p.relative_to(ROOT)), 'SHA_MISMATCH'])
    except (OSError, ValueError) as e: errors.append([group, str(p), str(e)])
spec = importlib.util.spec_from_file_location('publication_paths', ROOT/'code/portable/run.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
pairs = adapter.mappings()
selected = list(csv.DictReader((CON/'PATH_MAPPING.csv').open()))
seen_pt = set()
for row in selected:
    p = ROOT/row['destination']
    if row['sha256']: check(p, row['sha256'], 'selected_originals')
    if p.suffix == '.py' and p.is_file():
        _, changes = adapter.transformed(p.read_bytes(), str(p), pairs)
        counts['python_compilation'] += 1
        counts['path_adaptations'] += len(changes)
    if p.suffix in ('.pt', '.pth', '.ckpt') and row['sha256'] not in seen_pt:
        seen_pt.add(row['sha256'])
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
            counts['checkpoint_zip_crc'] += 1
            if bad: errors.append(['checkpoint_zip_crc', row['destination'], bad])
for base, dirs, files in os.walk(ROOT):
    for name in dirs + files:
        p = Path(base)/name
        if p.is_symlink():
            counts['internal_links'] += 1
            if not p.resolve().is_relative_to(ROOT) or not p.exists(): errors.append(['link', str(p), os.readlink(p)])
for ln in (STAGE/'_release/RELEASE.sha256').read_text().splitlines():
    h, name = ln.split(None, 1)
    check(STAGE/name.lstrip('*'), h, 'sealed_release')
for r in csv.DictReader((STAGE/'_release/plan/CORE_CONTEXT_MAPPING.csv').open()):
    check(STAGE/r['candidate'], r['sha256'], 'contextual_lineage')
for p in (ROOT/'code/campaigns').rglob('*'):
    if p.is_file() and p.name in ('BUNDLE.sha256', 'SHA256SUMS'):
        for ln in p.read_text().splitlines():
            z = ln.split(None, 1)
            if len(z) == 2 and re.fullmatch('[a-f0-9]{64}', z[0]): check(p.parent/z[1].lstrip('*'), z[0], 'campaign_bundle')
for p in (ROOT/'results').rglob('*.json'):
    if p.stat().st_size > 30*1024*1024: continue
    try: j = json.loads(p.read_bytes())
    except (ValueError, UnicodeError): continue
    if not isinstance(j, dict): continue
    for name, h in j.get('artifacts', {}).items():
        if isinstance(h, str) and re.fullmatch('[a-f0-9]{64}', h): check(p.parent/name, h, 'result_artifacts')
    if p.name in ('PLAN.json', 'FULL_PLAN.json'):
        jj = adapter.relocate_json(j, pairs)
        for field in ('stage','reference','direct','shooting'):
            if field in jj and isinstance(jj[field],str):
                counts['plan_roots'] += 1
                if not Path(jj[field]).is_dir(): errors.append(['plan_root', str(p), field, jj[field]])
        for name,h in j.get('inputs', {}).items(): check(p.parent/name,h,'plan_inputs')
        for name,h in j.get('model_input_bindings',{}).items(): check(STAGE/name,h,'model_inputs')
        for name,h in j.get('reference_artifacts',{}).items(): check(Path(jj['reference'])/name,h,'plan_references')
        for rec in j.get('models',[]):
            if isinstance(rec,dict) and 'checkpoint' in rec:
                check(STAGE/rec['checkpoint'],rec['checkpoint_sha256'],'plan_checkpoints')
                if 'evaluation_manifest' in rec: check(STAGE/rec['evaluation_manifest'],rec['evaluation_sha256'],'plan_evaluations')
cp = json.loads((ROOT/'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json').read_bytes())
for rec in cp: check(ROOT/'models/canonical'/rec['model']/f"seed{rec['seed']}.pt",rec['checkpoint_sha256'],'canonical_models')
# Pure path/JSON fixtures; no import of a scientific module.
home = os.environ.get('HOME')
old,new = pairs[0]
assert adapter.relocate_string(old+'/a',pairs) == new+'/a'
assert adapter.relocate_string('prefix '+old+'/a',pairs) == 'prefix '+old+'/a'
assert adapter.relocate_json({'x':[1,.125,False,None,old+'/a']},pairs) == {'x':[1,.125,False,None,new+'/a']}
code,changes=adapter.transformed('from pathlib import Path\nx=Path.home()\ny=2*3+0.125\n','c48_fixture.py',pairs)
ns={};exec(code,ns)
assert ns['x']==STAGE/'_release/home_sources' and ns['y']==6.125 and os.environ.get('HOME')==home
required = ['CONSOLIDATION_REPORT.md','INVENTORY_FULL.csv','SOURCE_REGISTRY.csv','CAMPAIGN_REGISTRY.csv','MODEL_REGISTRY.csv','ARCHIVE_REGISTRY.csv','RETENTION_MATRIX.csv','DUPLICATES_AND_CONFLICTS.csv','PATH_MAPPING.csv','DEPENDENCY_MATRIX.csv','MISSING_DEPENDENCIES.csv','HISTORICAL_REMOTE_ARCHIVE_INDEX.csv','STORAGE_REPORT.md','INTEGRITY_REPORT.json']
for name in required:
    if not (CON/name).is_file(): errors.append(['deliverable',name,'MISSING'])
print(json.dumps({'status':'PASS' if not errors else 'FAIL','counts':dict(counts),'failures':errors,'scientific_executions':0,'scientific_modules_imported':False,'checkpoint_deserialization':False,'source_directories_accessed':False},indent=2))
sys.exit(bool(errors))
