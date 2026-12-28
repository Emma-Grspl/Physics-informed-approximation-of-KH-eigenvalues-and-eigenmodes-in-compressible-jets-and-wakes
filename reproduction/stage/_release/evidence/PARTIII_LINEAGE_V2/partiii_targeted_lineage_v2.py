#!/usr/bin/env python3
"""Read-only targeted Part III checks. No training/shooting/deletion/STORE writes.
Only new output directory in HOME; recover exact launcher bytes and recompute
historical geometric partition fingerprints using selected pure source functions.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parent
ROOT_EXPECTED = Path('/lustre/fswork/projects/rech/fdb/usv13rn/Part_III')
HOME_EXPECTED = Path('/lustre/fshomisc/home/rech/gencph01/usv13rn')
SHA_RE = re.compile(r'[0-9a-f]{64}\Z')

def need(ok, msg):
    if not ok:
        raise RuntimeError('STOP: ' + msg)

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def rows(p):
    with p.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def safe_file(root, rel):
    rel = PurePosixPath(rel)
    need(not rel.is_absolute() and '..' not in rel.parts, 'unsafe relative path: '+str(rel))
    p = root.joinpath(*rel.parts)
    need(p.is_file() and p.resolve() == p, 'absent or symlinked path: '+str(p))
    return p

def verify(p, expected):
    need(SHA_RE.fullmatch(expected) is not None, 'invalid SHA')
    need(p.is_file() and sha(p)==expected, 'SHA mismatch: '+str(p))

def write_json(p, obj):
    with p.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True);f.write('\n')

def recover_launchers(config, home, out):
    dest=out/'launchers';dest.mkdir()
    recovered=[];missing=[]
    for spec in config['launchers']:
        name=spec['name'];h=spec['sha256'];p=home/name;data=None;origin=''
        need(Path(name).name==name, 'invalid launcher name')
        if p.is_file() and p.stat().st_size <= 1024*1024:
            buf=p.read_bytes()
            if hashlib.sha256(buf).hexdigest()==h:
                data=buf;origin=str(p.resolve())
        if data is None and spec['archive']:
            archive=Path(spec['archive'])
            if archive.is_file():
                # Existing archive already audited. Read only the exact member bytes.
                with tarfile.open(str(archive),'r:') as t:
                    m=t.getmember(spec['member'])
                    need(m.isfile() and m.size<=1024*1024,'unsafe archive member: '+m.name)
                    fd=t.extractfile(m);need(fd is not None,'missing archive payload')
                    with fd:buf=fd.read()
                need(hashlib.sha256(buf).hexdigest()==h,'archive member SHA changed: '+spec['member'])
                data=buf;origin=str(archive)+'::'+spec['member']
        if data is None:
            # Restricted fallback: only similarly named launcher scripts in HOME, no recursive scan.
            stem=Path(name).stem.rsplit('_v',1)[0]
            for q in sorted(home.glob(stem+'*.py')):
                if not q.is_file() or q.stat().st_size>1024*1024:continue
                buf=q.read_bytes()
                if hashlib.sha256(buf).hexdigest()==h:
                    data=buf;origin=str(q.resolve());break
        if data is None:
            missing.append(dict(name=name,sha256=h,expected_home=str(p),observed_sha256=sha(p) if p.is_file() and p.stat().st_size<=1024*1024 else None))
            print('LAUNCHER_MISSING',name,h,flush=True);continue
        q=dest/name
        with q.open('xb') as f:f.write(data)
        verify(q,h)
        recovered.append(dict(name=name,sha256=h,origin=origin))
        print('LAUNCHER_SHA_PASS',name,h,flush=True)
    return recovered,missing

def partition_check(config, root):
    import numpy as np
    paths={}
    for rel,h in config['partition_inputs'].items():
        p=safe_file(root,rel);verify(p,h);paths[rel]=p
        print('PARTITION_SOURCE_SHA_PASS',rel,flush=True)
    source=paths['code/scripts/learning/c31_b35_joint_compare_v1.py']
    tree=ast.parse(source.read_text(encoding='utf-8'),filename=str(source))
    funcs={'need','xykey','stratum','hkey','build_split','data_fingerprint'}
    consts={'SEED','VAL_FRACTION','STRATA','BUDGET_BY_STRATUM'}
    selected=[];seen=set()
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in funcs:
            selected.append(node);seen.add(node.name)
        elif isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in consts:
            ast.literal_eval(node.value);selected.append(node);seen.add(node.targets[0].id)
    need(seen==funcs|consts,'unexpected source structure')
    # No import or execution of the training module, no PyTorch/model calls.
    env={'np':np,'math':math,'hashlib':hashlib,'defaultdict':defaultdict}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),env)
    anchors=rows(paths['assets/anchors/C26_B34_wcr08_v1/C12D_ANCHORS_B_N034.csv'])
    evalrows=rows(paths['assets/anchors/C26_B34_wcr08_v1/C12D_EVAL_B_N034.csv'])
    spectrum=rows(paths['classical_ref/spectral/C11/reference_jet_all_full.csv'])
    test=rows(paths['results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'])
    val,_,extra,phys=env['build_split'](anchors,evalrows,spectrum,test)
    result={}
    for name,data in [('validation',val),('spectral_extra',extra),('phys',phys)]:
        h=env['data_fingerprint'](data);expected=config['fingerprints'][name]
        result[name]={'sha256':h,'expected_sha256':expected,'rows':len(data),'match':h==expected}
        print('PARTITION_FINGERPRINT_'+('PASS' if h==expected else 'FAIL'),name,len(data),h,flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    root=(Path(os.environ['WORK'])/'Part_III').resolve();home=Path(os.environ['HOME']).resolve()
    need(root==ROOT_EXPECTED.resolve() and root.is_dir(),'wrong Part III root')
    need(home==HOME_EXPECTED.resolve(),'wrong HOME')
    out=args.out.absolute();need(out.parent.resolve()==home and not out.exists() and not out.is_symlink(),'report must be a new direct child of HOME')
    config=json.loads((BASE/'TARGETS.json').read_text());targets=rows(BASE/'CHECKPOINT_TARGETS.csv')
    need(len(targets)==172 and len({x['path'] for x in targets})==172,'unexpected target count')
    need(len(config['launchers'])==4 and len(config['fingerprints'])==3,'unexpected target inventory')
    out.mkdir(mode=0o700)
    recovered,missing=recover_launchers(config,home,out)
    checks=[]
    # Check only the selected .pt paths, not historical checkpoint sweeps.
    for x in targets:
        p=safe_file(root,x['path']);need(p.stat().st_size==int(x['bytes']),'size changed: '+x['path']);verify(p,x['sha256']);checks.append(dict(x,status='LIVE_SHA_PASS'))
    with (out/'CHECKPOINT_LIVE_SHA.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
    print('SELECTED_CHECKPOINT_SHA_PASS',len(checks),flush=True)
    parts=partition_check(config,root)
    ok=len(recovered)==4 and not missing and all(v['match'] for v in parts.values())
    report=dict(status='TARGETED_LINEAGE_PASS' if ok else 'TARGETED_LINEAGE_REVIEW',launchers=recovered,missing_launchers=missing,selected_checkpoint_paths_verified=len(checks),partition_fingerprints=parts,training_updates=0,new_shooting=0,deletion_authorized=False,closure_proved=False)
    write_json(out/'SUMMARY.json',report)
    with (out/'REPORT.sha256').open('x') as f:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.name!='REPORT.sha256':f.write(sha(p)+'  '+p.relative_to(out).as_posix()+'\n')
    print(json.dumps(report,indent=2));print('NO_TRAINING NO_SHOOTING NO_STORE_WRITE NO_DELETION')
    if not ok:raise SystemExit(2)

if __name__=='__main__':main()
