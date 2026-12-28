#!/usr/bin/env python3
import code, json, os, runpy, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=Path(sys.argv[1]).resolve(); seed=int(sys.argv[2])
sys.path.insert(0,str(ROOT))
# Preserve stdlib code (used by pdb/torch), expose audited project submodules.
code.__path__=[str(ROOT/"code")]
manifest=json.loads((ROOT/'PREPARED.json').read_text())
allowed={str((ROOT/p).resolve()) for p in manifest['snapshot_sha256']}
allowed.add(str(ROOT/'PREPARED.json'))
seen=set(); denied=[]
output=ROOT/f'B_N034_seed{seed}_steps10000'
# Python-level guard; not an OS-level confinement claim.
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
    p=Path(os.fsdecode(args[0])).resolve()
    name=str(p)
    if p.is_relative_to(ROOT):
        seen.add(name)
        if p.suffix=='.pyc' and not p.exists(): return
        if name not in allowed and not p.is_relative_to(output):
            denied.append(name); raise PermissionError('unapproved stage file: '+name)
    elif p.is_relative_to(REPO) or p.suffix.lower() in {'.pt','.pth','.npz','.npy','.csv','.parquet','.h5','.hdf5'}:
        denied.append(name); raise PermissionError('out-of-stage repo/data access: '+name)
sys.addaudithook(audit)
import torch
if not torch.cuda.is_available(): raise RuntimeError('CUDA required for canonical B34 replay')
torch.set_num_threads(1)
script=ROOT/'code/scripts/learning/c26_train_v1.py'
sys.argv=[str(script),'--branch','B','--budget','34','--seed',str(seed),'--steps','10000']
# audit report is written in the approved output scope, even on failure.
try:
    runpy.run_path(str(script),run_name='__main__')
finally:
    output.mkdir(exist_ok=True)
    with (output/'PYTHON_FILE_ACCESS.json').open('x') as f:
        json.dump({'scope':'PYTHON_OPEN_EVENTS_NOT_OS_SANDBOX','stage_files':sorted(seen),'denied':denied},f,indent=2)
