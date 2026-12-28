import code,json,os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'PREPARED.json').read_text()); REPO=Path(m['original_repo']).resolve()
sys.path.insert(0,str(ROOT)); code.__path__=[str(ROOT/'code')]
script=Path(sys.argv[1]).resolve(); args=sys.argv[2:]
if not script.is_relative_to(ROOT): raise RuntimeError('script outside snapshot')
seen=set(); denied=[]
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
    p=Path(os.fsdecode(args[0])).resolve(); name=str(p)
    if p.is_relative_to(ROOT): seen.add(str(p.relative_to(ROOT))); return
    if p.is_relative_to(REPO) or p.suffix.lower() in {'.pt','.pth','.npz','.npy','.csv','.parquet','.h5','.hdf5'}:
        denied.append(name); raise PermissionError('out-of-stage access: '+name)
sys.addaudithook(audit)
sys.argv=[str(script),*args]
try: runpy.run_path(str(script),run_name='__main__')
finally:
    with (ROOT/'audit'/f'{os.getpid()}.json').open('x') as f:
        json.dump(dict(script=str(script.relative_to(ROOT)),args=args,stage_files=sorted(seen),denied=denied,scope='PYTHON_OPEN_EVENTS_NOT_OS_SANDBOX'),f,indent=2)
