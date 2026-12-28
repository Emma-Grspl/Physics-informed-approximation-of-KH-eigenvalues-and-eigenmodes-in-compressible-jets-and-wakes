import io, ast
from pathlib import Path
import numpy as np
import audit as a
# Python 3.9 grammar and real numerical edge cases.
ast.parse(Path(a.__file__).read_text(), feature_version=(3,9))
f=io.BytesIO();np.savez(f,Mach=np.array(0.5),alpha=np.array([.01,.1,.2]),branch=np.array('B'),global_index=np.array([1,2,3]),p_real=np.ones((3,751)),p_imag=np.zeros((3,751)))
f.seek(0)
with np.load(f,allow_pickle=False) as z:
 r=a.npz_sets(z,'classical_ref/modal/C11/slices/mode_pressure_B_slice_0001.npz');assert len(r)==1 and r[0][4]=='EXPLICIT_PHYSICAL';assert np.allclose(r[0][1],[[.5,.01],[.5,.1],[.5,.2]]) and list(r[0][2])==['B']*3
f=io.BytesIO();np.savez(f,xy=np.array([[.1,.2],[.3,.4]]));f.seek(0)
with np.load(f,allow_pickle=False) as z:assert a.npz_sets(z,'unknown.npz')[0][4]=='MATRIX_REQUIRES_SOURCE_CONFIRMATION'
assert np.allclose(a.nearest(np.array([[0,0],[1,2]]),np.array([[0,0]]),np.array([1,2])),[0,2**.5])
assert a.keys(np.array([[0.,.1],[0.,.1+1e-13]]))=={(0.,.1)}
try:a.rel('../bad')
except RuntimeError:pass
else:raise AssertionError('unsafe path accepted')
# Source-index checks derived from previous verified review.
import json,csv
idx={(r['source'],r['path']):r['sha256'] for r in json.loads((a.HERE/'SOURCE_INDEX.json').read_text())}
assert sum(k[0]=='release' for k in idx)==14073 and sum(k[0]=='historical' for k in idx)==7710
roles=a.csvrows((a.HERE/'SELECTED_MODEL_ROLES.csv').read_bytes());targets=a.csvrows((a.HERE/'CHECKPOINT_TARGETS.csv').read_bytes());assert len(roles)==60 and len(targets)==172
assert all(idx['release',r['path']]==r['sha256'] for r in roles+targets)
for model,pre in a.B_PREFIX.items():
 n=int(model[1:]);table={'B46':a.B46,'B50':a.B50}[model]
 for seed in (12345,34567,54321):
  p=pre.format(seed)
  for prefix,t in [(p+'/02_B42_ISOLATED/',a.B42),(p+f'/03_N{n}_ISOLATED/Part_III/',table)]:
   for q in (t,t.replace('.csv','_MODES.npz')):assert idx['release',prefix+q]==idx['release',q]
print('TARGETED_SELFTEST_PASS')
