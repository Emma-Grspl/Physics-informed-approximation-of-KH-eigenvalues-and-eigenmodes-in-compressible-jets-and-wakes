"""Independent A42 off-grid test: immutable samples, models, history."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
TEST=ROOT/'assets/tests/A42_offgrid_v1/A42_OFFGRID_80_PRECOMMITTED.csv'
PRECOMMIT=ROOT/'assets/tests/A42_offgrid_v1/A42_OFFGRID_PRECOMMITMENT.json'
FREEZE=ROOT/'results/learning/global_pinn/C30J42_joint_v1/A42_FREEZE_MANIFEST_20261015.json'
RUN=ROOT/'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint'
CHECKPOINT=RUN/'checkpoint.pt'
CLASSICAL=ROOT/'results/classical/A42_offgrid_v1'
OUT=ROOT/'results/learning/global_pinn/A42_offgrid_v1'
C11_INDEX=ROOT/'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv'
FULL=ROOT/'assets/anchors/C16_v4_full_domain/C12D_EVAL_A_N030.csv'
A42_ANCHORS=ROOT/'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv'
EXPECTED_CK='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'
def require(cond,message):
 if not bool(cond):raise RuntimeError(message)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def atomic_json_new(path,obj):
 """Serialize first, then create without overwriting. Accept NumPy scalars."""
 def convert(v):
  if isinstance(v,np.generic):return v.item()
  if isinstance(v,Path):return str(v)
  if isinstance(v,np.ndarray):return v.tolist()
  raise TypeError(f'Cannot serialize {type(v)}')
 data=json.dumps(obj,indent=2,allow_nan=False,default=convert)+'\n'
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf-8') as f:f.write(data)
def table():
 d=pd.read_csv(TEST)
 require(list(d.columns)==['test_id','region','cohort','Mach','alpha'],'Test schema mismatch')
 require(len(d)==80 and d.test_id.tolist()==list(range(80)),'Precommit IDs mismatch')
 require(d[['Mach','alpha']].drop_duplicates().shape[0]==80,'Duplicate test coordinates')
 require(int((d.cohort=='primary').sum())==64 and int((d.cohort=='stress').sum())==16,'Cohorts mismatch')
 require(np.isfinite(d[['Mach','alpha']].to_numpy()).all(),'Nonfinite test coordinates')
 return d
def frozen():
 meta=json.loads(PRECOMMIT.read_text());require(sha(TEST)==meta['sample_sha256'],'Sample hash mismatch')
 require(meta['checkpoint_sha256']==EXPECTED_CK,'Precommit checkpoint mismatch')
 require(CHECKPOINT.is_file() and FREEZE.is_file(),'A42 checkpoint/freeze manifest missing')
 f=json.loads(FREEZE.read_text());require(f['name']=='A42' and f['status']=='FROZEN','A42 not frozen')
 require(f['checkpoint_sha256']==EXPECTED_CK,'Freeze manifest SHA mismatch')
 require(sha(CHECKPOINT)==EXPECTED_CK,'Frozen checkpoint changed')
 train=json.loads((RUN/'status.json').read_text())
 acceptance=json.loads((RUN/'audit/acceptance.json').read_text())
 require(train['n_anchors']==42 and train['all_parameters_trainable'] is True,'Wrong joint model')
 require(acceptance['scientific_status']=='ALL_PASS' and all(acceptance['criteria'].values()),'Original audit invalid')
 return f,meta
def disjoint(d):
 for label,path in [('A42 training anchors',A42_ANCHORS),('historical 3809-point audit',FULL)]:
  require(path.exists(),f'Missing {label}: {path}')
  q=pd.read_csv(path,usecols=['Mach','alpha'])
  a=d[['Mach','alpha']].to_numpy(float);b=q[['Mach','alpha']].to_numpy(float)
  for i,coord in enumerate(a):
   require(not np.any(np.all(np.abs(b-coord)<1e-9,axis=1)),f'Test {i} overlaps {label}')
 return True
