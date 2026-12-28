"""C30-J42 independent additions: no writes to previous campaigns."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
V25_SEED=int(os.environ.get("C31_V25_SEED", "0"))
if V25_SEED not in (23456, 34567): raise RuntimeError("C31_V25_SEED must be 23456 or 34567")
CLASSICAL=ROOT/'results/classical/C30J42_classical_v1'
TRAIN_ROOT=ROOT/'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/C30J42_joint_v1'
CANDIDATES=ROOT/'assets/anchors/C30j42/C30J42_JOINT_CANDIDATES_A_N012_V1.csv'
OLD_ANCHORS=ROOT/'assets/anchors/C12d/C12D_ANCHORS_A_N030.csv'
C11_MODES=ROOT/'classical_ref/modal/C11/slices'
NEW_MANIFEST=ROOT/'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv'
NEW_MODES=CLASSICAL/'modes'
PARENT=ROOT/f'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/C30F0_modehead_v1_train/A_N030_seed{V25_SEED}_steps2000_wrel0200_f0mode/checkpoint.pt'
PARENT_SHA=None  # versioned parent: hash checked against F0 metadata below
RUN=f'A_N042_seed{V25_SEED}_steps2000_joint'
RUN_DIR=TRAIN_ROOT/RUN

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def require(flag,why):
 if not bool(flag):raise RuntimeError(why)
def json_write_new(path, value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as f: json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def csv_write_new(frame,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as f:frame.to_csv(f,index=False)
def ensure_new_dir(path):
 path=Path(path)
 require(not path.exists(),'Refusing populated or existing destination: '+str(path))
 path.mkdir(parents=True,exist_ok=False)
def candidates():
 d=pd.read_csv(CANDIDATES)
 require(len(d)==12 and d.candidate_id.is_unique,'Need 12 unique candidate IDs')
 require(set(d.branch)=={'A'},'Only branch A')
 require(d[['Mach','alpha']].drop_duplicates().shape[0]==12,'Duplicate candidate pairs')
 return d

def verify_parent():
 require(PARENT.is_file(),'Missing V25 C30-F0 '+str(PARENT))
 check=sha(PARENT)
 status_path=PARENT.parent/'status.json'
 require(status_path.is_file(),'Missing V25 F0 status')
 st=json.loads(status_path.read_text())
 require(st.get('status')=='PASS' and st.get('seed')==V25_SEED and
         st.get('branch')=='A' and st.get('completed_steps')==2000 and
         st.get('trainable_module')=='mode_head', 'V25 F0 status invalid')
 c28=ROOT/f'results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/C28S_relative_v1_train/A_N030_seed{V25_SEED}_steps10000_wrel0200/checkpoint.pt'
 require(c28.is_file() and st.get('parent_checkpoint_sha256')==sha(c28),'V25 F0 provenance mismatch')
 return check

def get_model(device, ck_path=None):
 import torch
 from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
 cp=Path(ck_path) if ck_path else PARENT
 ck=torch.load(cp,map_location='cpu',weights_only=False)
 require(ck.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1','Checkpoint class changed')
 require(ck.get('branch')=='A','Checkpoint branch mismatch')
 model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.0,M_min=0.0,M_max=1.9,alpha_min=0.001,alpha_max=1.998).to(device=device,dtype=torch.float64)
 model.load_state_dict(ck['model'],strict=True)
 return model,ck

def load_42():
 a=pd.read_csv(NEW_MANIFEST)
 require(len(a)==42,'Expected 42 anchors')
 require(a[['Mach','alpha']].drop_duplicates().shape[0]==42,'Duplicate anchors')
 require(set(a.source)=={'C11_historical','C30J42_new'},'Invalid source tags')
 modes=[]; yref=None
 for row in a.itertuples(index=False):
  if row.source=='C11_historical':
   file=C11_MODES/str(row.modal_slice_file)
   with np.load(file,allow_pickle=False) as z:
    y=z['y'].copy();ids=np.atleast_1d(z['global_index']).astype(int).reshape(-1)
    matches=np.flatnonzero(ids==int(row.global_index))
    require(len(matches)==1,'C11 historical index missing or duplicate '+str(row.global_index))
    i=int(matches[0]);pr=np.atleast_2d(z['p_real'])[i];pi=np.atleast_2d(z['p_imag'])[i]
  else:
   file=ROOT/str(row.modal_slice_file)
   with np.load(file,allow_pickle=False) as z:
    require(int(z['candidate_id'])==int(row.candidate_id),'New candidate mismatch')
    require(abs(float(z['Mach'])-float(row.Mach))<1e-12,'New Mach mismatch')
    require(abs(float(z['alpha'])-float(row.alpha))<1e-12,'New alpha mismatch')
    require(abs(float(z['cr'])-float(row.cr_ref))<1e-12,'New cr mismatch')
    require(abs(float(z['ci'])-float(row.ci_ref))<1e-12,'New ci mismatch')
    y=z['y'].copy();pr=z['p_real'].copy();pi=z['p_imag'].copy()
  require(len(y)==751 and np.allclose(y,np.linspace(-15,15,751),atol=1e-10),'Unexpected modal grid')
  if yref is None:yref=y
  require(np.max(np.abs(y-yref))<=1e-12,'Y-grid disagreement')
  p=np.asarray(pr+1j*pi,np.complex128)
  require(np.isfinite(p).all(),'Nonfinite reference mode')
  j=int(np.argmin(abs(y-1.0)))
  require(abs(p[j])>1e-12,'Zero gauge anchor')
  modes.append(p/p[j])
 P=np.asarray(modes,dtype=np.complex128)
 require(np.isfinite(a[['Mach','alpha','cr_ref','ci_ref']].to_numpy()).all(),'Nonfinite spectrum')
 return a,yref[yref>=0],P[:,yref>=0]
