#!/usr/bin/env python3
"""C28-S six losses + relative spectral, 42 paired anchors, C30-F0 warm start.
All 189924 parameters are trainable, no intervention on frozen old files.
"""
import sys,json,argparse,os,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_v28_common import (RUN_DIR,TRAIN_ROOT,PARENT,V28_SEED,V28_VARIANT,verify_parent,get_model,load_42,
 sha,require,json_write_new,ensure_new_dir)
from code.models.global_kh_pinn import multiplied_pressure_residual,asymptotic_robin_residual
DTYPE=torch.float64
SPECTRUM=ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv'
WEIGHTS=ROOT/'assets/configs/global_pinn/C13D_PILOT_WEIGHTS.json'

def tensor(x,device):return torch.as_tensor(x,device=device,dtype=DTYPE)

def write_checkpoint(path,record):
 tmp=path.with_suffix('.tmp')
 if tmp.exists():raise RuntimeError(f'Stale tmp checkpoint: {tmp}')
 with tmp.open('xb') as f:torch.save(record,f)
 os.replace(tmp,path)  # only in new C30J42 campaign output directory

def get_modal_loss(model,ma,aa,yref,ref,ids,device):
 na=len(ref);ny=len(ids)
 out=model(ma.repeat_interleave(ny,dim=0),aa.repeat_interleave(ny,dim=0),
  tensor(np.tile(yref[ids],na)[:,None],device))
 re=out['pr'].reshape(na,ny);im=out['pi'].reshape(na,ny)
 r=tensor(ref[:,ids].real,device);i=tensor(ref[:,ids].imag,device)
 return (((re-r)**2+(im-i)**2).sum(dim=1)/(r.square()+i.square()).sum(dim=1).clamp_min(1e-30)).mean()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,choices=[2,2000],required=True)
 ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 smoke=a.steps==2;outdir=TRAIN_ROOT/(f'SMOKE_A_N042_seed{V28_SEED}_steps2_joint' if smoke else f'A_N042_seed{V28_SEED}_steps2000_joint')
 require(not smoke or not a.resume,'Smoke must start new')
 parent_sha=verify_parent()
 if not a.resume:ensure_new_dir(outdir)
 else:require(outdir.exists() and (outdir/'checkpoint_progress.pt').exists(),'Resume requires existing progress checkpoint')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if not smoke:require(device.type=='cuda','Production joint training requires CUDA')
 seed=V28_SEED;torch.manual_seed(seed);np.random.seed(seed);rng=np.random.default_rng(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 a42,yref,pref=load_42()
 with open(WEIGHTS) as f:weights=json.load(f)['A']
 require(set(('pde','robin','cr_anchor','ci_anchor','mode_anchor','ci_negative')).issubset(weights),'Missing physical weights')
 support=pd.read_csv(SPECTRUM)
 support=support[support.branch=='A'][['Mach','alpha']].reset_index(drop=True)
 require(len(support)>=1000,'Unexpected physical collocation support')
 ma=tensor(a42.Mach.to_numpy()[:,None],device);aa=tensor(a42.alpha.to_numpy()[:,None],device)
 cr_ref=tensor(a42.cr_ref.to_numpy()[:,None],device);ci_ref=tensor(a42.ci_ref.to_numpy()[:,None],device)
 indices=np.unique(np.linspace(0,len(yref)-1,128).round().astype(int))
 model,ck=get_model(device)
 require(ck.get('seed')==V28_SEED and ck.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1','Wrong F0 checkpoint metadata')
 for p in model.parameters():p.requires_grad_(True)
 groups={name:sum(p.numel() for p in getattr(model,name).parameters() if p.requires_grad)
         for name in ('encoder','spectral_head','mode_head')}
 require(groups=={'encoder':67456,'spectral_head':29186,'mode_head':93282},f'Trainable group mismatch {groups}')
 optimizer=torch.optim.Adam(model.parameters(),lr=3e-5)
 first_step=1;history=[]
 if a.resume:
  progress=torch.load(outdir/'checkpoint_progress.pt',map_location='cpu',weights_only=False)
  require(progress['parent_sha256']==parent_sha and progress['steps_target']==a.steps,'Invalid resumable state')
  model.load_state_dict(progress['model'],strict=True)
  optimizer.load_state_dict(progress['optimizer'])
  rng.bit_generator.state=progress['numpy_rng_state']
  torch.set_rng_state(progress['torch_rng_state'])
  if torch.cuda.is_available() and progress['cuda_rng_state'] is not None:
   torch.cuda.set_rng_state_all(progress['cuda_rng_state'])
  first_step=progress['completed_step']+1;history=progress['history']
  require(first_step<=a.steps,'Training already complete: refuse resume')
 print('JOINT_TRAIN',device,groups,'from C30F0',parent_sha,'start_step',first_step,flush=True)
 for step in range(first_step,a.steps+1):
  lr=3e-5 if step<=750 else 1e-5 if step<=1500 else 3e-6
  for param_group in optimizer.param_groups:param_group['lr']=lr
  if V28_VARIANT=='V28_1_COLL':
   # 256 original-support samples + 256 new collocation points in low-M/low-alpha,
   # paired specifically with tail y in [8,15]. No classical TEST reference is used.
   n_global=256; n_target=256
   ids=rng.integers(0,len(support),size=n_global)
   sampled=support.iloc[ids]
   M_np=np.concatenate([sampled.Mach.to_numpy(),rng.uniform(0.0,0.65,size=n_target)])
   a_np=np.concatenate([sampled.alpha.to_numpy(),rng.uniform(0.02,0.08,size=n_target)])
   y_np=np.concatenate([rng.uniform(0,4,size=192),rng.uniform(4,15,size=64),rng.uniform(8,15,size=n_target)])
   shuffle=rng.permutation(512)
   M=tensor(M_np[shuffle,None],device);alpha=tensor(a_np[shuffle,None],device)
   y=tensor(y_np[shuffle,None],device).requires_grad_(True)
  else:
   # V28.2 exactly retains original C30J42 collocation.
   ids=rng.integers(0,len(support),size=512)
   sampled=support.iloc[ids]
   y_np=np.concatenate([rng.uniform(0,4,size=384),rng.uniform(4,15,size=128)]);rng.shuffle(y_np)
   M=tensor(sampled.Mach.to_numpy()[:,None],device);alpha=tensor(sampled.alpha.to_numpy()[:,None],device)
   y=tensor(y_np[:,None],device).requires_grad_(True)
  out=model(M,alpha,y)
  rr,ri=multiplied_pressure_residual(M=M,alpha=alpha,y=y,cr=out['cr'],ci=out['ci'],pr=out['pr'],pi=out['pi'])
  Lpde=(rr.square()+ri.square()).mean()
  yL=torch.full((512,1),15.0,dtype=DTYPE,device=device,requires_grad=True)
  outL=model(M,alpha,yL)
  br,bi=asymptotic_robin_residual(M=M,alpha=alpha,y=yL,cr=outL['cr'],ci=outL['ci'],pr=outL['pr'],pi=outL['pi'])
  robin_squared=br.square()+bi.square()
  Lrobin_abs=robin_squared.mean()
  if V28_VARIANT=='V28_2_ROBIN':
   # Same complex kappa=alpha*sqrt(1-M^2*c^2) as historical Robin operator;
   # denominator detached: gradients cannot minimize loss by inflating scale.
   # kappa floor 0.05, squared denominator floor 1e-3 protect tiny modes.
   c_bc=torch.complex(outL['cr'].detach(),outL['ci'].detach())
   kappa=alpha.to(torch.complex128)*torch.sqrt(1.0-M.to(torch.complex128).square()*c_bc.square())
   p_sq=outL['pr'].square()+outL['pi'].square()
   denom=(p_sq*(kappa.real.square()+kappa.imag.square()+0.05**2)).detach().clamp_min(1e-3)
   Lrobin_relative=(robin_squared/denom).mean()
   # Adds a regularized normalized term; original absolute Robin is retained.
   Lrobin=Lrobin_abs+0.01*Lrobin_relative
  else:
   Lrobin_relative=torch.zeros((),device=device,dtype=DTYPE)
   Lrobin=Lrobin_abs
  cr,ci=model.eigenvalue(ma,aa)
  Lcr=(cr-cr_ref).square().mean();Lci=(ci-ci_ref).square().mean()
  Lrelative=(((cr-cr_ref).square()+(ci-ci_ref).square())/(cr_ref.square()+ci_ref.square()+1e-6)).mean()
  Lmode=get_modal_loss(model,ma,aa,yref,pref,indices,device)
  _,ci_phys=model.eigenvalue(M,alpha)
  Lneg=torch.relu(-ci_phys).square().mean()
  losses={'pde':Lpde,'robin':Lrobin,'cr_anchor':Lcr,'ci_anchor':Lci,'mode_anchor':Lmode,'ci_negative':Lneg}
  total=sum(float(weights[k])*v for k,v in losses.items())+0.20*Lrelative
  optimizer.zero_grad(set_to_none=True);total.backward()
  require(bool(torch.isfinite(total).item()),f'Non-finite loss step {step}')
  grad_summary={};all_finite=True
  for name in groups:
   gg=[p.grad for p in getattr(model,name).parameters()]
   all_finite &= all(g is not None and torch.isfinite(g).all().item() for g in gg)
   grad_summary[name]=float(sum(g.detach().abs().sum().item() for g in gg if g is not None))
  require(all_finite and all(v>0 for v in grad_summary.values()),f'Missing/nonfinite joint gradients at step {step}: {grad_summary}')
  optimizer.step()
  if step==1 or step%100==0 or step==a.steps:
   h={'step':step,'lr':lr,'total':float(total.item()),'relative_spectral':float(Lrelative.item()),'grad_groups':grad_summary,'robin_abs':float(Lrobin_abs.item()),'robin_rel_stable':float(Lrobin_relative.item())}
   h.update({key:float(value.item()) for key,value in losses.items()})
   history.append(h);print(f"step {step:4d} total={h['total']:.6e} mode={h['mode_anchor']:.6e} rel={h['relative_spectral']:.6e} grads={grad_summary}",flush=True)
  if (step%250==0 and step<a.steps):
   write_checkpoint(outdir/'checkpoint_progress.pt',{'completed_step':step,'steps_target':a.steps,'model':model.state_dict(),
      'optimizer':optimizer.state_dict(),'numpy_rng_state':rng.bit_generator.state,
      'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
      'parent_sha256':parent_sha,'history':history})
 require(a.steps>0,'No completed steps')
 final={'model':model.state_dict(),'model_class':'GlobalKHPINNACoreFactorSpectralV1','branch':'A','budget':42,
  'seed':seed,'steps':a.steps,'core_scale':1.0,'config':dict(M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998),
  'parent_checkpoint':str(PARENT.relative_to(ROOT)),'parent_sha256':parent_sha,
  'weights':weights,'relative_weight':.20,'trainable_groups':groups,'learning_rate_schedule':'3e-5 <=750, 1e-5 <=1500, 3e-6 thereafter',
  'loss_provenance':'C28S_relative_v1 six losses + wrel=0.20; anchor reductions mean over 42',
  'ablation_variant':V28_VARIANT,'ablation_definition':('256 global+256 low-alpha tail collocation' if V28_VARIANT=='V28_1_COLL' else 'original collocation + Robin absolute and 0.01 normalized/stabilized term'),
  'anchors':'assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv','status':'TRAIN_COMPLETED'}
 with (outdir/'checkpoint.pt').open('xb') as f:torch.save(final,f)
 with (outdir/'history.json').open('x') as f:json.dump(history,f,indent=2)
 json_write_new(outdir/'status.json',{'status':'TRAIN_COMPLETED','branch':'A','n_anchors':42,'all_parameters_trainable':True,
  'groups':groups,'parent_sha256':parent_sha,'checkpoint_sha256':sha(outdir/'checkpoint.pt'),
  'steps':a.steps,'variant':V28_VARIANT,'seed':seed,'last_loss':history[-1],'is_smoke':smoke})
 print('C30J42 joint model saved',outdir/'checkpoint.pt',flush=True)
if __name__=='__main__':main()
