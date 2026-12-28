#!/usr/bin/env python3
"""Train-only worker; no P2 query or reference files, no historical fitted tensors."""
import argparse,copy,math,os,platform,shutil,time
from pathlib import Path
import numpy as np
from common import *
import torch
from models import fresh,digest,multiplied_pressure_residual,asymptotic_robin_residual

def T(x,device):return torch.as_tensor(x,dtype=torch.float64,device=device)

def data_batch(z,e,device):
    mask=z['local_'+str(e)]
    ix=375+np.unique(np.linspace(0,375,128).round().astype(int))
    need(len(ix)==128 and mask.any(),'modal training sampling')
    x={k:T(z[k][mask,None],device) for k in ('Mach','alpha','cr','ci')}
    x['m']=x['Mach'].repeat_interleave(len(ix),0)
    x['a']=x['alpha'].repeat_interleave(len(ix),0)
    x['y']=T(np.tile(Y[ix],int(mask.sum()))[:,None],device)
    x['r']=T(z['p_real'][mask][:,ix],device)
    x['i']=T(z['p_imag'][mask][:,ix],device)
    return x

def supervised(m,x):
    cr,ci=m.eigenvalue(x['Mach'],x['alpha'])
    dr=cr-x['cr'];di=ci-x['ci']
    pr,pi=m.mode(x['m'],x['a'],x['y'])
    err=(pr.reshape_as(x['r'])-x['r']).square()+(pi.reshape_as(x['i'])-x['i']).square()
    mode=(err.sum(1)/(x['r'].square()+x['i'].square()).sum(1).clamp_min(1e-30)).mean()
    return dict(cr_anchor=dr.square().mean(),ci_anchor=di.square().mean(),mode_anchor=mode,relative=((dr.square()+di.square())/(x['cr'].square()+x['ci'].square()+1e-6)).mean())

def physics(m,support,rng,device):
    xy=support[rng.integers(0,len(support),512)]
    yy=np.concatenate((rng.uniform(0,4,384),rng.uniform(4,15,128)));rng.shuffle(yy)
    M,A=T(xy[:,0:1],device),T(xy[:,1:2],device)
    y=T(yy[:,None],device).requires_grad_(True)
    rr,ri=multiplied_pressure_residual(M=M,alpha=A,y=y,**m(M,A,y))
    yL=torch.full_like(y,15.,requires_grad=True)
    rrL,riL=asymptotic_robin_residual(M=M,alpha=A,y=yL,**m(M,A,yL))
    _,ci=m.eigenvalue(M,A)
    return dict(pde=(rr.square()+ri.square()).mean(),robin=(rrL.square()+riL.square()).mean(),ci_negative=torch.relu(-ci).square().mean())

def scalar(v):
    x=float(v.detach().cpu());need(math.isfinite(x),'nonfinite loss term');return x

def check_output(m,z,e,device):
    mask=z['local_'+str(e)];M=T(z['Mach'][mask,None],device);A=T(z['alpha'][mask,None],device)
    with torch.no_grad():
        cr,ci=m.eigenvalue(M,A);pr,pi=m.mode(M,A,torch.ones_like(M))
        need(torch.isfinite(cr).all() and torch.isfinite(ci).all(),'finite spectrum')
        need((pr-1).abs().max()<=1e-12 and pi.abs().max()<=1e-12,'gauge')
        pr,pi=m.mode(M,A,torch.full_like(M,2.1));nr,ni=m.mode(M,A,torch.full_like(M,-2.1))
        sign=-1 if m.branch=='A' else 1
        need(torch.isfinite(pr).all() and torch.isfinite(pi).all() and (nr-sign*pr).abs().max()<=1e-12 and (ni-sign*pi).abs().max()<=1e-12,'finite/parity')

def one(initial,z,e,arm,rec,prep,steps,device,dir):
    p=protocol();m=copy.deepcopy(initial).to(device);init=digest(m)
    need(init==digest(initial),'transfer initialization')
    x=data_batch(z,e,device)
    rng=np.random.default_rng(rec['seed']+e)
    support=None
    if arm=='PINN':
        key='A' if rec['model']=='A27' else 'B'+str(e)
        with np.load(prep/'PHYSICS_COORDINATES.npz',allow_pickle=False) as f:support=f[key].copy()
    weights=p['weights'][rec['model'][0]]
    opt=torch.optim.Adam(m.parameters(),lr=p['learning_rate_schedule'][0][1],betas=(.9,.999),eps=1e-8,weight_decay=0)
    hist=[];start=time.perf_counter();m.train()
    for step in range(1,steps+1):
        lr=next(float(lr) for end,lr in p['learning_rate_schedule'] if step<=end)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        s=supervised(m,x)
        loss=sum(weights[k]*v for k,v in s.items())
        ph=physics(m,support,rng,device) if arm=='PINN' else {}
        total=loss+sum(weights[k]*v for k,v in ph.items())
        need(torch.isfinite(total),'finite total '+str(step))
        total.backward()
        # A B1 head need not have nonzero gradient on every batch; all gradient tensors must be finite.
        grads=[v.grad for v in m.parameters() if v.grad is not None]
        need(len(grads)>0 and torch.stack([torch.isfinite(g).all() for g in grads]).all(),'finite gradients '+str(step))
        opt.step()
        if step==1 or step%250==0 or step==steps:
            if device.type=='cuda':torch.cuda.synchronize()
            row=dict(arm=arm,expert=e,step=step,lr=lr,total=scalar(total),data_loss=scalar(loss),**{k:scalar(v) for k,v in s.items()},**{k:(scalar(ph[k]) if k in ph else None) for k in ('pde','robin','ci_negative')},elapsed_s=time.perf_counter()-start)
            hist.append(row);print('P9_TRAIN',rec['model'],rec['seed'],arm,e,step,row['total'],flush=True)
    need(all(bool(torch.isfinite(v).all()) for v in m.parameters()),'finite final weights')
    m.eval();check_output(m,z,e,device)
    end=digest(m);need(end!=init,'no update')
    stem=f'{arm}_E{e}'
    csvwr(dir/(stem+'_HISTORY.csv'),hist)
    if steps==p['steps_per_expert_per_arm']:
        state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        torch.save(dict(state=state,model=rec['model'],seed=rec['seed'],expert=e,arm=arm,steps=steps,initial_state_sha256=init,final_state_sha256=end),dir/(stem+'.pt'))
    return dict(arm=arm,expert=e,completed_steps=steps,initial_state_sha256=init,final_state_sha256=end,parameter_count=sum(v.numel() for v in m.parameters()),elapsed_s=time.perf_counter()-start,finite=True,initial_loss=hist[0]['total'],last_loss=hist[-1]['total'],last_data_loss=hist[-1]['data_loss'],physics_terms_used=arm=='PINN')

def main(prep,out,task,pilot):
    kb=kitcheck();prepcheck(prep);p=protocol()
    need(0<=task<9 and (not pilot or task in p['pilot']['tasks']),'task index')
    if not pilot:
        need((out/'PILOT_GATE.json').exists(),'pilot gate missing')
        freeze_train(out,pilot=True)
    rec=p['models'][task];steps=p['pilot']['steps_per_expert_per_arm'] if pilot else p['steps_per_expert_per_arm']
    need(torch.cuda.is_available(),'GPU required')
    device=torch.device('cuda:0');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    z=npz(prep/(rec['model']+'.npz'))
    d=taskdir(out,pilot,task);need(not d.exists(),'existing task')
    temp=newdir(d.parent,'.'+d.name+'_');result=[]
    try:
        for e in range(1 if rec['model']=='A27' else 2):
            ini=fresh(rec['model'],rec['seed'],e)
            for arm in ARMS:
                result.append(one(ini,z,e,arm,rec,prep,steps,device,temp))
            need(result[-1]['initial_state_sha256']==result[-2]['initial_state_sha256'],'pair initial hash')
        j=dict(status='P9_PILOT_TASK_PASS' if pilot else 'P9_TRAIN_TASK_PASS',task=task,record=rec,protocol_sha256=sha(HERE/'PROTOCOL.json'),kit_sha256=kb,prep_manifest_sha256=PREP_SHA,historical_weights_loaded=False,p2_reference_labels_read=False,new_shooting=0,expert_results=result,environment=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(0),host=platform.node(),cuda=torch.version.cuda),artifacts={f.name:sha(f) for f in temp.iterdir()})
        wr(temp/'RESULT.json',j);commit(temp,d);print(j['status'],task,rec,flush=True)
    except BaseException:
        # Keep prior completed histories for diagnostics but never publish a partial task.
        print('P9_UNCOMMITTED_TASK',str(temp),flush=True);raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prep',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--task',type=int,required=True);a.add_argument('--pilot',action='store_true');x=a.parse_args();main(x.prep,x.out,x.task,x.pilot)
