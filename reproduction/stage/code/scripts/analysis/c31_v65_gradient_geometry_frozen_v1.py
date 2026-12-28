#!/usr/bin/env python3
"""V65: READ-ONLY six-loss gradient geometry on frozen B34 / B35 checkpoints.

Runs from $WORK/Part_III. Never calls an optimizer or writes project outputs.
Uses B36's fixed nonvalidation C11 collocation sample and original 34 TRAIN anchors.
No V55 TEST labels are used for any metric or gradient. B35.prepare() reads V55
file solely to exclude coordinate overlaps, as in frozen B35/B36 protocol.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path.cwd()
B36=ROOT/'code/scripts/learning/c31_b36_constrained_joint_v1.py'
B36_SHA='ac376c7e0db5a44fe9a53f849eaefa6dda04cecbdc3d918dba8d2491ab6683e4'
PARTS=('pde','robin','cr_anchor','ci_anchor','mode_anchor','ci_negative')
GROUPS=('encoder','spectral_head','mode_head','all')
WEIGHTS={'pde':100.,'robin':3.,'cr_anchor':8.,'ci_anchor':6.,'mode_anchor':.6,'ci_negative':100.}


def need(test,message):
    if not test: raise RuntimeError('V65_STOP: '+message)


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_module(p,name):
    spec=importlib.util.spec_from_file_location(name,str(p))
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj


def build_losses(model,mod,anchors,phys_xy,phys_y,ref_y,pref,device,mode_count=128):
    # Sample is the deterministic B36 nonvalidation physics diagnostic, not V55 TEST.
    model.eval()
    M=torch.as_tensor(phys_xy[:,0:1],device=device,dtype=torch.float64)
    A=torch.as_tensor(phys_xy[:,1:2],device=device,dtype=torch.float64)
    y=torch.as_tensor(phys_y[:,None],device=device,dtype=torch.float64).requires_grad_(True)
    v=model(M,A,y)
    rr,ri=mod.multiplied_pressure_residual(M=M,alpha=A,y=y,
        cr=v['cr'],ci=v['ci'],pr=v['pr'],pi=v['pi'])
    pde=(rr.square()+ri.square()).mean()
    yL=torch.full((len(phys_xy),1),15.,device=device,dtype=torch.float64,requires_grad=True)
    vl=model(M,A,yL)
    br,bi=mod.asymptotic_robin_residual(M=M,alpha=A,y=yL,
        cr=vl['cr'],ci=vl['ci'],pr=vl['pr'],pi=vl['pi'])
    robin=(br.square()+bi.square()).mean()
    m,al,crr,cir=(torch.as_tensor(np.array([float(r[k]) for r in anchors])[:,None],device=device,dtype=torch.float64)
                for k in ('Mach','alpha','cr_ref','ci_ref'))
    crp,cip=model.eigenvalue(m,al)
    lcr=(crp-crr).square().mean()
    lci=(cip-cir).square().mean()
    inds=np.unique(np.linspace(0,len(ref_y)-1,mode_count).round().astype(int))
    n=len(inds)
    pmr=m.repeat_interleave(n,dim=0)
    pma=al.repeat_interleave(n,dim=0)
    pmy=torch.as_tensor(np.tile(ref_y[inds],len(anchors))[:,None],device=device,dtype=torch.float64)
    targetR=torch.as_tensor(pref[:,inds].real.copy(),device=device,dtype=torch.float64)
    targetI=torch.as_tensor(pref[:,inds].imag.copy(),device=device,dtype=torch.float64)
    den=(targetR.square()+targetI.square()).sum(dim=1)
    need(bool((den>0).all().item()),'invalid modal anchor norm')
    pp=model(pmr,pma,pmy)
    pr=pp['pr'].reshape(len(anchors),n)
    pi=pp['pi'].reshape(len(anchors),n)
    mode=((pr-targetR).square()+(pi-targetI).square()).sum(dim=1).div(den).mean()
    # B36 strengthened positivity penalty: average over negative collocation+anchors.
    candidates=torch.cat((v['ci'],cip),dim=0)
    count=int((candidates.detach()<0).sum().item())
    neg=torch.relu(-candidates).square().sum()/max(count,1)
    losses={'pde':pde,'robin':robin,'cr_anchor':lcr,
            'ci_anchor':lci,'mode_anchor':mode,'ci_negative':neg}
    return losses,count


def vectors(model,losses):
    params=[p for p in model.parameters() if p.requires_grad]
    need(len(params)>0,'no trainable parameters')
    group_indices={name:[i for i,(k,p) in enumerate(model.named_parameters())
                         if p.requires_grad and k.startswith(name+'.')]
                   for name in GROUPS if name!='all'}
    group_indices['all']=list(range(len(params)))
    need(all(len(group_indices[k])>0 for k in GROUPS),'unrecognized model parameter groups')
    sizes=[p.numel() for p in params]
    gradients={}
    for name,loss in losses.items():
        raw=torch.autograd.grad(WEIGHTS[name]*loss,params,retain_graph=True,allow_unused=True)
        gradients[name]=[g.detach().reshape(-1) if g is not None else
                         torch.zeros(s,device=params[i].device,dtype=params[i].dtype)
                         for i,(g,s) in enumerate(zip(raw,sizes))]
    result={}
    for group,inds in group_indices.items():
        g={k:torch.cat([v[i] for i in inds]) for k,v in gradients.items()}
        result[group]=g
    return result


def norm(v):return float(torch.linalg.vector_norm(v).item())


def cosine(a,b):
    na=norm(a);nb=norm(b)
    return None if na<1e-20 or nb<1e-20 else float(torch.dot(a,b).item()/(na*nb))


def num(x):return 'NA' if x is None else f'{x:+.4f}'


def report(tag,model,mod,fix,device):
    anchors,phys_xy,phys_y,yref,pref=fix
    losses,count=build_losses(model,mod,anchors,phys_xy,phys_y,yref,pref,device)
    vec=vectors(model,losses)
    print('\n==========',tag,'==========',flush=True)
    print('POSITIVE_LOSS_SAMPLE actual_negative_count',count,'sample_size',len(phys_xy)+len(anchors),flush=True)
    print('RAW_LOSSES '+str({k:float(v.detach().item()) for k,v in losses.items()}),flush=True)
    print('WEIGHTED_LOSSES '+str({k:float(WEIGHTS[k]*v.detach().item()) for k,v in losses.items()}),flush=True)
    for group in GROUPS:
        g=vec[group]
        spec=g['cr_anchor']+g['ci_anchor']
        physics=g['pde']+g['robin']
        constraints=g['mode_anchor']+g['ci_negative']
        total=spec+physics+constraints
        print('\nPARAM_GROUP',group,'gradient_norm_total',f'{norm(total):.6g}')
        print('WEIGHTED_GRAD_NORMS '+str({k:float(f'{norm(v):.7g}') for k,v in g.items()}))
        print('COMBINED_NORMS spectral',f'{norm(spec):.6g}',
              'physics',f'{norm(physics):.6g}','mode+pos',f'{norm(constraints):.6g}')
        print('COS cr_vs_ci',num(cosine(g['cr_anchor'],g['ci_anchor'])),
              'spectral_vs_PDE',num(cosine(spec,g['pde'])),
              'spectral_vs_Robin',num(cosine(spec,g['robin'])),
              'spectral_vs_modal',num(cosine(spec,g['mode_anchor'])),
              'spectral_vs_physics',num(cosine(spec,physics)))
        print('COS spec_vs_total',num(cosine(spec,total)),
              'PDE_vs_total',num(cosine(g['pde'],total)),
              'modal_vs_total',num(cosine(g['mode_anchor'],total)))
        # SGD local directional derivative only, NOT an Adam prediction.
        val=float(torch.dot(spec,total).item())
        print('SPECTRAL_FIRST_ORDER_DOT_WITH_TOTAL',f'{val:+.8g}',
              '(negative => full-loss SGD step locally increases spectral loss)')
    print('V65_MODEL_AUDIT_COMPLETE',tag,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',choices=['B34','B35_A','B35_B','B36_A_LATEST','B36_B_LATEST'],
                        default=['B34','B35_A'])
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    need(ROOT.name=='Part_III','cd "$WORK/Part_III" first')
    need(B36.is_file() and sha(B36)==B36_SHA,'B36 source missing/changed')
    b36=load_module(B36,'v65_verified_b36')
    b35=b36.load_b35()
    a,val,extra,phys,vm,y,pref,sources,splits=b36.reference_and_sources(b35)
    device=torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    torch.set_num_threads(1)
    torch.manual_seed(20261122)
    model_base,mod=b36.get_model(b35,device)
    phys_xy,phys_y=b36.fixed_physics_points(phys)
    yref,panchor=b35.load_modes(a)
    fix=(a,phys_xy,phys_y,yref,panchor)
    print('V65_READ_ONLY_GRADIENT_GEOMETRY_START device',device,'models',args.models,flush=True)
    print('B34_SHA',b35.SHA_CK,'B36_SOURCE_SHA',B36_SHA,'C11_SPLITS_SHA',splits,flush=True)
    print('SAMPLE fixed 128 NONVALIDATION C11 XY and Y, 34 original TRAIN anchors, 128 positive-y modal nodes')
    print('PDE/Robin computed using B36 residuals; positivity uses B36 negative-sample definition')
    for tag in args.models:
        if tag=='B34': model=model_base
        elif tag in ('B35_A','B35_B'):
            model,_=b36.load_existing_b35(b35,mod,tag,sources,splits)
            model=model.to(device=device,dtype=torch.float64)
        else:
            runname='stable34_steps3000_lr5e-06' if tag=='B36_A_LATEST' else 'balanced162_steps3000_lr5e-06'
            path=b36.OUT/runname/'checkpoint_latest.pt'
            need(path.is_file(),'missing B36 latest: '+str(path))
            c=torch.load(path,map_location='cpu',weights_only=False)
            need(c['protocol']=='B36_V1' and c['source_checkpoint_sha256']==b35.SHA_CK,
                 'B36 provenance mismatch')
            model,_=b36.get_model(b35,device)
            model.load_state_dict(c['model'],strict=True)
        report(tag,model,mod,fix,device)
        if tag!='B34':del model
        if device.type=='cuda':torch.cuda.empty_cache()
    print('\nV65_GRADIENT_AUDIT_COMPLETE read-only, no optimization, no project output files',flush=True)

if __name__=='__main__':main()
