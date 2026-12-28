#!/usr/bin/env python3
"""V66 read-only: first-order geometry for equal-weight symmetric PCGrad vs vanilla.

B34/B35_A, six existing weighted losses, V65 fixed 128 nonvalidation physics
points + original 34 training anchors. No optimizer, no output or checkpoint.
Local directions are SGD diagnostics, NOT guarantees for finite Adam updates.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import math
import sys
from pathlib import Path
import torch

ROOT=Path.cwd()
B36_PATH=ROOT/'code/scripts/learning/c31_b36_constrained_joint_v1.py'
V65_PATH=ROOT/'code/scripts/analysis/c31_v65_gradient_geometry_frozen_v1.py'
B36_SHA='ac376c7e0db5a44fe9a53f849eaefa6dda04cecbdc3d918dba8d2491ab6683e4'
V65_SHA='e4da7277e7581f517eb1038909b7d928e13872da21b13b5fa5f9cf44fba99542'


def need(test,msg):
    if not test: raise RuntimeError('V66_STOP: '+msg)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def importer(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj


def load_sources():
    need(ROOT.name=='Part_III','cd "$WORK/Part_III" before running')
    need(B36_PATH.is_file() and sha(B36_PATH)==B36_SHA,'B36 source mismatch')
    need(V65_PATH.is_file() and sha(V65_PATH)==V65_SHA,'V65 frozen source mismatch')
    b36=importer(B36_PATH,'c31_v66_verified_b36')
    v65=importer(V65_PATH,'c31_v66_verified_v65')
    return b36,v65


def paired_pcgrad(s,p,eps=1e-25):
    """Return two mutually projected gradients with original (unscaled) units.
    Symmetric PCGrad using a *frozen* original pair; if their dot is nonnegative,
    no projection. Losses of third objectives are appended independently.
    """
    dot=torch.dot(s,p)
    if float(dot.detach()) >= 0:
        return s,p,False
    ss=torch.dot(s,s);pp=torch.dot(p,p)
    if float(ss.detach()) <= eps or float(pp.detach()) <= eps:
        return s,p,False
    return s-(dot/pp)*p, p-(dot/ss)*s, True


def direction(s,p,c,method):
    if method=='vanilla': return s+p+c,False
    if method=='pcgrad':
        sp,pp,changed=paired_pcgrad(s,p)
        return sp+pp+c,changed
    raise ValueError(method)


def describe(g,method):
    s=g['cr_anchor']+g['ci_anchor'];p=g['pde']+g['robin'];c=g['mode_anchor']+g['ci_negative']
    d,changed=direction(s,p,c,method)
    ns=float(torch.linalg.vector_norm(s));np_=float(torch.linalg.vector_norm(p))
    dotsp=float(torch.dot(s,p));cos=dotsp/(ns*np_) if ns and np_ else None
    values={'method':method,'projected':changed,'cos_spectral_physics':cos,
            'grad_norm_spectral':ns,'grad_norm_physics':np_,
            'grad_norm_constraints':float(torch.linalg.vector_norm(c)),
            'direction_norm':float(torch.linalg.vector_norm(d)),
            'spectral_dot_direction':float(torch.dot(s,d)),
            'physics_dot_direction':float(torch.dot(p,d)),
            'constraints_dot_direction':float(torch.dot(c,d)),
            'spectral_first_order_descent':bool(torch.dot(s,d)>0),
            'physics_first_order_descent':bool(torch.dot(p,d)>0)}
    need(all(math.isfinite(v) for v in values.values() if isinstance(v,float)),
         'nonfinite gradient diagnostic')
    return values


def self_test():
    s=torch.tensor([1.,0.,0.],dtype=torch.float64)
    p=torch.tensor([-1.,1.,0.],dtype=torch.float64)
    c=torch.tensor([0.,0.,.25],dtype=torch.float64)
    x,y,changed=paired_pcgrad(s,p)
    need(changed and abs(float(torch.dot(x,p)))<1e-12 and abs(float(torch.dot(y,s)))<1e-12,
         'symmetric projection not orthogonal to opposite original gradient')
    vanilla=s+p+c
    pc=x+y+c
    need(float(torch.dot(s,vanilla))==0. and float(torch.dot(s,pc))>0.,
         'PCGrad should restore spectral first-order descent in controlled example')
    need(float(torch.dot(p,pc))>0.,'PCGrad should restore physics descent')
    a,b,flag=paired_pcgrad(s,torch.tensor([2.,3.,0.],dtype=torch.float64))
    need(not flag and torch.equal(a,s) and torch.equal(b,torch.tensor([2.,3.,0.],dtype=torch.float64)),
         'nonconflicting gradients changed')
    # Constraint gradient can legitimately reintroduce antagonism; no false promise.
    negative_c=-1e3*s
    d,_=direction(s,p,negative_c,'pcgrad')
    need(float(torch.dot(s,d))<0.,'constraints safety counterexample missing')
    print('V66_SELFTEST_PASS symmetric projection, nonconflict, constraint counterexample')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('self-test','preflight','audit'))
    parser.add_argument('--models',nargs='+',choices=['B34','B35_A'],default=['B34','B35_A'])
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    if args.action=='self-test':return self_test()
    b36,v65=load_sources()
    b35=b36.load_b35()
    fixture=b36.reference_and_sources(b35)
    anchors,val,extra,phys,vm,y,pref,sources,splits=fixture
    need((len(anchors),len(val),len(extra),len(phys),len(vm))==(34,1074,128,4329,229),'unexpected dataset sizes')
    print('V66_INPUT_PASS B34',b35.SHA_CK,'B36',sha(B36_PATH),'V65',sha(V65_PATH))
    print('V66_SPLITS_SHA',splits,'V55 labels not used; B35 prepare reads TEST coords for exclusion only')
    if args.action=='preflight':
        print('V66_PREFLIGHT_PASS')
        return
    device=torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    torch.set_num_threads(1)
    torch.manual_seed(20261122)
    base,mod=b36.get_model(b35,device)
    xy,yy=b36.fixed_physics_points(phys)
    yref,pa=b35.load_modes(anchors)
    fix=(anchors,xy,yy,yref,pa)
    for tag in args.models:
        if tag=='B34':model=base
        else:
            model,_=b36.load_existing_b35(b35,mod,'B35_A',sources,splits)
            model=model.to(device=device,dtype=torch.float64)
        losses,neg_count=v65.build_losses(model,mod,*fix,device)
        gradients=v65.vectors(model,losses)
        print('\nV66_MODEL',tag,'device',device,'negative_train_sample',neg_count,flush=True)
        for group in ('encoder','spectral_head','mode_head'):
            g=gradients[group]
            for method in ('vanilla','pcgrad'):
                report=describe(g,method)
                print('V66_DIRECTION',tag,group,report,flush=True)
        # Assemble the ACTUAL B37 projection: independently by parameter group,
        # with no projection of the mode_head. Projecting the concatenated full
        # vector as one pair would give a DIFFERENT algorithm and is not reported.
        names=list(model.named_parameters())
        dirs={group:direction(g['cr_anchor']+g['ci_anchor'],
                              g['pde']+g['robin'],
                              g['mode_anchor']+g['ci_negative'],
                              'pcgrad' if group!='mode_head' else 'vanilla')[0]
              for group,g in gradients.items() if group!='all'}
        pieces={}
        for group in ('encoder','spectral_head','mode_head'):
            sizes=[p.numel() for name,p in names if name.startswith(group+'.')]
            need(sum(sizes)==dirs[group].numel(), 'parameter group packing mismatch')
            pieces[group]=iter(torch.split(dirs[group],sizes))
        d_all=torch.cat([next(pieces[name.split('.')[0]]) for name,p in names])
        ga=gradients['all']
        spec=ga['cr_anchor']+ga['ci_anchor']; physics=ga['pde']+ga['robin']
        constraint=ga['mode_anchor']+ga['ci_negative']
        need(d_all.shape==spec.shape, 'assembled direction length mismatch')
        for method,d in [('vanilla',spec+physics+constraint),('pcgrad_groupwise',d_all)]:
            report={'method':method,'spectral_dot_direction':float(torch.dot(spec,d)),
                    'physics_dot_direction':float(torch.dot(physics,d)),
                    'constraints_dot_direction':float(torch.dot(constraint,d)),
                    'direction_norm':float(torch.linalg.vector_norm(d))}
            need(all(math.isfinite(v) for v in report.values() if isinstance(v,float)),
                 'nonfinite aggregated direction')
            print('V66_GLOBAL_ASSEMBLED',tag,report,flush=True)
        print('V66_MODEL_COMPLETE',tag,flush=True)
        if tag!='B34':del model
    print('V66_AUDIT_COMPLETE read-only; no training, no output/checkpoint',flush=True)

if __name__=='__main__':main()
