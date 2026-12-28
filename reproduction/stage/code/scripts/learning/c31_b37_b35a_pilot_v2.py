#!/usr/bin/env python3
"""C31 B37 V2: B35-A-initialized, 50-step, in-memory PCGrad vs vanilla pilot.

Same initial frozen B35-A model, RNG, original 34 TRAIN anchors, fixed C11
validation and physics collocation pool, Adam fresh state, six losses. Pairwise
symmetrical projection S vs P for encoder/spectral_head, C added unchanged.
Logs actual pre-update objective gradients dotted with the ACTUAL Adam step.
No V55 TEST labels in gradients/selection, no model or optimizer outputs saved.
"""
from __future__ import annotations
import argparse, hashlib, math, sys, importlib.util
from pathlib import Path
import numpy as np
import torch

ROOT=Path.cwd()
B36_PATH=ROOT/'code/scripts/learning/c31_b36_constrained_joint_v1.py'
V66_PATH=ROOT/'code/scripts/analysis/c31_v66_pcgrad_direction_audit_v1.py'
B36_SHA='ac376c7e0db5a44fe9a53f849eaefa6dda04cecbdc3d918dba8d2491ab6683e4'
B37_V1_SHA='f7e5f743f8d3d50693a5b5fff0e64b6762010dfab5e624e4ab3e499385582d98'
B37_V1_PATH=ROOT/'code/scripts/learning/c31_b37_pcgrad_pilot_v1.py'
SEED=20261122
WEIGHTS={'pde':100.,'robin':3.,'cr_anchor':8.,'ci_anchor':6.,'mode_anchor':.6,'ci_negative':100.}


def need(ok,msg):
    if not ok:raise RuntimeError('B37_STOP: '+msg)


def loadmod(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def prepare():
    need(ROOT.name=='Part_III','cd "$WORK/Part_III" first')
    need(B36_PATH.is_file(),'missing B36 code')
    need(B37_V1_PATH.is_file() and hashlib.sha256(B37_V1_PATH.read_bytes()).hexdigest()==B37_V1_SHA,
         'frozen B37 V1 source mismatch')
    h=hashlib.sha256(B36_PATH.read_bytes()).hexdigest()
    need(h==B36_SHA,'B36 code changed')
    b36=loadmod(B36_PATH,'c31_b37_verified_b36')
    b35=b36.load_b35()
    fixture=b36.reference_and_sources(b35)
    a,val,extra,phys,vm,y,pref,sources,splits=fixture
    need((len(a),len(val),len(extra),len(phys),len(vm))==(34,1074,128,4329,229),'bad train/validation sizes')
    return b36,b35,fixture


def source_gradients(model,losses):
    ps=list(model.parameters())
    weighted={k:WEIGHTS[k]*v for k,v in losses.items()}
    objectives=(weighted['cr_anchor']+weighted['ci_anchor'],
                weighted['pde']+weighted['robin'],
                weighted['mode_anchor']+weighted['ci_negative'])
    result=[]
    for j,objective in enumerate(objectives):
        raw=torch.autograd.grad(objective,ps,retain_graph=(j<2),allow_unused=True)
        result.append([g.detach() if g is not None else torch.zeros_like(p)
                       for p,g in zip(ps,raw)])
    need(all(torch.isfinite(g).all().item() for group in result for g in group),'invalid gradient')
    return ps,result


def dot(grads1,grads2,ix):
    return sum((torch.sum(grads1[i]*grads2[i]) for i in ix),
               torch.zeros((),device=grads1[0].device,dtype=grads1[0].dtype))


def apply_gradients(model,params,gradsets,method):
    need(method in ('vanilla','pcgrad'),'bad optimizer variant')
    named=list(model.named_parameters())
    need(len(named)==len(params) and all(p is q for (_,p),q in zip(named,params)),
         'parameter ordering mismatch')
    s,p,c=gradsets
    projection_info={}
    out=[x+y+z for x,y,z in zip(s,p,c)]
    if method=='pcgrad':
        for group in ('encoder','spectral_head'):
            ix=[i for i,(name,_) in enumerate(named) if name.startswith(group+'.')]
            need(ix,'missing '+group)
            sp=dot(s,p,ix);ss=dot(s,s,ix);pp=dot(p,p,ix)
            conflicted=bool(sp.item()<0 and ss.item()>1e-25 and pp.item()>1e-25)
            if conflicted:
                for i in ix:
                    out[i]=(s[i]-(sp/pp)*p[i])+(p[i]-(sp/ss)*s[i])+c[i]
            projection_info[group]={'conflict':conflicted,
                'cosine':float(sp.item()/math.sqrt((ss*pp).item())) if (ss*pp).item()>0 else None}
    for x,d in zip(params,out):
        need(torch.isfinite(d).all().item(),'nonfinite projected gradient')
        x.grad=d.contiguous()
    return projection_info


def losses_batch(model,mod,orig,ps,yanchor,panchor,rng,device):
    # Same batch construction and six losses as B36 stable34; no validation gradients.
    ix=rng.integers(0,len(ps),size=512)
    M=torch.as_tensor(ps[ix,0:1],device=device,dtype=torch.float64)
    A=torch.as_tensor(ps[ix,1:2],device=device,dtype=torch.float64)
    yy=np.concatenate((rng.uniform(0,4,384),rng.uniform(4,15,128)))
    rng.shuffle(yy)
    y0=torch.as_tensor(yy[:,None],device=device,dtype=torch.float64).requires_grad_(True)
    v=model(M,A,y0)
    rr,ri=mod.multiplied_pressure_residual(M=M,alpha=A,y=y0,
         cr=v['cr'],ci=v['ci'],pr=v['pr'],pi=v['pi'])
    pde=(rr.square()+ri.square()).mean()
    yL=torch.full((512,1),15.,device=device,dtype=torch.float64,requires_grad=True)
    vl=model(M,A,yL)
    br,bi=mod.asymptotic_robin_residual(M=M,alpha=A,y=yL,
         cr=vl['cr'],ci=vl['ci'],pr=vl['pr'],pi=vl['pi'])
    robin=(br.square()+bi.square()).mean()
    cr0,ci0=model.eigenvalue(orig[0],orig[1])
    lcr=(cr0-orig[2]).square().mean()
    lci=(ci0-orig[3]).square().mean()
    inds=np.unique(np.linspace(0,len(yanchor)-1,128).round().astype(int))
    nmode=len(inds)
    pmr=orig[0].repeat_interleave(nmode,dim=0)
    pma=orig[1].repeat_interleave(nmode,dim=0)
    pmy=torch.as_tensor(np.tile(yanchor[inds],34)[:,None],device=device,dtype=torch.float64)
    refR=torch.as_tensor(panchor[:,inds].real.copy(),device=device,dtype=torch.float64)
    refI=torch.as_tensor(panchor[:,inds].imag.copy(),device=device,dtype=torch.float64)
    refD=(refR.square()+refI.square()).sum(dim=1)
    o=model(pmr,pma,pmy)
    pr=o['pr'].reshape(34,nmode)
    pi=o['pi'].reshape(34,nmode)
    mode=((pr-refR).square()+(pi-refI).square()).sum(dim=1).div(refD).mean()
    ci_candidates=torch.cat((v['ci'],ci0),dim=0)
    numneg=int((ci_candidates.detach()<0).sum().item())
    neg=torch.relu(-ci_candidates).square().sum()/max(numneg,1)
    return {'pde':pde,'robin':robin,'cr_anchor':lcr,'ci_anchor':lci,
            'mode_anchor':mode,'ci_negative':neg},numneg


def self_test():
    torch.manual_seed(4)
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=torch.nn.Linear(2,2,bias=False)
            self.spectral_head=torch.nn.Linear(2,1,bias=False)
            self.mode_head=torch.nn.Linear(2,1,bias=False)
    mod=Fake().double()
    x=torch.tensor([[1.,2.]],dtype=torch.float64)
    for method in ('vanilla','pcgrad'):
        w=mod.encoder(x)
        z=mod.spectral_head(w)
        m=mod.mode_head(w)
        losses={'pde':z.square().mean()+m.square().mean(),
                'robin':(m-1).square().mean(),
                'cr_anchor':(z-1).square().mean(),
                'ci_anchor':(z+.5).square().mean(),
                'mode_anchor':(m-2).square().mean(),
                'ci_negative':torch.relu(-z).square().mean()}
        params=list(mod.parameters())
        if method=='vanilla':
            want=torch.autograd.grad(sum(WEIGHTS[k]*v for k,v in losses.items()),
                                     params,allow_unused=True,retain_graph=True)
        params,g=source_gradients(mod,losses)
        result=apply_gradients(mod,params,g,method)
        need(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),
             'invalid gradient in '+method)
        if method=='vanilla':
            need(all(torch.allclose(p.grad,goal) for p,goal in zip(params,want)),
                 'vanilla differs from original weighted loss gradient')
        else:need(set(result)=={'encoder','spectral_head'},'bad projected groups')
    # With no conflict, PCGrad is exactly vanilla.
    print('B37_SELFTEST_PASS vanilla equivalence, autograd, projected groups')



def actual_adam_effect(before,after,gradsets,named):
    # delta = theta_old - theta_new, so positive <grad L, delta> means
    # a first-order improvement of that objective for the ACTUAL Adam step.
    deltas=[p0-p1.detach() for p0,p1 in zip(before,after)]
    norms={}
    for label in ('encoder','spectral_head','all'):
        if label=='all':ix=list(range(len(named)))
        else:ix=[i for i,(n,_) in enumerate(named) if n.startswith(label+'.')]
        need(bool(ix), 'missing parameter group '+label)
        ds=torch.zeros((),device=deltas[0].device,dtype=deltas[0].dtype)
        for i in ix:ds=ds+deltas[i].square().sum()
        norms[label]={'update_norm':float(torch.sqrt(ds).item())}
        for k,grad in zip(('spectral','physics','mode_plus_positivity'),gradsets):
            value=sum((grad[i]*deltas[i]).sum() for i in ix)
            norms[label][k+'_dot_actual_update']=float(value.item())
    need(all(math.isfinite(x) for item in norms.values() for x in item.values()),
         'nonfinite Adam update diagnostic')
    return norms


def pilot(args):
    b36,b35,fixture=prepare()
    anchors,val,extra,phys,modal_rows,y,pref,sources,splits=fixture
    need(torch.cuda.is_available(),'GPU required for B37 B35-A pilot')
    torch.set_num_threads(1)
    torch.manual_seed(SEED);np.random.seed(SEED);torch.cuda.manual_seed_all(SEED)
    rng=np.random.default_rng(SEED)
    device=torch.device('cuda')
    b34,mod=b36.get_model(b35,device)
    del b34
    model,manifest=b36.load_existing_b35(b35,mod,'B35_A',sources,splits)
    model=model.to(device=device,dtype=torch.float64)
    need(manifest['variant']=='joint34','incorrect B35-A provenance')
    orig=b35.tensor_xy_c(anchors,device)
    yr,pr=b35.load_modes(anchors)
    ps=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in phys],dtype=float)
    b34_base,_,(fixed_xy,fixed_y)=b36.run_audit(b35,fixture,device,False)
    def evaluate():
        return b36.score_checkpoint(model,mod,anchors,val,modal_rows,y,pref,
                                    fixed_xy,fixed_y,device)
    b35a_base=evaluate()
    c=b35a_base['c11_validation']; m=b35a_base['c11_modal_phase_full']
    j=b35a_base['joint_phase_full'];ph=b35a_base['physics']
    need((c['spectral_pass'],c['negative_ci'],m['modal_pass'],
          j['pass'],j['pass_positive'])==(867,16,229,152,147),
         'B35-A step 0 does not reproduce V64')
    need(1.5e-5<ph['pde_mse']<2.5e-5 and 1e-5<ph['robin_mse']<2e-5,
         'B35-A physical baseline changed unexpectedly')
    print('B37_V2_START',args.method,'INIT B35_A',
          'checkpoint_sha',manifest['checkpoint_sha256'],
          'steps',args.steps,'lr',args.lr,'fresh Adam optimizer',
          'train 34 original anchors','validation 1074 C11',
          'partition_sha',splits,'V55 TEST labels not used for training or selection',
          flush=True)
    print('B37_V2_B34_REFERENCE',b36.fmt(b34_base),flush=True)
    print('B37_V2_B35A_REFERENCE',b36.fmt(b35a_base),flush=True)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    monitored={1,5,10,25,50,100,args.steps}
    def record(step):
        sc=evaluate();eligible_b34,checks_b34,_=b36.eligibility(sc,b34_base)
        cv=sc['c11_validation']; mv=sc['c11_modal_phase_full'];jp=sc['joint_phase_full']
        pp=sc['physics']
        # Diagnostics only; these are not conditions certifying the final PINN.
        guards={'spectral_not_below_B35A':cv['spectral_pass']>=867,
            'joint_positive_above_B35A':jp['pass_positive']>147,
            'modal_not_below_B35A':mv['modal_pass']>=229,
            'ci_negative_not_above_B35A':cv['negative_ci']<=16,
            'ci_negative_at_most_B34':cv['negative_ci']<=4,
            'pde_at_most_1p25_B35A':pp['pde_mse']<=1.25*b35a_base['physics']['pde_mse'],
            'robin_at_most_1p25_B35A':pp['robin_mse']<=1.25*b35a_base['physics']['robin_mse']}
        print('B37_V2_METRIC',args.method,'STEP',step,b36.fmt(sc),
              'vs_B35A',guards,'B34_B36_ELIGIBLE',eligible_b34,
              'B34_GUARDRAILS',checks_b34,flush=True)
        return sc
    record(0)
    for step in range(1,args.steps+1):
        model.train()
        losses,nneg=losses_batch(model,mod,orig,ps,yr,pr,rng,device)
        need(all(torch.isfinite(q).item() for q in losses.values()),'nonfinite batch loss')
        params,gradsets=source_gradients(model,losses)
        opt.zero_grad(set_to_none=True)
        projected=apply_gradients(model,params,gradsets,args.method)
        prec=float(torch.nn.utils.clip_grad_norm_(params,max_norm=2.))
        need(math.isfinite(prec),'nonfinite preclip gradient norm')
        checked=step in monitored
        if checked:
            before=[p.detach().clone() for p in params]
            named=list(model.named_parameters())
        opt.step()
        if checked:
            print('B37_V2_BATCH',args.method,'STEP',step,'LOSS',
                  f'{sum(WEIGHTS[k]*float(v.detach()) for k,v in losses.items()):.7g}',
                  'NEG_TRAIN',nneg,'GRAD_PRECLIP',f'{prec:.5g}',
                  'GROUP_PROJECTIONS',projected,flush=True)
            print('B37_V2_ACTUAL_ADAM_DIRECTION',args.method,'STEP',step,
                  actual_adam_effect(before,params,gradsets,named),flush=True)
            record(step)
    print('B37_V2_PILOT_COMPLETE',args.method,'in-memory only; no model files written',
          flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('self-test','preflight','pilot'))
    p.add_argument('--method',choices=('vanilla','pcgrad'),default='pcgrad')
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--lr',type=float,default=2e-6)
    args=p.parse_args()
    if args.action=='self-test':
        self_test()
        # Test actual-update dot product separately from the full model.
        a=torch.nn.Parameter(torch.tensor([1.,-2.],dtype=torch.float64))
        b=torch.nn.Parameter(torch.tensor([0.9],dtype=torch.float64))
        before=[a.detach().clone(),b.detach().clone()]
        gs=[ [torch.tensor([1.,1.]),torch.tensor([1.])],
             [torch.tensor([-1.,0.]),torch.tensor([2.])],
             [torch.tensor([0.,3.]),torch.tensor([-2.])] ]
        gs=[[x.to(dtype=torch.float64) for x in group] for group in gs]
        names=[('encoder.x',a),('spectral_head.x',b)]
        with torch.no_grad(): a-=0.01*gs[0][0];b-=0.01*gs[0][1]
        diagnostic=actual_adam_effect(before,[a,b],gs,names)
        need(diagnostic['all']['spectral_dot_actual_update']>0,'step dot sanity')
        print('B37_V2_SELFTEST_PASS actual update dot diagnostic',flush=True)
        return
    if args.action=='preflight':
        b36,b35,fixture=prepare()
        sources,splits=fixture[-2:]
        _,manifest=b36.load_existing_b35(b35,b35.load_model(torch.device('cpu'))[1],
                                          'B35_A',sources,splits)
        print('B37_V2_PREFLIGHT_PASS B35_A_SHA',manifest['checkpoint_sha256'],
              'B34_SHA',b35.SHA_CK,'B36_SOURCE_SHA',B36_SHA,'C11_SHA',splits,
              flush=True)
        return
    need(1<=args.steps<=100 and 1e-7<=args.lr<=5e-6,'pilot limits exceeded')
    pilot(args)

if __name__=='__main__':main()
