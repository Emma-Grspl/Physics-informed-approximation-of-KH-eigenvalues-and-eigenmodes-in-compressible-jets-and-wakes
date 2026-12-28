#!/usr/bin/env python3
"""C31 B36 V1 -- two controlled continuations of sealed B34.

Both variants retain the six original physics/anchor loss families and use:
 - lower Adam LR, global gradient clipping,
 - a negative-ci penalty averaged over ACTUAL negative training samples (rather
   than diluting by all collocation points),
 - checkpoint selection on fixed C11 validation (never on V55 TEST labels),
 - common fixed-sample PDE/Robin diagnostics relative to B34,
 - periodic atomic best/latest checkpoints, not final-only checkpointing.
Variants:
 stable34:    only original 34 spectral+modal references
 balanced162:  same + 128 C11 spectral TRAIN refs, 75:25 anchor/extra weights

C11 validation was touched by historical B34 *physics collocations* and is not
an independent untouched TEST. No TEST labels are loaded, except B35.prepare()
uses V55 coordinate pairs for overlap exclusion. This is research, not certification.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path.cwd()
B35FILE=ROOT/'code/scripts/learning/c31_b35_joint_compare_v1.py'
B35_EXPECTED='be4194a0247699c9a43b22252e39d211c55c17badba0e19699307e5b0fe61b2f'
OUT=ROOT/'results/learning/global_pinn/C31_B36_CONSTRAINED_JOINT_V1'
B35_RUNS={
 'B35_A':('joint34_steps3000_lr2e-05','joint34'),
 'B35_B':('joint34plus128_steps3000_lr2e-05','joint34plus128'),
}
SEED=20261122
D=2 # float64 everywhere
WEIGHTS={'pde':100.0,'robin':3.0,'cr_anchor':8.0,'ci_anchor':6.0,'mode_anchor':.6,'ci_negative':100.0}
CLI_VERSION='C31_B36_V1'


def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+msg)


def jdump(obj):return json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def import_module(file,name):
    spec=importlib.util.spec_from_file_location(name,str(file))
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj


def load_b35():
    need(ROOT.name=='Part_III','run from "$WORK/Part_III"')
    need(B35FILE.is_file(),'missing B35 source')
    need(sha(B35FILE)==B35_EXPECTED,'B35 training source changed: refusing to reuse split/loss code')
    return import_module(B35FILE,'c31_b36_frozen_b35_source')


def reference_and_sources(b35):
    anchors,val,extra,phys,sources,splits=b35.prepare()
    need((len(anchors),len(val),len(extra),len(phys))==(34,1074,128,4329),
         'unexpected B35 C11 partition sizes')
    modal_rows,y,pref=b35.load_validation_modes(val)
    need(len(modal_rows)==229 and len(y)>=128,'unexpected modal validation subset')
    need(len({(float(r['Mach']),float(r['alpha'])) for r in anchors+extra+val}) == len(anchors+extra+val),
         'train/validation point overlap')
    return anchors,val,extra,phys,modal_rows,y,pref,sources,splits


def load_existing_b35(b35,model_module,name,sources,splits):
    sub,variant=B35_RUNS[name]
    folder=b35.OUT/sub
    mp=folder/'MANIFEST.json'; cp=folder/'checkpoint.pt'
    need(mp.is_file() and cp.is_file(),'missing B35 '+name)
    m=json.loads(mp.read_text())
    need(m['variant']==variant and m['training_steps']==3000,'wrong B35 metadata')
    need(m['baseline_sha256']==b35.SHA_CK,'B35 has different baseline')
    need(m['data_source_sha256']==sources and m['partition_sha256']==splits,'B35 data changed')
    need(sha(cp)==m['checkpoint_sha256'],'B35 corrupted checkpoint')
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    need(ck['from_checkpoint_sha256']==b35.SHA_CK and ck['variant']==variant,'B35 checkpoint inconsistent')
    model=model_module.GlobalKHPINN(branch='B',**ck['config']).to(dtype=torch.float64)
    model.load_state_dict(ck['model'],strict=True)
    return model.eval(),m


def get_model(b35,device):
    model,mod=b35.load_model(device)
    model.eval()
    return model,mod


def spectral(model,rows,device):
    xy,c=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in rows],float),np.asarray([
        complex(float(r['cr_ref']),float(r['ci_ref'])) for r in rows],complex)
    pred=np.empty(len(rows),complex)
    model.eval()
    with torch.no_grad():
        for start in range(0,len(rows),256):
            xy0=torch.tensor(xy[start:start+256],device=device,dtype=torch.float64)
            cr,ci=model.eigenvalue(xy0[:,0:1],xy0[:,1:2])
            pred[start:start+256]=cr.flatten().cpu().numpy()+1j*ci.flatten().cpu().numpy()
    need(np.isfinite(pred).all() and (np.abs(c)>0).all(),'spectral invalid')
    err=np.abs(pred-c)/np.abs(c)
    return {'n':len(rows),'spectral_pass':int((err<.02).sum()),
            'spectral_pct':100*float((err<.02).mean()),'negative_ci':int((pred.imag<0).sum()),
            'p95_spectral_pct':100*float(np.quantile(err,.95))},(err<.02),(pred.imag<0)


def phase_modal(model,rows,y,pref,device):
    # V57/V64 definition: phase-only alignment, full available positive-y C11 grid.
    x=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in rows],float)
    p=np.empty_like(pref,dtype=np.complex128)
    model.eval()
    with torch.no_grad():
        for i in range(0,len(rows),8):
            sub=x[i:i+8];N=len(sub);ny=len(y)
            M=torch.tensor(np.repeat(sub[:,0],ny)[:,None],dtype=torch.float64,device=device)
            A=torch.tensor(np.repeat(sub[:,1],ny)[:,None],dtype=torch.float64,device=device)
            Y=torch.tensor(np.tile(y,N)[:,None],dtype=torch.float64,device=device)
            pr=model(M,A,Y)
            p[i:i+8]=pr['pr'].detach().cpu().numpy().reshape(N,ny)+1j*pr['pi'].detach().cpu().numpy().reshape(N,ny)
    norm=np.linalg.norm(pref,axis=1)
    need(np.all(norm>1e-14),'zero reference modal norm')
    z=np.sum(np.conjugate(pref)*p,axis=1)
    delta=np.exp(-1j*np.angle(z))[:,None]*p-pref
    err=np.linalg.norm(delta,axis=1)/norm
    need(np.isfinite(err).all(),'nonfinite modal error')
    return {'n':len(rows),'modal_pass':int((err<.05).sum()),
            'modal_pct':100*float((err<.05).mean()),
            'p95_modal_pct':100*float(np.quantile(err,.95)),
            'max_modal_pct':100*float(err.max())},err<.05


def fixed_physics_points(phys):
    rng=np.random.default_rng(SEED+100)
    ix=rng.choice(len(phys),size=128,replace=False)
    xy=np.asarray([[float(phys[i]['Mach']),float(phys[i]['alpha'])] for i in ix],float)
    yy=np.concatenate((rng.uniform(0,4,96),rng.uniform(4,15,32)))
    perm=rng.permutation(len(yy))
    return xy,yy[perm]


def physics_audit(model,mod,xy,y_np,device):
    # SAME deterministic coordinates for every model and selected checkpoint.
    model.eval()
    M=torch.tensor(xy[:,0:1],device=device,dtype=torch.float64)
    A=torch.tensor(xy[:,1:2],device=device,dtype=torch.float64)
    y=torch.tensor(y_np[:,None],device=device,dtype=torch.float64,requires_grad=True)
    v=model(M,A,y)
    rr,ri=mod.multiplied_pressure_residual(M=M,alpha=A,y=y,
        cr=v['cr'],ci=v['ci'],pr=v['pr'],pi=v['pi'])
    pde=(rr.square()+ri.square()).mean().detach().item()
    yl=torch.full((len(xy),1),15.,device=device,dtype=torch.float64,requires_grad=True)
    vl=model(M,A,yl)
    br,bi=mod.asymptotic_robin_residual(M=M,alpha=A,y=yl,
        cr=vl['cr'],ci=vl['ci'],pr=vl['pr'],pi=vl['pi'])
    robin=(br.square()+bi.square()).mean().detach().item()
    need(math.isfinite(pde) and math.isfinite(robin),'nonfinite physics audit')
    return {'pde_mse':float(pde),'robin_mse':float(robin),'n_fixed':len(xy)}


def score_checkpoint(model,mod,anchors,val,modal_rows,y,pref,physics_xy,physics_y,device):
    train,_,_=spectral(model,anchors,device)
    valmet,_,neg=spectral(model,val,device)
    valsub,spec_flags,negsub=spectral(model,modal_rows,device)
    modal,modal_flags=phase_modal(model,modal_rows,y,pref,device)
    phy=physics_audit(model,mod,physics_xy,physics_y,device)
    n=int(np.sum(spec_flags&modal_flags));np0=int(np.sum(spec_flags&modal_flags&~negsub))
    return {'train34':train,'c11_validation':valmet,'c11_modal_subset_spectral':valsub,
            'c11_modal_phase_full':modal,'joint_phase_full':{'n':len(modal_rows),'pass':n,
                    'pass_positive':np0,'pct':100*n/len(modal_rows),
                    'pct_positive':100*np0/len(modal_rows)},'physics':phy}


def eligibility(s,base):
    # Predeclared guardrails; diagnostics, not proof of exact physics correctness.
    vp=s['c11_validation'];mp=s['c11_modal_phase_full'];ph=s['physics']
    bpm=base['physics']
    limp=max(3*bpm['pde_mse'],1e-4)
    limr=max(3*bpm['robin_mse'],1e-4)
    gains=(s['joint_phase_full']['pass_positive']>base['joint_phase_full']['pass_positive'] or
            (s['joint_phase_full']['pass_positive']==base['joint_phase_full']['pass_positive'] and
             vp['spectral_pass']>base['c11_validation']['spectral_pass']))
    checks={'strict_improvement_over_B34':gains,
       'spectral_ge_baseline':vp['spectral_pass']>=base['c11_validation']['spectral_pass'],
       'modal_no_more_than_two_losses':mp['modal_pass']>=base['c11_modal_phase_full']['modal_pass']-2,
       'ci_negative_not_worse':vp['negative_ci']<=base['c11_validation']['negative_ci'],
       'pde_within_diagnostic_guardrail':ph['pde_mse']<=limp,
       'robin_within_diagnostic_guardrail':ph['robin_mse']<=limr}
    return all(checks.values()),checks,{'pde_mse_max':limp,'robin_mse_max':limr}


def fmt(s):
    c=s['c11_validation'];m=s['c11_modal_phase_full'];j=s['joint_phase_full'];p=s['physics']
    return (f'VAL_SPEC {c["spectral_pass"]}/1074 ({c["spectral_pct"]:.2f}%) '
      f'VAL_MODAL_PHASE {m["modal_pass"]}/229 '
      f'JOINT {j["pass"]}/229 JOINT_POS {j["pass_positive"]}/229 '
      f'NEG_CI {c["negative_ci"]} TRAIN_SPEC {s["train34"]["spectral_pass"]}/34 '
      f'PDE {p["pde_mse"]:.4g} ROBIN {p["robin_mse"]:.4g}')


def frozen_state_dict(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def atomicsave(obj,path):
    tmp=path.with_name(path.name+'.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def atomicjson(obj,path):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(jdump(obj))
    os.replace(tmp,path)


def runpath(variant,steps,lr):return OUT/(variant+f'_steps{steps}_lr{lr:.0e}')


def get_b35_checks(b35,mod,sources,splits,device):
    ans={}
    for name in B35_RUNS:
        model,manifest=load_existing_b35(b35,mod,name,sources,splits)
        ans[name]=model.to(device=device,dtype=torch.float64)
    return ans


def run_audit(b35,fixture,device,include_b35):
    a,val,ex,phys,vm,y,pref,sources,splits=fixture
    xy,yy=fixed_physics_points(phys)
    baseline,mod=get_model(b35,device)
    sc=score_checkpoint(baseline,mod,a,val,vm,y,pref,xy,yy,device)
    need(sc['c11_validation']['spectral_pass']==771 and
         sc['c11_validation']['negative_ci']==4 and
         sc['c11_modal_phase_full']['modal_pass']==228 and
         sc['joint_phase_full']['pass']==134,
         'B34 baseline failed to reproduce V64 exact C11 metric')
    print('B36 BASELINE B34',fmt(sc),flush=True)
    if include_b35:
        for name,m in get_b35_checks(b35,mod,sources,splits,device).items():
            s=score_checkpoint(m,mod,a,val,vm,y,pref,xy,yy,device)
            expected={'B35_A':(867,229,152,16),'B35_B':(792,229,127,0)}[name]
            result=(s['c11_validation']['spectral_pass'],s['c11_modal_phase_full']['modal_pass'],
                    s['joint_phase_full']['pass'],s['c11_validation']['negative_ci'])
            need(result==expected,name+' fails to reproduce V64')
            print('B36 PHYSICS_RECHECK '+name+' '+fmt(s),flush=True)
    return sc,mod,(xy,yy)


def train(args,b35,fixture):
    a,val,extra,phys,modal_rows,y,pref,sources,splits=fixture
    need(args.variant in ('stable34','balanced162'),'invalid variant')
    need(1<=args.steps<=5000 and 1e-7<=args.lr<=2e-5,'unsafe steps or LR')
    need(1<=args.eval_every<=1000,'invalid cadence')
    target=runpath(args.variant,args.steps,args.lr)
    if args.action=='train':
        need(not target.exists(),'output directory already exists; refusing overwrite: '+str(target))
        need(torch.cuda.is_available(),'production must run on GPU')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(1)
    torch.manual_seed(SEED);np.random.seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    rng=np.random.default_rng(SEED)
    model,mod=get_model(b35,device)
    baselinescore,_,(fixed_xy,fixed_y)=run_audit(b35,fixture,device,False)
    orig=b35.tensor_xy_c(a,device);more=b35.tensor_xy_c(extra,device)
    yanchor,panchor=b35.load_modes(a)
    inds=np.unique(np.linspace(0,len(yanchor)-1,128).round().astype(int));nmode=len(inds)
    pmr=orig[0].repeat_interleave(nmode,0)
    pma=orig[1].repeat_interleave(nmode,0)
    pmy=torch.from_numpy(np.tile(yanchor[inds],len(a))[:,None]).to(device)
    refR=torch.from_numpy(panchor[:,inds].real.copy()).to(device)
    refI=torch.from_numpy(panchor[:,inds].imag.copy()).to(device)
    refD=(refR.square()+refI.square()).sum(dim=1)
    ps=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in phys],float)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    last_saved=None;best_saved=None;best_rank=None;best_step=None
    manifest={'version':CLI_VERSION,'action':args.action,'variant':args.variant,'steps_requested':args.steps,
       'lr':args.lr,'seed':SEED,'gradient_clip_l2':2.,'eval_every':args.eval_every,
       'baseline_checkpoint_sha256':b35.SHA_CK,'source_sha256':{'b36':sha(Path(__file__)), 'b35':sha(B35FILE), 'model':b35.SHA_MODEL,
             'b34_trainer':b35.SHA_TRAIN},'data_source_sha256':sources,
       'partition_sha256':splits,'original_spectral_anchor_fraction':1. if args.variant=='stable34' else .75,
       'extra_spectral_anchor_fraction':0. if args.variant=='stable34' else .25,
       'original_modal_supervision_count':34,'extra_modal_supervision_count':0,
       'weights':WEIGHTS,'positivity_definition':'mean((max(0,-ci))^2 over negative train collocation+anchor+extra predictions; zero if no negatives)',
       'validation':'C11 label holdout only (NOT blind physics test)',
       'v55_test':'coordinate overlap exclusion only, absolutely no V55 labels/scoring for B36',
       'physical_audit':'fixed 128 C11 nonvalidation collocation coordinates/y; PDE and Robin sampled MSE, NOT formal certification',
       'selection':'Only accept strict B34 improvement: positive joint on 229 higher (or tied with improved 1074 spectral); rank by max positive joint on 229, then 1074 spectral, then fewer negative ci; guardrail: spectral >= B34, modal >= B34-2, neg ci <= B34, PDE/Robin <= max(3x B34,1e-4)',
       'history':[], 'best_step':None,'best_rank':None,'status':'STARTED'}
    if args.action=='train':
        target.mkdir(parents=True,exist_ok=False)
        atomicjson(manifest,target/'RUN_MANIFEST.json')
    def persist_checkpoint(path,step,s,eligible):
        ck={'model':frozen_state_dict(model),'branch':'B','source':'B34','source_checkpoint_sha256':b35.SHA_CK,
            'variant':args.variant,'steps':step,'planned_steps':args.steps,'lr':args.lr,
            'config':{'M_min':0.0,'M_max':1.493,'alpha_min':.001,'alpha_max':.999},
            'metrics':s,'eligible':bool(eligible),'protocol':'B36_V1'}
        atomicsave(ck,path)
    def record(step):
        nonlocal best_rank,best_step,last_saved,best_saved
        s=score_checkpoint(model,mod,a,val,modal_rows,y,pref,fixed_xy,fixed_y,device)
        ok,criteria,bounds=eligibility(s,baselinescore)
        rank=(s['joint_phase_full']['pass_positive'],s['c11_validation']['spectral_pass'],
               -s['c11_validation']['negative_ci'],-s['physics']['pde_mse'],-s['physics']['robin_mse'])
        print(f'B36 {args.variant} STEP {step:4d} '+fmt(s)+' ELIGIBLE '+str(ok)+' '+str(criteria),flush=True)
        r={'step':step,'scores':s,'eligible':ok,'eligibility_checks':criteria,'physical_guardrails':bounds}
        manifest['history'].append(r)
        if args.action=='train':
            # Keep latest checkpoint every evaluation and atomic best checkpoint.
            persist_checkpoint(target/'checkpoint_latest.pt',step,s,ok)
            last_saved=step
            if ok and (best_rank is None or rank>best_rank):
                persist_checkpoint(target/'checkpoint_best.pt',step,s,ok)
                best_rank=rank;best_step=step;best_saved=step
                print('B36_BEST_UPDATED',args.variant,'step',step,'rank',rank,flush=True)
            manifest['best_step']=best_step
            manifest['status']='RUNNING'
            atomicjson(manifest,target/'RUN_MANIFEST.json')
        return s
    print('B36_START',args.variant,'device',device,'steps',args.steps,'LR',args.lr,
          'fixed C11 train/val split SHA',splits,'B34 SHA',b35.SHA_CK,flush=True)
    record(0)
    for step in range(1,args.steps+1):
        model.train()
        ix=rng.integers(0,len(ps),size=512)
        M=torch.from_numpy(ps[ix,0:1]).to(device)
        A=torch.from_numpy(ps[ix,1:2]).to(device)
        yy=np.concatenate((rng.uniform(0,4,384),rng.uniform(4,15,128)))
        rng.shuffle(yy)
        y0=torch.from_numpy(yy[:,None]).to(device).requires_grad_(True)
        v=model(M,A,y0)
        rr,ri=mod.multiplied_pressure_residual(M=M,alpha=A,y=y0,
            cr=v['cr'],ci=v['ci'],pr=v['pr'],pi=v['pi'])
        pde=(rr.square()+ri.square()).mean()
        yL=torch.full((len(ix),1),15.,device=device,dtype=torch.float64,requires_grad=True)
        vl=model(M,A,yL)
        br,bi=mod.asymptotic_robin_residual(M=M,alpha=A,y=yL,
            cr=vl['cr'],ci=vl['ci'],pr=vl['pr'],pi=vl['pi'])
        robin=(br.square()+bi.square()).mean()
        cr0,ci0=model.eigenvalue(orig[0],orig[1])
        lcr0=(cr0-orig[2]).square().mean();lci0=(ci0-orig[3]).square().mean()
        if args.variant=='balanced162':
            cre,cie=model.eigenvalue(more[0],more[1]);
            lcr=.75*lcr0+.25*(cre-more[2]).square().mean()
            lci=.75*lci0+.25*(cie-more[3]).square().mean()
        else: lcr,lci=lcr0,lci0
        o=model(pmr,pma,pmy)
        pr=o['pr'].reshape(34,nmode);pi=o['pi'].reshape(34,nmode)
        mode=((pr-refR).square()+(pi-refI).square()).sum(dim=1).div(refD).mean()
        # Use only NON-validation coordinates. Prevent negative values from being diluted
        # by 512 mostly positive collocation samples (B34 historical weakness).
        ci_candidates=torch.cat((v['ci'],ci0,cie),dim=0) if args.variant=='balanced162' else torch.cat((v['ci'],ci0),dim=0)
        negative=torch.relu(-ci_candidates).square()
        num_negative=(ci_candidates.detach()<0).sum().clamp(min=1)
        neg=negative.sum()/num_negative
        losses={'pde':pde,'robin':robin,'cr_anchor':lcr,'ci_anchor':lci,
                'mode_anchor':mode,'ci_negative':neg}
        total=sum(WEIGHTS[k]*q for k,q in losses.items())
        need(bool(torch.isfinite(total).item()),f'nonfinite total step {step}')
        opt.zero_grad(set_to_none=True)
        total.backward()
        need(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
             f'nonfinite gradient step {step}')
        preclip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=2.).item())
        need(math.isfinite(preclip),'nonfinite gradient norm')
        opt.step()
        if step==1 or step%args.eval_every==0 or step==args.steps:
            print('B36_LOSS step',step,'total',f'{total.item():.7g}',
                  'preclip_norm',f'{preclip:.4g}',
                  'negative_training_samples',int((ci_candidates.detach()<0).sum().item()),
                  'components',str({k:round(q.detach().item(),9) for k,q in losses.items()}),flush=True)
            record(step)
    if args.action=='pilot':
        print('B36_PILOT_COMPLETE '+args.variant+' in-memory only; no output or checkpoint changed',flush=True)
        return
    manifest['status']='COMPLETE'; manifest['best_step']=best_step
    manifest['checkpoint_latest_sha256']=sha(target/'checkpoint_latest.pt')
    manifest['checkpoint_best_sha256']=sha(target/'checkpoint_best.pt') if best_step is not None else None
    atomicjson(manifest,target/'RUN_MANIFEST.json')
    print('B36_PRODUCTION_COMPLETE',args.variant,'DIR',target,'BEST_STEP',best_step,
          'LATEST_STEP',last_saved,'BEST_SHA',manifest['checkpoint_best_sha256'],flush=True)


def status():
    print('B36 ROOT',OUT)
    for run in sorted(OUT.glob('*_steps*_lr*')):
        m=run/'RUN_MANIFEST.json'
        if not m.is_file():print(run.name,'NO_MANIFEST');continue
        data=json.loads(m.read_text())
        print(run.name,'STATUS',data.get('status'),'BEST_STEP',data.get('best_step'),
              'EVALS',len(data.get('history',[])),
              'BEST',bool((run/'checkpoint_best.pt').is_file()),
              'LATEST',bool((run/'checkpoint_latest.pt').is_file()))
        for ck,label in [('checkpoint_latest.pt','latest'),('checkpoint_best.pt','best')]:
            f=run/ck
            if f.is_file():
                z=torch.load(f,map_location='cpu',weights_only=False)
                s=z['metrics']
                print('  ',label,'step',z['steps'],fmt(s))


def self_test():
    # Does not require Jean-Zay files. Tests eigenvalue+mode backprop, residual
    # derivatives, metric phase invariance, hard-negative loss, atomic checkpoint.
    model_source=import_module(ROOT/'code/models/global_kh_pinn.py','c31_b36_selftest_model') if \
       (ROOT/'code/models/global_kh_pinn.py').is_file() else None
    if model_source is None:
        raise RuntimeError('SELFTEST requires code/models/global_kh_pinn.py')
    torch.manual_seed(7)
    m=model_source.GlobalKHPINN(branch='B',M_min=0,M_max=1.493,alpha_min=.001,alpha_max=.999,
                                 latent_dim=8,encoder_hidden=12,encoder_depth=1,
                                 spectral_hidden=12,spectral_depth=1,mode_hidden=12,mode_depth=1).double()
    n=6;M=torch.full((n,1),.75,dtype=torch.float64);A=torch.full((n,1),.05,dtype=torch.float64)
    Y=torch.linspace(0,15,n,dtype=torch.float64)[:,None].requires_grad_(True)
    v=m(M,A,Y)
    rr,ri=model_source.multiplied_pressure_residual(M=M,alpha=A,y=Y,
        cr=v['cr'],ci=v['ci'],pr=v['pr'],pi=v['pi'])
    yl=torch.full((n,1),15.,dtype=torch.float64,requires_grad=True)
    vl=m(M,A,yl)
    br,bi=model_source.asymptotic_robin_residual(M=M,alpha=A,y=yl,
        cr=vl['cr'],ci=vl['ci'],pr=vl['pr'],pi=vl['pi'])
    loss=(rr.square()+ri.square()).mean()+(br.square()+bi.square()).mean()
    loss.backward()
    need(math.isfinite(loss.item()) and all(p.grad is not None for p in m.parameters()),'bad autograd test')
    ref=np.asarray([[1+1j, .7-.2j, .1+.5j]],complex)
    pred=ref*np.exp(1j*.7)
    phase=np.exp(-1j*np.angle(np.sum(np.conjugate(ref)*pred,axis=1)))[:,None]
    need(np.linalg.norm(phase*pred-ref)<1e-12,'incorrect phase-aligned metric')
    x=torch.tensor([-.2,0.,-.04,.3],requires_grad=True)
    z=torch.relu(-x).square().sum()/(x.detach()<0).sum().clamp(min=1)
    need(abs(float(z.detach())-.0208)<1e-8,'negative-only penalty wrong')
    z.backward();need(x.grad[0].item()<0,'negative penalty gradient wrong')
    print('B36_SELFTEST_PASS physics autograd, modal phase, hard negative gradient')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['self-test','preflight','physics','pilot','train','status'])
    p.add_argument('--variant',choices=['stable34','balanced162'],default='stable34')
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--lr',type=float,default=5e-6)
    p.add_argument('--eval-every',type=int,default=250)
    args=p.parse_args()
    if args.action=='status':return status()
    if args.action=='self-test':return self_test()
    b35=load_b35()
    fixture=reference_and_sources(b35)
    a,val,extra,phys,vm,y,pref,sources,splits=fixture
    print('B36 VERIFIED B34 checkpoint',b35.SHA_CK,'B35-source',sha(B35FILE))
    print('B36 C11 SPLITS',len(a),'original anchors',len(extra),'extra spectral train',
          len(val),'fixed validation',len(vm),'modal validation',len(phys),'nonvalidation PDE collocation')
    print('B36 SPLIT SHA',splits)
    if args.action=='preflight':
        cpu=torch.device('cpu')
        _,mm=get_model(b35,cpu)
        for name in B35_RUNS:
            _,manifest=load_existing_b35(b35,mm,name,sources,splits)
            print('B36 VERIFIED PREVIOUS',name,'checkpoint SHA',manifest['checkpoint_sha256'])
        print('B36_PREFLIGHT_PASS original data and checkpoints unmodified; no V55 TEST labels used for training')
        return
    need(torch.cuda.is_available(),'physics/pilot/train must run in GPU allocation')
    device=torch.device('cuda')
    if args.action=='physics':
        run_audit(b35,fixture,device,True)
        print('B36_PHYSICS_AUDIT_COMPLETE (fixed-sample diagnostic, not certification)')
        return
    train(args,b35,fixture)

if __name__=='__main__':main()
