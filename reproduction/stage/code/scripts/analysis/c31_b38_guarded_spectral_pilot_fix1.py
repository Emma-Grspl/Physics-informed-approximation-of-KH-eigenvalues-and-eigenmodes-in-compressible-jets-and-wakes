#!/usr/bin/env python3
"""B38-V1: 5-step PCGrad pilot with train-only safeguards and spectral stability.

Starts from frozen B35-A and *replays* PCGrad step 1 with SHA-equal weights to
V3, then tries steps 2..5. Two variants share RNG/optimizer/code:
  guard:     reject/line-search proposed Adam parameter steps using train-only QC.
  protected: same QC, plus distillation on 512 NONVALIDATION unlabeled C11
             physics coordinates and a trust radius around step-1 eigenvalues.
Reference labels for the 1074 C11 validation points are NEVER used for a
training gradient, line-search decision, or acceptance criterion. They are
read for post-step diagnostics only. V55 file is read by frozen B35.prepare()
ONLY to prove geometric disjointness; V55 labels are unused.
No frozen model or new model checkpoint is written. Development pilot only.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path.cwd()
V68=ROOT/'code/scripts/analysis/c31_v68_b37_step1_to5_diagnostic_v1.py'
V68_SHA='bcc31f9b94f64574bcc6e38cea6fb634e9eb36ebc2b33ce57f99af4d563c35e1'
OUT=ROOT/'results/analysis/C31_B38_GUARDED_SPECTRAL_PILOT_V1'
SEED_TEACHER=20261123
STEPS=5
LR=2e-6
TEACHER_N=512
DISTILL_WEIGHT=100.0
# Absolute eigenvalue change relative to step-1 teacher (not reference error).
TRUST_P95=0.0004
FRACTIONS=(1.,.5,.25,.125,.0625,.03125)
V3_PC_SHA='9ce7fbc70cc94391af6411b100b7e0a14521d6951d08b33a81121a0308794ec8'


def need(ok,msg):
    if not ok: raise RuntimeError('B38_STOP: '+msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def load():
    need(ROOT.name=='Part_III','cd "$WORK/Part_III" first')
    need(V68.is_file() and sha(V68)==V68_SHA,'frozen V68 source mismatch')
    spec=importlib.util.spec_from_file_location('c31_b38_verified_v68',str(V68))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    v2,b36,b35,fixture=mod.prepare()
    return mod,v2,b36,b35,fixture


def choose_unlabeled_teacher(phys,n=TEACHER_N):
    """Geometry-only stratified sample of nonvalidation PDE pool, no labels."""
    coords=np.asarray([(float(r['Mach']),float(r['alpha'])) for r in phys],float)
    need(len(coords)==4329,'unexpected nonvalidation physical pool')
    strata=np.searchsorted(np.asarray([.005,.01,.05,.15]),coords[:,1],side='right')
    rng=np.random.default_rng(SEED_TEACHER)
    chosen=[]
    for k in range(5):
        ids=np.flatnonzero(strata==k)
        chosen.extend(rng.choice(ids,size=min(32,len(ids)),replace=False).tolist())
    rest=np.setdiff1d(np.arange(len(coords)),np.asarray(chosen,dtype=int))
    chosen.extend(rng.choice(rest,size=n-len(chosen),replace=False).tolist())
    chosen=np.asarray(chosen,dtype=int)
    need(len(chosen)==n and len(set(chosen.tolist()))==n,'bad fixed geometry sample')
    out=coords[chosen]
    need(np.isfinite(out).all(),'nonfinite teacher coordinates')
    return out,hashlib.sha256(out.astype('<f8').tobytes()).hexdigest()


def eigenvalues(model,xy,device,with_grad=False):
    xy=torch.as_tensor(xy,device=device,dtype=torch.float64)
    if with_grad:
        cr,ci=model.eigenvalue(xy[:,0:1],xy[:,1:2]); return torch.cat((cr,ci),dim=1)
    with torch.no_grad():
        pieces=[]
        for start in range(0,len(xy),256):
            cr,ci=model.eigenvalue(xy[start:start+256,0:1],xy[start:start+256,1:2])
            pieces.append(torch.cat((cr,ci),dim=1).detach())
        return torch.cat(pieces)


def alpha_bins(rows):
    a=np.asarray([float(r['alpha']) for r in rows])
    return np.searchsorted(np.asarray([.005,.01,.05,.15]),a,side='right')


def training_gate(model,b36,mod,anchors,extra,yr,pr,fixed_xy,fixed_y,
                  teacher_xy,teacher_c,device):
    """NO C11 validation labels used here. Only supervised TRAIN and fixed physics."""
    sa,anchor_ok,_=b36.spectral(model,anchors,device)
    se,extra_ok,neg_extra=b36.spectral(model,extra,device)
    mm,modal_ok=b36.phase_modal(model,anchors,yr,pr,device)
    phy=b36.physics_audit(model,mod,fixed_xy,fixed_y,device)
    pred=eigenvalues(model,teacher_xy,device).detach()
    change=torch.linalg.vector_norm(pred-teacher_c,dim=1).cpu().numpy()
    negatives=int((pred[:,1]<0).sum().item())
    bins=alpha_bins(extra)
    by_bin=[int(np.sum(extra_ok[bins==i])) for i in range(5)]
    result={'train34_pass':sa['spectral_pass'],
       'extra128_pass':se['spectral_pass'],
       'extra128_by_alpha':by_bin,
       'extra128_negative_ci':int(neg_extra.sum()),
       'teacher512_negative_ci':negatives,
       'modal_train34_pass':mm['modal_pass'],
       'pde_mse':phy['pde_mse'],'robin_mse':phy['robin_mse'],
       'teacher_change_p95':float(np.quantile(change,.95)),
       'teacher_change_max':float(np.max(change))}
    need(all(math.isfinite(v) for k,v in result.items() if isinstance(v,float)),'nonfinite gate')
    return result


def gate_checks(candidate,baseline,protected):
    # Fixed step-1 reference, no ratchet across accepted proposals.
    checks={
      'anchors_not_worse':candidate['train34_pass']>=baseline['train34_pass'],
      'extra128_not_worse':candidate['extra128_pass']>=baseline['extra128_pass'],
      'extra128_alpha_bins_allow_one':all(x>=b-1 for x,b in zip(candidate['extra128_by_alpha'],baseline['extra128_by_alpha'])),
      'modal_train_not_worse':candidate['modal_train34_pass']>=baseline['modal_train34_pass'],
      'ci_extra_not_worse':candidate['extra128_negative_ci']<=baseline['extra128_negative_ci'],
      'ci_teacher_not_worse':candidate['teacher512_negative_ci']<=baseline['teacher512_negative_ci'],
      'pde_under_115pct_step1':candidate['pde_mse']<=1.15*baseline['pde_mse'],
      'robin_under_115pct_step1':candidate['robin_mse']<=1.15*baseline['robin_mse'],
    }
    if protected:
        checks['teacher_95pct_change_below_4e-4']=candidate['teacher_change_p95']<=TRUST_P95
    return checks


def safe_json(obj): return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n'


def selftest():
    x={'train34_pass':26,'extra128_pass':75,'extra128_by_alpha':[10,12,15,17,21],
       'modal_train34_pass':34,'extra128_negative_ci':0,'teacher512_negative_ci':0,
       'pde_mse':1e-5,'robin_mse':1e-5,'teacher_change_p95':0.,'teacher_change_max':0.}
    need(all(gate_checks(x,x,True).values()),'baseline must pass')
    y=dict(x,extra128_pass=74)
    need(not all(gate_checks(y,x,False).values()),'TRAIN reference loss must block')
    z=dict(x,teacher_change_p95=0.0005)
    need(all(gate_checks(z,x,False).values()) and not all(gate_checks(z,x,True).values()),'trust radius test')
    k=dict(x,modal_train34_pass=33)
    need(not all(gate_checks(k,x,True).values()),'modal guard test')
    t=torch.tensor([[.4,.0],[.7,.1]],dtype=torch.float64)
    need(abs(torch.linalg.vector_norm(t-t,dim=1).max().item())<1e-15,'teacher delta test')
    # Synthetic Adam full step, interpolation and full state rollback.
    param=torch.nn.Parameter(torch.tensor([1.0],dtype=torch.float64))
    opt=torch.optim.Adam([param],lr=0.1)
    old_param=param.detach().clone()
    old_state=copy.deepcopy(opt.state_dict())
    (param.square().sum()).backward()
    opt.step()
    new_param=param.detach().clone()
    with torch.no_grad():
        param.copy_(old_param+.25*(new_param-old_param))
    need(float(param.item())<float(old_param.item()) and float(param.item())>float(new_param.item()),
         'Adam parameter interpolation')
    with torch.no_grad():param.copy_(old_param)
    opt.load_state_dict(old_state)
    need(torch.equal(param,old_param) and len(opt.state)==0,'failed Adam state rollback')
    print('B38_SELFTEST_PASS train-only QC, spectral radius, Adam interpolation/rollback',flush=True)


def preflight():
    v68,v2,b36,b35,fixture=load()
    a,val,extra,phys,vm,y,pref,sources,splits=fixture
    ck,meta=v68.verify_replay('pcgrad',splits)
    need(sha(ck)==V3_PC_SHA,'V3 PCGrad state changed')
    xy,fprint=choose_unlabeled_teacher(phys)
    need(len(val)==1074 and len(vm)==229 and len(extra)==128,'split changed')
    print('B38_PREFLIGHT_PASS V3_PCGRAD_SHA',V3_PC_SHA,
          'V68_SHA',V68_SHA,'TRAIN_SPLITS',splits,'TEACHER_XY_SHA',fprint,
          'TEACHER_N',len(xy),'NO_V55_TEST_LABELS_FOR_TRAIN_OR_SELECTION',flush=True)


def dev_summary(model,b36,mod,fixture,fixed_xy,fixed_y,device):
    a,val,extra,phys,vm,y,pref,sources,splits=fixture
    score=b36.score_checkpoint(model,mod,a,val,vm,y,pref,fixed_xy,fixed_y,device)
    return {'c11_spectral':score['c11_validation']['spectral_pass'],
        'c11_modal':score['c11_modal_phase_full']['modal_pass'],
        'c11_joint_positive':score['joint_phase_full']['pass_positive'],
        'c11_negative_ci':score['c11_validation']['negative_ci'],
        'pde_mse_fixed':score['physics']['pde_mse'],
        'robin_mse_fixed':score['physics']['robin_mse']}


def run(method):
    need(method in ('guard','protected'),'bad method')
    target=OUT/method
    need(not target.exists(),'existing pilot result, refuse overwrite: '+str(target))
    v68,v2,b36,b35,fixture=load()
    anchors,val,extra,phys,vm,y,pref,sources,splits=fixture
    replay_ck,_=v68.verify_replay('pcgrad',splits)
    need(torch.cuda.is_available(),'GPU required for deterministic replay')
    torch.set_num_threads(1)
    torch.manual_seed(v2.SEED)
    np.random.seed(v2.SEED)
    torch.cuda.manual_seed_all(v2.SEED)
    rng=np.random.default_rng(v2.SEED)
    device=torch.device('cuda')
    baseline_model,mod=b36.get_model(b35,device);del baseline_model
    model,manifest=b36.load_existing_b35(b35,mod,'B35_A',sources,splits)
    model=model.to(device=device,dtype=torch.float64)
    need(manifest['checkpoint_sha256']==v68.B35A_SHA,'B35-A SHA changed')
    orig=b35.tensor_xy_c(anchors,device)
    yr,pr=b35.load_modes(anchors)
    pool=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in phys],dtype=float)
    _,_,(fixed_xy,fixed_y)=b36.run_audit(b35,fixture,device,False)
    teacher_xy,teacher_sha=choose_unlabeled_teacher(phys)
    teacher_coords=torch.as_tensor(teacher_xy,device=device,dtype=torch.float64)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    # Deterministic first step identical to B37-V2/V3; no data-dependent selection.
    model.train()
    losses,nneg=v2.losses_batch(model,mod,orig,pool,yr,pr,rng,device)
    params,gradsets=v2.source_gradients(model,losses)
    opt.zero_grad(set_to_none=True)
    v2.apply_gradients(model,params,gradsets,'pcgrad')
    torch.nn.utils.clip_grad_norm_(params,max_norm=2.)
    opt.step()
    replay_state=torch.load(replay_ck,map_location='cpu',weights_only=False)['model']
    diff=max(float((p.detach().cpu()-replay_state[n]).abs().max()) for n,p in model.state_dict().items())
    need(math.isfinite(diff) and diff <= 1e-14,f'step1 reproducibility failure max abs diff {diff}')
    teacher_c=eigenvalues(model,teacher_coords,device).detach().clone()
    base=training_gate(model,b36,mod,anchors,extra,yr,pr,fixed_xy,fixed_y,teacher_coords,teacher_c,device)
    dev0=dev_summary(model,b36,mod,fixture,fixed_xy,fixed_y,device)
    need((dev0['c11_spectral'],dev0['c11_modal'],dev0['c11_joint_positive'],dev0['c11_negative_ci'])
         ==(887,229,160,0),'step1 C11 baseline differs')
    history=[{'step':1,'decision':'CERTIFIED_REPLAY','train_gate':base,'dev_only':dev0}]
    print('B38_START',method,'FROM B35_A deterministic PCGRAD step1','MAXDIFF',diff,
          'C11_DEV',dev0,'TRAIN_GATE',base,'TEACHER_XY_SHA',teacher_sha,
          'C11_VALIDATION_NOT_USED_FOR_GRADIENTS_OR_GATING',flush=True)
    for step in range(2,STEPS+1):
        # One shared deterministic draw per step, independent of backtracking count.
        model.train()
        losses,nneg=v2.losses_batch(model,mod,orig,pool,yr,pr,rng,device)
        params=list(model.parameters())
        optional_teacher=0.
        if method=='protected':
            prediction=eigenvalues(model,teacher_coords,device,with_grad=True)
            kd=(prediction-teacher_c).square().sum(dim=1).mean()
            optional_teacher=float(kd.detach().item())
            teacher_grads=torch.autograd.grad(DISTILL_WEIGHT*kd,params,
                   retain_graph=True,allow_unused=True)
        else:
            teacher_grads=[None]*len(params)
        params,gradsets=v2.source_gradients(model,losses)
        opt.zero_grad(set_to_none=True)
        projected=v2.apply_gradients(model,params,gradsets,'pcgrad')
        for p,g in zip(params,teacher_grads):
            if g is not None: p.grad.add_(g.detach())
        preclip=float(torch.nn.utils.clip_grad_norm_(params,max_norm=2.))
        need(math.isfinite(preclip),'nonfinite gradient')
        old_params=[p.detach().clone() for p in params]
        old_optimizer=copy.deepcopy(opt.state_dict())
        opt.step()
        proposed=[p.detach().clone() for p in params]
        attempts=[];accepted=None; accepted_metric=None
        for frac in FRACTIONS:
            with torch.no_grad():
                for p,x,y0 in zip(params,old_params,proposed):p.copy_(x+frac*(y0-x))
            candidate=training_gate(model,b36,mod,anchors,extra,yr,pr,
                      fixed_xy,fixed_y,teacher_coords,teacher_c,device)
            checks=gate_checks(candidate,base,method=='protected')
            passed=all(checks.values())
            attempts.append({'fraction':frac,'passed':passed,'checks':checks,
                'train34':candidate['train34_pass'],'extra128':candidate['extra128_pass'],
                'modal34':candidate['modal_train34_pass'],'teacher_p95':candidate['teacher_change_p95'],
                'pde_mse':candidate['pde_mse'],'robin_mse':candidate['robin_mse']})
            if passed:
                accepted=frac;accepted_metric=candidate;break
        if accepted is None:
            with torch.no_grad():
                for p,x in zip(params,old_params):p.copy_(x)
            opt.load_state_dict(old_optimizer)
            chosen=training_gate(model,b36,mod,anchors,extra,yr,pr,
                   fixed_xy,fixed_y,teacher_coords,teacher_c,device)
            decision='REJECT_ROLLBACK'
        else:
            chosen=accepted_metric
            decision='ACCEPT_BACKTRACK' if accepted<1 else 'ACCEPT_FULL'
        # Diagnostic C11 happens only AFTER the training-only acceptance decision.
        dev=dev_summary(model,b36,mod,fixture,fixed_xy,fixed_y,device)
        obj={'step':step,'decision':decision,'accepted_fraction':accepted,
            'teacher_raw_mse_at_step_start':optional_teacher,'train_negative_minibatch':nneg,
            'preclip_grad_norm':preclip,'projection':projected,
            'candidates':attempts,'train_gate':chosen,'dev_only':dev}
        history.append(obj)
        print('B38_STEP',method,step,'DECISION',decision,'FRACTION',accepted,
              'TRAIN',chosen,'C11_DEV_ONLY',dev,'REJECTIONS',
              [{ 'fraction':u['fraction'],'failed': [k for k,v in u['checks'].items() if not v]}
               for u in attempts if not u['passed']],flush=True)
    # Write diagnostic artifacts ONLY, and do not select based on C11.
    need(not target.exists(),'existing directory appeared during pilot')
    target.mkdir(parents=True,exist_ok=False)
    manifest={'protocol':'C31_B38_GUARDED_SPECTRAL_PILOT_V1',
         'status':'COMPLETE_DIAGNOSTIC_ONLY_NO_CHECKPOINT',
         'method':method,'source_sha256':{'v68':V68_SHA,'b35a':v68.B35A_SHA,'v3_pcgrad':V3_PC_SHA},
         'partition_sha256':splits,'teacher_coordinate_sha256':teacher_sha,
         'steps_after_certified_step1':4,'adam_lr':LR,'allowed_step_fractions':list(FRACTIONS),
         'distillation_weight':DISTILL_WEIGHT if method=='protected' else 0,
         'teacher_p95_radius':TRUST_P95 if method=='protected' else None,
         'history':history,
         'limitations':'No V55 TEST labels in training. C11 validation labels are development-only and not used in gradients/gates. Prior B35 studies did inspect C11. No model checkpoint saved; guards on TRAIN cannot certify generalization; physical check sample only.'}
    with (target/'RUN_MANIFEST.json').open('x',encoding='utf-8') as f:f.write(safe_json(manifest))
    print('B38_PILOT_COMPLETE',method,'OUTPUT',target,'C11_DEV_FINAL',history[-1]['dev_only'],
          'NO_CHECKPOINT_CREATED',flush=True)


def status():
    for method in ('guard','protected'):
        p=OUT/method/'RUN_MANIFEST.json'
        if not p.is_file():
            print('B38_STATUS',method,'NOT_COMPLETE');continue
        m=json.loads(p.read_text())
        need(m['status']=='COMPLETE_DIAGNOSTIC_ONLY_NO_CHECKPOINT','invalid manifest')
        need(len(m['history'])==5,'invalid history length')
        print('B38_STATUS',method,'PASS','accepted_steps',
              sum(r.get('accepted_fraction') is not None for r in m['history'][1:]),
              'FINAL',m['history'][-1]['dev_only'],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('self-test','preflight','pilot','status'))
    ap.add_argument('--method',choices=('guard','protected'),default='guard')
    args=ap.parse_args()
    if args.action=='self-test':selftest()
    elif args.action=='preflight':preflight()
    elif args.action=='pilot':run(args.method)
    else:status()

if __name__=='__main__':main()
