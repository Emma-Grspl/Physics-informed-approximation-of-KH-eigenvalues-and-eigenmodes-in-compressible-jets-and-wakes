#!/usr/bin/env python3
"""Deterministic B37-V2 one-step replay and archival, with strict science gate.
Never overwrites or edits B34/B35/B36/B37-V1/V2 and never trains on V55 labels.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path.cwd()
V2_SOURCE=ROOT/'code/scripts/learning/c31_b37_b35a_pilot_v2.py'
V2_SHA='d71d6c6c4f79926a32f6648d4cc0a26e6e01e4dab4b482c47359fc384ff148de'
OUT=ROOT/'results/analysis/C31_B37_B35A_ONE_STEP_REPLAY_V3'
EXPECTED={
  'pcgrad': {'spectral':887, 'modal':229, 'joint_pos':160, 'neg_ci':0},
  'vanilla':{'spectral':879, 'modal':229, 'joint_pos':156, 'neg_ci':0},
}

def need(ok,msg):
    if not ok: raise RuntimeError('V3_STOP: '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def load_v2():
    need(ROOT.name=='Part_III','cd "$WORK/Part_III" first')
    need(V2_SOURCE.is_file() and sha(V2_SOURCE)==V2_SHA, 'B37-V2 source SHA differs')
    spec=importlib.util.spec_from_file_location('c31_b37_frozen_v2_replay',str(V2_SOURCE))
    v2=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=v2
    spec.loader.exec_module(v2)
    return v2

def score_triplet(sc):
    c=sc['c11_validation']; m=sc['c11_modal_phase_full']; j=sc['joint_phase_full']
    return {'spectral':int(c['spectral_pass']), 'modal':int(m['modal_pass']),
            'joint_pos':int(j['pass_positive']), 'neg_ci':int(c['negative_ci'])}

def atomic_write_json(path, obj):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(temp,path)

def replay(method):
    v2=load_v2()
    b36,b35,fixture=v2.prepare()
    anchors,val,extra,phys,modal_rows,y,pref,sources,splits=fixture
    need(torch.cuda.is_available(),'GPU needed for deterministic same-environment replay')
    torch.set_num_threads(1)
    torch.manual_seed(v2.SEED); np.random.seed(v2.SEED); torch.cuda.manual_seed_all(v2.SEED)
    rng=np.random.default_rng(v2.SEED)
    device=torch.device('cuda')
    b34,mod=b36.get_model(b35,device); del b34
    model,base_manifest=b36.load_existing_b35(b35,mod,'B35_A',sources,splits)
    model=model.to(device=device,dtype=torch.float64)
    need(base_manifest['variant']=='joint34','wrong B35-A source')
    orig=b35.tensor_xy_c(anchors,device)
    yr,pr=b35.load_modes(anchors)
    pool=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in phys],dtype=float)
    b34_base,_,(fixed_xy,fixed_y)=b36.run_audit(b35,fixture,device,False)
    def evaluate():
        return b36.score_checkpoint(model,mod,anchors,val,modal_rows,y,pref,
                                    fixed_xy,fixed_y,device)
    initial=evaluate()
    need(score_triplet(initial)=={'spectral':867,'modal':229,'joint_pos':147,'neg_ci':16},
         'B35-A baseline score changed')
    opt=torch.optim.Adam(model.parameters(),lr=2e-6)
    model.train()
    losses,nneg=v2.losses_batch(model,mod,orig,pool,yr,pr,rng,device)
    need(all(bool(torch.isfinite(q).item()) for q in losses.values()),'nonfinite batch loss')
    params,gradsets=v2.source_gradients(model,losses)
    opt.zero_grad(set_to_none=True)
    proj=v2.apply_gradients(model,params,gradsets,method)
    clip=float(torch.nn.utils.clip_grad_norm_(params,max_norm=2.).item())
    opt.step()
    score=evaluate()
    observed=score_triplet(score)
    print('V3_REPLAY_OBSERVED',method,'step=1',observed,'expected',EXPECTED[method],flush=True)
    print('V3_REPLAY_PHYSICS',method,score['physics'],'train_neg_batch',nneg,'preclip_norm',clip,flush=True)
    # Never save an unverified replay, even if it happens to look good.
    need(observed==EXPECTED[method],'replay differs from the original V2 job (not saving)')
    pde=score['physics']['pde_mse']; robin=score['physics']['robin_mse']
    need(pde <= 1.25*initial['physics']['pde_mse'] and
         robin <= 1.25*initial['physics']['robin_mse'],
         'physics guardrails fail (not saving)')
    need(observed['spectral']>=867 and observed['modal']>=229 and
         observed['joint_pos']>147 and observed['neg_ci']<=4,
         'B35A-derived acceptance checks fail (not saving)')
    target=OUT/method
    need(not target.exists(), f'output exists: {target}; no overwrite allowed')
    target.mkdir(parents=True,exist_ok=False)
    state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    obj={'model':state,'config':{'M_min':0.0,'M_max':1.493,'alpha_min':.001,'alpha_max':.999},
         'branch':'B','source':'B35_A','protocol':'C31_B37_V3_STEP1_REPLAY',
         'method':method,'steps':1,'lr':2e-6,'source_b35a_checkpoint_sha256':base_manifest['checkpoint_sha256'],
         'v2_source_sha256':V2_SHA, 'partition_sha256':splits, 'metrics':score}
    ck=target/'checkpoint_step1.pt'
    temp=target/'checkpoint_step1.pt.tmp'
    torch.save(obj,temp);os.replace(temp,ck)
    digest=sha(ck)
    manifest={'status':'COMPLETE_REPRODUCED_C11_DEV_ONLY','protocol':'C31_B37_V3_STEP1_REPLAY',
         'method':method,'step':1,'lr':2e-6,'seed':v2.SEED,
         'checkpoint_sha256':digest,
         'checkpoint_file':ck.name,'source_b35a_sha256':base_manifest['checkpoint_sha256'],
         'v2_source_sha256':V2_SHA,'partition_sha256':splits,
         'observed':observed,'physics':score['physics'],'initial':score_triplet(initial),
         'sampled_negative_count':nneg,'preclip_grad_norm':clip,
         'projections':proj,
         'limitations':'C11 development validation; 1 step only; NOT 99% validated; NOT blind TEST; NOT a certified scientific model'}
    atomic_write_json(target/'RUN_MANIFEST.json',manifest)
    print('V3_STEP1_REPLAY_PASS',method,'CHECKPOINT',ck,'SHA256',digest,flush=True)

def verify(method):
    target=OUT/method
    manifest=json.loads((target/'RUN_MANIFEST.json').read_text())
    ck=target/manifest['checkpoint_file']
    need(sha(ck)==manifest['checkpoint_sha256'],'checkpoint SHA invalid')
    data=torch.load(ck,map_location='cpu',weights_only=False)
    need(data['method']==method and data['steps']==1 and data['v2_source_sha256']==V2_SHA,
         'checkpoint metadata mismatch')
    print('V3_VERIFY_PASS',method,manifest['observed'],'SHA256',sha(ck),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('self-test','preflight','replay','verify'))
    p.add_argument('--method',choices=('pcgrad','vanilla'),default='pcgrad')
    a=p.parse_args()
    if a.action=='self-test':
        need(EXPECTED['pcgrad']['spectral']>EXPECTED['vanilla']['spectral'],'expected ranking')
        need(EXPECTED['pcgrad']['joint_pos']>EXPECTED['vanilla']['joint_pos'],'expected ranking joint')
        print('V3_SELFTEST_PASS')
    elif a.action=='preflight':
        v2=load_v2(); b36,b35,fixture=v2.prepare()
        model,manifest=b36.load_existing_b35(b35,b35.load_model(torch.device('cpu'))[1],
                                               'B35_A',fixture[-2],fixture[-1])
        print('V3_PREFLIGHT_PASS B35A_SHA',manifest['checkpoint_sha256'],
              'V2_SHA',V2_SHA,'C11_SPLIT_SHA',fixture[-1],flush=True)
    elif a.action=='replay':replay(a.method)
    else:verify(a.method)

if __name__=='__main__': main()
