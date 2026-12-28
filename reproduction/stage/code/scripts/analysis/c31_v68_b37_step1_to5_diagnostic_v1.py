#!/usr/bin/env python3
"""C31 V68: reproduce B37-V2 steps 0..5 and diagnose pointwise C11 errors.

Identical B35-A start, seed, minibatches, objective gradients, clipping, and
fresh Adam as B37-V2. Each method's step 1 is compared with the immutable V3
replay checkpoint. No V55 TEST labels, no new long training, no model files.
One new C11-only CSV + manifest per method, never overwrite prior outputs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
V2 = ROOT / 'code/scripts/learning/c31_b37_b35a_pilot_v2.py'
V2_SHA = 'd71d6c6c4f79926a32f6648d4cc0a26e6e01e4dab4b482c47359fc384ff148de'
V3 = ROOT / 'code/scripts/learning/c31_b37_b35a_step1_replay_v3.py'
V3_SHA = '28a180cc45eec29fe1b5cc640cf2622e9ffa9b814d1feb0d1604761408290e79'
V3_ROOT = ROOT / 'results/analysis/C31_B37_B35A_ONE_STEP_REPLAY_V3'
OUT = ROOT / 'results/analysis/C31_V68_B37_STEP1_TO5_DIAGNOSTIC_V1'
B35A_SHA = '8f84cb4e5d5d126aac822467566b6f526a37ed771ff6a61d6740984874a5bf51'
V3_EXPECTED = {
    'pcgrad': {'sha': '9ce7fbc70cc94391af6411b100b7e0a14521d6951d08b33a81121a0308794ec8',
               'spectral': 887, 'joint_pos': 160},
    'vanilla': {'sha': '2a13d4b4a764dd333bc403c42dbd6f8af7125884538d9c932eab9c77c7ab6505',
                'spectral': 879, 'joint_pos': 156},
}
C11_N = 1074
STEPS = 5
LR = 2e-6
REGIONS_ALPHA = [(0, .005), (.005, .01), (.01, .05), (.05, .15), (.15, 1.01)]
REGIONS_M = [(0, .5), (.5, 1), (1, 1.3), (1.3, 1.51)]


def need(cond, msg):
    if not cond:
        raise RuntimeError('V68_STOP: ' + msg)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'cannot import ' + str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def source_check():
    need(ROOT.name == 'Part_III', 'cd "$WORK/Part_III" first')
    for path, expected in ((V2, V2_SHA), (V3, V3_SHA)):
        need(path.is_file(), 'source missing: ' + str(path))
        need(sha256(path) == expected, 'source SHA mismatch: ' + str(path))
    return load_file(V2, 'c31_v68_verified_b37_v2')


def verify_replay(method, splits):
    p = V3_ROOT / method
    manifest_path = p / 'RUN_MANIFEST.json'
    need(manifest_path.is_file(), f'{method}: missing V3 manifest')
    meta = json.loads(manifest_path.read_text())
    ck = p / meta['checkpoint_file']
    need(ck.is_file(), f'{method}: missing V3 checkpoint')
    need(sha256(ck) == meta['checkpoint_sha256'] == V3_EXPECTED[method]['sha'],
         f'{method}: V3 SHA mismatch')
    need(meta['source_b35a_sha256'] == B35A_SHA and meta['partition_sha256'] == splits and
         meta['v2_source_sha256'] == V2_SHA and
         meta['status'] == 'COMPLETE_REPRODUCED_C11_DEV_ONLY' and meta['step'] == 1,
         f'{method}: bad V3 provenance')
    need(meta['observed']['spectral'] == V3_EXPECTED[method]['spectral'] and
         meta['observed']['joint_pos'] == V3_EXPECTED[method]['joint_pos'] and
         meta['observed']['neg_ci'] == 0 and meta['observed']['modal'] == 229,
         f'{method}: bad recorded V3 metrics')
    return ck, meta


def spectral_pointwise(model, rows, device):
    coords = np.asarray([[float(r['Mach']), float(r['alpha'])] for r in rows], float)
    true = np.asarray([complex(float(r['cr_ref']), float(r['ci_ref'])) for r in rows], complex)
    pred = np.empty(len(rows), dtype=np.complex128)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), 256):
            x = torch.as_tensor(coords[i:i+256], device=device, dtype=torch.float64)
            cr, ci = model.eigenvalue(x[:, 0:1], x[:, 1:2])
            pred[i:i+256] = (cr.detach().reshape(-1).cpu().numpy() +
                             1j * ci.detach().reshape(-1).cpu().numpy())
    need(np.isfinite(pred).all() and np.isfinite(true).all() and (np.abs(true) > 0).all(),
         'invalid spectral validation predictions')
    err = np.abs(pred-true)/np.abs(true)
    return {'xy': coords, 'true': true, 'pred': pred,
            'err': err, 'ok': err < .02, 'negative': pred.imag < 0}


def summarize_pointwise(obj):
    t = obj['true']; p = obj['pred']; e = obj['err']
    return {'pass': int(obj['ok'].sum()), 'negative_ci': int(obj['negative'].sum()),
            'complex_abs_mae': float(np.abs(p-t).mean()),
            'complex_rel_mean_pct': float(e.mean()*100),
            'complex_rel_median_pct': float(np.median(e)*100),
            'complex_rel_p90_pct': float(np.quantile(e,.9)*100),
            'complex_rel_p95_pct': float(np.quantile(e,.95)*100),
            'complex_rel_p99_pct': float(np.quantile(e,.99)*100),
            'cr_mae': float(np.abs((p-t).real).mean()),
            'ci_mae': float(np.abs((p-t).imag).mean()),
            'cr_mean_signed_bias': float((p-t).real.mean()),
            'ci_mean_signed_bias': float((p-t).imag.mean())}


def transition(old, new):
    recovered = ~old['ok'] & new['ok']; lost = old['ok'] & ~new['ok']
    margin = np.abs(old['err']-.02)
    dp = new['pred']-old['pred']
    de = new['err']-old['err']
    return {'recovered': int(recovered.sum()), 'lost': int(lost.sum()),
            'recovered_near_0p25_percentage_point': int((recovered & (margin < .0025)).sum()),
            'lost_near_0p25_percentage_point': int((lost & (margin < .0025)).sum()),
            'new_pass': int(new['ok'].sum()),
            'delta_error_pct_p05_p50_p95': [float(x*100) for x in np.quantile(de,[.05,.5,.95])],
            'delta_abs_cr_p50_p95_max': [float(x) for x in np.quantile(abs(dp.real), [.5,.95,1])],
            'delta_abs_ci_p50_p95_max': [float(x) for x in np.quantile(abs(dp.imag), [.5,.95,1])]}


def regions(old, new):
    reports = {}
    for axis, x, bins in [('alpha', old['xy'][:,1], REGIONS_ALPHA),
                          ('Mach', old['xy'][:,0], REGIONS_M)]:
        out = []
        for lo,hi in bins:
            ix = (x >= lo) & (x < hi)
            out.append({'range': [lo,hi], 'n': int(ix.sum()),
                        'before': int((ix & old['ok']).sum()),
                        'after': int((ix & new['ok']).sum()),
                        'recovered': int((ix & ~old['ok'] & new['ok']).sum()),
                        'lost': int((ix & old['ok'] & ~new['ok']).sum())})
        reports[axis] = out
    return reports


def train_anchor_mae(model, anchor_rows, device):
    d = spectral_pointwise(model, anchor_rows, device)
    return {'n': len(anchor_rows), 'pass': int(d['ok'].sum()),
            'cr_mae': float(np.abs((d['pred']-d['true']).real).mean()),
            'ci_mae': float(np.abs((d['pred']-d['true']).imag).mean()),
            'complex_rel_mean_pct': float(d['err'].mean()*100)}


def weighted_batch_components(losses, v2):
    r = {k:float(q.detach().item()) for k,q in losses.items()}
    w = {k:float(v2.WEIGHTS[k]*r[k]) for k in r}
    return {'raw':r, 'weighted':w,
            'spectral_weighted':w['cr_anchor']+w['ci_anchor'],
            'physics_weighted':w['pde']+w['robin'],
            'total_weighted':sum(w.values())}


def prepare():
    v2 = source_check()
    b36, b35, fixture = v2.prepare()
    anchors, val, extra, phys, modal_rows, y, pref, sources, splits = fixture
    need((len(anchors),len(val),len(modal_rows)) == (34, C11_N, 229),
         'unexpected C11 split lengths')
    for method in ('pcgrad','vanilla'):
        verify_replay(method,splits)
    return v2,b36,b35,fixture


def preflight():
    v2,b36,b35,fixture = prepare()
    anchors,val,extra,phys,modal_rows,y,pref,sources,splits = fixture
    _,m = b36.load_existing_b35(b35,b35.load_model(torch.device('cpu'))[1],
                                 'B35_A',sources,splits)
    need(m['checkpoint_sha256'] == B35A_SHA, 'B35-A initial SHA mismatch')
    print('V68_PREFLIGHT_PASS B35A_SHA',B35A_SHA,'V2_SHA',V2_SHA,
          'V3_SHA',V3_SHA,'C11_PARTITIONS',splits,flush=True)


def write_result(folder, rows, records, summary, method, splits, replay_ck):
    need(not folder.exists(), 'diagnostic output already exists: ' + str(folder))
    folder.mkdir(parents=True, exist_ok=False)
    csv_file = folder/'POINTWISE_C11_STEPS_0_TO_5.csv'
    fieldnames = ['method','step','global_index','Mach','alpha','cr_ref','ci_ref',
                  'cr_pred','ci_pred','complex_rel_err_pct','spectral_pass','negative_ci']
    with csv_file.open('x',newline='',encoding='utf-8') as fh:
        w = csv.DictWriter(fh,fieldnames=fieldnames)
        w.writeheader()
        for step,obj in enumerate(records):
            for i,r in enumerate(rows):
                w.writerow({'method':method,'step':step,
                            'global_index':r.get('global_index',str(i)),
                            'Mach':format(float(r['Mach']),'.17g'),
                            'alpha':format(float(r['alpha']),'.17g'),
                            'cr_ref':format(float(r['cr_ref']),'.17g'),
                            'ci_ref':format(float(r['ci_ref']),'.17g'),
                            'cr_pred':format(float(obj['pred'][i].real),'.17g'),
                            'ci_pred':format(float(obj['pred'][i].imag),'.17g'),
                            'complex_rel_err_pct':format(float(obj['err'][i]*100),'.17g'),
                            'spectral_pass':int(bool(obj['ok'][i])),
                            'negative_ci':int(bool(obj['negative'][i]))})
    manifest = {'version':'C31_V68_B37_STEP1_TO5_DIAGNOSTIC_V1',
                'status':'COMPLETE_C11_DEVELOPMENT_DIAGNOSTIC_ONLY',
                'method':method,'seed':20261122,
                'lr':LR,'steps':STEPS,'source_initial_b35a_sha256':B35A_SHA,
                'source_b37_v2_sha256':V2_SHA,'source_b37_v3_sha256':V3_SHA,
                'verified_replay_v3_sha256':sha256(replay_ck),
                'c11_partitions_sha256':splits,
                'pointwise_file':csv_file.name,
                'pointwise_sha256':sha256(csv_file),
                'history':summary,
                'limitations':'C11 development only; no TEST V55 labels; no models saved; mini-batch direction != generalization; fixed collocation PDE/Robin is diagnostic.'}
    mp = folder/'RUN_MANIFEST.json'
    with mp.open('x',encoding='utf-8') as fh:
        json.dump(manifest,fh,indent=2,sort_keys=True,allow_nan=False)
        fh.write('\n')
    print('V68_ARCHIVE_WRITTEN',method,folder,'CSV_SHA256',manifest['pointwise_sha256'],flush=True)


def run(method):
    v2,b36,b35,fixture = prepare()
    anchors,val,extra,phys,modal_rows,y,pref,sources,splits = fixture
    need(torch.cuda.is_available(), 'replay must run on GPU (same as B37-V2/V3)')
    need(method in V3_EXPECTED, 'unknown method')
    target = OUT/method
    need(not target.exists(), 'existing V68 result; refusing overwrite: '+str(target))
    torch.set_num_threads(1)
    torch.manual_seed(v2.SEED)
    np.random.seed(v2.SEED)
    torch.cuda.manual_seed_all(v2.SEED)
    rng = np.random.default_rng(v2.SEED)
    device = torch.device('cuda')
    b34,mod = b36.get_model(b35,device)
    del b34
    model,manifest = b36.load_existing_b35(b35,mod,'B35_A',sources,splits)
    need(manifest['variant']=='joint34' and manifest['checkpoint_sha256']==B35A_SHA,
         'not the frozen B35-A model')
    model = model.to(device=device,dtype=torch.float64)
    orig = b35.tensor_xy_c(anchors,device)
    ya,pa = b35.load_modes(anchors)
    pool = np.asarray([[float(r['Mach']),float(r['alpha'])] for r in phys],float)
    _,_,(fixed_xy,fixed_y) = b36.run_audit(b35,fixture,device,False)
    opt = torch.optim.Adam(model.parameters(),lr=LR)
    replay_ck, replay_manifest = verify_replay(method,splits)
    replay_state = torch.load(replay_ck,map_location='cpu',weights_only=False)['model']
    history=[]; pointwise=[]
    print('V68_START',method,'FROM_B35A_SHA',B35A_SHA,'V3_SHA',sha256(replay_ck),
          'SPLITS_SHA',splits,'steps',STEPS,'lr',LR,'NO_V55_LABELS',flush=True)
    previous=None
    step1=None
    for step in range(STEPS+1):
        if step:
            model.train()
            state = copy.deepcopy(rng.bit_generator.state)
            losses,nneg = v2.losses_batch(model,mod,orig,pool,ya,pa,rng,device)
            need(all(torch.isfinite(x).item() for x in losses.values()),
                 'nonfinite training losses')
            before_losses = weighted_batch_components(losses,v2)
            params,gradsets = v2.source_gradients(model,losses)
            opt.zero_grad(set_to_none=True)
            projection = v2.apply_gradients(model,params,gradsets,method)
            clip = float(torch.nn.utils.clip_grad_norm_(params,max_norm=2.))
            need(math.isfinite(clip),'nonfinite clipped gradient')
            before_params = [p.detach().clone() for p in params]
            named = list(model.named_parameters())
            opt.step()
            actual = v2.actual_adam_effect(before_params,params,gradsets,named)
            # Re-evaluate the EXACT minibatch immediately after Adam, not a new draw.
            same_rng = np.random.default_rng()
            same_rng.bit_generator.state = state
            same_losses,_ = v2.losses_batch(model,mod,orig,pool,ya,pa,same_rng,device)
            after_losses = weighted_batch_components(same_losses,v2)
            batch_d = {'negative_samples_before':nneg,
                       'preclip_grad_norm':clip, 'projection':projection,
                       'actual_adam_direction':actual,
                       'before':before_losses,'after':after_losses,
                       'delta_spectral_weighted':after_losses['spectral_weighted']-before_losses['spectral_weighted'],
                       'delta_physics_weighted':after_losses['physics_weighted']-before_losses['physics_weighted']}
        else:
            batch_d = None
        sc = b36.score_checkpoint(model,mod,anchors,val,modal_rows,y,pref,
                                  fixed_xy,fixed_y,device)
        p = spectral_pointwise(model,val,device)
        pointwise.append(p)
        pq = summarize_pointwise(p)
        need(sc['c11_validation']['spectral_pass']==pq['pass'] and
             sc['c11_validation']['negative_ci']==pq['negative_ci'],
             'independent pointwise metrics disagree with B36 scorer')
        train = train_anchor_mae(model,anchors,device)
        expected = {0:(867,229,147,16),1:(V3_EXPECTED[method]['spectral'],229,
                 V3_EXPECTED[method]['joint_pos'],0)}.get(step)
        observed = (pq['pass'],sc['c11_modal_phase_full']['modal_pass'],
                    sc['joint_phase_full']['pass_positive'],pq['negative_ci'])
        if expected is not None:
            need(observed==expected,f'nonreproducible step {step}: {observed} != {expected}')
        diffstate=None
        if step==1:
            diffs=[float((x.detach().cpu()-replay_state[k]).abs().max())
                   for k,x in model.state_dict().items()]
            diffstate=max(diffs)
            need(diffstate<=1e-10,f'V3 checkpoint tensor mismatch maxdiff={diffstate}')
            print('V68_V3_STEP1_REPRODUCED',method,'max_tensor_abs_diff',diffstate,flush=True)
        against0=transition(pointwise[0],p)
        againstprev=transition(previous,p) if previous is not None else None
        against1=transition(step1,p) if step1 is not None else None
        regional=regions(pointwise[0],p)
        info={'step':step,'spectral':pq,'train34':train,
              'modal_phase_pass':int(sc['c11_modal_phase_full']['modal_pass']),
              'joint_pass':int(sc['joint_phase_full']['pass']),
              'joint_pos':int(sc['joint_phase_full']['pass_positive']),
              'pde_mse':float(sc['physics']['pde_mse']),
              'robin_mse':float(sc['physics']['robin_mse']),
              'vs_B35A_step0':against0,
              'vs_previous_step':againstprev,
              'vs_step1':against1,
              'regions_vs_B35A':regional,
              'train_same_minibatch':batch_d,
              'v3_state_max_abs_diff':diffstate}
        history.append(info)
        summary=('V68_STEP %s %d PASS %d/1074 NEG_CI %d MODAL %d/229 JOINT_POS %d/229 '
                 'ERR_P50 %.6f%% ERR_P95 %.6f%% C11_CR_MAE %.8g C11_CI_MAE %.8g '
                 'TRAIN34_PASS %d PDE %.8g ROBIN %.8g RECOVERED0 %d LOST0 %d' %
                 (method,step,pq['pass'],pq['negative_ci'],info['modal_phase_pass'],
                  info['joint_pos'],pq['complex_rel_median_pct'],pq['complex_rel_p95_pct'],
                  pq['cr_mae'],pq['ci_mae'],train['pass'],info['pde_mse'],
                  info['robin_mse'],against0['recovered'],against0['lost']))
        print(summary,flush=True)
        if batch_d is not None:
            print('V68_BATCH',method,'step',step,'same_batch_delta_spec',
                  format(batch_d['delta_spectral_weighted'],'.9g'),
                  'same_batch_delta_physics',format(batch_d['delta_physics_weighted'],'.9g'),
                  'actual_adam_global_dot_spec',
                  format(actual['all']['spectral_dot_actual_update'],'.9g'),
                  'actual_adam_global_dot_physics',
                  format(actual['all']['physics_dot_actual_update'],'.9g'),
                  'negative_train',nneg,'projection',projection,flush=True)
        if step:
            print('V68_CHANGE',method,'STEP',step,'vs_prev',againstprev,
                  'vs_step1',against1,'vs_B35A',against0,flush=True)
        for row in regional['alpha']:
            print('V68_ALPHA',method,'STEP',step,'range',row['range'],
                  'pass',f"{row['after']}/{row['n']}",
                  'recovered',row['recovered'],'lost',row['lost'],flush=True)
        if step==1:step1=p
        previous=p
    write_result(target,val,pointwise,history,method,splits,replay_ck)
    print('V68_COMPLETE',method,'C11_ONLY','NO_MODEL_CHECKPOINT_WRITTEN',flush=True)


def selftest():
    x={'ok':np.asarray([1,0,1,0],dtype=bool),
       'err':np.asarray([.01,.021,.019,.03]),
       'pred':np.asarray([1+.1j]*4),
       'xy':np.asarray([[.1,.001],[.2,.01],[1.4,.02],[1.48,.12]])}
    y={**x,'ok':np.asarray([1,1,0,0],dtype=bool),
       'err':np.asarray([.01,.019,.021,.03]),
       'pred':np.asarray([1+.101j]*4)}
    z=transition(x,y)
    need(z['recovered']==1 and z['lost']==1 and z['new_pass']==2,'transition math')
    need(sum(q['n'] for q in regions(x,y)['alpha'])==4,'region partition')
    need(abs(z['delta_abs_ci_p50_p95_max'][0]-.001)<1e-12,'prediction difference')
    print('V68_SELFTEST_PASS transitions, percentiles, regions, signed differences',flush=True)


def status():
    for method in V3_EXPECTED:
        folder=OUT/method
        manifest=folder/'RUN_MANIFEST.json'
        if not manifest.is_file():
            print('V68_STATUS',method,'NOT_COMPLETE')
            continue
        m=json.loads(manifest.read_text())
        csvpath=folder/m['pointwise_file']
        need(sha256(csvpath)==m['pointwise_sha256'],'V68 pointwise archive SHA mismatch')
        need(len(m['history'])==6,'expected 0..5 step history')
        a=m['history'][1];b=m['history'][5]
        print('V68_STATUS',method,'PASS step1',a['spectral']['pass'],'step5',b['spectral']['pass'],
              'joint_pos step1',a['joint_pos'],'step5',b['joint_pos'],
              'pointwise_SHA',m['pointwise_sha256'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('self-test','preflight','run','status'))
    parser.add_argument('--method',choices=('pcgrad','vanilla'),default='pcgrad')
    a=parser.parse_args()
    if a.action=='self-test': selftest()
    elif a.action=='preflight': preflight()
    elif a.action=='status': status()
    else: run(a.method)


if __name__=='__main__': main()
