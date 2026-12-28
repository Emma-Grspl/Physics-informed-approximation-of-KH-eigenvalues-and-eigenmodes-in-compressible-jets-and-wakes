#!/usr/bin/env python3
"""Frozen Part III inference. Workers never load P2 spectral or modal labels."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNTIME = HERE/'runtime'
RELEASE_SHA = 'f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
REFERENCE_SHA = '90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922'
GEOMETRY_SHA = '92b066fc33732aae079a350b50d7b4fca45a5414b6fa68addc53db46cbcd8139'
PRIMARY_SHA = 'c24c96db2b4802b3853523c7ddbcbe1718bea1d8d62b6b03c92ad3a64cf53197'
Y = np.linspace(-15., 15., 751)
Y241 = np.linspace(-12., 12., 241)


def need(ok, message):
    if not bool(ok):
        raise RuntimeError('P2_DIRECT_STOP: '+str(message))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    need(Path(path).is_file() and sha(path) == expected, 'SHA '+str(path))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def csvwrite(path, data, fields=None):
    if fields is None:
        need(bool(data), 'empty CSV without fields')
        fields = list(data[0])
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def imp(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bundle():
    bindings = {}
    for line in (HERE/'BUNDLE.sha256').read_text().splitlines():
        h, name = line.split('  ', 1)
        verify(HERE/name, h)
        bindings[name] = h
    need(bindings.get('predict.py') == sha(__file__), 'worker not in bundle')
    return sha(HERE/'BUNDLE.sha256')


def region(M, alpha):
    return ('M0' if M < 1 else 'M1' if M < 1.4 else 'M2')+('_LOW' if alpha <= .1 else '_HIGH')


def coords():
    verify(HERE/'geometry/PRIMARY.csv', PRIMARY_SHA)
    verify(HERE/'geometry/MANIFEST.json', GEOMETRY_SHA)
    out = []
    for x in rows(HERE/'geometry/PRIMARY.csv'):
        out.append(dict(sample_id=int(x['sample_id']), branch=x['branch'], Mach=float(x['Mach']), alpha=float(x['alpha'])))
    need(len(out) == 2000 and len({r['sample_id'] for r in out}) == 2000, 'primary count')
    for b, lo in [('A',10000), ('B',11200)]:
        need([r['sample_id'] for r in out if r['branch'] == b] == list(range(lo,lo+1000)), 'primary IDs '+b)
    return out


def baseline_predictions(train, query, baseline):
    # Same P1 arithmetic; only the query population is new.
    output = []
    for model, (b, _, _, dm, da) in baseline.SPECS.items():
        for r in query:
            if r['branch'] != b:
                continue
            M, a = r['Mach'], r['alpha']
            e = int(b == 'B' and a > .1)
            anchors = train[model][e]
            d = [((M-t[1])/dm)**2+((a-t[2])/da)**2 for t in anchors]
            j = min(range(len(anchors)), key=lambda k:(d[k],anchors[k][0]))
            near = anchors[j]
            if d[j] < 1e-20:
                cr, ci = near[3:5]
            else:
                w = [max(v,1e-18)**-2 for v in d]
                sw = math.fsum(w)
                cr = math.fsum(v*t[3] for v,t in zip(w,anchors))/sw
                ci = math.fsum(v*t[4] for v,t in zip(w,anchors))/sw
            for method, c1, c2 in [('NEAREST',near[3],near[4]),('IDW',cr,ci)]:
                need(math.isfinite(c1) and math.isfinite(c2) and c2 > 0, 'baseline finite')
                output.append(dict(model=model, method=method, **r, expert=e, n_local=len(anchors), nearest_anchor_id=near[0], nearest_d2=d[j], cr_pred=c1, ci_pred=c2))
    need(len(output) == 6000, 'baseline coverage')
    return output


def prepare(stage, reference, out):
    need(not out.exists(), 'output already exists')
    bh = bundle()
    stage, reference = stage.resolve(), reference.resolve()
    verify(stage/'_release/RELEASE.sha256', RELEASE_SHA)
    sealed = {n:h for h,n in (line.split('  ',1) for line in (stage/'_release/RELEASE.sha256').read_text().splitlines())}
    sources = read(HERE/'SOURCE_BINDINGS.json')
    for name,h in sources.items():
        need(sealed.get(name) == h, 'source outside sealed release '+name)
        verify(stage/name,h)
        verify(RUNTIME/name,h)
    verify(reference/'MANIFEST.json', REFERENCE_SHA)
    rm = read(reference/'MANIFEST.json')
    need(rm['status'] == 'P2_PRIMARY_ALL_CERTIFIED' and rm['n_primary'] == rm['n_certified'] == 2000 and rm['n_review'] == 0, 'reference gate')
    need(rm['geometry_sha256'] == GEOMETRY_SHA and rm['neural_inference'] == 0 and not rm['reserve_used'], 'reference scope')
    # Byte verification only: no parsing of P2 reference eigenvalues or modes here.
    for name,h in rm['artifacts'].items():
        verify(reference/name,h)
    query = coords()
    models = read(HERE/'CHECKPOINTS.json')
    need(len(models) == 9 and [r['task'] for r in models] == list(range(9)), 'model count')
    panel = []
    model_inputs = {}
    for rec in models:
        cp, em = stage/rec['checkpoint'], stage/rec['evaluation_manifest']
        need(sealed.get(rec['checkpoint']) == rec['checkpoint_sha256'], 'checkpoint seal')
        need(sealed.get(rec['evaluation_manifest']) == rec['evaluation_sha256'], 'evaluation manifest seal')
        verify(cp,rec['checkpoint_sha256'])
        verify(em,rec['evaluation_sha256'])
        m = read(em)
        need(m['budget'] == dict(spectral=rec['budget'], modal=rec['budget'], unique_coordinates=rec['budget'], spectral_only=0), 'historical budget')
        need(rec['checkpoint_sha256'] in m['source_sha256'].values(),'checkpoint not committed by historical evaluation')
        table = em.parent/'POINTWISE.csv'
        oldhash = m['artifacts_sha256']['POINTWISE.csv']
        verify(table,oldhash)
        model_inputs[str(table.relative_to(stage))] = oldhash
        old = rows(table)
        need(len(old) == 2000 and len({int(x['sample_id']) for x in old}) == 2000, 'historical replay table')
        bins = defaultdict(list)
        for x in old:
            need(x.get('branch',rec['branch']) == rec['branch'], 'historical branch')
            bins[region(float(x['Mach']),float(x['alpha']))].append(x)
        # Geometry-only historical canaries, never selected by accuracy.
        for name, group in sorted(bins.items()):
            group.sort(key=lambda x:int(x['sample_id']))
            x = group[len(group)//2]
            panel.append(dict(task=rec['task'], model=rec['model'], seed=rec['seed'], branch=rec['branch'], sample_id=int(x['sample_id']), Mach=float(x['Mach']), alpha=float(x['alpha']), cr_pred=float(x['cr_pred']), ci_pred=float(x['ci_pred']), region=name))
        print('CHECKPOINT_SHA_PASS',rec['model'],rec['seed'],flush=True)
    baseline = imp(HERE/'baseline_original.py','p2_baseline_original')
    assignments = {}
    for key,v in read(HERE/'BASELINE_ASSIGNMENTS.json').items():
        need(sealed.get(v['path']) == v['sha256'], 'TRAIN assignment seal')
        verify(stage/v['path'],v['sha256'])
        model, seed = key.rsplit('_',1)
        assignments[model,int(seed)] = (stage/v['path']).read_bytes()
        model_inputs[v['path']] = v['sha256']
    train, train_table = baseline.training((HERE/'FINAL_TRAIN_COORDINATES.csv').read_bytes(), assignments)
    initial = baseline_predictions(train,query,baseline)
    out.mkdir()
    (out/'chunks').mkdir()
    (out/'logs').mkdir()
    csvwrite(out/'QUERY_COORDINATES.csv',query)
    csvwrite(out/'TRAIN.csv',train_table)
    csvwrite(out/'INITIALIZATIONS.csv',initial)
    write(out/'HISTORICAL_CANARIES.json',panel)
    plan = dict(status='P2_DIRECT_RUNTIME_FROZEN', stage=str(stage), reference=str(reference), release_sha256=RELEASE_SHA, reference_manifest_sha256=REFERENCE_SHA, reference_artifacts=rm['artifacts'], geometry_sha256=GEOMETRY_SHA, primary_sha256=PRIMARY_SHA, bundle_sha256=bh, worker_sha256=sha(__file__), protocol_sha256=sha(HERE/'PROTOCOL.json'), models=models, source_bindings=sources, model_input_bindings=model_inputs, inputs={n:sha(out/n) for n in ('QUERY_COORDINATES.csv','TRAIN.csv','INITIALIZATIONS.csv','HISTORICAL_CANARIES.json')}, direct_predictions=9000, baseline_initializations=6000, training_updates=0, new_shooting=0, reserve_used=False, reference_labels_in_worker_inputs=False)
    write(out/'PLAN.json',plan)
    write(out/'PLAN_SHA.json',dict(sha256=sha(out/'PLAN.json')))
    print('P2_DIRECT_PREPARE_PASS 9 MODELS 9000 DIRECT 6000 BASELINE_INITIALIZATIONS',sha(out/'PLAN.json'),flush=True)


def getplan(out):
    ph = read(out/'PLAN_SHA.json')['sha256']
    verify(out/'PLAN.json',ph)
    p = read(out/'PLAN.json')
    need(p['worker_sha256'] == sha(__file__) and p['bundle_sha256'] == bundle(), 'runtime changed')
    need(p['models'] == read(HERE/'CHECKPOINTS.json') and p['protocol_sha256'] == sha(HERE/'PROTOCOL.json'), 'protocol changed')
    for name,h in p['inputs'].items():
        verify(out/name,h)
    verify(Path(p['stage'])/'_release/RELEASE.sha256',p['release_sha256'])
    return p,ph


def runtime():
    # Retain stdlib code's interactive APIs while exposing the verified model package.
    import code
    code.__path__ = [str(RUNTIME/'code')]
    sys.path.insert(0,str(RUNTIME))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    audit = imp(RUNTIME/'code/scripts/analysis/c32_anchor_audit_v1.py','p2_original_predictor')
    b0 = imp(RUNTIME/'code/scripts/learning/c41_b0_spatial_adapter_v1.py','p2_original_b0')
    local = imp(RUNTIME/'code/scripts/learning/c41_b1_local_ci_v1.py','p2_original_local_ci')
    return torch,audit,b0,local


def load_models(rec, stage, rt):
    torch,audit,b0,local = rt
    path = stage/rec['checkpoint']
    verify(path,rec['checkpoint_sha256'])
    cp = torch.load(path,map_location='cpu',weights_only=False)
    if rec['branch'] == 'A':
        from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
        need(cp['seed'] == rec['seed'] and cp['N'] == 27 and cp['initialization'] == 'FROM_SCRATCH','A metadata')
        models = [GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.,M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998).double()]
        models[0].load_state_dict(cp['model'],strict=True)
    else:
        from code.models.global_kh_pinn import GlobalKHPINN
        n = rec['budget']
        need(cp['seed'] == rec['seed'] and cp['branch'] == 'B' and cp['atlas'] == 'C2' and cp['b0_kind'] == cp['arm'] == 'LINEAR','B metadata')
        need(cp['budget'] == dict(spectral=n,modal=n,unique_coordinates=n,spectral_only=0),'B budget')
        models = [b0.new_model('LINEAR'),GlobalKHPINN(branch='B',M_min=0.,M_max=1.493,alpha_min=.001,alpha_max=.999).double()]
        for e,m in enumerate(models):
            m.load_state_dict(cp['models'][f'expert_{e}'],strict=True)
        local.attach_local_ci(models[1],cp['local_ci'])
    for m in models:
        m.eval().requires_grad_(False)
    return models


def state_digest(models):
    h = hashlib.sha256()
    for i,m in enumerate(models):
        for key,t in sorted(m.state_dict().items()):
            h.update(str((i,key,str(t.dtype),tuple(t.shape))).encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def smoke(out):
    p,ph = getplan(out)
    need(not (out/'SMOKE_PASS.json').exists(),'smoke already committed')
    rt = runtime()
    panel = read(out/'HISTORICAL_CANARIES.json')
    results = []
    for rec in p['models']:
        models = load_models(rec,Path(p['stage']),rt)
        before = state_digest(models)
        for x in panel:
            if x['task'] != rec['task']:
                continue
            e = int(rec['branch'] == 'B' and x['alpha'] > .1)
            c,pp,qq = rt[1].predict(models[e],x['Mach'],x['alpha'])
            delta = abs(c-complex(x['cr_pred'],x['ci_pred']))
            need(delta <= 1e-12,'historical spectrum replay '+str((rec['model'],rec['seed'],x['sample_id'],delta)))
            need(pp.shape == qq.shape == (751,) and np.isfinite(pp).all() and np.isfinite(qq).all(),'smoke mode')
            need(abs(pp[400]-1) <= 1e-12,'smoke gauge')
            results.append(dict(model=rec['model'],seed=rec['seed'],sample_id=x['sample_id'],expert=e,delta_c=delta))
        need(state_digest(models) == before,'smoke model mutation')
        print('P2_MODEL_CANARY_PASS',rec['model'],rec['seed'],flush=True)
    write(out/'SMOKE_PASS.json',dict(status='ALL_NINE_MODELS_HISTORICAL_REPLAY_PASS',plan_sha256=ph,worker_sha256=sha(__file__),historical_canaries=len(results),results=results,neural_p2_predictions=0))


def check_smoke(out,ph):
    m = read(out/'SMOKE_PASS.json')
    need(m['status'] == 'ALL_NINE_MODELS_HISTORICAL_REPLAY_PASS' and m['plan_sha256'] == ph and m['worker_sha256'] == sha(__file__),'smoke gate')


def worker(out, task):
    p,ph = getplan(out)
    check_smoke(out,ph)
    need(0 <= task < 9,'task index')
    rec = p['models'][task]
    dest = out/'chunks'/f'{task:03d}'
    need(not dest.exists(),'chunk already exists')
    query = [r for r in rows(out/'QUERY_COORDINATES.csv') if r['branch'] == rec['branch']]
    need(len(query) == 1000,'worker coordinates')
    rt = runtime()
    models = load_models(rec,Path(p['stage']),rt)
    before = state_digest(models)
    pp = np.full((1000,751),np.nan+1j*np.nan)
    qq = pp.copy()
    cc = np.full(1000,np.nan+1j*np.nan)
    diagnostics = []
    for j,x in enumerate(query):
        M,alpha = float(x['Mach']),float(x['alpha'])
        e = int(rec['branch'] == 'B' and alpha > .1)
        error = None
        start = time.perf_counter()
        try:
            c,u,v = rt[1].predict(models[e],M,alpha)
            cc[j],pp[j],qq[j] = c,u,v
            need(np.isfinite(c) and np.isfinite(u).all() and np.isfinite(v).all(),'nonfinite prediction')
            status = 'PREDICTED'
        except Exception:
            error = traceback.format_exc(limit=5)
            status = 'PREDICTION_ERROR'
            # Preserve a separately available spectral output from the same frozen model.
            try:
                with rt[0].no_grad():
                    cr,ci = models[e].eigenvalue(rt[1].T([[M]]),rt[1].T([[alpha]]))
                    cc[j] = complex(cr.item(),ci.item())
            except Exception:
                pass
        diagnostics.append(dict(sample_id=int(x['sample_id']),Mach=M,alpha=alpha,expert=e,status=status,error=error,predict_total_s=time.perf_counter()-start))
        if (j+1)%100 == 0:
            print('P2_DIRECT_PROGRESS',rec['model'],rec['seed'],j+1,'/ 1000',flush=True)
    need(state_digest(models) == before,'model state changed')
    temp = Path(tempfile.mkdtemp(prefix=f'.{task:03d}_',dir=out/'chunks'))
    np.savez_compressed(temp/'PREDICTIONS.npz',sample_id=np.array([int(x['sample_id']) for x in query]),xy=np.array([[float(x['Mach']),float(x['alpha'])] for x in query]),y=Y,cr=cc.real,ci=cc.imag,p_real=pp.real,p_imag=pp.imag,q_real=qq.real,q_imag=qq.imag,expert=np.array([r['expert'] for r in diagnostics],dtype=np.int64))
    write(temp/'RESULT.json',dict(status='P2_DIRECT_OUTPUT_COMPLETE',task=task,model=rec,plan_sha256=ph,worker_sha256=sha(__file__),predictions_sha256=sha(temp/'PREDICTIONS.npz'),n=1000,counts=dict(Counter(r['status'] for r in diagnostics)),state_before_sha256=before,state_after_sha256=state_digest(models),diagnostics=diagnostics,environment=dict(python=platform.python_version(),torch=rt[0].__version__,numpy=np.__version__,host=platform.node(),threads=rt[0].get_num_threads()),reference_labels_read=False,training_updates=0,new_shooting=0))
    temp.rename(dest)
    print('P2_DIRECT_TASK_COMPLETE',task,rec['model'],rec['seed'],flush=True)


def validate_chunk(out,p,ph,i):
    d = out/'chunks'/f'{i:03d}'
    z = read(d/'RESULT.json')
    need(z['status'] == 'P2_DIRECT_OUTPUT_COMPLETE' and z['task'] == i and z['model'] == p['models'][i] and z['plan_sha256'] == ph and z['worker_sha256'] == sha(__file__),'chunk identity')
    need(z['state_before_sha256'] == z['state_after_sha256'] and z['reference_labels_read'] is False and z['training_updates'] == z['new_shooting'] == 0,'worker scope')
    verify(d/'PREDICTIONS.npz',z['predictions_sha256'])
    query = [r for r in rows(out/'QUERY_COORDINATES.csv') if r['branch'] == p['models'][i]['branch']]
    need(z['n'] == len(z['diagnostics']) == len(query) == 1000,'chunk rows')
    with np.load(d/'PREDICTIONS.npz',allow_pickle=False) as archive:
        # Materialize each compressed array once, outside the pointwise checks.
        a = {k:archive[k] for k in archive.files}
        need(np.array_equal(a['sample_id'],[int(r['sample_id']) for r in query]) and np.array_equal(a['xy'],[[float(r['Mach']),float(r['alpha'])] for r in query]) and np.array_equal(a['y'],Y),'output geometry')
        need(all(a[k].shape == (1000,751) for k in ('p_real','p_imag','q_real','q_imag')) and a['cr'].shape == a['ci'].shape == a['expert'].shape == (1000,),'array shape')
        need(np.array_equal(a['expert'],[int(r['branch']=='B' and float(r['alpha'])>.1) for r in query]),'output route')
        for j,(r,q) in enumerate(zip(z['diagnostics'],query)):
            need(r['sample_id'] == int(q['sample_id']) and r['Mach'] == float(q['Mach']) and r['alpha'] == float(q['alpha']) and r['expert'] == int(a['expert'][j]),'diagnostic geometry')
            need(r['status'] in {'PREDICTED','PREDICTION_ERROR'} and math.isfinite(r['predict_total_s']) and r['predict_total_s'] >= 0,'prediction diagnostic')
            if r['status'] == 'PREDICTED':
                need(all(np.isfinite(a[k][j]).all() for k in ('cr','ci','p_real','p_imag','q_real','q_imag')),'finite successful row')
        need(z['counts'] == dict(Counter(r['status'] for r in z['diagnostics'])),'status counts')
    return z


def scorers():
    h = imp(RUNTIME/'code/scripts/analysis/c31_harmonized_metrics_fix1.py','p2_original_fd4')
    c54 = imp(RUNTIME/'_release/home_sources/c54_final_scoring_v2.py','p2_original_modal')
    return h,c54


def overlap(u,v):
    den = np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.clip(abs(np.vdot(u,v))/den,0,1)) if den > 0 and np.isfinite(den) else np.nan


def modal_grid(p,q,r,t,y,threshold):
    mask = abs(r) > .02*threshold
    result = dict(mask_n=int(mask.sum()),p_rel=np.nan,p_overlap=np.nan,q_rel=np.nan,q_overlap=np.nan,modal=False)
    if mask.sum() < 32 or not np.isfinite(p).all() or not np.isfinite(q[mask]).all():
        return result
    u,v = p[mask],r[mask]
    a,b = q[mask],t[mask]
    if min(np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(a),np.linalg.norm(b)) <= 0:
        return result
    scale = np.vdot(u,v)/np.vdot(u,u)
    result.update(p_rel=float(np.linalg.norm(scale*u-v)/np.linalg.norm(v)),p_overlap=overlap(u,v),q_rel=float(np.linalg.norm(scale*a-b)/np.linalg.norm(b)),q_overlap=overlap(a,b))
    result['modal'] = bool(result['p_rel'] <= .35 and result['p_overlap'] >= .9 and result['q_overlap'] >= .8)
    return result


def interpolate(v):
    return np.interp(Y241,Y,v.real)+1j*np.interp(Y241,Y,v.imag)


def spectral(c,cr,ci,alpha):
    valid = bool(np.isfinite(c))
    dr = abs(c.real-cr) if valid else np.nan
    di = abs(c.imag-ci) if valid else np.nan
    result = dict(cr_pred=c.real,ci_pred=c.imag,cr_ref=cr,ci_ref=ci,cr_abs=dr,ci_abs=di,cr_reg=dr/max(abs(cr),.05),ci_reg=di/max(abs(ci),.05),omega_i_abs=alpha*di)
    result['spectral'] = bool(valid and c.imag > 0 and dr <= .01 and di <= .01 and result['cr_reg'] <= .1 and result['ci_reg'] <= .1 and result['omega_i_abs'] <= .002)
    return result


def score_one(c,p,q,ref,alpha,sc):
    cr,ci,r,t = ref
    result = spectral(c,cr,ci,alpha)
    fd = sc[0].deriv(p,.04)
    primary = sc[1].modal_exact(p,fd,r,t)
    ad = sc[1].modal_exact(p,q,r,t)
    common = modal_grid(interpolate(p),interpolate(fd),interpolate(r),interpolate(t),Y241,np.max(abs(r)))
    for name,values in [('native',primary),('ad',ad),('common241',common)]:
        result.update({name+'_'+k:v for k,v in values.items()})
        result[name+'_joint'] = bool(result['spectral'] and values['modal'])
    result['joint'] = result['native_joint']
    for label,sa,sr,so,pr,qo in [('strict',.005,.05,.001,.1,.95),('permissive',.02,.2,.004,.5,.7)]:
        result[label+'_joint'] = bool(np.isfinite(c) and c.imag > 0 and result['cr_abs'] <= sa and result['ci_abs'] <= sa and result['cr_reg'] <= sr and result['ci_reg'] <= sr and result['omega_i_abs'] <= so and primary['mask_n'] >= 32 and primary['p_rel'] <= pr and primary['p_overlap'] >= .9 and primary['q_overlap'] >= qo)
    mask = (abs(Y)<=12+1e-12)&(abs(r)>.02*np.max(abs(r)))
    result['ad_vs_fd4_rel'] = float(np.linalg.norm((q-fd)[mask])/np.linalg.norm(q[mask])) if mask.any() and np.isfinite(q[mask]).all() and np.isfinite(fd[mask]).all() and np.linalg.norm(q[mask]) > 0 else np.nan
    return result


def summarized(data,keys):
    groups = defaultdict(list)
    for x in data:
        groups[tuple(x[k] for k in keys)].append(x)
    result = []
    for key,g in sorted(groups.items()):
        n = len(g)
        row = dict(zip(keys,key))
        row['n'] = n
        for name in ('spectral','joint','ad_joint','common241_joint','strict_joint','permissive_joint'):
            if name in g[0]:
                row[name+'_pass'] = sum(bool(x[name]) for x in g)
                row[name+'_rate'] = row[name+'_pass']/n
        if 'inference_status' in g[0]:
            row['prediction_errors'] = sum(x['inference_status'] != 'PREDICTED' for x in g)
        for name in ('cr_abs','ci_abs','omega_i_abs','native_p_rel','native_q_rel','native_q_overlap','predict_total_s'):
            if name in g[0]:
                v = [x[name] for x in g if math.isfinite(x[name])]
                row[name+'_finite_n'] = len(v)
                row[name+'_median'] = float(np.median(v)) if v else np.nan
                row[name+'_p95'] = float(np.quantile(v,.95)) if v else np.nan
        result.append(row)
    return result


def report(out):
    p,ph = getplan(out)
    check_smoke(out,ph)
    need(not (out/'FINAL').exists(),'final already exists')
    chunks = [validate_chunk(out,p,ph,i) for i in range(9)]
    frozen = dict(status='ALL_DIRECT_OUTPUTS_SEALED_BEFORE_SCORING',plan_sha256=ph,worker_sha256=sha(__file__),n_predictions=9000,initializations_sha256=sha(out/'INITIALIZATIONS.csv'),chunks={str(i):dict(result_sha256=sha(out/'chunks'/f'{i:03d}'/'RESULT.json'),predictions_sha256=z['predictions_sha256']) for i,z in enumerate(chunks)})
    if (out/'NUMERICAL_FREEZE.json').exists():
        need(read(out/'NUMERICAL_FREEZE.json') == frozen,'numerical freeze changed')
    else:
        write(out/'NUMERICAL_FREEZE.json',frozen)
    print('P2_DIRECT_NUMERICAL_FREEZE_PASS 9000',flush=True)
    # First parsing of new reference spectral/modal labels occurs below.
    reference = Path(p['reference'])
    verify(reference/'MANIFEST.json',REFERENCE_SHA)
    rm = read(reference/'MANIFEST.json')
    need(rm['artifacts'] == p['reference_artifacts'],'reference artifacts changed')
    for name,h in p['reference_artifacts'].items():
        verify(reference/name,h)
    spec = {int(r['sample_id']):r for r in rows(reference/'SPECTRUM_CERTIFIED.csv')}
    refs = {}
    for b in 'AB':
        with np.load(reference/f'MODES_{b}_1000.npz',allow_pickle=False) as z:
            need(np.allclose(z['y'],Y,rtol=0,atol=1e-12),'reference grid')
            ids = z['sample_id']
            pp = z['p_real']+1j*z['p_imag']
            qq = z['q_real']+1j*z['q_imag']
            need(pp.shape == qq.shape == (1000,751) and np.isfinite(pp).all() and np.isfinite(qq).all(),'reference bank shape')
            for j,sid in enumerate(ids):
                r = spec[int(sid)]
                need(r['branch'] == b,'reference branch')
                refs[int(sid)] = (float(r['cr']),float(r['ci']),pp[j],qq[j])
    need(len(refs) == 2000,'reference count')
    sc = scorers()
    pointwise = []
    seeds = []
    for i,z in enumerate(chunks):
        rec = z['model']
        with np.load(out/'chunks'/f'{i:03d}'/'PREDICTIONS.npz',allow_pickle=False) as archive:
            a = {k:archive[k] for k in archive.files}
            for j,sid in enumerate(a['sample_id']):
                sid = int(sid)
                diag = z['diagnostics'][j]
                r = spec[sid]
                need(diag['Mach'] == float(r['Mach']) and diag['alpha'] == float(r['alpha']) and rec['branch'] == r['branch'],'reference pairing')
                c = complex(a['cr'][j],a['ci'][j])
                pp = a['p_real'][j]+1j*a['p_imag'][j]
                qq = a['q_real'][j]+1j*a['q_imag'][j]
                metrics = score_one(c,pp,qq,refs[sid],diag['alpha'],sc)
                if diag['status'] != 'PREDICTED':
                    # Preserve diagnostic metrics, but a failed inference cannot be an accepted eigenpair.
                    for key in ('joint','native_joint','ad_joint','common241_joint','strict_joint','permissive_joint'):
                        metrics[key] = False
                identity = dict(model=rec['model'],branch=rec['branch'],seed=rec['seed'],sample_id=sid,Mach=diag['Mach'],alpha=diag['alpha'],expert=diag['expert'],region=region(diag['Mach'],diag['alpha']))
                pointwise.append(dict(identity,inference_status=diag['status'],predict_total_s=diag['predict_total_s'],**metrics))
                seeds.append(dict(identity,method='PINN_SEEDED',seed_cr=c.real,seed_ci=c.imag,inference_status=diag['status']))
        print('P2_DIRECT_SCORED',rec['model'],rec['seed'],1000,flush=True)
    need(len(pointwise) == len(seeds) == 9000,'score count')
    need(len({(r['model'],r['seed'],r['sample_id']) for r in pointwise}) == 9000,'duplicate scores')
    need(all(r['joint'] <= r['spectral'] for r in pointwise),'joint without spectral')
    baseline_rows = []
    for r in rows(out/'INITIALIZATIONS.csv'):
        sid = int(r['sample_id'])
        v = spec[sid]
        need(v['branch'] == r['branch'] and float(v['Mach']) == float(r['Mach']) and float(v['alpha']) == float(r['alpha']),'baseline pairing')
        m = spectral(complex(float(r['cr_pred']),float(r['ci_pred'])),float(v['cr']),float(v['ci']),float(v['alpha']))
        baseline_rows.append(dict(model=r['model'],method=r['method'],branch=r['branch'],sample_id=sid,Mach=float(r['Mach']),alpha=float(r['alpha']),expert=int(r['expert']),**m))
    lookup = {(r['model'],r['method'],r['sample_id']):r['spectral'] for r in baseline_rows}
    pairs = []
    for rec in p['models']:
        g = [r for r in pointwise if r['model'] == rec['model'] and r['seed'] == rec['seed']]
        for method in ('NEAREST','IDW'):
            counts = Counter()
            for r in g:
                d,b = r['spectral'],lookup[r['model'],method,r['sample_id']]
                counts['both' if d and b else 'direct_only' if d else 'baseline_only' if b else 'neither'] += 1
            pairs.append(dict(model=rec['model'],seed=rec['seed'],baseline=method,n=1000,**{k:counts[k] for k in ('both','direct_only','baseline_only','neither')}))
    per_seed = summarized(pointwise,['model','seed'])
    need(len(per_seed) == 9 and all(r['n'] == 1000 for r in per_seed),'per-seed denominator')
    pooled = summarized(pointwise,['model'])
    need(all(r['n'] == 3000 for r in pooled),'pooled denominator')
    temp = Path(tempfile.mkdtemp(prefix='.FINAL_',dir=out))
    csvwrite(temp/'POINTWISE.csv',pointwise)
    csvwrite(temp/'SUMMARY.csv',per_seed)
    csvwrite(temp/'POOLED.csv',pooled)
    csvwrite(temp/'REGIONS.csv',summarized(pointwise,['model','seed','region']))
    csvwrite(temp/'BASELINE_SPECTRAL.csv',baseline_rows)
    csvwrite(temp/'BASELINE_SUMMARY.csv',summarized(baseline_rows,['model','method']))
    csvwrite(temp/'PAIRED_RAW_SPECTRAL.csv',pairs)
    csvwrite(temp/'NEURAL_INITIALIZATIONS.csv',seeds)
    errors = [dict(model=z['model']['model'],seed=z['model']['seed'],**r) for z in chunks for r in z['diagnostics'] if r['status'] != 'PREDICTED']
    write(temp/'PREDICTION_ERRORS.json',errors)
    artifacts = {f.name:sha(f) for f in sorted(temp.iterdir())}
    write(temp/'MANIFEST.json',dict(status='P2_DIRECT_SCORED_COMPLETE',n_direct=9000,n_primary_coordinates=2000,n_model_seed_groups=9,n_raw_baseline_initializations=6000,n_prediction_errors=len(errors),plan_sha256=ph,numerical_freeze_sha256=sha(out/'NUMERICAL_FREEZE.json'),reference_manifest_sha256=REFERENCE_SHA,protocol_sha256=p['protocol_sha256'],new_shooting=0,training_updates=0,reserve_used=False,primary_metric='native FD4 predicted derivative versus exact reference ODE derivative; common241 and AD controls reported separately',timing_scope='Single-pass prediction including AD derivative, no repeated benchmark claim',sampling_scope='Frozen C11 supported geometric population; not identical density to historical REF2000',artifacts=artifacts))
    for i,z in enumerate(chunks):
        verify(out/'chunks'/f'{i:03d}'/'RESULT.json',frozen['chunks'][str(i)]['result_sha256'])
        verify(out/'chunks'/f'{i:03d}'/'PREDICTIONS.npz',z['predictions_sha256'])
    temp.rename(out/'FINAL')
    for r in per_seed:
        print('P2_DIRECT_RESULT',r['model'],r['seed'],r['joint_pass'],'/ 1000',flush=True)
    print('P2_DIRECT_SCORED_COMPLETE 9000',sha(out/'FINAL/MANIFEST.json'),flush=True)


def selftest():
    bundle()
    sc = scorers()
    p = np.exp(-.1*Y**2+.2j*Y)
    q = (-.2*Y+.2j)*p
    ref = (.5,.1,p,q)
    g = 2-3j
    x = score_one(.5+.1j,g*p,g*q,ref,.5,sc)
    need(x['joint'] and x['ad_joint'] and x['common241_joint'],'analytic exact/gauge fixture')
    need(x['ad_q_rel'] < 1e-13,'shared pressure/derivative alignment')
    x = score_one(.5+.106j,p,q,ref,.5,sc)
    need(not x['joint'] and not x['spectral'],'spectral rejection fixture')
    x = score_one(.5+.1j,p,2*q,ref,.5,sc)
    need(x['ad_modal'] and abs(x['ad_q_rel']-1) < 1e-12,'derivative amplitude diagnostic fixture')
    z = np.full(Y.shape,np.nan+1j*np.nan)
    x = score_one(complex(np.nan,np.nan),z,z,ref,.5,sc)
    need(not x['joint'] and not x['ad_joint'] and not x['common241_joint'],'invalid prediction retained as failure')
    baseline = imp(HERE/'baseline_original.py','p2_test_baseline')
    # Same P1 interpolation arithmetic on a paired TRAIN-only analytic fixture.
    train = {m:[[(1,0.,.01,.5,.1),(2,1.,.1,.7,.2)]]*(1 if m=='A27' else 2) for m in baseline.SPECS}
    query = [dict(branch=b,sample_id=i,Mach=.4,alpha=.05) for b in 'AB' for i in range(1000)]
    generated = baseline_predictions(train,query,baseline)
    need(len(generated)==6000 and len({(r['model'],r['method'],r['branch'],r['sample_id']) for r in generated})==6000,'baseline output population')
    # Verify original P1 predict function except its fixed historical row-count assertion.
    import inspect
    original = inspect.getsource(baseline.predict)
    original = original.replace("need(len(output)==12000,'prediction count')", "need(len(output)==6000,'prediction count')")
    ns = dict(baseline.__dict__)
    exec(compile(original,'original_p1_predict_count_only_change','exec'),ns)
    old = ns['predict'](train,query)
    need(old == generated,'P1 baseline arithmetic parity')
    print('P2_DIRECT_ANALYTIC_SCORING_AND_BASELINE_SELFTEST_PASS',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','smoke','worker','report','selftest'])
    ap.add_argument('--out',type=Path)
    ap.add_argument('--stage',type=Path)
    ap.add_argument('--reference',type=Path)
    ap.add_argument('--task',type=int)
    a = ap.parse_args()
    if a.mode == 'prepare':
        need(a.stage is not None and a.reference is not None and a.out is not None,'prepare arguments')
        prepare(a.stage,a.reference,a.out)
    elif a.mode == 'selftest':
        selftest()
    else:
        need(a.out is not None,'output argument')
        {'smoke':lambda:smoke(a.out),'worker':lambda:worker(a.out,a.task),'report':lambda:report(a.out)}[a.mode]()
