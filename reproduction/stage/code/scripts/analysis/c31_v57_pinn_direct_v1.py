#!/usr/bin/env python3
"""V57: CPU float64 inference on immutable A42/B34 at final V55 TEST.

No training, no classical shooting, no V19 inputs, no mutation of V55 or models.
Outputs are provisional until the V56 continuity-review flags are adjudicated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
REF=ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
OUT=ROOT/'results/analysis/C31_V57_PINN_DIRECT_AB_V1'
A_CK=ROOT/'results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt'
B_RUN=ROOT/'results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000'
B_CK=B_RUN/'checkpoint.pt'
A_EXPECTED_SHA='d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def preflight(check_torch=False):
    assert ROOT.name=='Part_III','Script location incorrect'
    manifest=json.loads((REF/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())
    assert manifest['n_total']==4000 and manifest['n_A']==manifest['n_B']==2000
    for fname,sha in manifest['output_sha256'].items():
        assert digest(REF/fname)==sha,f'V55 source mismatch: {fname}'
    assert A_CK.is_file() and B_CK.is_file(), 'Missing frozen A42/B34 checkpoint on WORK'
    a_sha=digest(A_CK)
    assert a_sha==A_EXPECTED_SHA,f'A42 frozen SHA mismatch: {a_sha}'
    statusfile=B_RUN/'status.json'
    assert statusfile.is_file(), 'B34 frozen training status missing'
    status=json.loads(statusfile.read_text())
    assert status['status']=='PASS' and status['branch']=='B' and int(status['anchor_budget'])==34
    assert int(status['seed'])==34567 and int(status['completed_steps'])==10000
    if check_torch:
        import torch
        ckA=torch.load(A_CK,map_location='cpu')
        ckB=torch.load(B_CK,map_location='cpu')
        assert ckA['branch']=='A' and ckA['budget']==42 and ckA['model_class']=='GlobalKHPINNACoreFactorSpectralV1'
        assert ckB['branch']=='B' and ckB['budget']==34 and ckB['seed']==34567 and ckB['steps']==10000
        assert isinstance(ckB['config'],dict)
    return manifest,dict(A=digest(A_CK),B=digest(B_CK))


def fetch(branch):
    man, hashes=preflight()
    with (REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==4000
    ids=np.array([int(q['sample_id']) for q in rows])
    assert np.array_equal(ids,np.arange(4000))
    lo=0 if branch=='A' else 2000
    subset=rows[lo:lo+2000]
    assert all(q['branch']==branch for q in subset)
    with np.load(REF/f'MODES_{branch}_2000_QC_PROVISIONAL.npz',allow_pickle=False) as z:
        assert np.array_equal(z['sample_id'],np.arange(lo,lo+2000))
        y=z['y'].astype(np.float64)
        ref_mode=(z['p_real']+1j*z['p_imag']).astype(np.complex128)
    assert ref_mode.shape==(2000,376) and len(y)==376 and abs(y[25]-1.)<1e-10
    coords=np.array([[float(q['Mach']),float(q['alpha'])] for q in subset],dtype=np.float64)
    eigen=np.array([complex(float(q['cr_ref']),float(q['ci_ref'])) for q in subset])
    assert np.isfinite(coords).all() and np.isfinite(eigen).all() and np.isfinite(ref_mode).all()
    return man,hashes,subset,coords,eigen,y,ref_mode


def model_for(branch):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ckpt=A_CK if branch=='A' else B_CK
    ck=torch.load(ckpt,map_location='cpu')
    if branch=='A':
        from code.models.global_kh_pinn_A_corefactor_spectral_v1 import GlobalKHPINNACoreFactorSpectralV1
        assert ck.get('branch')=='A' and ck.get('budget')==42
        assert ck.get('model_class')=='GlobalKHPINNACoreFactorSpectralV1'
        assert ck.get('seed')==12345
        model=GlobalKHPINNACoreFactorSpectralV1(branch='A',core_scale=1.0,
            M_min=0.,M_max=1.9,alpha_min=.001,alpha_max=1.998)
    else:
        from code.models.global_kh_pinn import GlobalKHPINN
        assert ck.get('branch')=='B' and ck.get('budget')==34
        assert ck.get('seed')==34567 and ck.get('steps')==10000
        model=GlobalKHPINN(branch='B',**ck['config'])
    model=model.to(device='cpu',dtype=torch.float64)
    model.load_state_dict(ck['model'],strict=True)
    return model.eval()


def err_mode(pred, truth):
    if pred.shape!=truth.shape or not np.isfinite(pred).all() or np.linalg.norm(pred)<1e-14:
        return float('nan'),float('nan'),float('nan')
    ov=np.vdot(truth,pred)
    rp=float(np.linalg.norm(truth));pp=float(np.linalg.norm(pred))
    phase=np.exp(-1j*np.angle(ov))
    phase_rel=float(np.linalg.norm(phase*pred-truth)/rp)
    overlap=float(abs(ov)/(rp*pp))
    coeff=np.vdot(pred,truth)/np.vdot(pred,pred)
    scaled_rel=float(np.linalg.norm(coeff*pred-truth)/rp)
    return phase_rel,scaled_rel,overlap


def quantiles(x):
    x=np.asarray(x,float)
    x=x[np.isfinite(x)]
    if not len(x):return {'n':0}
    return {'n':int(len(x)),'mean':float(np.mean(x)),
            'p50':float(np.median(x)),'p95':float(np.quantile(x,.95)),
            'p99':float(np.quantile(x,.99)),'max':float(np.max(x))}


def process(branch):
    import torch
    man,ck_hashes,rows,coords,ref_eig,y,ref_modes=fetch(branch)
    base=OUT/branch
    assert not base.exists(),f'STOP: output exists for {branch}, no overwrite'
    model=model_for(branch)
    y_t=torch.as_tensor(y.reshape(-1,1),dtype=torch.float64)
    M_t=torch.empty_like(y_t)
    A_t=torch.empty_like(y_t)
    # Warm-up before collecting pointwise latencies.
    m0,a0=(float(v) for v in coords[0])
    with torch.inference_mode():
        for _ in range(6):
            model.eigenvalue(torch.tensor([[m0]],dtype=torch.float64),torch.tensor([[a0]],dtype=torch.float64))
            M_t.fill_(m0);A_t.fill_(a0);model(M_t,A_t,y_t)
    p_real=np.full((2000,376),np.nan,dtype=np.float64)
    p_imag=np.full((2000,376),np.nan,dtype=np.float64)
    records=[]
    for ix,(r,coord,truth) in enumerate(zip(rows,coords,ref_eig)):
        sid=int(r['sample_id']);m=float(coord[0]);a=float(coord[1]);
        mt=torch.tensor([[m]],dtype=torch.float64)
        at=torch.tensor([[a]],dtype=torch.float64)
        M_t.fill_(m);A_t.fill_(a)
        t0=time.perf_counter_ns()
        try:
            with torch.inference_mode():
                cr,ci=model.eigenvalue(mt,at)
            t1=time.perf_counter_ns()
            with torch.inference_mode():
                out=model(M_t,A_t,y_t)
            t2=time.perf_counter_ns()
            cr=float(cr.item());ci=float(ci.item())
            pred=(out['pr'].detach().numpy().ravel()+1j*out['pi'].detach().numpy().ravel())
            assert pred.shape==(376,) and np.isfinite(pred).all()
            assert np.isfinite([cr,ci]).all()
            if 'cr' in out and 'ci' in out:
                assert abs(float(out['cr'][0].item())-cr)<1e-9
                assert abs(float(out['ci'][0].item())-ci)<1e-9
            phase_l2,shape_l2,overlap=err_mode(pred,ref_modes[ix])
            assert np.isfinite([phase_l2,shape_l2,overlap]).all()
            p_real[ix]=pred.real;p_imag[ix]=pred.imag
            c=complex(cr,ci)
            record=dict(sample_id=sid,branch=branch,Mach=m,alpha=a,
                source_phase=r['source_phase'],status='PINN_DIRECT_OK',
                cr_pred=cr,ci_pred=ci,cr_ref=truth.real,ci_ref=truth.imag,
                cr_abs_err=abs(cr-truth.real),ci_abs_err=abs(ci-truth.imag),
                complex_abs_err=abs(c-truth),complex_rel_err=abs(c-truth)/max(abs(truth),1e-12),
                mode_phase_relative_l2=phase_l2,mode_scaled_relative_l2=shape_l2,
                modal_overlap=overlap,negative_ci=bool(ci<0),
                spectrum_forward_ms=(t1-t0)/1e6,full_forward_ms=(t2-t1)/1e6)
        except Exception as ex:
            record=dict(sample_id=sid,branch=branch,Mach=m,alpha=a,source_phase=r['source_phase'],
                status='PINN_DIRECT_FAILED',reason=(type(ex).__name__+': '+str(ex))[:350])
        records.append(record)
        if (ix+1)%500==0:
            print(f'V57 {branch}: {ix+1}/2000 evaluated',flush=True)
    failures=[q for q in records if q['status']!='PINN_DIRECT_OK']
    if failures:
        print('V57 failures:',len(failures),failures[:3],flush=True)
        # Never publish an incomplete result as a completed comparison.
        raise RuntimeError(f'V57 {branch}: {len(failures)} inference failures; results not written')
    results={key:quantiles([r[key] for r in records]) for key in [
        'cr_abs_err','ci_abs_err','complex_abs_err','complex_rel_err',
        'mode_phase_relative_l2','mode_scaled_relative_l2','modal_overlap',
        'spectrum_forward_ms','full_forward_ms']}
    summary=dict(campaign='C31_V57_PINN_DIRECT_AB_V1',branch=branch,
        source_geometry_sha256=man['final_geometry_sha256'],
        reference_status=man['certification_status'],
        benchmark_status='PROVISIONAL_CONTINUITY_REVIEW_PENDING',
        checkpoint=str((A_CK if branch=='A' else B_CK).relative_to(ROOT)),
        checkpoint_sha256=ck_hashes[branch],model='A42' if branch=='A' else 'B34',
        device='cpu',dtype='float64',torch_num_threads=1,
        n_predicted=2000,n_negative_ci=sum(q['negative_ci'] for q in records),
        timing_definition='single-point forward calls after CPU warm-up, input preparation excluded; spectral and full 376-mode separately',
        modal_metric_definition='phase-aligned L2, scale-and-phase-aligned L2 and absolute overlap vs V55 fixed-mode gauge',
        stats=results)
    OUT.mkdir(parents=True,exist_ok=True)
    base.mkdir(exist_ok=False)
    path=base/f'PINN_DIRECT_{branch}_2000.csv'
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    modes=base/f'PINN_MODES_{branch}_2000.npz'
    with modes.open('xb') as f:
        np.savez_compressed(f,sample_id=np.arange(0 if branch=='A' else 2000,
                                                2000 if branch=='A' else 4000),
                            y=y,p_real=p_real,p_imag=p_imag)
    summary['artifacts_sha256']={path.name:digest(path),modes.name:digest(modes)}
    (base/'RUN_SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(f'V57_{branch}_COMPLETE: 2000/2000 | negatives ci={summary["n_negative_ci"]}')
    for key in ('cr_abs_err','ci_abs_err','complex_rel_err','mode_phase_relative_l2','spectrum_forward_ms','full_forward_ms'):
        print(key,results[key],flush=True)


def status():
    man,_=preflight()
    for branch in ('A','B'):
        base=OUT/branch
        p=base/'RUN_SUMMARY.json'
        if not p.exists():
            print('V57',branch,'PENDING');continue
        d=json.loads(p.read_text())
        assert d['source_geometry_sha256']==man['final_geometry_sha256']
        assert d['n_predicted']==2000
        for name,hashval in d['artifacts_sha256'].items():
            assert digest(base/name)==hashval
        print(f'V57 {branch} INTEGRITY_PASS 2000/2000',
              'negative ci',d['n_negative_ci'],
              'ci MAE',d['stats']['ci_abs_err']['mean'],
              'mode L2 median',d['stats']['mode_phase_relative_l2']['p50'])
    print('V57 is a preliminary benchmark, not proof of V56 branch identity')


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--branch',choices=['A','B'])
    g.add_argument('--status',action='store_true')
    a=p.parse_args()
    if a.preflight:
        man,digests=preflight(check_torch=True)
        print('V57_PREFLIGHT_PASS geometry',man['final_geometry_sha256'],
              'A42_sha256',digests['A'],'B34_sha256',digests['B'])
        return
    if a.status:status();return
    process(a.branch)


if __name__=='__main__':main()
