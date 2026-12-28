#!/usr/bin/env python3
"""Read-only diagnostics and create-only report of 3 fixed-seed B34 retrainings vs historical B34567."""
from __future__ import annotations
import argparse, csv, json, math, statistics
from pathlib import Path
import numpy as np
import torch
import c31_v29_policy as p


def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def stats(m):
    return {
      'spectral_mean':m['spectral_relative_error']['mean'],
      'spectral_max':m['spectral_relative_error']['max'],
      'modal_mean':m['modal_phase_relative_l2']['mean'],
      'modal_max':m['modal_phase_relative_l2']['max'],
    }

def accepted(row):
    return row['spectral_mean'] < .02 and row['spectral_max'] < .05 and row['modal_mean'] < .05 and row['modal_max'] < .07

def compare_weights(first,second):
    d1=first['model'];d2=second['model']
    p.require(d1.keys()==d2.keys(),'checkpoint model layer set differs')
    absmax=0.0; n_diff=0; n_all=0
    for key in d1:
        a=d1[key].detach().cpu();b=d2[key].detach().cpu()
        p.require(a.shape==b.shape and a.dtype==b.dtype,'different tensors '+key)
        p.require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),'nonfinite tensors '+key)
        n_all+=a.numel()
        count=int(torch.count_nonzero(a!=b).item());n_diff+=count
        if count:
            absmax=max(absmax,float(torch.max(torch.abs(a-b)).item()))
    return {'identical_tensors':n_diff==0,'differing_tensor_elements':n_diff,
            'total_tensor_elements':n_all,'max_abs_tensor_delta':absmax}

def compare_hist(base_path,rep_path):
    a=read_csv(base_path);b=read_csv(rep_path)
    p.require(len(a)==len(b)>0 and [r['step'] for r in a]==[r['step'] for r in b],
            'historical steps not identical')
    cols=tuple(k for k in a[0] if k!='step')
    p.require(a[0].keys()==b[0].keys(),'history columns differ')
    discrepancies={}
    for col in cols:
        va=np.array([float(r[col]) for r in a]);vb=np.array([float(r[col]) for r in b])
        p.require(np.isfinite(va).all() and np.isfinite(vb).all(),'non-finite training history')
        discrepancies[col]=float(np.max(np.abs(va-vb)))
    return {'history_rows':len(a),'all_numeric_columns_identical':all(x==0 for x in discrepancies.values()),
            'max_abs_by_column':discrepancies}

def compare_scores(base_path,rep_path):
    a=read_csv(base_path);b=read_csv(rep_path)
    p.require(len(a)==len(b)==2000,'expected B TEST 2000')
    fields=('sample_id','Mach','alpha','cr_ref','ci_ref','reference_source')
    for x,y in zip(a,b):
        p.require(all(x[k]==y[k] for k in fields),'mismatched TEST point')
    keys=('cr_pred','ci_pred','spectral_rel_error','modal_phase_rel_l2')
    values={}
    for key in keys:
        va=np.array([float(r[key]) for r in a]);vb=np.array([float(r[key]) for r in b])
        p.require(np.isfinite(va).all() and np.isfinite(vb).all(),'nonfinite prediction/score')
        values[key]={'max_abs_delta':float(np.max(np.abs(va-vb))),
                     'mean_abs_delta':float(np.mean(np.abs(va-vb)))}
    return values

def compare_modes(base_path, rep_path):
    with np.load(base_path,allow_pickle=False) as zb,np.load(rep_path,allow_pickle=False) as zr:
        ib=np.asarray(zb['sample_id']);ir=np.asarray(zr['sample_id'])
        p.require(np.array_equal(ib,ir) and len(ib)==2000 and
                  np.array_equal(zb['y'],zr['y']),'mode sample ids/grid mismatch')
        x=np.asarray(zb['p_real'])+1j*np.asarray(zb['p_imag'])
        y=np.asarray(zr['p_real'])+1j*np.asarray(zr['p_imag'])
    p.require(x.shape==y.shape==(2000,376),'unexpected mode shape')
    err=np.abs(x-y)
    p.require(np.isfinite(err).all(),'nonfinite mode comparison')
    return {'max_abs_complex_delta':float(err.max()),
            'mean_abs_complex_delta':float(err.mean()),
            'identical_modes':bool(np.array_equal(x,y))}

def gather():
    p.verify_snapshot();p.trainer_diff()
    orig=p.seed_ck(p.SEED)
    ck0=torch.load(orig,map_location='cpu',weights_only=False)
    origstatus=p.jread(orig.parent/'status.json')
    p.require(origstatus.get('status')=='PASS','baseline training invalid')
    base_summary=p.jread(p.v27.V20/'scores/SUMMARY_V20.json')['branches']['B']
    base_score=p.v27.V20/'scores/POINTWISE_PINN_DIRECT_B_2000.csv'
    base_modes=p.v27.V20/'B/PINN_MODES_B_2000.npz'
    baseline={**stats(base_summary),'replicate':0,'seed':p.SEED,
              'label':'historical_B34_34567','checkpoint_sha256':p.sha(orig),
              'accepted':bool(accepted(stats(base_summary)))}
    report=[baseline]; details=[]
    for rep in p.REPS:
        ck=p.validate_rep(rep)
        rs=p.EVAL/f'B_seed34567_rep{rep:02d}'
        summary=p.jread(rs/'scores/SUMMARY_V29.json')
        p.require(summary.get('replicate')==rep and summary.get('seed')==p.SEED and
                  summary.get('checkpoint_sha256')==p.sha(ck),'incorrect V29 eval provenance')
        scorefile=rs/'scores/POINTWISE_PINN_DIRECT_B_2000.csv'
        m=summary['metrics']
        p.require(p.sha(scorefile)==m['scored_csv_sha256'] and m['n_finite']==2000,'V29 scores incomplete')
        q=stats(m)
        row={**q,'replicate':rep,'seed':p.SEED,'label':f'new_rep{rep:02d}',
             'checkpoint_sha256':p.sha(ck),'accepted':bool(accepted(q))}
        weights=compare_weights(ck0,torch.load(ck,map_location='cpu',weights_only=False))
        history=compare_hist(orig.parent/'history.csv',ck.parent/'history.csv')
        predictions=compare_scores(base_score,scorefile)
        modes=compare_modes(base_modes,rs/'B/PINN_MODES_B_2000.npz')
        details.append({'replicate':rep,'weights':weights,'history':history,
                        'per_point_differences':predictions,'modes':modes})
        report.append(row)
        print(f'REP {rep} weights_identical={weights["identical_tensors"]} '
              f'max_delta_weights={weights["max_abs_tensor_delta"]:.4g} '
              f'pred_cr_max_delta={predictions["cr_pred"]["max_abs_delta"]:.4g} '
              f'pred_ci_max_delta={predictions["ci_pred"]["max_abs_delta"]:.4g} '
              f'PASS={row["accepted"]}',flush=True)
    result={
      'campaign':'C31_V29_B34_REPEATABILITY_V1',
      'meaning':'Three separately initialized retrainings with identical seed 34567 and original C26 B34 10k-step training protocol, compared to frozen baseline. This tests fixed-seed repeatability, NOT robustness to different seeds.',
      'baseline_B34_seed':p.SEED,'frozen_ten_seed_manifest_sha256':p.sha(p.FREEZE),
      'replays':report,'comparisons':details,
      'repeatability':{'all_four_pass':all(x['accepted'] for x in report),
                       'all_tensors_exactly_equal_to_original':all(x['weights']['identical_tensors'] for x in details),
                       'all_training_histories_identical':all(x['history']['all_numeric_columns_identical'] for x in details),
                       'all_evaluated_modes_identical':all(x['modes']['identical_modes'] for x in details),
                       'max_spectral_mean_spread':max(x['spectral_mean'] for x in report)-min(x['spectral_mean'] for x in report),
                       'max_modal_max_spread':max(x['modal_max'] for x in report)-min(x['modal_max'] for x in report)},
      'caveat':'Numerical/bitwise determinism depends on GPU kernels, PyTorch, CUDA and hardware. CPU latency is not expected to be identical. V19 is previously examined diagnostic test.'}
    return result,report

def main():
    ap=argparse.ArgumentParser()
    gp=ap.add_mutually_exclusive_group(required=True)
    gp.add_argument('--preflight',action='store_true')
    gp.add_argument('--write',action='store_true')
    args=ap.parse_args()
    result,rows=gather()
    print('V29 REPLAY CHECK: all passes',result['repeatability']['all_four_pass'],
          'all checkpoint tensors identical',result['repeatability']['all_tensors_exactly_equal_to_original'])
    if args.preflight:return
    p.EVAL.mkdir(parents=True,exist_ok=True)
    j=p.EVAL/'REPEATABILITY_B34_SEED34567_V29.json'
    c=p.EVAL/'REPEATABILITY_B34_SEED34567_V29.csv'
    p.require(not j.exists() and not c.exists(),'report output already exists')
    with j.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    with c.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('V29 FINAL REPORT',j,'SHA256',p.sha(j))

if __name__=='__main__':main()
