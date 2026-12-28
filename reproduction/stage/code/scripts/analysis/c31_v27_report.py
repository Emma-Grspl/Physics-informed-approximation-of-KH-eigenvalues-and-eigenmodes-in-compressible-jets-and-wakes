#!/usr/bin/env python3
"""C31 V27: 10-seed B34 reproducibility summary; read-only on source campaigns."""
from __future__ import annotations
import csv, json, math, statistics
from collections import Counter
from pathlib import Path
import c31_v27_policy as p

LEGACY_SEEDS=(12345,23456,34567)
ALL=tuple(sorted(LEGACY_SEEDS+p.SEEDS))


def score_path(seed):
    if seed==34567:return p.V20/'scores/POINTWISE_PINN_DIRECT_B_2000.csv'
    if seed in (12345,23456):return p.V25/f'B_seed{seed}/scores/POINTWISE_PINN_DIRECT_B_2000.csv'
    return p.EVAL/f'B_seed{seed}/scores/POINTWISE_PINN_DIRECT_B_2000.csv'


def summary_path(seed):
    if seed==34567:return p.V20/'scores/SUMMARY_V20.json'
    if seed in (12345,23456):return p.V25/f'B_seed{seed}/scores/SUMMARY_V25.json'
    return p.EVAL/f'B_seed{seed}/scores/SUMMARY_V27.json'


def num(row,key):
    x=float(row[key]);p.require(math.isfinite(x),'nonfinite '+key+' '+str(row['sample_id']))
    return x


def gather():
    p.source_preflight()
    with (p.V19/'TEST_B_2000.csv').open(newline='') as f:
        ref=list(csv.DictReader(f))
    p.require(len(ref)==2000,'V19 B incomplete')
    records=[]; perpoint=[]; source_hashes={}
    for seed in ALL:
        current=summary_path(seed)
        score=score_path(seed)
        p.require(current.is_file() and score.is_file(),f'missing score for seed {seed}')
        source_hashes[str(current.relative_to(p.ROOT))]=p.sha(current)
        source_hashes[str(score.relative_to(p.ROOT))]=p.sha(score)
        with score.open(newline='') as f:rs=list(csv.DictReader(f))
        p.require(len(rs)==2000,'incomplete 2000-point seed '+str(seed))
        for r0,r in zip(ref,rs):
            p.require(r['branch']=='B' and r['inference_status']=='FINITE' and
                      int(r['sample_id'])==int(r0['sample_id']) and
                      all(num(r,k)==float(r0[k]) for k in ('Mach','alpha','cr_ref','ci_ref')),
                      f'TEST/prediction mismatch {seed} sample={r0["sample_id"]}')
        doc=p.jread(current)
        if seed==34567:
            stat=doc['branches']['B']
            hash_expected=stat['scored_csv_sha256']
            ck=p.cpath(seed,original=True)
        else:
            stat=doc['metrics']
            hash_expected=stat['scored_csv_sha256']
            ck=p.cpath(seed,original=seed in LEGACY_SEEDS)
            p.require(doc.get('seed')==seed and doc.get('branch')=='B' and
                      doc.get('checkpoint_sha256')==p.sha(ck),
                      f'wrong seed checkpoint metadata {seed}')
        p.require(hash_expected==p.sha(score),'pointwise digest mismatch '+str(seed))
        p.require(stat['n_finite']==2000,'nonfinite test seed '+str(seed))
        spectral=[num(r,'spectral_rel_error') for r in rs]
        modal=[num(r,'modal_phase_rel_l2') for r in rs]
        sm=sum(spectral)/2000;mm=sum(modal)/2000
        p.require(abs(sm-stat['spectral_relative_error']['mean'])<1e-12 and
                  abs(mm-stat['modal_phase_relative_l2']['mean'])<1e-12 and
                  abs(max(spectral)-stat['spectral_relative_error']['max'])<1e-12 and
                  abs(max(modal)-stat['modal_phase_relative_l2']['max'])<1e-12,
                  f'pointwise vs summary discrepancy {seed}')
        result={
            'seed':seed,'historical':seed in LEGACY_SEEDS,
            'checkpoint_sha256':p.sha(ck),'n_points':2000,
            'spectral_mean':sm,'spectral_max':max(spectral),
            'modal_mean':mm,'modal_max':max(modal),
            'n_spectral_above_5pct':sum(x>=.05 for x in spectral),
            'n_modal_above_7pct':sum(x>=.07 for x in modal),
            'spectrum_latency_p50_ms':stat['per_point_spectrum_p50_ms']['p50'],
            'full_latency_p50_ms':stat['per_point_full_p50_ms']['p50'],
        }
        result['accepted']=bool(result['spectral_mean']<.02 and result['spectral_max']<.05
                      and result['modal_mean']<.05 and result['modal_max']<.07)
        records.append(result)
        for r in rs:
            perpoint.append((int(r['sample_id']),seed,num(r,'spectral_rel_error'),num(r,'modal_phase_rel_l2')))
        print('V27 SEED',seed,'pass',result['accepted'],'spectral_mean',sm,'spectral_max',max(spectral),
              'modal_mean',mm,'modal_max',max(modal),flush=True)
    return records,perpoint,source_hashes


def wilson(k,n,z=1.959963984540054):
    ph=k/n; denominator=1+z*z/n
    mid=(ph+z*z/(2*n))/denominator
    margin=(z/denominator)*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))
    return [max(0,mid-margin),min(1,mid+margin)]


def main():
    import argparse
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--write',action='store_true')
    a=ap.parse_args()
    rows,pointwise,hashes=gather()
    count=sum(r['accepted'] for r in rows)
    metrics=('spectral_mean','spectral_max','modal_mean','modal_max','spectrum_latency_p50_ms','full_latency_p50_ms')
    summary={'campaign':'C31_V27_B34_10SEED_REPRO_V1','model':'B34 fixed 34 anchors C26 architecture',
             'thresholds':{'spectral_mean_lt':.02,'spectral_max_lt':.05,'modal_mean_lt':.05,'modal_max_lt':.07},
             'n_seeds':10,'accepted_seeds':count,'rejected_seeds':10-count,
             'observed_fraction':count/10,'wilson_95_interval_exploratory':wilson(count,10),
             'warning':'10 seeds yield an imprecise pass-rate estimate; fixed V19 was used for model diagnostics. A new untouched test is needed after tuning.',
             'seeds':rows,
             'descriptive_over_seeds':{k:{'mean':statistics.mean(r[k] for r in rows),
                                        'sd_sample':statistics.stdev(r[k] for r in rows),
                                        'min':min(r[k] for r in rows), 'max':max(r[k] for r in rows)} for k in metrics},
             'source_sha256':hashes}
    bad_by_id=Counter(sid for sid,seed,spec,modal in pointwise if spec>=.05 or modal>=.07)
    bad_points=[{'sample_id':sid,'n_seeds_with_pointwise_max_exceedance':n} for sid,n in
                sorted(bad_by_id.items(),key=lambda x:(-x[1],x[0]))]
    print('V27 FINAL',count,'/10 seeds accepted; pointwise problem IDs:',len(bad_points))
    if a.preflight:
        print('V27 REPORT PREFLIGHT PASS; no files changed')
        return
    p.EVAL.mkdir(parents=True,exist_ok=True)
    dest=p.EVAL/'TEN_SEEDS_SUMMARY_V27.json'
    csvout=p.EVAL/'TEN_SEEDS_SUMMARY_V27.csv'
    worstout=p.EVAL/'TEN_SEEDS_WORST_POINTS_V27.csv'
    p.require(not any(f.exists() for f in (dest,csvout,worstout)),'results already exist: refusing overwrite')
    # Write only after all ten legacy/novel data sets and digests have passed checks.
    with dest.open('x') as f:json.dump(summary,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    with csvout.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with worstout.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','n_seeds_with_pointwise_max_exceedance']);w.writeheader();w.writerows(bad_points)
    print('V27 REPORT WRITTEN',dest)

if __name__=='__main__':main()
