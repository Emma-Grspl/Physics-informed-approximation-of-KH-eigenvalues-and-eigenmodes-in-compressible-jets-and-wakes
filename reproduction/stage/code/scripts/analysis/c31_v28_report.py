#!/usr/bin/env python3
"""Paired V28 comparison vs immutable historical A42 V25 seeds; diagnostic only."""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import c31_v28_policy as policy

ROOT=policy.ROOT
V25=policy.V25


def read_score(path):
    policy.require(path.is_file(),'Missing scores '+str(path))
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    policy.require(len(rows)==2000 and [int(r['sample_id']) for r in rows]==list(range(2000)),
        'Unexpected score sample IDs '+str(path))
    return rows


def desc(rows):
    spec=np.asarray([float(r['spectral_rel_error']) for r in rows])
    mode=np.asarray([float(r['modal_phase_rel_l2']) for r in rows])
    return {'n':len(rows),'spec_mean':float(spec.mean()),'spec_max':float(spec.max()),
            'mode_mean':float(mode.mean()),'mode_max':float(mode.max()),
            'n_modal_ge_7pct':int(np.sum(mode>=.07)),
            'n_spec_ge_5pct':int(np.sum(spec>=.05)),
            'all_finite':bool(np.isfinite(spec).all() and np.isfinite(mode).all()),
            'global_accepted':bool(len(rows)==2000 and np.isfinite(spec).all() and np.isfinite(mode).all()
               and spec.mean()<.02 and spec.max()<.05 and mode.mean()<.05 and mode.max()<.07)}


def main():
    policy.check_snapshot(create=False)
    frozen={}
    variant_data={}
    for seed in policy.SEEDS:
        frozen[seed]=read_score(V25/f'A_seed{seed}/scores/POINTWISE_PINN_DIRECT_A_2000.csv')
        for variant in policy.VARIANTS:
            cp=policy.check_joint(variant,seed)
            folder=policy.EVAL/variant/f'A_seed{seed}'
            q=policy.jload(folder/'scores/SUMMARY_V28.json')
            policy.require(q['checkpoint_sha256']==policy.sha(cp) and
                q['variant']==variant and q['seed']==seed,'Summary provenance inconsistency')
            data=read_score(folder/'scores/POINTWISE_PINN_DIRECT_A_2000.csv')
            policy.require(policy.sha(folder/'scores/POINTWISE_PINN_DIRECT_A_2000.csv')==q['score_sha256'],
                'Scores modified')
            variant_data[(variant,seed)]=data
    measures=[];details=[]
    for seed in policy.SEEDS:
        old=frozen[seed]
        orig=desc(old)
        measures.append({'seed':seed,'variant':'V25_BASELINE','comparison':'REFERENCE',**orig})
        for variant in policy.VARIANTS:
            new=variant_data[(variant,seed)]
            cur=desc(new)
            measures.append({'seed':seed,'variant':variant,'comparison':'V19 diagnostic',**cur})
            for r0,r1 in zip(old,new):
                policy.require(all(r0[k]==r1[k] for k in ('sample_id','Mach','alpha','cr_ref','ci_ref')),
                        'Not same V19 point in baseline and V28')
                M=float(r0['Mach']);a=float(r0['alpha'])
                details.append({'seed':seed,'variant':variant,'sample_id':int(r0['sample_id']),
                    'Mach':M,'alpha':a,'low_alpha_box':M<.65 and .02<=a<=.08,
                    'baseline_modal':float(r0['modal_phase_rel_l2']),
                    'variant_modal':float(r1['modal_phase_rel_l2']),
                    'delta_modal':float(r1['modal_phase_rel_l2'])-float(r0['modal_phase_rel_l2']),
                    'baseline_spectral':float(r0['spectral_rel_error']),
                    'variant_spectral':float(r1['spectral_rel_error'])})
    report={'campaign':'C31_V28_A42_ABLATIONS_EVAL_V1','reference':'V25 original A42 (23456,34567)',
        'warning':'V19 TEST used in diagnosing issue: these are diagnostic results, not new blind validation',
        'study_design':'paired-seed ablation: shared new C28S/F0 from scratch per seed, variants differ only in C30J42',
        'criteria':{'spec_mean':.02,'spec_max':.05,'modal_mean':.05,'modal_max':.07},
        'results':measures,'regional_effects':{}}
    for variant in policy.VARIANTS:
        for seed in policy.SEEDS:
            d=[r for r in details if r['variant']==variant and r['seed']==seed]
            for box in (False,True):
                sub=[r for r in d if r['low_alpha_box']==box]
                report['regional_effects'][f'{variant}_{seed}_{"low_box" if box else "rest"}']={
                    'n':len(sub), 'mean_delta_modal':float(np.mean([r['delta_modal'] for r in sub])) if sub else None,
                    'n_improved':sum(r['delta_modal']<0 for r in sub)}
    policy.EVAL.mkdir(parents=True,exist_ok=True)
    path=policy.EVAL/'REPORT_PAIRED_V28.json'
    csvpath=policy.EVAL/'REPORT_METRICS_V28.csv'
    perpoint=policy.EVAL/'POINTWISE_PAIR_V28.csv'
    for p in (path,csvpath,perpoint):policy.require(not p.exists(),'Report exists - no overwriting '+str(p))
    with csvpath.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(measures[0]));w.writeheader();w.writerows(measures)
    with perpoint.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    with path.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    for row in measures:
        print('V28_RESULT',row['variant'],row['seed'],'accept',row['global_accepted'],
              'modal max',row['mode_max'],'spectral max',row['spec_max'],flush=True)
    print('V28 REPORT COMPLETE',path)

if __name__=='__main__':main()
