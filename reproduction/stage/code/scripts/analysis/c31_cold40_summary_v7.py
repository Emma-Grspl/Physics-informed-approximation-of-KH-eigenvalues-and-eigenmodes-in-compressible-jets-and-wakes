#!/usr/bin/env python3
"""C31 V7 read-only progress and scientifically qualified 40-point statistics."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_pilot20_preflight_v3 import checked
from c31_onepoint_common_v2 import A_SHA,B_SHA,require
OUT=ROOT/'results/analysis/C31_cold40_v7'


def main():
    pts,manifest=checked()
    reports=[];missing=[]
    for row in pts.itertuples(index=False):
        p=OUT/'pointwise'/f'C31V7_{int(row.sample_id):03d}_{row.branch}.json'
        if not p.is_file(): missing.append(int(row.sample_id));continue
        d=json.loads(p.read_text())
        require(d['status']=='C31_V7_COLD40_COMPLETED' and d['sample_id']==int(row.sample_id)
                and d['branch']==row.branch and d['sample_sha256']==manifest['sample_sha256'],
                f'Invalid V7 report {p}')
        require(d['checkpoint_sha256']==(A_SHA if row.branch=='A' else B_SHA),
                'Checkpoint hash mismatch '+str(p))
        reports.append(d)
    print('C31 V7 COLD40 finished:',len(reports),'/40 | missing:',missing)
    print('Scope: C11 calibration points, NOT independent testing. Historical C9 producer NOT located.')
    print('Timings exclude offline scoring, checkpoint/model load, PINN training.')
    for branch in ('A','B'):
        ds=[r for r in reports if r['branch']==branch]
        print(f'\n===== {branch} {len(ds)}/20 =====')
        if not ds:continue
        pin=[r['methods']['PINN'] for r in ds]
        print('PINN spectral/full p50(ms):',
              round(np.median([r['spectral_time_p50_s'] for r in pin])*1000,4),
              round(np.median([r['full_time_p50_s'] for r in pin])*1000,4),
              'spectral err mean/max %:',
              round(np.mean([r['accuracy']['spectral_rel_error'] for r in pin])*100,4),
              round(np.max([r['accuracy']['spectral_rel_error'] for r in pin])*100,4))
        for name in ('deterministic_multistart','PINN_seeded','random_multistart'):
            q=[r['methods'][name] for r in ds]
            durations=np.array([r['end_to_end_time_s'] for r in q]);
            correct=sum(bool(r['target_eigenpair_match']) for r in q)
            numerical=sum(bool(r['success_numerical_and_parity']) for r in q)
            polished=sum(any(t['success'] and t.get('v7_refined',False)
                    for t in r['trials']) for r in q)
            print(name,'correct',f'{correct}/{len(q)}','numerical',f'{numerical}/{len(q)}',
                  'polished_success',polished,
                  'total CPU s',round(float(sum(durations)),2),
                  'P50 s',round(float(np.median(durations)),3),
                  'P95 s',round(float(np.quantile(durations,.95)),3),
                  'objective_calls',sum(int(r['total_objective_calls']) for r in q))
        for rg in ('low_alpha','high_alpha','subsonic','supersonic'):
            x=[r for r in ds if r['region']==rg]
            if x:print(' ',rg,'PINN-seeded correct',sum(r['methods']['PINN_seeded']['target_eigenpair_match'] for r in x),f'/{len(x)}')
    if len(reports)==40:
        print('\nC31V7_PILOT_COMPLETE; no equal-success speedups reported until failure/mode coverage checked.')
    else:
        print('\nC31V7_INCOMPLETE; partial statistics only.')

if __name__=='__main__':main()
