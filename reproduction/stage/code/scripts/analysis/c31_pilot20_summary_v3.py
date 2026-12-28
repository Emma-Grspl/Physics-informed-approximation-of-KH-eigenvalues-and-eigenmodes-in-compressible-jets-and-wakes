#!/usr/bin/env python3
"""Read-only progress and robust preliminary stats: censored times not speedups."""
from pathlib import Path
from collections import Counter
import numpy as np
import json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_pilot20_preflight_v3 import checked,OUT


def fmt(x):return f'{x:.4f}' if np.isfinite(x) else 'NA'

def main():
    points,meta=checked();good=[];missing=[]
    for r in points.itertuples(index=False):
        p=OUT/'pointwise'/f'C31V3_{r.sample_id:03d}_{r.branch}.json'
        if not p.exists():missing.append(r.sample_id);continue
        d=json.loads(p.read_text())
        if (d['status']!='C31_V3_PILOT20_COMPLETED' or d['sample_id']!=r.sample_id
            or d['point_manifest_sha256']!=meta['sample_sha256']):
            raise RuntimeError(f'Unverified result {p}')
        good.append(d)
    print('C31V3 pilot20 complete',len(good),'/40; missing IDs',missing)
    print('All figures are PILOT ONLY, C11 calibration points, not independent.')
    for branch in ('A','B'):
        q=[d for d in good if d['branch']==branch]
        print(f'\n=== {branch}: {len(q)}/20 completed ===')
        if not q:continue
        z=[d['methods']['PINN'] for d in q]
        print('PINN: median spectral ms',fmt(1000*np.median([x['spectral_time_median_s'] for x in z])),
              'median full ms',fmt(1000*np.median([x['full_time_median_s'] for x in z])),
              'spectral error mean %',fmt(100*np.mean([x['accuracy']['spectral_rel_error'] for x in z])),
              'spectral error max %',fmt(100*np.max([x['accuracy']['spectral_rel_error'] for x in z])),
              'modal error mean %',fmt(100*np.mean([x['accuracy']['modal_phase_rel_l2'] for x in z])),
              'ci clipped',sum(bool(x['ci_clipped']) for x in z))
        for key in ('deterministic_multistart','PINN_seeded','random_multistart'):
            s=[d['methods'][key] for d in q]
            correct=sum(x['target_eigenpair_match'] for x in s)
            accepted=sum(x['success_numerical_and_parity'] for x in s)
            wrong=sum(x['first_accepted_is_wrong_target'] for x in s)
            durations=[x['end_to_end_time_s'] for x in s]
            calls=[x['root_objective_calls'] for x in s]
            print(f'{key}: correct {correct}/{len(s)}, accepted {accepted}/{len(s)}, wrong branch {wrong}/{len(s)}, '
                  f'wall (incl failures) sum {fmt(sum(durations))} s, median {fmt(np.median(durations))} s, '
                  f'median objective calls {fmt(np.median(calls))}')
            if correct:
                successes=[x['end_to_end_time_s'] for x in s if x['target_eigenpair_match']]
                print('  Conditional successful-only median',fmt(np.median(successes)),
                      's (NOT comparable as an overall speedup)')
    if len(good)==40:print('\nC31V3_ALL_40_COMPLETE (pilot, not validation of 2000-point benchmark)')
    else:print('\nC31V3_INCOMPLETE no final aggregate conclusion')
if __name__=='__main__':main()
