#!/usr/bin/env python3
"""V9 progress and statistical coverage, never upgrades unverified oracle."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
import numpy as np
from c31_indep4000_common_v9 import BASE,check_sample

METHODS=('deterministic_multistart','PINN_seeded','random_multistart')
def quant(x,q):return float(np.quantile(x,q)) if x else float('nan')

def main():
    pts,meta=check_sample()
    for br in ('A','B'):
        a=pts[pts.branch==br]
        b=[];r=[];s=[]
        for row in a.itertuples(index=False):
            key=f'{int(row.sample_id):04d}_{br}'
            for directory,pattern,dest in (
              ('benchmark/pointwise',f'C31V9_{key}.json',b),
              ('oracle/pointwise',f'C31V9_REF_{key}.json',r),
              ('scores',f'C31V9_SCORE_{key}.json',s)):
                file=BASE/directory/pattern
                if file.is_file():
                    z=json.loads(file.read_text())
                    if z['geometry_sha256']!=meta['sample_sha256']:
                        raise RuntimeError('Tampered geometry key in '+str(file))
                    dest.append(z)
        oracle_ok=sum(q['status']=='REPEATED_NUMERICALLY_VERIFIED' for q in r)
        scored=[q for q in s if q['status']=='C31V9_OFFLINE_SCORING_COMPLETE']
        print('\n'+('='*68))
        print(f'BRANCH {br}: benchmark {len(b)}/2000; oracle {len(r)}/2000 (verified {oracle_ok}); scored {len(s)}/2000 (verified {len(scored)})')
        if r:
            statuses={}
            for q in r:statuses[q['status']]=statuses.get(q['status'],0)+1
            print('Oracle statuses:',statuses)
        if b:
            for m in METHODS:
                x=[v['methods'][m] for v in b]
                t=[float(v['end_to_end_time_s']) for v in x]
                print('TIMED',m,'numerical',sum(v['success_numerical_and_parity'] for v in x),'/',len(x),
                      'CPU sum',round(sum(t),2),'p50',round(quant(t,.5),3),'p95',round(quant(t,.95),3))
        if scored:
            for m in ('PINN',)+METHODS+('classical_continuation',):
                entries=[q['methods'][m] for q in scored if m in q['methods']]
                if not entries:continue
                if m=='PINN':evaluated=entries;correct=len(entries)
                else:
                    evaluated=[v for v in entries if v['correct_eigenpair']]
                    correct=len(evaluated)
                print('SCORED',m,'correct',correct,'/',len(scored),'conditional on verified oracle; n_stats=',len(evaluated))
                if evaluated:
                    for metric,mul in (('cr_abs_error',1),('ci_abs_error',1),('spectral_rel_error',100),('modal_phase_rel_l2',100)):
                        z=[v['accuracy'][metric]*mul for v in evaluated]
                        print(' ',metric,'mean',f'{np.mean(z):.7g}','p95',f'{np.quantile(z,.95):.7g}','max',f'{max(z):.7g}',
                              '(% if rel)' if mul==100 else '(abs)')
    print('\nC31 V9 independence statement: new fixed coordinates, C11 seeded ORACLE ONLY, reference never read during timed methods.')
    if len(list((BASE/'scores').glob('C31V9_SCORE_*.json')))==4000:
        print('C31_V9_ALL_SCORE_FILES_PRESENT; verify oracle coverage and branch correctness separately.')

if __name__=='__main__':main()
