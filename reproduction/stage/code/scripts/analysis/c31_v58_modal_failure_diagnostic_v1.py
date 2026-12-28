#!/usr/bin/env python3
"""Read-only diagnosis of V58. No new shooting, no files created."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RAW=ROOT/'results/analysis/C31_V58_PINN_SEEDED_SHOOTING_V1/RAW_80'
REF=ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'

def qstats(values):
    v=np.asarray(values,dtype=float)
    if not len(v):return '(none)'
    return 'n={} p50={:.5g} p95={:.5g} max={:.5g}'.format(len(v),np.median(v),np.quantile(v,.95),v.max())

with REF.open(newline='') as f:truth=list(csv.DictReader(f))
assert len(truth)==4000 and [int(r['sample_id']) for r in truth]==list(range(4000))
records=[]
for k in range(80):
    d=json.loads((RAW/f'chunk_{k:03d}.json').read_text())
    assert d['chunk']==k and len(d['pointwise'])==50
    records.extend(d['pointwise'])
assert len(records)==4000 and [int(r['sample_id']) for r in records]==list(range(4000))

print('========== V58 MODAL FAILURE DIAGNOSIS ==========')
for branch in ('A','B'):
    data=[r for r in records if r['branch']==branch]
    states=Counter(r['status'] for r in data)
    print('\nBRANCH',branch,'states:',dict(states))
    rejected=[r for r in data if r['status']=='MODAL_QC_FAILED']
    miss=Counter()
    combinations=Counter()
    spec_d=[]; seed_d=[]; close=[]
    for r in rejected:
        checks=r.get('modal_checks') or {}
        failed=tuple(sorted(k for k,v in checks.items() if v is not True))
        if not failed:failed=('NO_MODAL_CHECKS_RECORD',)
        miss.update(failed);combinations[failed]+=1
        sid=int(r['sample_id'])
        c=complex(float(r['cr']),float(r['ci']))
        t=complex(float(truth[sid]['cr_ref']),float(truth[sid]['ci_ref']))
        delta=abs(c-t)
        spec_d.append(delta)
        seed_d.append(abs(complex(float(r['seed_cr']),float(r['seed_ci']))-t))
        if delta<1e-5:close.append(sid)
    print('  MODAL_QC_FAILED total:',len(rejected))
    print('  Failing QC criteria:',dict(miss))
    print('  Top failing combinations:')
    for key,n in combinations.most_common(8):print('   ',n,','.join(key))
    print('  Rejected but eigenvalue |c - c_ref| < 1e-5:',len(close))
    print('  Eigenvalue delta for modal rejects:',qstats(spec_d))
    print('  PINN seed delta for modal rejects:',qstats(seed_d))
    print('  Representative rejected cases:')
    for r in rejected[:5]:
        sid=int(r['sample_id']); t=complex(float(truth[sid]['cr_ref']),float(truth[sid]['ci_ref']))
        c=complex(float(r['cr']),float(r['ci']))
        print('   ID',sid,'M',r['Mach'],'alpha',r['alpha'],'delta_c',round(abs(c-t),10),
              'checks',r.get('modal_checks'))

    # Root and L40 success are not the same as the complete numeric_qc flag.
    roots=sum(r.get('successful_root',False) for r in data)
    independent=sum(r.get('independent_L40_residual') is not None and
                    math.isfinite(float(r['independent_L40_residual'])) and
                    float(r['independent_L40_residual'])<1e-6 for r in data)
    close_roots=0
    for r in data:
        if r.get('cr') is None or r.get('ci') is None:continue
        sid=int(r['sample_id'])
        t=complex(float(truth[sid]['cr_ref']),float(truth[sid]['ci_ref']))
        close_roots+=abs(complex(float(r['cr']),float(r['ci']))-t)<1e-5
    print('  Root accepted:',roots,'/2000; L40 passes:',independent,'/2000')
    print('  Root value within 1e-5 of V55:',close_roots,'/2000 (does not certify modal target)')
print('\nV58_MODAL_DIAGNOSTIC_READ_ONLY_COMPLETE')
