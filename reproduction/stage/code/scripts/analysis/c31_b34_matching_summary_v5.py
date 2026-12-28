#!/usr/bin/env python3
"""Read-only summary of targeted B34 numerical polishing; NEVER a speedup claim."""
from pathlib import Path
import json
ids=(24,25,26,37,38)
root=Path('results/analysis/C31_b34_matching_polish_v5/points')
missing=[]; success=[]; unresolved=[]
for i in ids:
    p=root/f'C31_B_MATCH_{i:03d}_v5.json'
    if not p.is_file():missing.append(i);continue
    d=json.loads(p.read_text())
    match=[a for a in d['attempts'] if a.get('numeric_and_modal_pass')]
    (success if match else unresolved).append(i)
    prev=d['original_V3_root']['matching_L15']
    best=min((a.get('modal',{}).get('match',{}).get('complex_gamma_mismatch_at_match',float('inf')) for a in d['attempts']),default=float('inf'))
    print(f"B ID={i:02d} {d['region']} M={d['Mach']:.6f} a={d['alpha']:.6f} "
          f"prev_match={prev:.3e} post_best={best:.3e} "
          f"numeric_pass={bool(match)} time_s={d['total_polish_time_s']:.2f}")
print('C31 V5 targeted results: PASS',success,'UNRESOLVED',unresolved,'MISSING',missing)
print('B 20-point ACCEPTANCE NOT UPDATED; V5 is diagnostic only.')
if missing:raise SystemExit(2)
