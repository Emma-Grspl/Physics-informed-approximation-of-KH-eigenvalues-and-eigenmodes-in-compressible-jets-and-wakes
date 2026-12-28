#!/usr/bin/env python3
"""C31 V6: diagnostic-only summary of two numerical acceptance repairs."""
import json
from pathlib import Path
p=Path('results/analysis/C31_b34_root_acceptance_v6/points')
passed=[]; unresolved=[]; missing=[]
for sid in (25,26):
    path=p/f'C31_B_MATCH_{sid:03d}_v6.json'
    if not path.is_file():
        missing.append(sid)
        continue
    d=json.loads(path.read_text())
    candidates=[]
    for at in d['attempts']:
        if 'solver' not in at: continue
        root=at['solver']; checks=at.get('checks',{})
        candidates.append(at)
        print(f"B id={sid} method={at['parameterization']} "
              f"accepted={root['accepted']} root_residual={root['residual_norm']:.3e} "
              f"bounds_active={root.get('active_lower_ci') or root.get('active_upper_ci')} "
              f"L40={at['independent_L40']['residual_norm']:.3e} "
              f"matching={at['modal']['match']['complex_gamma_mismatch_at_match']:.3e} "
              f"QC={checks} time={at['compute_time_s']:.3f}s")
    (passed if d['new_candidate_pass'] else unresolved).append(sid)
print('C31 V6 targeted reports: PASS', passed, 'UNRESOLVED', unresolved, 'MISSING', missing)
print('V3/V4/V5 acceptance, prior timings, and B34 frozen checkpoint have not been altered.')
print('C31 V6 remains a numerical diagnostic, NOT a four-method benchmark or production pass.')
if missing: raise SystemExit(2)
