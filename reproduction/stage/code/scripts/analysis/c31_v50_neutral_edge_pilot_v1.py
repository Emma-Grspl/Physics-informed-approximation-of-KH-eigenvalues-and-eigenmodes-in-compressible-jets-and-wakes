#!/usr/bin/env python3
"""Read-only pilot for three V48B unresolved B roots near the neutral edge.

Tests whether direct TARGET refinement with scaled bounded least-squares can
recover independent roots missed by V49 intermediate-step continuation.
No result files, no QC relaxation, no TEST mutation, no certification claims.
"""
from __future__ import annotations

from collections import Counter
import math
import numpy as np
from scipy.optimize import least_squares

from code.scripts.analysis.c31_v49_adaptive_recovery_v1 import inputs
from code.scripts.analysis.c31_v47_match_refinement_v1 import mismatch
from code.scripts.analysis.c31_v46_classical_candidates_v1 import independent_modal_qc

IDS = (3576, 3672, 3985)
MATCH_TOL = 1e-9
PAIR_TOL = 1e-6
C_SCALE = 1e-4
JAC_STEP = 1e-3  # 1e-7 in physical eigenvalue units


def normfun(m, a, c):
    return float(np.linalg.norm(mismatch(m, a, c)))


def ls_refine(m, a, c0):
    """Bounded scaled least squares; numerical Jacobian using absolute c steps.

    This is a diagnostic independent of the old HYBR solver; solver success
    is not used as a certification criterion, only the actual residual and QC.
    """
    lo = (1e-14 - c0.imag) / C_SCALE
    x0 = np.zeros(2, dtype=float)
    lower = np.array([-np.inf, lo])
    upper = np.array([np.inf, np.inf])

    def c_of(x):
        return complex(c0.real + C_SCALE * float(x[0]),
                       c0.imag + C_SCALE * float(x[1]))

    def fun(x):
        return 1e8 * np.asarray(mismatch(m, a, c_of(x)), dtype=float)

    def jac(x):
        J = np.empty((2, 2), dtype=float)
        for i in range(2):
            plus = np.array(x, copy=True)
            minus = np.array(x, copy=True)
            plus[i] += JAC_STEP
            minus[i] -= JAC_STEP
            if minus[1] <= lo:
                J[:, i] = (fun(plus) - fun(x)) / JAC_STEP
            else:
                J[:, i] = (fun(plus) - fun(minus)) / (2 * JAC_STEP)
        return J

    res = least_squares(
        fun, x0, jac=jac, bounds=(lower, upper), method='trf',
        max_nfev=80, xtol=1e-12, ftol=1e-12, gtol=1e-12,
    )
    c = c_of(res.x)
    return c, dict(optimizer_success=bool(res.success),
                   nfev=int(res.nfev), njev=int(res.njev) if res.njev is not None else None,
                   message=str(res.message).strip(),
                   start_residual=normfun(m,a,c0),
                   final_residual=normfun(m,a,c),
                   displacement=abs(c-c0))


def trial_seeds(q):
    """Use distinct V48B donor origins, never an unrecorded/implied solution."""
    candidates = []
    for t in q.get('trials', []):
        if t.get('source') != 'DONOR' or not t.get('trace'):
            continue
        last = t['trace'][-1]
        try:
            c = complex(float(last['cr']), float(last['ci']))
            r = float(last.get('mismatch_L15', float('inf')))
            donor_id = int(t['donor_id'])
        except (ValueError, TypeError, KeyError):
            continue
        if np.isfinite([c.real, c.imag, r]).all() and c.imag > 0:
            candidates.append((r, donor_id, c, t['result']))
    candidates.sort(key=lambda x: x[0])
    out = []
    seen = set()
    for item in candidates:
        if item[1] not in seen:
            out.append(item)
            seen.add(item[1])
        if len(out) == 3:
            break
    return out


def main():
    pending, qcfailed, donors, manifest = inputs()
    assert len(pending) == 24 and len(qcfailed) == 2
    q_by_id = {int(q['sample_id']): q for q in pending}
    assert all(sid in q_by_id for sid in IDS)
    print('V50_READONLY_PILOT geometry_sha256=',manifest['geometry_sha256'],flush=True)
    print('TEST IDs:', IDS, 'No V46/V47/V48A/V48B/V49 mutation',flush=True)
    for sid in IDS:
        q=q_by_id[sid]
        m=float(q['Mach']);a=float(q['alpha'])
        print(f'\n=== ID {sid} | B M={m:.10f} alpha={a:.10f} ===',flush=True)
        successes=[]
        seeds=trial_seeds(q)
        print('DONOR_ORIGINS=',len(seeds),flush=True)
        for reported_r,donor,c0,state in seeds:
            print(f'DONOR={donor} state={state} c0={c0} '
                  f'recorded_residual={reported_r:.5e}',flush=True)
            try:
                c1,info=ls_refine(m,a,c0)
                print('LS_RESULT',f'c={c1}',
                      f'r0={info["start_residual"]:.5e}',
                      f'r1={info["final_residual"]:.5e}',
                      f'dc={info["displacement"]:.5e}',
                      f'nfev={info["nfev"]}',
                      f'optimizer_success={info["optimizer_success"]}',
                      f'message={info["message"]}',flush=True)
                if c1.imag>0 and np.isfinite([c1.real,c1.imag]).all() and info['final_residual']<MATCH_TOL:
                    successes.append((donor,c1,info['final_residual']))
            except Exception as exc:
                print('LS_EXCEPTION',donor,type(exc).__name__,str(exc)[:220],flush=True)
        pairs=[]
        for i,(d1,c1,r1) in enumerate(successes):
            for d2,c2,r2 in successes[i+1:]:
                if d1 != d2 and abs(c1-c2)<PAIR_TOL:
                    pairs.append((d1,d2,c1,c2,abs(c1-c2)))
        print('L15_PASS_ROOTS=',len(successes),'DISTINCT_ORIGIN_PAIRS=',len(pairs),flush=True)
        if pairs:
            d1,d2,c1,c2,gap = min(pairs,key=lambda x:x[-1])
            c = min((c1,c2),key=lambda z:normfun(m,a,z))
            print('BEST_PAIR donors=',d1,d2,'gap=',gap,flush=True)
            try:
                mode,qc=independent_modal_qc('B',m,a,c.real,c.imag)
                print('V46_EQUIVALENT_QC_PILOT mode=',mode is not None,
                      'reason=',qc.get('reason'),
                      'L40=',qc.get('L40_independent_residual',qc.get('residual')),
                      'checks=',qc.get('checks'),flush=True)
            except Exception as exc:
                print('QC_EXCEPTION',type(exc).__name__,str(exc)[:220],flush=True)
        else:
            print('UNRESOLVED: do not claim certified root',flush=True)
    print('\nV50_READONLY_PILOT_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
