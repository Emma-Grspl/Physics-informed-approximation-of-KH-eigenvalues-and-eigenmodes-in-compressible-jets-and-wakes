#!/usr/bin/env python3
"""A42 read-only diagnostic of tail errors and effective boundary decay.

Not a replacement for PDE/Robin autograd diagnostics; the κ reference
below is a high-order *finite-difference estimate* from the reference mode.
No training, no mutations of existing experiments.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[3]
V19=R/'results/analysis/C31_V19_FINAL_TEST_AB_2000_V1'
V20=R/'results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1'
V25=R/'results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1'
OUT=R/'results/analysis/C31_V27_A42_TAIL_ROBIN_DIAG_V1'
SEEDS=(12345,23456,34567)

def require(q,reason):
    if not q:raise RuntimeError(reason)

def modes(p):
    require(p.is_file(),f'missing mode archive {p}')
    with np.load(p,allow_pickle=False) as z:
        ids=np.asarray(z['sample_id'],dtype=np.int64)
        y=np.asarray(z['y'],dtype=np.float64)
        pp=np.asarray(z['p_real'],dtype=np.float64)+1j*np.asarray(z['p_imag'],dtype=np.float64)
    require(pp.shape==(2000,376) and np.array_equal(ids,np.arange(2000)),'bad modal shapes or ids')
    require(y.shape==(376,) and np.allclose(np.diff(y),.04,rtol=0,atol=1e-12),'unexpected mode grid')
    return y,pp

def score_path(seed):
    return ((V20/'scores') if seed==12345 else (V25/f'A_seed{seed}'/'scores'))/'POINTWISE_PINN_DIRECT_A_2000.csv'

def mode_path(seed):
    return (V20/'A/PINN_MODES_A_2000.npz') if seed==12345 else (V25/f'A_seed{seed}/A/PINN_MODES_A_2000.npz')

def deriv_4th(p,h):
    return (25*p[:,-1]-48*p[:,-2]+36*p[:,-3]-16*p[:,-4]+3*p[:,-5])/(12*h)

def process():
    refcsv=V19/'TEST_A_2000.csv'
    with refcsv.open(newline='') as f: coords=list(csv.DictReader(f))
    require(len(coords)==2000 and [int(r['sample_id']) for r in coords]==list(range(2000)),'wrong TEST A')
    y,ref=modes(V19/'MODES_A_2000.npz')
    dref=deriv_4th(ref,.04)
    require(np.min(abs(ref[:,-1]))>1e-12,'reference zero at y=15: cannot estimate decay')
    kref=-dref/ref[:,-1]  # finite-difference effective *reference* decay
    records=[]
    for seed in SEEDS:
        yy,p=modes(mode_path(seed));require(np.array_equal(yy,y),'different grids')
        with score_path(seed).open(newline='') as f:sc=list(csv.DictReader(f))
        require(len(sc)==2000 and [int(r['sample_id']) for r in sc]==list(range(2000)),'wrong score ids')
        require(all(int(r['sample_id'])==i and float(r['Mach'])==float(coords[i]['Mach']) and
                    float(r['alpha'])==float(coords[i]['alpha']) for i,r in enumerate(sc)),
                'score/test coordinates differ')
        ov=np.sum(np.conj(ref)*p,axis=1)
        aligned=p*np.exp(-1j*np.angle(ov))[:,None]
        dp=deriv_4th(p,.04)
        # Exact far-field coefficient of the classical pressure equation:
        # kappa = alpha sqrt(1 - M^2 c^2), principal complex root Re(k)>=0.
        mach=np.array([float(r['Mach']) for r in sc])
        alpha=np.array([float(r['alpha']) for r in sc])
        c_ref=np.array([complex(float(r['cr_ref']),float(r['ci_ref'])) for r in sc])
        c_pred=np.array([complex(float(r['cr_pred']),float(r['ci_pred'])) for r in sc])
        kphysics_ref=alpha*np.sqrt(1 - mach*mach*c_ref*c_ref)
        kphysics_pred=alpha*np.sqrt(1 - mach*mach*c_pred*c_pred)
        robin_ref_phys_fd=dref+kphysics_ref*ref[:,-1]
        robin_pred_phys_fd=dp+kphysics_pred*p[:,-1]
        robin_pred_phys_fd_relative=(abs(robin_pred_phys_fd)/
                np.maximum(abs(dp)+abs(kphysics_pred*p[:,-1]),1e-12))
        robin_fd=dp+kref*p[:,-1]
        robin_relative=np.abs(robin_fd)/np.maximum(np.abs(dp)+np.abs(kref*p[:,-1]),1e-12)
        kpin=-dp/np.where(abs(p[:,-1])>1e-12,p[:,-1],np.nan+1j*np.nan)
        diff2=np.abs(aligned-ref)**2
        norm2=np.sum(abs(ref)**2,axis=1)
        phase=np.sqrt(diff2.sum(axis=1)/norm2)
        expected=np.array([float(r['modal_phase_rel_l2']) for r in sc])
        require(np.allclose(phase,expected,rtol=0,atol=1e-9),'modal error not V20-consistent')
        tail=(y>=8)
        boundary=(y>=14)
        total=np.maximum(diff2.sum(axis=1),1e-30)
        for i,r in enumerate(sc):
            row={'sample_id':i,'seed':seed,'Mach':float(coords[i]['Mach']),
                 'alpha':float(coords[i]['alpha']), 'modal_phase_l2':float(phase[i]),
                 'fails_modal_7pct':bool(phase[i]>=.07),
                 'tail_8_15_fraction_squared_error':float(diff2[i,tail].sum()/total[i]),
                 'last_14_15_fraction_squared_error':float(diff2[i,boundary].sum()/total[i]),
                 'abs_p_reference_y15':float(abs(ref[i,-1])),
                 'abs_p_prediction_y15':float(abs(p[i,-1])),
                 'norm_ratio':float(np.linalg.norm(p[i])/np.linalg.norm(ref[i])),
                 'kappa_ref_fd_real':float(kref[i].real),
                 'kappa_ref_fd_imag':float(kref[i].imag),
                 'kappa_pinn_fd_real':float(kpin[i].real),
                 'kappa_pinn_fd_imag':float(kpin[i].imag),
                 'absolute_robin_proxy_fd':float(abs(robin_fd[i])),
                 'relative_robin_proxy_fd':float(robin_relative[i]),
                 'kappa_physics_ref_real':float(kphysics_ref[i].real),
                 'kappa_physics_ref_imag':float(kphysics_ref[i].imag),
                 'kappa_physics_pred_real':float(kphysics_pred[i].real),
                 'kappa_physics_pred_imag':float(kphysics_pred[i].imag),
                 'robin_reference_physics_fd_abs':float(abs(robin_ref_phys_fd[i])),
                 'robin_pinn_physics_fd_abs':float(abs(robin_pred_phys_fd[i])),
                 'robin_pinn_physics_fd_relative':float(robin_pred_phys_fd_relative[i])}
            require(all(not isinstance(v,float) or math.isfinite(v) for v in row.values()),
                    f'nonfinite FD diagnostic seed={seed} ID={i}')
            records.append(row)
        bad=phase>=.07
        print(f'A42 seed={seed}: failed={bad.sum()} | max modal={max(phase):.5f} '
              f'| robin FD median failed={np.median(robin_relative[bad]) if bad.any() else float("nan"):.4g}',flush=True)
        for i in (39,269,878):
            print(f' ID={i} kref_fd={kref[i]:.6g} kpred_fd={kpin[i]:.6g} '
                  f'phys_robin_FD={abs(robin_pred_phys_fd[i]):.5g} '
                  f'phys_robin_relative={robin_pred_phys_fd_relative[i]:.5g} '
                  f'ref_phys_robin_FD={abs(robin_ref_phys_fd[i]):.5g}',flush=True)
    return records

def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--write',action='store_true')
    args=ap.parse_args()
    rows=process()
    if args.preflight:
        print('V27 A TAIL PREFLIGHT PASS: zero writes, all modes and V20 errors consistent')
        return
    require(not OUT.exists(),'V27 A diagnostic output exists; refusing overwrite')
    OUT.mkdir(parents=True,exist_ok=False)
    out=OUT/'A_TAIL_ROBIN_FD_6000.csv'
    with out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (OUT/'METHODOLOGY.json').open('x') as f:
        json.dump({'method':'4th-order one-sided FD derivative at y=15, h=0.04',
          'kappa_reference_proxy':'-reference_derivative / reference_value at y=15',
          'normalized_robin_proxy':'abs(PINN_derivative + kappa_reference_proxy * PINN_value) / (abs(PINN_derivative) + abs(kappa_reference_proxy*PINN_value))',
          'physical_kappa':'alpha * principal_complex_sqrt(1 - Mach**2 * c**2), using each reference/predicted eigenvalue',
          'robin_physics_fd':'p_y_FD(15) + physical_kappa * p(15), normalized by |p_y_FD| + |physical_kappa*p(15)|',
          'warning':'The physical Robin coefficient is exact, but the derivative is 4th-order finite-difference rather than autograd, so the result is NOT the exact autograd Robin residual. Near-zero boundary magnitude and FD noise can amplify relative errors. 6000 = 2000 TEST points x 3 seeds.',
          'baseline_unchanged':True},f,indent=2)
    print('V27 A DIAGNOSTIC WRITTEN:',out)

if __name__=='__main__':main()
