#!/usr/bin/env python3
"""V56 numerical convergence experiments for every V55 classical eigenvalue/mode.

Three independently integrated settings: L15/h.2, L15/h.1, L40/h.2.
A seeded re-solve is NOT independent discovery of the branch. V56 output is a
numeric comparison requiring review, not automatic certification.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
REF=ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
OUT=ROOT/'results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1'
RAW=OUT/'NUMERIC_RAW_V1'
NCHUNKS=80
PERCHUNK=50
SETS=[('L15_H02',15.,.2,1e-12,1e-14),
      ('L15_H01',15.,.1,1e-12,1e-14),
      ('L40_H02',40.,.2,1e-12,1e-14)]
PILOT_IDS=[0,1856,2000,3406,3672,3999]


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def check_sources():
    man=json.loads((REF/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())
    assert man['n_total']==4000
    for fname,dig in man['output_sha256'].items():
        assert sha(REF/fname)==dig, f'STOP: V55 source changed: {fname}'
    p=OUT/'CONTINUITY_SUMMARY.json'
    assert p.is_file(),'Run V56 continuity analysis first'
    continuity=json.loads(p.read_text())
    assert continuity['source_geometry_sha256']==man['final_geometry_sha256']
    assert sha(OUT/'CONTINUITY_ALL_4000.csv')==continuity['continuity_csv_sha256']
    with (REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==4000 and [int(q['sample_id']) for q in rows]==list(range(4000))
    return rows,man


def baseline_modes():
    z=[]; y=None
    for br in ('A','B'):
        with np.load(REF/f'MODES_{br}_2000_QC_PROVISIONAL.npz',allow_pickle=False) as f:
            yy=f['y'].astype(float)
            if y is None:y=yy
            else:assert np.array_equal(y,yy)
            z.append(f['p_real']+1j*f['p_imag'])
    return y,np.vstack(z)


def physics():
    # Lazy: only numerical jobs need heavyweight SciPy/physical solver imports.
    from scipy.optimize import root as scipy_root
    from classical_solver.riccati_shooting import SolverSettings,matching_residual
    from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
    from classical_solver.mode_symmetry import symmetrize_mode_from_positive_half,classify_pressure_parity_from_center
    from base_flows.profiles import BickleyJet
    from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,OUTPUT_DY,METHOD
    return (scipy_root,SolverSettings,matching_residual,integrate_branch,reconstruct_mode,
            symmetrize_mode_from_positive_half,classify_pressure_parity_from_center,
            BickleyJet,canonicalize,OUTPUT_DY,METHOD)


def rel_shape_error(a,b):
    # Optimal complex amplitude+phase adjustment. 0 identical shape, 1 orthogonal.
    aa=float(np.vdot(a,a).real);bb=float(np.vdot(b,b).real)
    if aa<=0 or bb<=0 or not np.isfinite([aa,bb]).all():return float('nan')
    corr=abs(np.vdot(b,a))**2/(aa*bb)
    return float(np.sqrt(max(0.,1.-min(1.,corr))))


def calculate(q,y_ref,mode_ref,P):
    (root_fn,SolverSettings,matching_residual,integrate_branch,reconstruct_mode,
     symmetrize,classify,BickleyJet,canonicalize,OUTPUT_DY,METHOD)=P
    m=float(q['Mach']);a=float(q['alpha']);br=q['branch'];sid=int(q['sample_id'])
    cbase=complex(float(q['cr_ref']),float(q['ci_ref']))
    flow=BickleyJet()
    result={'sample_id':sid,'branch':br,'Mach':m,'alpha':a,'c_reference':[cbase.real,cbase.imag],
            'source_phase':q['source_phase'],'by_setting':{},'elapsed_s':None}
    rebuilt={}
    t0=time.perf_counter()
    for label,L,h,rtol,atol in SETS:
        entry={'setting':label,'domain_half_length':L,'max_step':h,'rtol':rtol,'atol':atol}
        try:
            settings=SolverSettings('C31_V56_'+label,L,1.,h,rtol,atol)
            calls=[0]
            def mismatch(z):
                calls[0]+=1
                c=complex(float(z[0]),float(z[1]))
                r=matching_residual(Mach=m,alpha=a,c=c,settings=settings,base_flow=flow)
                return np.array([float(r['delta_kappa']),float(r['delta_q'])])
            # Start each numerical setting from the SAME V55 root.
            sol=root_fn(mismatch,[cbase.real,cbase.imag],method='hybr',options={'xtol':1e-11,'maxfev':65})
            c=complex(float(sol.x[0]),float(sol.x[1]))
            defect=float(np.linalg.norm(mismatch(sol.x)))
            entry.update(cr=c.real,ci=c.imag,delta_c_from_V55=abs(c-cbase),
                         root_mismatch=defect,optimizer_success=bool(sol.success),
                         optimizer_message=str(sol.message),root_nfev=int(sol.nfev),
                         evaluated_calls=calls[0])
            if not (np.isfinite([c.real,c.imag,defect]).all() and c.imag>0 and defect<1e-7):
                entry['status']='ROOT_NOT_NUMERICALLY_RESOLVED'
            else:
                kw=dict(Mach=m,alpha=a,c=c,settings=settings,output_dy=OUTPUT_DY,
                        method=METHOD,base_flow=flow)
                left=integrate_branch(side='left',**kw)
                right=integrate_branch(side='right',**kw)
                raw,match=reconstruct_mode(left,right)
                parity=classify(raw)
                expected={'A':'odd','B':'even'}[br]
                canon=canonicalize(symmetrize(raw,parity=expected),expected)
                yp=np.asarray(canon['y'],float)
                pp=np.asarray(canon['p'],complex)
                mask=(yp>=-1e-12)
                yp=yp[mask];pp=pp[mask]
                order=np.argsort(yp);yp=yp[order];pp=pp[order]
                # Exact target gauge p(y=1)=1 on the common V55 half-domain grid.
                if (yp[0]>1e-8 or yp[-1]<15-1e-8 or
                    parity['preferred_parity'] != expected):
                    raise RuntimeError('Mode domain/parity invalid for comparison')
                pi=np.interp(y_ref,yp,pp.real)+1j*np.interp(y_ref,yp,pp.imag)
                j=int(np.argmin(abs(y_ref-1.)))
                if abs(pi[j])<1e-12 or not np.isfinite(pi).all():
                    raise RuntimeError('Mode gauge/finite failure')
                pi=pi/pi[j]
                rebuilt[label]=pi
                entry.update(status='RECONSTRUCTED',mode_half_grid_points=len(yp),
                             modal_gauge_error=float(abs(pi[j]-1)),
                             mode_shape_delta_from_V55=rel_shape_error(mode_ref,pi),
                             match_at_refined_root=float(match['complex_gamma_mismatch_at_match']))
        except Exception as exc:
            entry['status']='EXCEPTION'
            entry['exception']=f'{type(exc).__name__}: {exc}'
            entry['traceback_tail']=traceback.format_exc()[-600:]
        result['by_setting'][label]=entry
    result['elapsed_s']=round(time.perf_counter()-t0,4)
    if all(z in rebuilt for z,_,_,_,_ in SETS):
        p1,p2,p3=(rebuilt[z] for z,_,_,_,_ in SETS)
        e1,e2,e3=(result['by_setting'][z] for z,_,_,_,_ in SETS)
        c1,c2,c3=(complex(e['cr'],e['ci']) for e in (e1,e2,e3))
        result['comparison']={
          'L15_step_delta_c':abs(c1-c2),
          'L15_step_delta_ci':abs(c1.imag-c2.imag),
          'L15_step_modal_shape_error':rel_shape_error(p1,p2),
          'L15_vs_L40_delta_c':abs(c1-c3),
          'L15_vs_L40_delta_ci':abs(c1.imag-c3.imag),
          'L15_vs_L40_modal_shape_error':rel_shape_error(p1,p3),
        }
        result['status']='THREE_SETTINGS_COMPARABLE'
    else:
        result['status']='REVIEW_NUMERICAL_FAILURE'
    return result,rebuilt


def run(indices,write,index=None):
    rows,man=check_sources()
    y,modes=baseline_modes()
    P=physics()
    reports=[]; rebuilt_by_setting={name:[] for name,_,_,_,_ in SETS}
    for sid in indices:
        report,rebuilt=calculate(rows[sid],y,modes[sid],P)
        reports.append(report)
        for label in rebuilt_by_setting:
            rebuilt_by_setting[label].append(rebuilt.get(label,np.full(len(y),np.nan+1j*np.nan)))
        print(f'V56_NUMERIC ID={sid} {report["status"]} '+
              f'elapsed={report["elapsed_s"]:.2f}s',flush=True)
    if not write:
        print('V56_PILOT_COMPLETE; no files written');return
    assert index is not None
    RAW.mkdir(parents=True,exist_ok=True)
    jpath=RAW/f'chunk_{index:03d}.json';zpath=RAW/f'chunk_{index:03d}.npz'
    if jpath.exists() or zpath.exists():raise RuntimeError(f'STOP output already exists for chunk {index}')
    # Write packed mode comparison profiles before JSON manifest, atomically, without overwrite.
    ztmp=None;jtmp=None
    try:
        with tempfile.NamedTemporaryFile('wb',dir=RAW,prefix='.v56_',suffix='.npz',delete=False) as f:
            ztmp=Path(f.name)
            kw={'sample_id':np.asarray(indices,dtype=np.int64),'y':y}
            for label, seq in rebuilt_by_setting.items():
                kw['p_'+label+'_real']=np.asarray(seq).real
                kw['p_'+label+'_imag']=np.asarray(seq).imag
            np.savez_compressed(f,**kw)
        with np.load(ztmp,allow_pickle=False) as z:
            assert np.array_equal(z['sample_id'],np.asarray(indices))
        payload=dict(campaign='C31_V56_ALL_REFERENCE_AUDIT_V1',chunk=index,
                     sample_ids=indices,geometry_sha256=man['final_geometry_sha256'],
                     source_V55_manifest_sha256=sha(REF/'MANIFEST_V55_QC_PROVISIONAL.json'),
                     settings=SETS,pointwise=reports,mode_npz_sha256=sha(ztmp))
        with tempfile.NamedTemporaryFile('w',dir=RAW,prefix='.v56_',suffix='.json',delete=False) as f:
            jtmp=Path(f.name)
            json.dump(payload,f,indent=2,allow_nan=False)
            f.write('\n')
        os.link(ztmp,zpath)
        os.link(jtmp,jpath)
    finally:
        if ztmp is not None:ztmp.unlink(missing_ok=True)
        if jtmp is not None:jtmp.unlink(missing_ok=True)
    print(f'V56_CHUNK_COMPLETE {index} n={len(indices)} '+
          f'comparable={sum(p["status"]=="THREE_SETTINGS_COMPARABLE" for p in reports)}')


def status():
    rows,man=check_sources()
    complete=[];invalid=[];statuses={}; seen=set()
    for i in range(NCHUNKS):
        j=RAW/f'chunk_{i:03d}.json';z=RAW/f'chunk_{i:03d}.npz'
        if not j.exists() and not z.exists():continue
        try:
            assert j.is_file() and z.is_file()
            d=json.loads(j.read_text()); ids=list(range(i*PERCHUNK,(i+1)*PERCHUNK))
            assert d['chunk']==i and d['sample_ids']==ids
            assert d['geometry_sha256']==man['final_geometry_sha256']
            assert d['mode_npz_sha256']==sha(z)
            assert len(d['pointwise'])==PERCHUNK
            for k,p in zip(ids,d['pointwise']):
                assert p['sample_id']==k and k not in seen
                seen.add(k)
                statuses[p['status']]=statuses.get(p['status'],0)+1
            complete.append(i)
        except Exception as exc:invalid.append((i,str(exc)))
    print(f'V56_NUMERIC {len(complete)}/{NCHUNKS} complete chunks; {len(seen)}/4000 examined')
    print('Statuses:',statuses,'invalid:',invalid[:10])
    if not invalid and len(complete)==NCHUNKS and len(seen)==4000:
        print('V56_NUMERIC_INTEGRITY_PASS 4000/4000; review convergence metrics')
    return complete,invalid,seen


def finalize():
    complete,invalid,seen=status()
    assert not invalid and len(complete)==NCHUNKS and len(seen)==4000,'All chunks must finish before finalizing'
    if (OUT/'NUMERIC_CONVERGENCE_ALL_4000.csv').exists():
        raise RuntimeError('STOP: final numerical summary exists')
    data=[]
    keys=['L15_step_delta_c','L15_step_delta_ci','L15_step_modal_shape_error',
          'L15_vs_L40_delta_c','L15_vs_L40_delta_ci','L15_vs_L40_modal_shape_error']
    for i in range(NCHUNKS):
        d=json.loads((RAW/f'chunk_{i:03d}.json').read_text())
        for p in d['pointwise']:
            q=dict(sample_id=p['sample_id'],branch=p['branch'],Mach=p['Mach'],alpha=p['alpha'],
                   status=p['status'],source_phase=p['source_phase'],elapsed_s=p['elapsed_s'])
            for label,_,_,_,_ in SETS:
                entry=p['by_setting'][label]
                q[label+'_mismatch']=entry.get('root_mismatch')
                q[label+'_optimizer_success']=entry.get('optimizer_success')
                q[label+'_status']=entry['status']
            for k in keys:q[k]=p.get('comparison',{}).get(k)
            data.append(q)
    assert len(data)==4000
    p=OUT/'NUMERIC_CONVERGENCE_ALL_4000.csv'
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary={'campaign':OUT.name,'source_geometry_sha256':json.loads((REF/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())['final_geometry_sha256'],
             'n_total':4000,'statuses':{},'interpretation':
             'Comparison of seeded re-solved roots/modes at L15 h.2/h.1 and L40 h.2; '+
             'not an independently discovered-branch certification.',
             'threshold_policy':'No unapproved modal/spectral tolerances imposed; inspect distributions and anomalies.',
             'metrics':{},'summary_csv_sha256':sha(p)}
    for d in data:summary['statuses'][d['status']]=summary['statuses'].get(d['status'],0)+1
    for k in keys:
        vals=np.array([float(d[k]) for d in data if d[k] is not None and np.isfinite(float(d[k]))])
        summary['metrics'][k]=dict(n=int(len(vals)),median=float(np.median(vals)) if len(vals) else None,
                q95=float(np.quantile(vals,.95)) if len(vals) else None,
                q99=float(np.quantile(vals,.99)) if len(vals) else None,
                maximum=float(vals.max()) if len(vals) else None)
    (OUT/'NUMERIC_SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print('V56_NUMERIC_SUMMARY_CREATED',len(data),'rows')
    for k,v in summary['metrics'].items():print(k,v)
    print('STATUS: REVIEW_NUMERICAL_CONVERGENCE; not automatic certification')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true')
    g.add_argument('--pilot',action='store_true')
    g.add_argument('--chunk',type=int)
    g.add_argument('--status',action='store_true')
    g.add_argument('--finalize',action='store_true')
    arg=parser.parse_args()
    if arg.audit:
        rows,man=check_sources()
        print('V56_NUMERIC_PREFLIGHT_PASS',len(rows),'geom',man['final_geometry_sha256'])
    elif arg.pilot:run(PILOT_IDS,False)
    elif arg.chunk is not None:
        assert 0<=arg.chunk<NCHUNKS
        run(list(range(arg.chunk*PERCHUNK,(arg.chunk+1)*PERCHUNK)),True,arg.chunk)
    elif arg.status:status()
    else:finalize()
