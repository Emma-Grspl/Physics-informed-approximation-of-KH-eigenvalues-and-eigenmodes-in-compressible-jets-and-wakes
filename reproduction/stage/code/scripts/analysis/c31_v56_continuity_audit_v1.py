#!/usr/bin/env python3
"""V56 global spectral/modal *screening* across all 4000 V55 provisional references.

No PINN; no shooting; neighbor discontinuities are investigation flags, not proof of
branch switching. Can be followed by full numerical-refinement audit V56.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
OUT = ROOT/'results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1'
CSV = REF/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
MANIFEST = REF/'MANIFEST_V55_QC_PROVISIONAL.json'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def source():
    man=json.loads(MANIFEST.read_text())
    assert man['n_total']==4000 and man['n_A']==man['n_B']==2000
    for name,digest in man['output_sha256'].items():
        assert sha(REF/name)==digest, f'STOP: V55 hash mismatch {name}'
    with CSV.open(newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==4000
    ids=np.array([int(r['sample_id']) for r in rows]);assert np.array_equal(ids,np.arange(4000))
    assert [r['branch'] for r in rows]==['A']*2000+['B']*2000
    coords=np.asarray([[float(r['Mach']),float(r['alpha'])] for r in rows])
    eig=np.asarray([complex(float(r['cr_ref']),float(r['ci_ref'])) for r in rows])
    assert np.isfinite(coords).all() and np.isfinite(eig).all() and np.all(eig.imag>0)
    modes=[]; y0=None
    for branch,lo in [('A',0),('B',2000)]:
        with np.load(REF/f'MODES_{branch}_2000_QC_PROVISIONAL.npz',allow_pickle=False) as z:
            assert np.array_equal(z['sample_id'],np.arange(lo,lo+2000))
            y=z['y'].astype(float)
            assert y.shape==(376,) and abs(y[25]-1)<1e-10
            if y0 is None:y0=y
            assert np.allclose(y,y0,atol=1e-12,rtol=0)
            p=z['p_real']+1j*z['p_imag']
            assert p.shape==(2000,376) and np.isfinite(p).all()
            assert np.max(np.abs(p[:,25]-1))<5e-6
            modes.append(p)
    return man, rows, coords, eig, np.vstack(modes), y0


def compute():
    man,rows,coords,eig,modes,y=source()
    if OUT.exists():
        raise SystemExit(f'STOP: V56 folder already exists: {OUT}; use --status')
    OUT.mkdir(parents=True,exist_ok=False)
    result=[]
    summary={'campaign':OUT.name,'source_manifest_sha256':sha(MANIFEST),
             'source_geometry_sha256':man['final_geometry_sha256'],
             'interpretation':'Neighbor checks are screening flags, not independent branch certification.',
             'branches':{}}
    for br,st in [('A',0),('B',2000)]:
        en=st+2000; crd=coords[st:en]; vals=eig[st:en]; p=modes[st:en]
        span=np.ptp(crd,axis=0);assert np.all(span>0)
        x=(crd-crd.min(axis=0))/span
        tree=cKDTree(x)
        dd,ii=tree.query(x,k=9)
        # Nearest-neighbor local spectrum and mode, with phase/scale alignment.
        nearest_dist=dd[:,1]
        nearest_id=ii[:,1]
        nn_spectral=np.abs(vals-vals[nearest_id])
        # Mode relative error after optimal complex scale alignment.
        a=p
        b=p[nearest_id]
        aa=np.einsum('ij,ij->i',a.conj(),a).real
        bb=np.einsum('ij,ij->i',b.conj(),b).real
        cross=np.einsum('ij,ij->i',b.conj(),a)
        moderr=np.sqrt(np.maximum(0,1-np.abs(cross)**2/np.maximum(aa*bb,1e-300)))
        # Affine fit to 8 nearest points: local prediction error, no imposed physical smoothness.
        fit=np.full(2000,np.nan)
        for j in range(2000):
            neighbors=ii[j,1:]
            d=dd[j,1:]
            if d[-1]>0.09:continue  # sparse neighborhood: do not interpolate across gaps
            X=np.column_stack((np.ones(len(neighbors)),x[neighbors]-x[j]))
            weights=1/np.maximum(d,1e-4)
            pred=np.linalg.lstsq(X*weights[:,None],vals[neighbors]*weights,rcond=None)[0][0]
            fit[j]=abs(pred-vals[j])
        q_s=float(np.quantile(nn_spectral,0.99));q_m=float(np.quantile(moderr,0.99))
        valid=fit[np.isfinite(fit)]
        q_f=float(np.quantile(valid,.99)) if len(valid) else None
        flag= (nn_spectral>q_s)|(moderr>q_m)
        if q_f is not None:flag |= (fit>q_f)
        isolated=dd[:,8]>0.09
        flag |= isolated
        summary['branches'][br]={
          'n':2000,'spectral_nn_q50':float(np.quantile(nn_spectral,.5)),
          'spectral_nn_q99':q_s,'spectral_nn_max':float(nn_spectral.max()),
          'modal_shape_nn_q50':float(np.quantile(moderr,.5)),
          'modal_shape_nn_q99':q_m,'modal_shape_nn_max':float(moderr.max()),
          'local_fit_abs_q99':q_f,
          'isolated_8neighbor_count':int(isolated.sum()),
          'flagged_for_review_count':int(flag.sum()),
          'caveat':'High gradients/edges and support holes can produce legitimate flags; manual inspection required.',
        }
        for j in range(2000):
            k=st+j
            result.append(dict(sample_id=k,branch=br,Mach=f'{coords[k,0]:.10f}',
                alpha=f'{coords[k,1]:.10f}',cr_ref=f'{vals[j].real:.17g}',ci_ref=f'{vals[j].imag:.17g}',
                nearest_sample_id=st+int(nearest_id[j]),
                nearest_geometry_distance_normalized=f'{nearest_dist[j]:.9g}',
                nearest_delta_c=f'{nn_spectral[j]:.9g}',
                nearest_phase_aligned_modal_shape_error=f'{moderr[j]:.9g}',
                local_affine_spectral_residual=f'{fit[j]:.9g}',
                insufficient_local_neighbors=bool(isolated[j]),
                review_flag=bool(flag[j]),source_phase=rows[k]['source_phase']))
        print(f'{br}: n=2000, spectral nn q99={q_s:.4e}, modal-shape nn q99={q_m:.4e}, '+
              f'review={int(flag.sum())}, isolated={int(isolated.sum())}',flush=True)
    path=OUT/'CONTINUITY_ALL_4000.csv'
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    summary['continuity_csv_sha256']=sha(path)
    (OUT/'CONTINUITY_SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print('V56_CONTINUITY_SCREEN_COMPLETE: 4000/4000; NOT A CERTIFICATION VERDICT')
    print('FILES:',path,OUT/'CONTINUITY_SUMMARY.json')


def status():
    _,_,_,_,_,_=source()
    p=OUT/'CONTINUITY_SUMMARY.json'
    assert p.is_file(),'No continuity output; run --continuity'
    man=json.loads(p.read_text())
    assert sha(OUT/'CONTINUITY_ALL_4000.csv')==man['continuity_csv_sha256']
    print('V56_CONTINUITY_INTEGRITY_PASS 4000/4000')
    for b,s in man['branches'].items():
        print(b, 'review flags',s['flagged_for_review_count'],'isolated',s['isolated_8neighbor_count'])
    print('STATUS: SCREENING_ONLY; numerical convergence still required')


if __name__=='__main__':
    a=argparse.ArgumentParser(); g=a.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true');g.add_argument('--continuity',action='store_true');g.add_argument('--status',action='store_true')
    q=a.parse_args()
    if q.preflight:
        man,rows,coords,eig,modes,y=source()
        print('V56_PREFLIGHT_PASS',len(rows),'refs, modes',modes.shape,'geometry',man['final_geometry_sha256'])
    elif q.continuity:compute()
    else:status()
