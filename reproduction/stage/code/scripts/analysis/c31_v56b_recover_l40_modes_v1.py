#!/usr/bin/env python3
"""C31 V56B: repair the fixed 751-vs-2001-point modal canonicalization failure.

IMPORTANT: the L40 eigenvalues were already refined successfully in V56.
This program DOES NOT SOLVE ANY NEW ROOTS. It reconstructs only L40 modes,
then merges them with the archived V56 L15 roots and modes to compute
numerical-convergence diagnostics. V55 and V56 remain immutable.

No results constitute independent branch certification. No tolerance changes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT/'results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1'
OLD = PARENT/'NUMERIC_RAW_V1'
REF = ROOT/'results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
OUT = ROOT/'results/analysis/C31_V56B_L40_MODAL_GRID_FIX_V1'
RAW = OUT/'L40_MODAL_RAW_V1'
ORIGINAL_SCRIPT = ROOT/'code/scripts/analysis/c31_v56_numeric_refinement_v1.py'
EXPECTED_EXCEPTION = 'Expected 751 y points, got 2001'
NCHUNKS=80
NPOINTS_PER_CHUNK=50
PILOT_IDS=(0,1856,2000,3406,3672,3999)
SETTINGS_KEY='L40_H02'
L40 = 40.0
TARGET_HALF = 15.0
DY = 0.04


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def require(ok,description):
    if not ok: raise RuntimeError('STOP: '+description)


def original():
    require(ORIGINAL_SCRIPT.is_file(),'Original V56 numerical code absent')
    spec=importlib.util.spec_from_file_location('c31_v56_original_readonly',ORIGINAL_SCRIPT)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_source(validate_all=False):
    mod=original()
    csvrows,man=mod.check_sources()  # audits V55 hashes and prior continuity report
    require(len(csvrows)==4000,'V55 reference CSV not 4000 rows')
    parent_code_sha=checksum(ORIGINAL_SCRIPT)
    expected_manifest=checksum(REF/'MANIFEST_V55_QC_PROVISIONAL.json')
    old_ids=range(NCHUNKS) if validate_all else (0,37,79)
    for chunk in old_ids:
        p=OLD/f'chunk_{chunk:03d}.json'
        z=OLD/f'chunk_{chunk:03d}.npz'
        require(p.is_file() and z.is_file(),f'V56 old chunk {chunk} absent')
        data=json.loads(p.read_text())
        require(data['chunk']==chunk,'V56 original chunk ID mismatch')
        require(data['sample_ids']==list(range(chunk*50,(chunk+1)*50)),
                'V56 original chunk coordinate IDs mismatch')
        require(data['geometry_sha256']==man['final_geometry_sha256'],
                'V56 original geometry hash mismatch')
        require(data['source_V55_manifest_sha256']==expected_manifest,
                'V56 original V55 manifest SHA mismatch')
        require(checksum(z)==data['mode_npz_sha256'],f'V56 original mode SHA mismatch {chunk}')
        for pt in data['pointwise']:
            require(pt['by_setting']['L15_H02']['status']=='RECONSTRUCTED',
                    f'Original V56 L15_H02 unavailable at {pt["sample_id"]}')
            require(pt['by_setting']['L15_H01']['status']=='RECONSTRUCTED',
                    f'Original V56 L15_H01 unavailable at {pt["sample_id"]}')
            l40=pt['by_setting'][SETTINGS_KEY]
            require(l40['status']=='EXCEPTION' and
                    EXPECTED_EXCEPTION in l40.get('exception',''),
                    f'Unexpected original L40 result ID {pt["sample_id"]}: {l40["status"]}')
            c=complex(float(l40['cr']),float(l40['ci']))
            defect=float(l40['root_mismatch'])
            require(np.isfinite([c.real,c.imag,defect]).all() and c.imag>0 and defect<1e-7,
                    f'L40 eigenvalue not usable ID {pt["sample_id"]}')
    return mod,csvrows,man,parent_code_sha,expected_manifest


def load_original_chunk(k,man):
    p=OLD/f'chunk_{k:03d}.json';z=OLD/f'chunk_{k:03d}.npz'
    data=json.loads(p.read_text())
    require(data['chunk']==k and
            data['sample_ids']==list(range(k*50,(k+1)*50)) and
            data['geometry_sha256']==man['final_geometry_sha256'],
            f'V56 source JSON chunk {k} invalid')
    require(checksum(z)==data['mode_npz_sha256'],f'V56 source NPZ changed chunk {k}')
    with np.load(z,allow_pickle=False) as npz:
        require(np.array_equal(npz['sample_id'],np.arange(k*50,(k+1)*50)),
                f'V56 NPZ source IDs altered {k}')
        for label in ('L15_H02','L15_H01'):
            require(npz[f'p_{label}_real'].shape == (50,376),
                    f'V56 old L15 modes shape invalid {k}')
            require(np.isfinite(npz[f'p_{label}_real']).all() and
                    np.isfinite(npz[f'p_{label}_imag']).all(),
                    f'V56 old L15 modes nonfinite {k}')
    return data


def mode_shape_error(a,b):
    aa=float(np.vdot(a,a).real);bb=float(np.vdot(b,b).real)
    if not (np.isfinite([aa,bb]).all() and aa>0 and bb>0):
        return float('nan')
    cosine_sq=float(abs(np.vdot(b,a))**2/(aa*bb))
    return math.sqrt(max(0.,1.-min(1.,cosine_sq)))


def compute_l40_mode(item,yref,refmode,PHYS):
    (unused_root,SolverSettings,unused_matching,integrate_branch,reconstruct_mode,
     symmetrize,classify,BaseFlow,canonicalize,OUTPUT_DY,METHOD)=PHYS
    entry=item['by_setting'][SETTINGS_KEY]
    sid=int(item['sample_id']);branch=item['branch']
    m=float(item['Mach']);alpha=float(item['alpha'])
    expected={'A':'odd','B':'even'}[branch]
    out={'sample_id':sid,'branch':branch,'Mach':m,'alpha':alpha,
         'status':'V56B_EXCEPTION','reason':None,
         'L40_eigenvalue_from':'V56-original-saved-L40-root',
         'V56_L40_root_mismatch':float(entry['root_mismatch'])}
    try:
        require(entry['status']=='EXCEPTION' and EXPECTED_EXCEPTION in entry.get('exception',''),
                f'Unexpected parent L40 status ID {sid}')
        c=complex(float(entry['cr']),float(entry['ci']))
        require(np.isfinite([c.real,c.imag]).all() and c.imag>0,
                f'Invalid parent L40 eigenvalue ID {sid}')
        # Exactly the original L40 numerical settings, no re-solve or altered thresholds.
        settings=SolverSettings('C31_V56_L40_H02',L40,1.,.2,1e-12,1e-14)
        kw=dict(Mach=m,alpha=alpha,c=c,settings=settings,
                output_dy=OUTPUT_DY,method=METHOD,base_flow=BaseFlow())
        left=integrate_branch(side='left',**kw)
        right=integrate_branch(side='right',**kw)
        frame,matching=reconstruct_mode(left,right)
        parity=classify(frame)
        require(parity['preferred_parity']==expected,
                f'Pressure parity mismatch ID {sid}')
        symmetric=symmetrize(frame,parity=expected)
        ys=np.sort(symmetric['y'].to_numpy(float))
        require(ys.shape==(2001,) and
                np.allclose(ys,np.linspace(-40,40,2001),atol=1e-10,rtol=0),
                f'Unexpected L40 modal grid ID {sid}, n={len(ys)}')
        # Crucial fix: C11 canonicalize() is defined only on [-15,15]/751 points.
        # Only the OUTPUT mode frame is cropped; the Riccati integration remains L40.
        crop=symmetric.loc[(symmetric['y'] >= -TARGET_HALF-1e-10) &
                           (symmetric['y'] <= TARGET_HALF+1e-10)].copy()
        cy=np.sort(crop['y'].to_numpy(float))
        require(cy.shape==(751,) and
                np.allclose(cy,np.linspace(-15,15,751),atol=1e-10,rtol=0),
                f'Invalid cropped L40 grid ID {sid}')
        canonical=canonicalize(crop,expected)
        yf=np.asarray(canonical['y'],float)
        pf=np.asarray(canonical['p'],complex)
        mask=yf>=-1e-12
        yp=yf[mask];pp=pf[mask]
        require(yp.shape==(376,) and np.allclose(yp,yref,atol=1e-10,rtol=0),
                f'L40 positive domain grid differs from V55 ID {sid}')
        require(np.isfinite(pp).all(),f'L40 pressure nonfinite ID {sid}')
        j=int(np.argmin(abs(yp-1.)))
        require(abs(yp[j]-1.)<1e-10 and abs(pp[j])>1e-12,
                f'Mode pressure gauge absent ID {sid}')
        pp=pp/pp[j]
        require(np.isfinite(pp).all() and abs(pp[j]-1.)<1e-10,
                f'Invalid normalized pressure mode ID {sid}')
        out.update(status='V56B_L40_MODE_RECONSTRUCTED',reason=None,
                   cr=c.real,ci=c.imag,
                   full_L40_n=2001,canonical_grid_n=751,half_grid_n=376,
                   match_at_refined_root=float(matching['complex_gamma_mismatch_at_match']),
                   shape_error_vs_V55=mode_shape_error(refmode,pp))
        return out,pp
    except Exception as exc:
        out.update(status='V56B_EXCEPTION',reason=f'{type(exc).__name__}: {exc}'[:350],
                   traceback_tail=traceback.format_exc()[-500:])
        return out,None


def pilot():
    mod,rows,man,_,_=get_source(validate_all=False)
    y,modes=mod.baseline_modes()
    phys=mod.physics()
    print('V56B_PILOT: only L40 modal reconstruction; original L15/L40 roots reused')
    for sid in PILOT_IDS:
        source=load_original_chunk(sid//50,man)
        item=source['pointwise'][sid%50]
        require(int(item['sample_id'])==sid,'Pilot row mismatch')
        t0=time.perf_counter()
        out,_=compute_l40_mode(item,y,modes[sid],phys)
        print(f'ID={sid} {out["status"]} mode_shape_vs_V55={out.get("shape_error_vs_V55")} '
              f'grid={out.get("canonical_grid_n")} elapsed_s={time.perf_counter()-t0:.3f} '
              f'error={out.get("reason")}',flush=True)
    print('V56B_PILOT_COMPLETE diagnostic only; no scientific outputs written',flush=True)


def chunk(k):
    require(0<=k<NCHUNKS,'Chunk out of range')
    mod,rows,man,parent_code_sha,manifestsha=get_source(validate_all=False)
    target=RAW/f'chunk_{k:03d}.json'
    target_npz=RAW/f'chunk_{k:03d}.npz'
    require(not target.exists() and not target_npz.exists(),f'V56B chunk {k} exists; refusing overwrite')
    source=load_original_chunk(k,man)
    y,modes=mod.baseline_modes()
    phys=mod.physics()
    reports=[];array=[]
    for item in source['pointwise']:
        sid=int(item['sample_id'])
        t0=time.perf_counter()
        report,profile=compute_l40_mode(item,y,modes[sid],phys)
        report['elapsed_s']=round(time.perf_counter()-t0,5)
        reports.append(report)
        array.append(profile if profile is not None else np.full(376,np.nan+1j*np.nan))
        print(f'V56B ID={sid} {report["status"]} elapsed={report["elapsed_s"]:.2f}s',flush=True)
    data=np.asarray(array,dtype=np.complex128)
    assert data.shape==(50,376)
    RAW.mkdir(parents=True,exist_ok=True)
    jtmp=ntmp=None
    try:
        with tempfile.NamedTemporaryFile('wb',dir=RAW,prefix='.v56b_',suffix='.npz',delete=False) as f:
            ntmp=Path(f.name)
            np.savez_compressed(f,sample_id=np.arange(k*50,(k+1)*50,dtype=np.int64),
                                y=y,p_L40_H02_real=data.real,p_L40_H02_imag=data.imag)
        payload={'campaign':OUT.name,'chunk':k,'source_V55_manifest_sha256':manifestsha,
                 'source_V56_code_sha256':parent_code_sha,
                 'source_V56_chunk_json_sha256':checksum(OLD/f'chunk_{k:03d}.json'),
                 'source_V56_chunk_npz_sha256':source['mode_npz_sha256'],
                 'geometry_sha256':man['final_geometry_sha256'],
                 'mode_npz_sha256':checksum(ntmp),
                 'pointwise':reports}
        with tempfile.NamedTemporaryFile('w',dir=RAW,prefix='.v56b_',suffix='.json',delete=False) as f:
            jtmp=Path(f.name)
            json.dump(payload,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
        require(not target.exists() and not target_npz.exists(),'target appeared during write')
        os.link(ntmp,target_npz)
        os.link(jtmp,target)
    finally:
        if jtmp:jtmp.unlink(missing_ok=True)
        if ntmp:ntmp.unlink(missing_ok=True)
    good=sum(r['status']=='V56B_L40_MODE_RECONSTRUCTED' for r in reports)
    print(f'V56B_CHUNK_COMPLETE {k} {good}/50 L40 modes reconstructed',flush=True)


def inspect_chunks(check_hash=True):
    out=[];bad=[];statuses=Counter()
    man=json.loads((REF/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())
    for k in range(NCHUNKS):
        j=RAW/f'chunk_{k:03d}.json';n=RAW/f'chunk_{k:03d}.npz'
        if not j.exists() and not n.exists():continue
        try:
            require(j.is_file() and n.is_file(),f'Missing paired JSON/NPZ chunk {k}')
            d=json.loads(j.read_text())
            require(d['chunk']==k and d['geometry_sha256']==man['final_geometry_sha256'],
                    f'Incorrect chunk/geometry {k}')
            require(len(d['pointwise'])==50,f'Incorrect row count {k}')
            require([p['sample_id'] for p in d['pointwise']]==list(range(k*50,(k+1)*50)),
                    f'Incorrect point IDs chunk {k}')
            if check_hash: require(d['mode_npz_sha256']==checksum(n),f'NPZ SHA mismatch {k}')
            for r in d['pointwise']:statuses[r['status']]+=1
            out.append(k)
        except Exception as exc:
            bad.append((k,str(exc)))
    return out,bad,statuses


def status():
    out,bad,st=inspect_chunks()
    print(f'V56B_L40 chunks {len(out)}/80 | L40 modes {sum(st.values())}/4000')
    print('statuses:',dict(st),'invalid chunks:',bad[:10])
    if len(out)==80 and not bad:
        print('V56B_L40_INTEGRITY_PASS 4000/4000 results (scientific status separate)')


def metrics(values):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    return dict(n=int(a.size),median=float(np.median(a)) if a.size else None,
                p95=float(np.quantile(a,.95)) if a.size else None,
                p99=float(np.quantile(a,.99)) if a.size else None,
                maximum=float(a.max()) if a.size else None)


def finalize():
    good,bad,st=inspect_chunks(check_hash=True)
    require(not bad and len(good)==NCHUNKS and sum(st.values())==4000,
            f'V56B missing or invalid chunks {bad}')
    summarypath=OUT/'NUMERIC_SUMMARY_CORRECTED.json'
    csvpath=OUT/'NUMERIC_CONVERGENCE_ALL_4000_CORRECTED.csv'
    require(not summarypath.exists() and not csvpath.exists(),
            'V56B final output already exists; refusing overwrite')
    mod,refrows,man,parentcode,manifestsha=get_source(validate_all=True)
    points=[]
    names=['L15_step_delta_c','L15_step_delta_ci','L15_step_modal_shape_error',
           'L15_vs_L40_delta_c','L15_vs_L40_delta_ci','L15_vs_L40_modal_shape_error']
    computed_by_branch={'A':{name:[] for name in names},'B':{name:[] for name in names}}
    for k in range(NCHUNKS):
        old=load_original_chunk(k,man)
        p=RAW/f'chunk_{k:03d}.json'
        repaired=json.loads(p.read_text())
        require(repaired['source_V56_code_sha256']==parentcode and
                repaired['source_V56_chunk_json_sha256']==checksum(OLD/f'chunk_{k:03d}.json') and
                repaired['source_V56_chunk_npz_sha256']==old['mode_npz_sha256'] and
                repaired['source_V55_manifest_sha256']==manifestsha,
                f'V56B provenance failed chunk {k}')
        with (
            np.load(OLD/f'chunk_{k:03d}.npz',allow_pickle=False) as orig,
            np.load(RAW/f'chunk_{k:03d}.npz',allow_pickle=False) as fixed,
        ):
            ids=np.arange(k*50,(k+1)*50)
            require(np.array_equal(orig['sample_id'],ids) and
                    np.array_equal(fixed['sample_id'],ids),f'Joined IDs mismatch {k}')
            for pos,sid in enumerate(ids):
                base=old['pointwise'][pos]
                fresh=repaired['pointwise'][pos]
                require(int(base['sample_id'])==int(fresh['sample_id'])==sid,
                        f'pointwise join mismatch {sid}')
                br=base['branch']
                row=dict(sample_id=int(sid),branch=br,Mach=base['Mach'],alpha=base['alpha'],
                         status=fresh['status'],source_phase=base.get('source_phase'),
                         L40_modal_error_reason=fresh.get('reason',''))
                pair=('L15_H02','L15_H01','L40_H02')
                for label in pair:
                    b=base['by_setting'][label]
                    row[f'{label}_cr']=b.get('cr')
                    row[f'{label}_ci']=b.get('ci')
                    row[f'{label}_root_mismatch']=b.get('root_mismatch')
                for label in pair[:2]:
                    require(base['by_setting'][label]['status']=='RECONSTRUCTED',
                            f'Original V56 L15 not reconstructed at {sid}')
                if fresh['status']=='V56B_L40_MODE_RECONSTRUCTED':
                    a=base['by_setting']['L15_H02'];b=base['by_setting']['L15_H01'];c=base['by_setting']['L40_H02']
                    c1,c2,c3=(complex(float(q['cr']),float(q['ci'])) for q in (a,b,c))
                    ma=orig['p_L15_H02_real'][pos]+1j*orig['p_L15_H02_imag'][pos]
                    mb=orig['p_L15_H01_real'][pos]+1j*orig['p_L15_H01_imag'][pos]
                    mc=fixed['p_L40_H02_real'][pos]+1j*fixed['p_L40_H02_imag'][pos]
                    require(np.isfinite(ma).all() and np.isfinite(mb).all() and np.isfinite(mc).all(),
                            f'Nonfinite modes for numeric comparison {sid}')
                    val={'L15_step_delta_c':abs(c1-c2),
                         'L15_step_delta_ci':abs(c1.imag-c2.imag),
                         'L15_step_modal_shape_error':mode_shape_error(ma,mb),
                         'L15_vs_L40_delta_c':abs(c1-c3),
                         'L15_vs_L40_delta_ci':abs(c1.imag-c3.imag),
                         'L15_vs_L40_modal_shape_error':mode_shape_error(ma,mc)}
                    for key,v in val.items():
                        row[key]=v
                        computed_by_branch[br][key].append(v)
                else:
                    for name in names: row[name]=None
                points.append(row)
    require(len(points)==4000 and [r['sample_id'] for r in points]==list(range(4000)),
            'V56B assembled indices invalid')
    totals={name:metrics(computed_by_branch['A'][name]+computed_by_branch['B'][name]) for name in names}
    by_branch={br:{name:metrics(vals) for name,vals in m.items()} for br,m in computed_by_branch.items()}
    summarize={'campaign':OUT.name,
               'provenance_geometry_sha256':man['final_geometry_sha256'],
               'source_V55_manifest_sha256':manifestsha,'source_V56_code_sha256':parentcode,
               'numerical_settings':{'L15_H02':'V56 original','L15_H01':'V56 original',
                                     'L40_H02':'V56 saved L40 root; cropped modal output to ±15'},
               'n_points':4000,'statuses':dict(st), 'metrics':totals,'branch_metrics':by_branch,
               'interpretation':'Numeric stability comparisons; independent branch identity and physical modal certification still require explicit review.',
               'does_not_change':'Any V55 or V56 source, any original root or integration settings'}
    OUT.mkdir(parents=True,exist_ok=True)
    # One consolidated CSV and one summary JSON, refusing overwrite.
    with csvpath.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
    summarize['csv_sha256']=checksum(csvpath)
    with summarypath.open('x') as f:
        json.dump(summarize,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(f'V56B_MERGED {len(points)}/4000 | L40 mode successes={st["V56B_L40_MODE_RECONSTRUCTED"]}')
    for k,m in totals.items():print(k,m)
    print('OUTPUT:',csvpath,summarypath)
    print('REVIEW_REQUIRED: numeric metrics are NOT a final certification verdict')


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--audit',action='store_true')
    group.add_argument('--pilot',action='store_true')
    group.add_argument('--chunk',type=int)
    group.add_argument('--status',action='store_true')
    group.add_argument('--finalize',action='store_true')
    q=p.parse_args()
    require(ROOT.name=='Part_III','V56B must be installed under Part_III/code/scripts/analysis')
    if q.audit:
        mod,rows,man,parent,manifest=get_source(validate_all=True)
        print('V56B_PREFLIGHT_PASS 4000 preexisting L15 reconstructions and L40 roots')
        print('SOURCE GEOMETRY SHA256:',man['final_geometry_sha256'])
        print('SOURCE V56 NUMERIC SCRIPT SHA256:',parent)
        print('L40 mode-only repairs, original V55/V56 unchanged')
    elif q.pilot:pilot()
    elif q.chunk is not None:chunk(q.chunk)
    elif q.status:status()
    else:finalize()

if __name__=='__main__':main()
