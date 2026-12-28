#!/usr/bin/env python3
"""New-coordinate C31 V31 classical reference CANDIDATES, reference-only inputs.

NO PINN checkpoints, outputs or V19 eigenvalues are read in this file.
Results are provisional until independently reviewed and fully QC-certified.
"""
import argparse, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
from classical_solver.riccati_shooting import (solve_with_fallbacks,matching_residual,SolverSettings)
from classical_solver.modal_reconstruction import integrate_branch,reconstruct_mode
from classical_solver.mode_symmetry import symmetrize_mode_from_positive_half,classify_pressure_parity_from_center
from base_flows.profiles import BickleyJet
from code.scripts.classical.c11a_produce_pressure_modes import canonicalize,SETTINGS,OUTPUT_DY,METHOD
from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import NUM_CONFIG
from code.scripts.analysis.c31_v31_final import BASE,check_geo,jwrite_new,preflight,hashfile


# V2: serialization-only correction. Never modify V31 original scripts/data.
# This file is a copy of c31_v31_classical_candidates.py with output isolation.
import os
import tempfile

ORIGINAL_V1_SHA256 = "2f67ed679a777efd65b6ad18f11877bfc95998596b49d181506d229309f686de"
PRODUCER_V2 = "C31_V31_CLASSICAL_NUMPY_JSON_FIX_V2"

def json_native_v2(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Unserializable scientific value: {type(obj).__name__}")

def check_v2_sources():
    v1 = ROOT / 'code/scripts/analysis/c31_v31_classical_candidates.py'
    if not v1.is_file() or hashfile(v1) != ORIGINAL_V1_SHA256:
        raise RuntimeError('STOP: original classical V31 source differs from frozen V1')
    preflight()
    rows, manifest = check_geo()
    print('V31 CLASSICAL V2 AUDIT PASS: original V1 unchanged; 4000 geometry fixed')
    return rows, manifest

def json_selftest_v2():
    sample = {'success': np.bool_(True), 'count': np.int64(2),
              'score': np.float64(1.25), 'arr': np.array([np.bool_(True), np.bool_(False)])}
    z = json.loads(json.dumps(sample, default=json_native_v2, allow_nan=False))
    assert z == {'success': True, 'count': 2, 'score': 1.25, 'arr': [True, False]}
    for bad in (np.nan, np.inf):
        try:
            json.dumps({'bad':bad}, default=json_native_v2, allow_nan=False)
        except ValueError:
            pass
        else:
            raise RuntimeError('Nonfinite JSON was silently accepted')
    print('V31 CLASSICAL V2 JSON SELFTEST PASS')

def atomic_json_npz_v2(dest, chunk, report, ids, arrays):
    """Pre-serialize all scientific results, then publish complete data without overwrite.
    The JSON is published last; a chunk is complete only with both valid and hashed files.
    """
    pjson = dest / f'chunk_{chunk:03d}.json'
    pnpz = dest / f'chunk_{chunk:03d}.npz'
    if pjson.exists() or pnpz.exists():
        raise RuntimeError(f'Output exists; refusing overwrite: {chunk}')
    # Validate all nested NumPy booleans/floats/arrays before any write.
    report = json.loads(json.dumps(report, default=json_native_v2, allow_nan=False))
    tmp_npz = None
    tmp_json = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=dest, prefix=f'.chunk_{chunk:03d}_', suffix='.npz', delete=False) as f:
            tmp_npz = Path(f.name)
            np.savez_compressed(
                f, sample_id=np.asarray(ids, dtype=np.int64),
                y=np.linspace(0.,15.,376),
                p_real=np.asarray([m.real for m in arrays],dtype=float).reshape(-1,376),
                p_imag=np.asarray([m.imag for m in arrays],dtype=float).reshape(-1,376),
            )
            f.flush(); os.fsync(f.fileno())
        with np.load(tmp_npz,allow_pickle=False) as z:
            assert len(z['sample_id']) == len(ids)
            assert z['p_real'].shape == (len(ids), 376)
            assert z['p_imag'].shape == (len(ids), 376)
        report['npz_sha256'] = hashfile(tmp_npz)
        s = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
        assert json.loads(s)['npz_sha256'] == hashfile(tmp_npz)
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=dest, prefix=f'.chunk_{chunk:03d}_', suffix='.json', delete=False) as f:
            tmp_json = Path(f.name)
            f.write(s); f.flush(); os.fsync(f.fileno())
        # No destination is overwritten, even in case of double submission.
        os.link(tmp_npz, pnpz)
        os.link(tmp_json, pjson)
    finally:
        if tmp_npz is not None:
            tmp_npz.unlink(missing_ok=True)
        if tmp_json is not None:
            tmp_json.unlink(missing_ok=True)

REF_SOURCE=ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv'
FLOW=BickleyJet()
VERIFY=SolverSettings('C31_V31_STRICT_L40',40.,1.,.2,1e-11,1e-13)
PARITY={'A':'odd','B':'even'}
N_PER_CHUNK=20


def classical_seeds(branch,m,a,n=8):
 ref=pd.read_csv(REF_SOURCE,usecols=['branch','Mach','alpha','global_index','cr_final','ci_final'])
 z=ref[(ref.branch==branch)&(ref.ci_final>0)].drop_duplicates('global_index').copy()
 coords=z[['Mach','alpha']].to_numpy(float)
 if len(coords)<n:raise RuntimeError('Insufficient C11 reference seed support')
 dist,idx=cKDTree(coords).query([m,a],k=n)
 return [dict(source_global_index=int(z.iloc[int(i)].global_index),
              cr=float(z.iloc[int(i)].cr_final),ci=float(z.iloc[int(i)].ci_final)) for i in np.atleast_1d(idx)]


def independent_modal_qc(branch,m,a,cr,ci):
 c=complex(cr,ci)
 verify=matching_residual(Mach=m,alpha=a,c=c,base_flow=FLOW,settings=VERIFY)
 if float(verify['residual_norm'])>=1e-6:
  return None,{'reason':'L40_INDEPENDENT_RESIDUAL','residual':float(verify['residual_norm'])}
 kw=dict(Mach=m,alpha=a,c=c,settings=SETTINGS,output_dy=OUTPUT_DY,method=METHOD,base_flow=FLOW)
 left=integrate_branch(side='left',**kw)
 right=integrate_branch(side='right',**kw)
 raw,match=reconstruct_mode(left,right)
 parity=classify_pressure_parity_from_center(raw)
 canon=canonicalize(symmetrize_mode_from_positive_half(raw,parity=PARITY[branch]),PARITY[branch])
 p=np.asarray(canon['p'],dtype=np.complex128)
 y=np.asarray(canon['y'],dtype=np.float64)
 j=int(np.argmin(abs(y-1.0)))
 checks={
 'match':float(match['complex_gamma_mismatch_at_match'])<1e-7,
 'parity':parity['preferred_parity']==PARITY[branch],
 'center':float(canon['center_condition_error'])<1e-8,
 'symmetry':float(canon['parity_error'])<1e-8,
 'phase':float(canon['phase_anchor_imag_abs'])<1e-9 and float(canon['phase_anchor_real'])>0,
 'grid':len(y)==751 and abs(y[j]-1)<1e-12,
 'finite':np.isfinite(p).all() and abs(p[j])>1e-12
 }
 diagnostics={'checks':checks,'L40_independent_residual':float(verify['residual_norm']),
              'boundary_amplitude':float(canon['boundary_amplitude']),
              'canonical_mode_source':'C11 pressure mode reconstruction: y=1 gauge',
              'wave_decay_warning':'Do not reject solely for large p(15) when alpha is small'}
 if not all(checks.values()):return None,diagnostics
 half=p[y>=0]/p[j]
 if half.shape!=(376,):return None,{'reason':'HALF_GRID_MISMATCH',**diagnostics}
 return half,diagnostics


def solve_point(r):
 sid=int(r['sample_id']);branch=r['branch'];m=float(r['Mach']);a=float(r['alpha'])
 attempts=[];accepted=[]
 for seed in classical_seeds(branch,m,a,8):
  entry={'source_global_index':seed['source_global_index'],'seed_cr':seed['cr'],'seed_ci':seed['ci']}
  try:
   root,trace=solve_with_fallbacks(Mach=m,alpha=a,seed_cr=seed['cr'],seed_ci=seed['ci'],config=NUM_CONFIG,base_flow=FLOW)
   entry['n_solver_attempts']=len(trace)
   if root is None:
    entry['reason']='NO_ACCEPTED_ROOT'
   else:
    entry['root_residual']=float(root['residual_norm'])
    entry.update(cr=float(root['cr']),ci=float(root['ci']))
    if bool(root['accepted']) and entry['ci']>0 and entry['root_residual']<1e-8:
     entry['accepted_root']=True;accepted.append(entry.copy())
    else:entry['reason']='ROOT_QC_FAILED'
  except Exception as exc:entry.update(reason='EXCEPTION',exception=repr(exc),traceback=traceback.format_exc()[-800:])
  attempts.append(entry)
  if len(accepted)>=2:
   for i in range(len(accepted)):
    for j in range(i+1,len(accepted)):
     u=accepted[i];v=accepted[j]
     if abs(complex(u['cr'],u['ci'])-complex(v['cr'],v['ci']))<1e-5:
      try:
       p,qc=independent_modal_qc(branch,m,a,u['cr'],u['ci'])
       if p is not None:
        return {'sample_id':sid,'branch':branch,'Mach':m,'alpha':a,'status':'CLASSICAL_CANDIDATE_QC_PASS',
                'cr_ref_candidate':u['cr'],'ci_ref_candidate':u['ci'],'root_convergent_n_seeds':2,
                'source_C11_ids':[u['source_global_index'],v['source_global_index']],
                'diagnostics':qc,'attempts':attempts},p
      except Exception as exc:
       attempts.append({'reason':'MODAL_EXCEPTION','exception':repr(exc),'traceback':traceback.format_exc()[-800:]})
 return {'sample_id':sid,'branch':branch,'Mach':m,'alpha':a,
         'status':'UNCERTIFIED_REFERENCE','reason':'NO_CONVERGENT_INDEPENDENT_MODAL_PAIR',
         'attempts':attempts},None


def run_chunk(chunk,pilot=False):
    rows,manifest=check_v2_sources()
    if pilot and chunk not in (0,100):
        raise RuntimeError('Pilot accepts chunks 0 (A) and 100 (B)')
    idx=chunk*N_PER_CHUNK
    if not (0<=idx<4000):
        raise RuntimeError('Invalid chunk index')
    subset=rows[idx:idx+(1 if pilot else N_PER_CHUNK)]
    dest=BASE/('CLASSICAL_PILOT_V2' if pilot else 'CLASSICAL_RAW_V2')
    dest.mkdir(parents=True,exist_ok=True)
    # Never read/modify original broken V1 pilot files or the original failed job.
    reports=[];arrays=[];ids=[]
    for r in subset:
        report,mode=solve_point(r)
        reports.append(report)
        if mode is not None:
            ids.append(int(r['sample_id']));arrays.append(mode)
        print('V31_CLASSICAL_V2',r['sample_id'],report['status'],flush=True)
    payload={
        'campaign':'C31_V31_FINAL_INDEPENDENT_V1',
        'producer_version':PRODUCER_V2,
        'geometry_sha256':manifest['geometry_sha256'],
        'chunk':chunk,
        'pilot':bool(pilot),
        'n_total':len(reports),
        'n_candidates':len(ids),
        'pointwise':reports,
        'reference_source':'C11 classical roots only; no PINN inference or V19 labels',
    }
    atomic_json_npz_v2(dest,chunk,payload,ids,arrays)
    print('V31_CLASSICAL_V2_CHUNK_COMPLETE',chunk,len(ids),'/',len(reports),flush=True)
    if pilot and len(ids)!=len(reports):
        raise RuntimeError('Pilot classical candidate QC failed: full production array must NOT start')


def status():
    rows,manifest=check_v2_sources()
    for pilot in (True,False):
        dest=BASE/('CLASSICAL_PILOT_V2' if pilot else 'CLASSICAL_RAW_V2')
        files=sorted(dest.glob('chunk_*.json')) if dest.exists() else []
        expected_chunks=2 if pilot else 200
        n=accepted=0
        for p in files:
            d=json.loads(p.read_text())
            if d['producer_version']!=PRODUCER_V2 or d['geometry_sha256']!=manifest['geometry_sha256']:
                raise RuntimeError(f'Wrong producer or geometry: {p}')
            q=p.with_suffix('.npz')
            if not q.is_file() or hashfile(q)!=d['npz_sha256']:
                raise RuntimeError(f'NPZ pair missing or changed: {p}')
            expected=1 if pilot else N_PER_CHUNK
            if len(d['pointwise'])!=expected or d['n_total']!=expected:
                raise RuntimeError(f'Unexpected chunk count: {p}')
            n+=d['n_total']; accepted+=d['n_candidates']
        name='PILOT_V2' if pilot else 'RAW_V2'
        print(f'V31 CLASSICAL {name}: {len(files)}/{expected_chunks} chunks; {n}/{2 if pilot else 4000} points; {accepted} QC candidates')
    print('PROVISIONAL ONLY: independent reference certification is still required')


if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--chunk',type=int);g.add_argument('--status',action='store_true');g.add_argument('--audit',action='store_true');g.add_argument('--selftest',action='store_true')
 p.add_argument('--pilot',action='store_true');a=p.parse_args()
 try:
  if a.selftest:json_selftest_v2()
  elif a.audit:check_v2_sources();json_selftest_v2()
  elif a.chunk is not None:run_chunk(a.chunk,pilot=a.pilot)
  else:status()
 except Exception as exc:
  print('V31 CLASSICAL STOP',repr(exc),file=sys.stderr);raise SystemExit(2)
