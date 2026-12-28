#!/usr/bin/env python3
"""C34 B: prepare eight paired references, replay unchanged C31 numerical certification.
No PINN, no modification of existing outputs. Run from installed repo path.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/classical/C34_B_CLASSICAL_8_NEW_ANCHORS_V2'
PARENT = ROOT / 'code/scripts/classical/c31_b42_classical_anchors_v1.py'
PARENT_SHA = '73196d6cc94142da0f781379ce64b6532ce224c97e0f22a96cd1422383a7b259'
AB = 'results/analysis/C31_AB_FINAL_BASELINES_BUDGET_FREEZE_V1/MANIFEST.json'
BF = 'results/analysis/C31_AB_FINAL_BENCHMARK_FREEZE_V1/MANIFEST.json'
FIX = 'results/analysis/C31_AB_FINAL_REF2000_3METHODS_FIX1'
AC = 'assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1/TRAIN_B_42.csv'
SP = 'classical_ref/spectral/C11/reference_jet_all_full.csv'
C33 = 'results/learning/global_pinn/C33_B_ENRICHED_ATLAS_V1/C2'
CAND = OUT / 'CANDIDATES.csv'
MAN = OUT / 'CANDIDATES_MANIFEST.json'
TOL = 1e-10
COORDS = np.array([[0,.007],[.35,.003],[1.451,.064],[1.05,.15],[.6,.01],[.45,.001],[1.35,.1],[.3,.15],[.25,.008],[.15,.002],[1.488,.075],[1.15,.3]], dtype=float)

def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())
def write(p,m):
    with Path(p).open('x') as f: json.dump(m,f,indent=2,allow_nan=False); f.write('\n')
def verify(p,d): need(sha(p)==d,f'SHA mismatch {p}')
def relative(p): return str(Path(p).relative_to(ROOT))
def distances(q,s): return np.max(np.abs(q[:,None,:]-s[None,:,:]),axis=2)

def geometry(checked):
    def check(p,d):
        verify(ROOT/p,d); checked[p]=d
    check(AB,'11f1ba332b913d73c19785d23ab56363457691468f5294635fd7ac10f107486d')
    check(BF,'d825bb8e6005c7fe9977cc548c5b44b3c440ad815898b75447ad7189b862b2a8')
    a=read(ROOT/AB); b=read(ROOT/BF)
    check(AC,a['source_sha256'][AC]); check(SP,a['source_sha256'][SP])
    for p in ['code/scripts/classical/c11a_produce_pressure_modes.py','code/src/base_flows/profiles.py','code/src/classical_solver/riccati_shooting.py','code/src/classical_solver/modal_reconstruction.py','code/src/classical_solver/mode_symmetry.py']:
        check(p,a['source_sha256'][p])
    check(relative(PARENT),PARENT_SHA)
    prot=FIX+'/PROTOCOL.json'; inp=FIX+'/inputs/B.npz'
    check(prot,b['source_sha256'][prot]); check(inp,read(ROOT/prot)['inputs_sha256'][inp])
    mp=C33+'/MANIFEST.json'; checked[mp]=sha(ROOT/mp); m=read(ROOT/mp)
    need(m['status']=='C33_B_ENRICHED_ATLAS_COMPLETE' and m['reference_test_labels_read'] is False,'C33 status')
    ps=C33+'/PHYSICS_SPLIT.csv'; check(ps,m['artifacts_sha256']['PHYSICS_SPLIT.csv'])
    A=pd.read_csv(ROOT/AC,usecols=['global_index','Mach','alpha']); Axy=A[['Mach','alpha']].to_numpy(float)
    with np.load(ROOT/inp,allow_pickle=False) as z: R=z['xy'].copy()
    p=pd.read_csv(ROOT/ps); need(p.holdout.dtype==bool,'holdout dtype')
    X=p[['Mach','alpha']].to_numpy(float); T=X[~p.holdout.to_numpy()]; H=X[p.holdout.to_numpy()]
    need(Axy.shape==(42,2) and R.shape==(2000,2) and X.shape==(5403,2) and len(H)==1067,'geometry shape')
    for q in (Axy,R,X): need(np.isfinite(q).all(),'nonfinite geometry')
    D=distances(COORDS,T); need(np.all((D<=TOL).sum(axis=1)==1),'candidate missing/ambiguous in train physics')
    C=T[D.argmin(axis=1)].copy()
    for name,q in [('REF2000',R),('HOLDOUT',H),('EXISTING_ANCHORS',Axy)]:
        d=distances(C,q).min(); need(d>TOL,'overlap '+name); print('C34_DISJOINT_PASS',name,d)
    for N in (42,46,50,54):
        S=np.vstack([Axy,C[:N-42]]); D=distances(S,S); np.fill_diagonal(D,np.inf)
        need(D.min()>TOL and distances(S,R).min()>TOL,'budget duplicate / REF overlap')
        print('C34_BUDGET_DISJOINT_PASS',N)
    return A,C

def qualify_seed(candidate_id, gid, r, xy):
    # C11 final fields can be missing after spectral recovery. Do not treat
    # missing metadata as a verified mode: the only authorized fallback is
    # the diagnosed C10f-even seed at gid 4738. All numerical acceptance is
    # still performed by the unchanged C31 solver.
    preferred=r['preferred_parity'].strip().lower()
    expected=r['expected_parity'].strip().lower()
    recovered=r['C10f_parity'].strip().lower()
    missing={'', 'nan', 'none', 'na', 'null'}
    context=f'candidate={candidate_id} gid={gid} preferred={preferred!r} C10f={recovered!r}'
    need(r['C10_threshold_pass'].strip().lower()=='true', 'C11 threshold failed '+context)
    if preferred=='even':
        return 'C11_PREFERRED_EVEN'
    need(expected in missing | {'even'}, 'C11 contradictory expected parity '+context)
    need(recovered=='even', 'C10f missing or contradictory parity '+context)
    need(candidate_id==3 and gid==4738 and np.max(np.abs(np.asarray(xy)-[1.451,.064]))<=TOL and preferred in missing and recovered=='even' and float(r['n_solver_accepted'])>=3, 'C11 source qualification failed '+context)
    return 'C10F_EVEN_SEED_ONLY_GID4738'

def prepare():
    need(not OUT.exists(),'Output already exists')
    checked={relative(Path(__file__).resolve()):sha(__file__)}
    A,C=geometry(checked)
    # Only the eight selected rows supply classical starting roots. No PINN labels.
    found=[[] for _ in range(8)]
    with (ROOT/SP).open(newline='') as f:
        r=csv.DictReader(f)
        need(set(['branch','Mach','alpha','global_index','cr_final','ci_final','preferred_parity','C10_threshold_pass','C10f_parity','expected_parity','n_solver_accepted'])<=set(r.fieldnames),'C11 schema')
        for row in r:
            if row['branch']!='B': continue
            xy=np.array([float(row['Mach']),float(row['alpha'])])
            for i in np.flatnonzero(np.max(np.abs(C[:8]-xy),axis=1)<=TOL):
                found[i].append(row)
    rows=[]
    for i,rs in enumerate(found):
        need(len(rs)==1,f'C11 match count {i+1}: {len(rs)}')
        r=rs[0]; gid=int(r['global_index']); cr=float(r['cr_final']); ci=float(r['ci_final'])
        need(gid not in set(A.global_index.astype(int)),'existing gid')
        parity_source = qualify_seed(i+1, gid, r, C[i])
        print('C34_SEED_QUALIFICATION_PASS', i+1, gid, parity_source)
        need(np.isfinite([cr,ci]).all() and ci>0,'seed invalid')
        rows.append(dict(candidate_id=i+1,global_index=gid,branch='B',Mach=float(C[i,0]),alpha=float(C[i,1]),cr_seed=cr,ci_seed=ci,required_parity='even',first_budget=46 if i<4 else 50,seed_parity_source=parity_source))
    need(len({r['global_index'] for r in rows})==8,'duplicate gid')
    for p,d in checked.items(): verify(ROOT/p,d)
    OUT.mkdir(parents=True,exist_ok=False)
    for name in ('modes','diagnostics','logs'): (OUT/name).mkdir()
    with CAND.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    doc=dict(status='C34_CANDIDATES_PREPARED_NOT_CERTIFIED',branch='B',n_new_candidates=8,target_paired_anchor_budget=50,target_spectral_only_anchors=0,candidate_csv_sha256=sha(CAND),source_sha256=checked,ref_disjoint_tolerance=TOL,reference_labels_used=False,seed_source='C11_SELECTED_EIGHT_ONLY',seed_parity_fallback={'candidate_id':3,'global_index':4738,'qualification':'C10F_EVEN_SEED_ONLY','final_certification_unchanged':True},reserve_coordinates=C[8:].tolist())
    write(MAN,doc)
    for r in rows: print('C34_CANDIDATE',r)
    print('C34_CANDIDATE_MANIFEST_SHA256',sha(MAN))
    print('C34_PREPARED',len(rows))

def load(expected):
    verify(MAN,expected); m=read(MAN)
    need(m['status']=='C34_CANDIDATES_PREPARED_NOT_CERTIFIED','manifest status')
    for p,d in m['source_sha256'].items(): verify(ROOT/p,d)
    verify(CAND,m['candidate_csv_sha256'])
    with CAND.open(newline='') as f: rows=list(csv.DictReader(f))
    need(len(rows)==8 and [int(r['candidate_id']) for r in rows]==list(range(1,9)),'candidate IDs')
    A,C=geometry({})
    need(np.array_equal(np.array([[float(r['Mach']),float(r['alpha'])] for r in rows]),C[:8]),'candidate coordinates changed')
    return rows,m

def solver(expected):
    rows,m=load(expected)
    spec=importlib.util.spec_from_file_location('c34_reuse_b42',PARENT)
    v=importlib.util.module_from_spec(spec); sys.modules[spec.name]=v; spec.loader.exec_module(v)
    # Reuse actual numerical solver unchanged; only bind new candidate source and isolated output.
    v.OUT=OUT; v.CANDIDATES=CAND; v.MANIFEST=MAN
    v.CSV_SHA=m['candidate_csv_sha256']; v.MANIFEST_SHA=expected
    v.load_candidates=lambda: (rows,m)
    return v,rows,m

def audit(expected):
    rows,m=load(expected); accepted=[]
    for r in rows:
        i=int(r['candidate_id']); stem=f'B42_B_candidate_{i:02d}'
        jp=OUT/'diagnostics'/f'{stem}.json'; mp=OUT/'modes'/f'{stem}.npz'
        if not jp.is_file(): print('MISSING_REPORT',i); continue
        d=read(jp); need(d['candidate_id']==i and d['global_index']==int(r['global_index']),'report ID')
        need(d['candidate_csv_sha256']==sha(CAND) and d['candidate_manifest_sha256']==expected and d['solver_sha256']==PARENT_SHA,'report provenance')
        if d['status']!='VERIFIED_NUMERICAL': print('FAILED',i,d.get('failure'),d['n_verified_seeds']); continue
        need(d['n_verified_seeds']>=2 and all(d['selected']['spectral_tests'].values()) and all(d['selected']['modal']['tests'].values()),'certificate failed')
        need(d['max_verified_root_spread']<1e-6 and d['max_verified_relative_ci_spread']<1e-2,'repeat spread')
        need(ROOT/d['mode_file']==mp,'mode path'); verify(mp,d['mode_sha256'])
        with np.load(mp,allow_pickle=False) as z:
            need(int(z['candidate_id'])==i and int(z['global_index'])==int(r['global_index']) and str(z['branch'])=='B','mode identity')
            need(float(z['Mach'])==float(r['Mach']) and float(z['alpha'])==float(r['alpha']),'mode coords')
            need(float(z['cr'])==float(d['selected']['root']['cr']) and float(z['ci'])==float(d['selected']['root']['ci']) and float(z['ci'])>0,'mode root')
            y=z['y']; p=z['p_real']+1j*z['p_imag']; need(y.shape==p.shape==(751,) and np.allclose(y,np.linspace(-15,15,751),rtol=0,atol=1e-10) and np.isfinite(p).all(),'mode grid')
            need(abs(p[400]-1)<1e-9 and np.linalg.norm(p-p[::-1])/np.linalg.norm(p)<1e-8,'mode gauge/parity')
        accepted.append(i); print('CERTIFIED',i,'gid',r['global_index'],'repeats',d['n_verified_seeds'],'mode_sha256',d['mode_sha256'])
    print('CERTIFIED_COUNT',len(accepted),'IDS',accepted)
    print('N46_READY',set(range(1,5))<=set(accepted)); print('N50_READY',len(accepted)==8)
    print('NO_PAIRED_RELEASE_WRITTEN')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['prepare','preflight','solve','audit']); ap.add_argument('--manifest-sha'); ap.add_argument('--candidate-id',type=int,choices=range(1,9)); args=ap.parse_args()
    if args.mode=='prepare': prepare()
    else:
        need(args.manifest_sha is not None,'manifest SHA required')
        if args.mode=='audit': audit(args.manifest_sha)
        else:
            v,rows,m=solver(args.manifest_sha)
            if args.mode=='preflight': v.preflight(); print('C34_CLASSICAL_PREFLIGHT_PASS')
            else: need(args.candidate_id is not None,'candidate id required'); v.solve_candidate(args.candidate_id)
