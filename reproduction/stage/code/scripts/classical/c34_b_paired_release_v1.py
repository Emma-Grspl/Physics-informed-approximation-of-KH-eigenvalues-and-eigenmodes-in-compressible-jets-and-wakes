#!/usr/bin/env python3
"""Build nested paired releases from certified B42 and C34 classical outputs; no optimization."""
import importlib.util, sys
from pathlib import Path
import numpy as np
import pandas as pd

SRC=Path('code/scripts/classical/c34_b_classical_anchors_v2.py')
BASE=Path('assets/anchors/C31_B42/B42_PAIRED_RELEASE_V1')
OUT=Path('assets/anchors/C34_B_PAIRED_RELEASE_V1')

def main():
    assert Path.cwd().name=='Part_III' and not OUT.exists()
    spec=importlib.util.spec_from_file_location('c34classical',SRC)
    v=importlib.util.module_from_spec(spec); sys.modules[spec.name]=v; spec.loader.exec_module(v)
    v.verify(SRC,'4f04275320940f95a46cd5b006661ab6e830a21081cf87ade41186c280c2e37c')
    expected=(v.OUT/'logs/MANIFEST_SHA.txt').read_text().strip()
    rows,cm=v.load(expected)
    v.audit(expected)
    checked=dict(cm['source_sha256']); checked[str(SRC)]=v.sha(SRC)
    checked[str(v.MAN.relative_to(v.ROOT))]=expected
    checked[str(v.CAND.relative_to(v.ROOT))]=v.sha(v.CAND)
    ab=v.read(v.ROOT/v.AB)
    for name in ('MANIFEST.json','TRAIN_B_42.csv','TRAIN_B_42_MODES.npz'):
        path=BASE/name; digest=ab['source_sha256'][str(path)]; v.verify(path,digest); checked[str(path)]=digest
    bm=v.read(BASE/'MANIFEST.json')
    assert all(bm[k]==42 for k in ('n_unique_anchors','n_spectral_anchors','n_modal_anchors')) and bm['n_spectral_only_anchors']==0
    for name in ('TRAIN_B_42.csv','TRAIN_B_42_MODES.npz'): assert checked[str(BASE/name)]==bm['artifact_sha256'][name]
    csv=pd.read_csv(BASE/'TRAIN_B_42.csv')
    with np.load(BASE/'TRAIN_B_42_MODES.npz',allow_pickle=False) as z:
        assert str(z['branch'])=='B'
        y=z['y'].copy(); xy=np.column_stack([z['Mach'],z['alpha']]); c=z['cr']+1j*z['ci']; pressure=z['p_real']+1j*z['p_imag']; gids=z['global_index'].astype(int)
    assert xy.shape==(42,2) and pressure.shape==(42,751) and c.shape==(42,) and len(set(gids))==42
    assert np.array_equal(csv.global_index,gids) and np.allclose(csv[['Mach','alpha']],xy,rtol=0,atol=1e-12)
    for col,val in [('cr_ref',c.real),('ci_ref',c.imag),('cr',c.real),('ci',c.imag)]:
        if col in csv: assert np.allclose(csv[col],val,rtol=0,atol=1e-10)
    assert np.allclose(y,np.linspace(-15,15,751),rtol=0,atol=1e-10)
    metadata=[dict(global_index=int(g),Mach=float(q[0]),alpha=float(q[1]),cr_ref=float(z.real),ci_ref=float(z.imag),source='B42_PAIRED_RELEASE_V1',candidate_id=0) for g,q,z in zip(gids,xy,c)]
    pp=list(pressure); certificates=[]
    for row in rows:
        i=int(row['candidate_id']); stem=f'B42_B_candidate_{i:02d}'
        report=v.OUT/'diagnostics'/f'{stem}.json'; mode=v.OUT/'modes'/f'{stem}.npz'; d=v.read(report)
        assert d['status']=='VERIFIED_NUMERICAL' and d['n_verified_seeds']==5
        assert d['candidate_id']==i and d['global_index']==int(row['global_index'])
        assert d['candidate_csv_sha256']==v.sha(v.CAND) and d['candidate_manifest_sha256']==expected and d['solver_sha256']==v.PARENT_SHA
        assert all(d['selected']['spectral_tests'].values()) and all(d['selected']['modal']['tests'].values())
        assert d['max_verified_root_spread']<1e-6 and d['max_verified_relative_ci_spread']<1e-2
        assert v.ROOT/d['mode_file']==mode; v.verify(mode,d['mode_sha256'])
        with np.load(mode,allow_pickle=False) as z:
            assert int(z['candidate_id'])==i and int(z['global_index'])==int(row['global_index']) and str(z['branch'])=='B'
            M,alpha,cr,ci=map(lambda k:float(z[k]),('Mach','alpha','cr','ci'))
            assert M==float(row['Mach']) and alpha==float(row['alpha']) and cr==float(d['selected']['root']['cr']) and ci==float(d['selected']['root']['ci']) and ci>0
            assert np.allclose(z['y'],y,rtol=0,atol=1e-10)
            p=z['p_real']+1j*z['p_imag']; assert p.shape==(751,) and np.isfinite(p).all() and abs(p[400]-1)<1e-9 and np.linalg.norm(p-p[::-1])/np.linalg.norm(p)<1e-8
        metadata.append(dict(global_index=int(row['global_index']),Mach=M,alpha=alpha,cr_ref=cr,ci_ref=ci,source='C34_CERTIFIED_V2',candidate_id=i)); pp.append(p)
        certificates.append({str(report.relative_to(v.ROOT)):v.sha(report),str(mode.relative_to(v.ROOT)):d['mode_sha256']})
    d=pd.DataFrame(metadata); pressure=np.asarray(pp); assert len(d)==50 and d.global_index.nunique()==50 and np.isfinite(pressure).all()
    with np.load(v.ROOT/v.FIX/'inputs/B.npz',allow_pickle=False) as z: R=z['xy'].copy()
    phys=pd.read_csv(v.ROOT/v.C33/'PHYSICS_SPLIT.csv'); H=phys.loc[phys.holdout,['Mach','alpha']].to_numpy()
    assert len(R)==2000 and len(H)==1067
    for N in (46,50):
        xy=d.iloc[:N][['Mach','alpha']].to_numpy(); dist=v.distances(xy,xy); np.fill_diagonal(dist,np.inf)
        assert dist.min()>v.TOL and v.distances(xy,R).min()>v.TOL and v.distances(xy,H).min()>v.TOL
    checked[str(Path(__file__).resolve().relative_to(Path.cwd()))]=v.sha(__file__)
    for path,digest in checked.items(): v.verify(path,digest)
    OUT.mkdir(parents=True,exist_ok=False)
    for N in (46,50):
        target=OUT/f'N{N:03d}'; target.mkdir()
        sub=d.iloc[:N]; p=pressure[:N]; fn=f'TRAIN_B_{N}.csv'; mn=f'TRAIN_B_{N}_MODES.npz'
        sub.to_csv(target/fn,index=False,mode='x',float_format='%.17g')
        with (target/mn).open('xb') as f: np.savez_compressed(f,branch='B',y=y,global_index=sub.global_index.to_numpy(),Mach=sub.Mach.to_numpy(),alpha=sub.alpha.to_numpy(),cr=sub.cr_ref.to_numpy(),ci=sub.ci_ref.to_numpy(),p_real=p.real,p_imag=p.imag)
        sources=dict(checked)
        for cert in certificates[:N-42]: sources.update(cert)
        m=dict(status='C34_B_PAIRED_RELEASE_COMPLETE',branch='B',n_unique_anchors=N,n_spectral_anchors=N,n_modal_anchors=N,n_spectral_only_anchors=0,old_budget=42,new_candidate_ids=list(range(1,N-41)),ref_overlap=0,holdout_overlap=0,disjoint_tolerance=v.TOL,reference_test_labels_read=False,source_sha256=sources,artifact_sha256={k:v.sha(target/k) for k in (fn,mn)})
        v.write(target/'MANIFEST.json',m)
        print('C34_B_PAIRED_RELEASE_COMPLETE',N,v.sha(target/'MANIFEST.json'))
    print('NESTED_PAIRED_RELEASES_COMPLETE',42,46,50)

if __name__=='__main__':main()
