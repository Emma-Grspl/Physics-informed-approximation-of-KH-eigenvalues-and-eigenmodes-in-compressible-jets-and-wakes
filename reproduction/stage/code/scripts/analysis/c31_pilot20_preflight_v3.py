#!/usr/bin/env python3
"""C31 V3 diagnostic point set; no reference values influence selection.

Requires frozen C31 V2 interfaces. C11 coordinate-only selection is NOT independent
of historical model development and is NOT the final 2000-point test.
"""
import argparse, hashlib, io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_onepoint_common_v2 import C11_INDEX,C11_MODES,preflight,require,sha

OUT=ROOT/'results/analysis/C31_pilot20_v3'
CSV=OUT/'PRECOMMITTED_40_C11_COORDINATES.csv'
MANIFEST=OUT/'PRECOMMITTED_40_MANIFEST.json'
REGIONS=('low_alpha','high_alpha','subsonic','supersonic')

def select():
    # Only use geometry fields. Never inspect or rank by cr/ci or model errors.
    src=pd.read_csv(C11_INDEX,usecols=['global_index','branch','Mach','alpha'])
    all_rows=[]
    for branch in ('A','B'):
        d=src.loc[src.branch==branch].drop_duplicates(['Mach','alpha']).copy()
        require(len(d)>=20,'Insufficient C11 coordinates '+branch)
        d=d.sort_values(['Mach','alpha','global_index']).reset_index(drop=True)
        a=d.alpha.to_numpy(float);M=d.Mach.to_numpy(float)
        lo=a<=.07
        hi=(a>=1.0) if branch=='A' else (a>=.7)
        sub=(M<1)&~lo&~hi
        sup=(M>=1)&~lo&~hi
        masks=dict(low_alpha=lo,high_alpha=hi,subsonic=sub,supersonic=sup)
        chosen=set()
        for j,region in enumerate(REGIONS):
            pool=d.loc[masks[region]].copy()
            pool=pool.loc[~pool.global_index.isin(chosen)]
            require(len(pool)>=5,f'{branch}/{region} only {len(pool)} candidates')
            # Sample Mach nearly uniformly rather than points uniformly:
            # B C11 has thousands of dense near-neutral points around M=1.45.
            # Unweighted row sampling would almost entirely select that patch.
            rng=np.random.default_rng(310020+1000*(branch=='B')+j)
            machs=np.sort(pool.Mach.unique())
            require(len(machs)>=5,f'{branch}/{region} lacks five distinct Mach values')
            positions=np.linspace(0,len(machs)-1,7)[1:-1]
            target_machs=machs[np.rint(positions).astype(int)]
            selected_rows=[]
            for mm in target_machs:
                sub=pool.loc[pool.Mach==mm]
                selected_rows.append(sub.iloc[int(rng.integers(0,len(sub)))])
            selected=pd.DataFrame(selected_rows)
            for _,r in selected.iterrows():
                gi=int(r.global_index)
                require(gi not in chosen,'Duplicate point')
                chosen.add(gi)
                all_rows.append(dict(sample_id=len(all_rows),branch=branch,region=region,
                                     global_index=gi,Mach=float(r.Mach),alpha=float(r.alpha)))
    result=pd.DataFrame(all_rows,columns=['sample_id','branch','region','global_index','Mach','alpha'])
    require(len(result)==40 and result.sample_id.tolist()==list(range(40)),'Wrong sample length')
    return result

def checked():
    require(CSV.is_file() and MANIFEST.is_file(),'Precommitted sample missing; run --prepare once')
    d=CSV.read_bytes();m=json.loads(MANIFEST.read_text())
    require(hashlib.sha256(d).hexdigest()==m['sample_sha256'],'PRECOMMITTED SAMPLE HASH CHANGED')
    pts=pd.read_csv(io.BytesIO(d))
    require(len(pts)==40 and list(pts.sample_id)==list(range(40)),'Wrong sample')
    require((pts.groupby('branch').size().to_dict()=={'A':20,'B':20}),'Wrong per-branch sample')
    idx=pd.read_csv(C11_INDEX,usecols=['global_index','branch','Mach','alpha','slice_file'])
    for r in pts.itertuples(index=False):
        q=idx.loc[(idx.branch==r.branch)&(idx.global_index==r.global_index)]
        require(len(q)==1,f'Nonunique C11 point {r.sample_id}')
        z=q.iloc[0]
        require(abs(z.Mach-r.Mach)<1e-10 and abs(z.alpha-r.alpha)<1e-10,
                f'Index coordinate mismatch point {r.sample_id}')
        require((C11_MODES/str(z.slice_file)).is_file(),f'Missing modal slice {r.sample_id}')
    return pts,m

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare',action='store_true')
    args=ap.parse_args()
    for branch in ('A','B'):
        preflight(branch) # verifies both frozen SHA256 + projection convention
    if args.prepare:
        require(not CSV.exists() and not MANIFEST.exists(),'No overwrite of precommitted sample')
        pts=select()
        payload=pts.to_csv(index=False,float_format='%.10f').encode()
        OUT.mkdir(parents=True,exist_ok=True)
        with CSV.open('xb') as f: f.write(payload)
        meta={'status':'PRECOMMITTED_GEOMETRY_ONLY','n':40,'A':20,'B':20,
              'sample_sha256':hashlib.sha256(payload).hexdigest(),
              'source_coordinate_index':str(C11_INDEX.relative_to(ROOT)),
              'source_coordinate_index_sha256':sha(C11_INDEX),
              'selection_rules':REGIONS,
              'randomness':'numpy PCG64 deterministic seeds 310020+branch_offset+region_index',
              'disclosure':'Diagnostic points selected from historical C11 index. NOT independent heldout final benchmark.',
              'no_reference_eigenvalues_read_in_sampling':True}
        with MANIFEST.open('x') as f: json.dump(meta,f,indent=2);f.write('\n')
        print('PRECOMMITTED V3 POINTS CREATED',str(CSV))
    pts,m=checked()
    require(sha(C11_INDEX)==m['source_coordinate_index_sha256'],'C11 index changed')
    print('C31 V3 PREFLIGHT PASS; N:',len(pts),'sha:',m['sample_sha256'])
    for b in ('A','B'):
        print(b,pts.loc[pts.branch==b,'region'].value_counts().to_dict())
if __name__=='__main__':main()
