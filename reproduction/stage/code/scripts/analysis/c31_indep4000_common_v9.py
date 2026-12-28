"""C31 V9 independent off-grid geometry, frozen checkpoint and pilot policy.

No C11 eigenvalues are consulted for generating target coordinates.
C11 values are allowed only in the separately identified reference-oracle job.
"""
from __future__ import annotations
import hashlib, io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'code/scripts/analysis'))
from c31_onepoint_common_v2 import A_SHA,B_SHA,preflight,require,sha
from c31_cold40_run_v8 import deterministic_seeds, draw_seeds, evaluate_mode_qc, attempt_seed, run_strategy
BASE=ROOT/'results/analysis/C31_independent4000_v9'
SAMPLE=BASE/'FROZEN_OFFGRID_COORDINATES_V9.csv'
MANIFEST=BASE/'FROZEN_OFFGRID_MANIFEST_V9.json'
ROUTES=BASE/'FROZEN_CONTINUATION_ROUTES_V9.csv'
INDEX=ROOT/'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv'
REFERENCE_SPECTRAL=ROOT/'classical_ref/spectral/C11/reference_jet_all_full.csv'
A30_ANCHORS=ROOT/'assets/anchors/C12d/C12D_ANCHORS_A_N030.csv'
A12_ADDED=ROOT/'assets/anchors/C30j42/C30J42_CANDIDATES_A_N012_V1.csv'
REGIONS=('low_alpha','high_alpha','subsonic','supersonic')
PER_REGION=500
N=4000
M_MIN,M_MAX=0.0,1.9
A_MIN,A_MAX=0.001,1.998


def region_mask(df,branch,rg):
    M=df.Mach.to_numpy(float);a=df.alpha.to_numpy(float)
    low=a<=.07
    high=a>= (1.0 if branch=='A' else .7)
    if rg=='low_alpha': return low
    if rg=='high_alpha': return high & ~low
    if rg=='subsonic': return (M<1) & ~low & ~high
    if rg=='supersonic':return (M>=1) & ~low & ~high
    raise ValueError(rg)


def select_geometry(df, n_per_region=PER_REGION, extra_excluded=None):
    """Stratified, seeded, geometrical-only off-grid perturbations.

    Training/model scores and C11 cr/ci/p are never inspected. The source
    coordinate cloud defines the validated support; new points are genuinely
    off its exact lattice. Distances are Euclidean in raw (M, alpha) units.
    """
    require({'branch','Mach','alpha'}.issubset(df.columns),'Missing geometry')
    src=df[['branch','Mach','alpha']].drop_duplicates().copy()
    extra_excluded=extra_excluded or {}
    rng=np.random.default_rng(20261020)
    arr=[];sample_id=0
    for branch in ('A','B'):
        br=src[src.branch==branch].copy()
        require(len(br)>100,'Insufficient '+branch+' geometry')
        tree=cKDTree(br[['Mach','alpha']].to_numpy(float))
        extra=np.asarray(extra_excluded.get(branch,[]),dtype=float).reshape((-1,2))
        exclusion_tree=cKDTree(extra) if len(extra)>0 else None
        for region in REGIONS:
            candidates=br.loc[region_mask(br,branch,region)]
            require(len(candidates)>=12, f'Insufficient geometry in {branch}/{region}')
            candidates=candidates[['Mach','alpha']].to_numpy(float)
            seen=set();accepted=0
            for trial in range(n_per_region*250):
                if accepted>=n_per_region: break
                # Draw a source region, but never reuse an exact source point.
                M0,a0=candidates[int(rng.integers(0,len(candidates)))]
                dM=float(rng.uniform(.0015,.0065))*float(rng.choice([-1,1]))
                da=float(rng.uniform(.0015,.0065))*float(rng.choice([-1,1]))
                M=round(float(M0+dM),10);a=round(float(a0+da),10)
                if not (M_MIN<=M<=M_MAX and A_MIN<=a<=A_MAX):continue
                p=pd.DataFrame([{'Mach':M,'alpha':a}])
                if not region_mask(p,branch,region)[0]:continue
                distance=float(tree.query([M,a],k=1)[0])
                # Minimum off-grid clearance avoids accidental C11 duplicates
                # and makes tiny coordinate rounding changes nonfatal.
                if distance<.0003:continue
                if exclusion_tree is not None and float(exclusion_tree.query([M,a])[0])<.0003:continue
                key=(M,a)
                if key in seen:continue
                seen.add(key)
                arr.append(dict(sample_id=sample_id,branch=branch,region=region,
                                Mach=M,alpha=a,min_C11_geometry_distance=distance))
                sample_id+=1;accepted+=1
            require(accepted==n_per_region,f'Failed to draw {branch}/{region}: {accepted}/{n_per_region}')
    result=pd.DataFrame(arr)
    result=result[['sample_id','branch','region','Mach','alpha','min_C11_geometry_distance']]
    require(len(result)==2*len(REGIONS)*n_per_region,'Wrong sample size')
    return result


def build_routes(pts):
    """One deterministic nearest-neighbor traversal for each branch/stratum.

    Uses only precommitted off-grid geometry. No model or C11 spectral values.
    """
    result=[]
    for route_id,(branch,rg) in enumerate((b,r) for b in ('A','B') for r in REGIONS):
        z=pts[(pts.branch==branch)&(pts.region==rg)].reset_index(drop=True)
        require(len(z)==PER_REGION,'Route geometry not 500')
        coords=z[['Mach','alpha']].to_numpy(float)
        start=int(np.lexsort((coords[:,1],coords[:,0]))[0])
        remaining=set(range(len(z)));remaining.remove(start)
        order=[start]
        while remaining:
            others=sorted(remaining)
            dist=np.linalg.norm(coords[others]-coords[order[-1]],axis=1)
            next_id=others[int(np.argmin(dist))]
            remaining.remove(next_id);order.append(next_id)
        for j,local in enumerate(order):
            prev=order[j-1] if j else None
            distance=float(np.linalg.norm(coords[prev]-coords[local])) if prev is not None else 0.0
            result.append(dict(route_id=route_id,branch=branch,region=rg,step=j,
                               sample_id=int(z.iloc[local].sample_id),predecessor_id=int(z.iloc[prev].sample_id) if prev is not None else -1,
                               previous_geometry_distance=distance))
    out=pd.DataFrame(result)
    require(len(out)==N and out.sample_id.is_unique,'Incorrect route permutation')
    return out


def check_routes(geometry=None,meta=None):
    if geometry is None or meta is None:geometry,meta=check_sample()
    require(ROUTES.is_file(),'Frozen route manifest missing')
    raw=ROUTES.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==meta['route_sha256'],'Route SHA mismatch')
    r=pd.read_csv(io.BytesIO(raw))
    require(len(r)==N and r.sample_id.is_unique,'Route IDs invalid')
    require(sorted(r.sample_id.tolist())==list(range(N)),'Route IDs not complete')
    for rid in range(8):
        z=r[r.route_id==rid].sort_values('step')
        require(len(z)==PER_REGION and z.step.tolist()==list(range(PER_REGION)),'Route steps wrong')
        require(z.iloc[0].predecessor_id==-1,'Route first parent wrong')
        require(z.iloc[1:].predecessor_id.tolist()==z.iloc[:-1].sample_id.tolist(),'Broken route predecessor chain')
    return r

def check_sample(verify_source_files=False):
    require(SAMPLE.is_file() and MANIFEST.is_file(),'Missing V9 frozen geometry; run --prepare once')
    raw=SAMPLE.read_bytes();d=json.loads(MANIFEST.read_text())
    require(hashlib.sha256(raw).hexdigest()==d['sample_sha256'],'Geometry SHA mismatch')
    if verify_source_files:
        require(sha(INDEX)==d['source_geometry_index_sha256'],'Source C11 index changed')
        # Guard training-anchor sources once per preflight, not during every job.
        for rel,expected in d.get('scanned_training_anchor_csv_sha256',{}).items():
            require(sha(ROOT/rel)==expected,'Training anchor file changed: '+rel)
    pts=pd.read_csv(io.BytesIO(raw))
    require(len(pts)==N and pts.sample_id.to_list()==list(range(N)),'Bad sample ids')
    require(pts.branch.value_counts().to_dict()=={'A':2000,'B':2000},'Bad branch count')
    require(pts[['Mach','alpha']].notna().all().all(),'Nonfinite coordinates')
    require((pts.min_C11_geometry_distance>=.0003-1e-12).all(),'Offgrid clearance broken')
    for b in ('A','B'):
        for rg in REGIONS:
            x=pts[(pts.branch==b)&(pts.region==rg)]
            require(len(x)==PER_REGION,f'Wrong stratum {b}/{rg}')
            require(region_mask(x,b,rg).all(),f'Stratum mismatch {b}/{rg}')
    return pts,d


def check_checkpoints():
    for br,expected in (('A',A_SHA),('B',B_SHA)):
        actual=preflight(br)['checkpoint_sha256']
        require(actual==expected,br+' frozen checkpoint changed')


def known_training_anchor_geometry():
    """Explicitly check known A42 anchors and enumerate other anchor CSVs.

    No spectral columns are read. Additional anchored coordinates can only
    exclude candidate geometry, never influence its model errors.
    """
    require(A30_ANCHORS.is_file(),'Missing mandatory A30 anchors: '+str(A30_ANCHORS))
    require(A12_ADDED.is_file(),'Missing mandatory 12 off-grid A42 anchors: '+str(A12_ADDED))
    paths=sorted(set((ROOT/'assets/anchors').glob('**/*.csv')))
    excluded={'A':set(),'B':set()}
    scanned={}
    for path in paths:
        try:
            header=pd.read_csv(path,nrows=0)
            if not {'Mach','alpha'}.issubset(header.columns):continue
            df=pd.read_csv(path,usecols=['Mach','alpha'])
        except (ValueError,OSError):continue
        pairs=set((float(m),float(a)) for m,a in df[['Mach','alpha']].dropna().itertuples(index=False,name=None))
        if not pairs:continue
        # Some old CSVs are branch-agnostic; conservatively exclude for BOTH.
        name=path.as_posix().upper()
        targets=('A',) if ('ANCHORS_A_' in name or 'C30J42' in name or 'C30F1' in name) else \
                ('B',) if 'ANCHORS_B_' in name else ('A','B')
        for b in targets:excluded[b].update(pairs)
        scanned[str(path.relative_to(ROOT))]=sha(path)
    require(str(A30_ANCHORS.relative_to(ROOT)) in scanned,'A30 anchor schema unreadable')
    require(str(A12_ADDED.relative_to(ROOT)) in scanned,'A42 offgrid anchor schema unreadable')
    return {b:sorted(excluded[b]) for b in excluded},scanned

def prepare():
    require(not SAMPLE.exists() and not MANIFEST.exists() and not ROUTES.exists(),'Existing V9 geometry/routes; refusing replacement')
    check_checkpoints()
    src=pd.read_csv(INDEX,usecols=['branch','Mach','alpha'])
    excluded,anchor_hashes=known_training_anchor_geometry()
    pts=select_geometry(src,extra_excluded=excluded)
    payload=pts.to_csv(index=False,float_format='%.10f').encode('utf-8')
    route_payload=build_routes(pts).to_csv(index=False,float_format='%.10f').encode('utf-8')
    BASE.mkdir(parents=True,exist_ok=True)
    with SAMPLE.open('xb') as f:f.write(payload)
    with ROUTES.open('xb') as f:f.write(route_payload)
    manifest={'status':'FROZEN_PRECOMMITTED_OFFGRID_GEOMETRY','n':N,'per_branch':2000,
              'per_branch_per_region':PER_REGION,'seed':20261020,
              'sample_sha256':hashlib.sha256(payload).hexdigest(),
              'route_sha256':hashlib.sha256(route_payload).hexdigest(),
              'scanned_training_anchor_csv_sha256':anchor_hashes,
              'source_geometry_index':str(INDEX.relative_to(ROOT)),
              'source_geometry_index_sha256':sha(INDEX),
              'A42_sha256':A_SHA,'B34_sha256':B_SHA,
              'min_exact_C11_geometry_distance':float(pts.min_C11_geometry_distance.min()),
              'selection':'C11 coordinate support + seeded off-grid jitter (0.0015-0.0065); do not inspect C11 eigenvalues',
              'disclosure':'Off-grid from historical C11 coordinates, within their support. This does not by itself prove disjointness from every unenumerated prior validation/training point.',
              'independence':'No model predictions, model errors or reference eigenvalues used to select or adjust locations',
              'oracles':'C11 values allowed ONLY in separate reference-oracle, never timed strategy',
              'baseline':'V8 explicitly new cold-start policy; NOT historical C9 continuation'}
    with MANIFEST.open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    return pts,manifest


def run_preflight():
    pts,manifest=check_sample(verify_source_files=True)
    routes=check_routes(pts,manifest)
    check_checkpoints()
    print('C31 V9 FROZEN GEOMETRY VERIFIED:',len(pts),'SHA256:',manifest['sample_sha256'])
    print('8 frozen continuation routes verified, SHA256:',manifest['route_sha256'])
    for br in ('A','B'):
        print(br,pts.loc[pts.branch==br,'region'].value_counts().to_dict())
    print('No reference eigenvalues read in geometry/preflight; model hashes verified.')
    return pts,manifest

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    run_preflight()
