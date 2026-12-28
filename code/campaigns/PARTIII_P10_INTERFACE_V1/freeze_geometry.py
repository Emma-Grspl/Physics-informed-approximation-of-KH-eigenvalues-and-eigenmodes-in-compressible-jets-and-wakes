#!/usr/bin/env python3
"""Geometry-only P10 probe; reproduce using the original geometry SciPy version."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import Delaunay
HERE=Path(__file__).resolve().parent
MACH=sorted(set(np.linspace(0.,1.493,101).tolist()+[1.,1.25,1.4]))
ALPHA=[.095,.099,.0999,.099999,.1,.100001,.1001,.101,.105,.11,.125,.15]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build():
    geom=HERE/'geometry'
    original=json.loads((geom/'FROZEN/MANIFEST.json').read_text())
    assert sha(geom/'C11_B_COORDINATES.csv')==original['input_sha256']['C11_B_COORDINATES.csv']
    assert sha(geom/'FROZEN/PRIMARY.csv')==original['artifacts']['PRIMARY.csv']
    s=np.array([(float(r['Mach']),float(r['alpha'])) for r in csv.DictReader(open(geom/'C11_B_COORDINATES.csv'))])
    lo=np.array([0.,.001]);scale=np.array([1.493,.998])
    su=(s-lo)/scale;mesh=Delaunay(su);tri=su[mesh.simplices]
    good=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(axis=1)<=.075
    assert len(s)==5403 and len(good)==10671 and int(good.sum())==10644
    def support(xy):
        ix=mesh.find_simplex((xy-lo)/scale);ins=ix>=0
        ins[ins]=good[ix[ins]]
        return ins
    xy=np.array([(m,a) for m in MACH for a in ALPHA])
    inside=support(xy)
    rr=[dict(probe_id=f'G{i:04d}',cohort='GRID',source_sample_id='',mach_index=i//len(ALPHA),alpha_index=i%len(ALPHA),Mach=float(m),alpha=float(a),support='C11_SUPPORTED' if ok else 'OUTSIDE_C11_SUPPORT',routed_expert=int(a>.1)) for i,((m,a),ok) in enumerate(zip(xy,inside))]
    q=[r for r in csv.DictReader(open(geom/'FROZEN/PRIMARY.csv')) if r['branch']=='B' and .095<=float(r['alpha'])<=.15]
    q.sort(key=lambda r:int(r['sample_id']))
    assert len(q)==77
    qs=np.array([(float(r['Mach']),float(r['alpha'])) for r in q])
    assert support(qs).all()
    rr.extend(dict(probe_id='P'+r['sample_id'],cohort='P2_OVERLAP',source_sample_id=r['sample_id'],mach_index='',alpha_index='',Mach=float(r['Mach']),alpha=float(r['alpha']),support='C11_SUPPORTED',routed_expert=int(float(r['alpha'])>.1)) for r in q)
    return rr,dict(status='P10_GEOMETRY_PRECOMMITTED',mach_points=len(MACH),alpha_levels=ALPHA,grid_points=len(xy),grid_supported=int(inside.sum()),seam_supported=int(np.sum(inside & (xy[:,1]==.1))),P2_overlap_points=len(q),P2_overlap_low_route=sum(float(r['alpha'])<=.1 for r in q),all_points=len(rr),numpy=np.__version__,scipy=scipy.__version__,support_rule=original['support_rule'],original_geometry_sha256=sha(geom/'FROZEN/MANIFEST.json'),support_source_sha256=sha(geom/'C11_B_COORDINATES.csv'),P2_primary_sha256=sha(geom/'FROZEN/PRIMARY.csv'),no_model_or_solver_used=True)
if __name__=='__main__':
    rr,meta=build()
    with (HERE/'PROBES.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    meta['probes_sha256']=sha(HERE/'PROBES.csv')
    (HERE/'GEOMETRY.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')
    print(json.dumps(meta,indent=2))
