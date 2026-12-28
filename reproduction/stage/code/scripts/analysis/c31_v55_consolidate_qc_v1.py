#!/usr/bin/env python3
"""V55: strictly assemble 4000 provisional QC reference eigenvalues and pressure modes.

Read-only on V46/V47/V48A/V48B/V51/V54. --audit reads and verifies originals.
--assemble writes exactly four new artifact files in one new results directory.
Neither this assembly nor previous provisional QC certifies independent branch identity.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'results' / 'analysis'
V46 = RESULTS / 'C31_V46_UNIFORM_TEST_AB_V1'
V54 = RESULTS / 'C31_V54_B15_REPLACEMENTS_V1'
OUT = RESULTS / 'C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1'
SHA46 = 'cc27c53df1a8b4a1b821e841b21dc06126f6cf46f26a22b3b5078f3de8995e91'
REPLACE_IDS = (3672,3827,3902,3950,3956,3962,3963,3985,3992,3993,3995,3996,3997,3998,3999)

SOURCES = [
    ('V46', 'C31_V46_UNIFORM_TEST_AB_V1', 'CLASSICAL_RAW_V1', 200,
     'CLASSICAL_CANDIDATE_QC_PASS', 3728),
    ('V47', 'C31_V47_MATCH_REFINEMENT_V1', 'REFINED_RAW_V1', 14,
     'V47_REFINED_QC_PASS', 174),
    ('V48A', 'C31_V48A_QC_RECONCILE_V1', 'RECONCILED_RAW_V1', 1,
     'V48A_V46_EQUIVALENT_QC_PASS', 21),
    ('V48B', 'C31_V48B_LOCAL_CONTINUATION_V1', 'CONTINUATION_RAW_V1', 4,
     'V48B_V46_EQUIVALENT_QC_PASS', 51),
    ('V51', 'C31_V51_DIRECT_TARGET_RECOVERY_V1', 'DIRECT_RAW_V1', 4,
     'V51_V46_EQUIVALENT_QC_PASS', 11),
    ('V54', 'C31_V54_B15_REPLACEMENTS_V1', 'CLASSICAL_15_V1', 1,
     'V54_CLASSICAL_CANDIDATE_QC_PASS', 15),
]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def invariant(check,message):
    if not check:raise RuntimeError('STOP: '+message)


def read_geometry():
    man46=json.loads((V46/'PRECOMMIT_V46.json').read_text())
    man54=json.loads((V54/'PRECOMMIT_V54.json').read_text())
    g46=V46/'GEOMETRY_V46_4000.csv'
    g54=V54/'GEOMETRY_V54_4000.csv'
    invariant(sha(g46)==man46['geometry_sha256']==man54['parent_geometry_sha256']==SHA46,
              'V46 original geometry provenance mismatch')
    invariant(sha(g54)==man54['new_geometry_sha256'], 'V54 geometry changed')
    old,new=rows(g46),rows(g54)
    invariant(len(old)==len(new)==4000,'geometry must have 4000 rows')
    invariant(set(man54['sample_ids'])==set(REPLACE_IDS),'replacement ID manifest mismatch')
    changed=[]
    for i,(a,b) in enumerate(zip(old,new)):
        invariant(int(a['sample_id'])==int(b['sample_id'])==i, 'sample_id geometry order '+str(i))
        invariant(a['branch']==b['branch']==('A' if i<2000 else 'B'),'branch geometry order '+str(i))
        if a!=b:changed.append(i)
        if i not in REPLACE_IDS:
            invariant(a==b,'coordinate or metadata mutation outside replacement '+str(i))
        else:
            invariant((a['Mach'],a['alpha'])!=(b['Mach'],b['alpha']),
                      'replacement coordinate unchanged '+str(i))
    invariant(changed==list(REPLACE_IDS),'changed rows not precisely the 15 replacements')
    proposals=rows(V54/'REPLACEMENTS_15.csv')
    invariant([int(q['sample_id']) for q in proposals]==list(REPLACE_IDS),'V54 replacement rows/order')
    invariant(Counter(q['group'] for q in proposals)=={'LOW_M_LOW_ALPHA':7,'MID_M_MID_ALPHA':8},
              'replacement zone split must be 7+8')
    for q in proposals:
        i=int(q['sample_id'])
        invariant(abs(float(q['Mach'])-float(new[i]['Mach']))<1e-9 and
                  abs(float(q['alpha'])-float(new[i]['alpha']))<1e-9,
                  'V54 replacement coordinate mismatch '+str(i))
    byid={int(q['sample_id']):q for q in rows(V54/'TEST_B_2000_V2.csv')}
    invariant(len(byid)==2000 and set(byid)==set(range(2000,4000)),'V54 B coordinate CSV incomplete')
    for i in range(2000,4000):
        q=byid[i]
        invariant(q['branch']=='B' and
                  abs(float(q['Mach'])-float(new[i]['Mach']))<1e-9 and
                  abs(float(q['alpha'])-float(new[i]['alpha']))<1e-9,
                  'B V2 coordinate CSV discrepancy '+str(i))
    return old,new,man54


def load_everything():
    old,geom,manifest=read_geometry()
    accepted={}
    source_counts={}
    source_hashes=[]
    mode_y=None
    for short,campaign,subdir,nchunks,pass_label,expected in SOURCES:
        count=0
        for k in range(nchunks):
            folder=RESULTS/campaign/subdir
            jp=folder/f'chunk_{k:03d}.json'
            zp=folder/f'chunk_{k:03d}.npz'
            invariant(jp.is_file() and zp.is_file(),f'{short} missing JSON/NPZ chunk {k}')
            j_sha=sha(jp)
            doc=json.loads(jp.read_text())
            invariant(doc['chunk']==k, f'{short} chunk numbering {k}')
            expected_geom=manifest['new_geometry_sha256'] if short=='V54' else SHA46
            invariant(doc['geometry_sha256']==expected_geom,
                      f'{short} wrong geometry for chunk {k}')
            if short=='V54':
                invariant(doc['parent_sha256']==SHA46,'V54 parent SHA missing')
            invariant(sha(zp)==doc['npz_sha256'],f'{short} NPZ SHA mismatch chunk {k}')
            reports=doc['pointwise']
            invariant(len(reports)==doc['n_total'],f'{short} total reports mismatch chunk {k}')
            winning=[r for r in reports if r['status']==pass_label]
            invariant(len(winning)==doc['n_candidates'],f'{short} candidate count mismatch chunk {k}')
            if short=='V54':
                invariant([int(r['sample_id']) for r in reports]==list(REPLACE_IDS),
                          'V54 replacement IDs changed')
            with np.load(zp,allow_pickle=False) as z:
                ids=z['sample_id'].astype(int).tolist()
                invariant(ids==[int(r['sample_id']) for r in winning],
                          f'{short} stored mode ID mismatch chunk {k}')
                y=z['y'].astype(float)
                invariant(y.shape==(376,) and np.isfinite(y).all()
                          and abs(y[0])<1e-12 and abs(y[-1]-15)<1e-12,
                          f'{short} mode y grid invalid chunk {k}')
                if mode_y is None:mode_y=y.copy()
                invariant(np.allclose(y,mode_y,atol=1e-12,rtol=0),
                          f'{short} mode y grid inconsistent chunk {k}')
                pre=z['p_real'];pim=z['p_imag']
                invariant(pre.shape==pim.shape==(len(ids),376),
                          f'{short} mode shape mismatch chunk {k}')
                invariant(np.isfinite(pre).all() and np.isfinite(pim).all(),
                          f'{short} nonfinite pressure mode chunk {k}')
                for pos,r in enumerate(winning):
                    sid=int(r['sample_id'])
                    invariant(sid not in accepted,f'duplicate accepted source ID {sid}')
                    invariant(0<=sid<4000,'invalid source sample_id')
                    invariant((sid in REPLACE_IDS)==(short=='V54'),
                              f'wrong source for replaced ID {sid} {short}')
                    q=geom[sid]
                    invariant(r['branch']==q['branch'],f'branch mismatch ID {sid}')
                    invariant(abs(float(r['Mach'])-float(q['Mach']))<1e-9 and
                              abs(float(r['alpha'])-float(q['alpha']))<1e-9,
                              f'coordinate mismatch ID {sid}: {short}')
                    cr,ci=float(r['cr_ref_candidate']),float(r['ci_ref_candidate'])
                    invariant(math.isfinite(cr) and math.isfinite(ci) and ci>0,
                              f'nonfinite or non-growing eigenvalue ID {sid}')
                    qc=r.get('diagnostics',{})
                    checks=qc.get('checks',{})
                    invariant(checks and all(v is True or v==True for v in checks.values()),
                              f'{short} modal checks incomplete/failed ID {sid}')
                    l40=float(qc.get('L40_independent_residual',math.inf))
                    invariant(math.isfinite(l40) and l40<1e-6,
                              f'{short} independent L40 QC fail ID {sid}')
                    mode=pre[pos].astype(np.float64)+1j*pim[pos].astype(np.float64)
                    invariant(mode.shape==(376,) and abs(mode[25]-1)<5e-6,
                              f'{short} y=1 gauge mismatch ID {sid}')
                    accepted[sid]=dict(
                        sid=sid,branch=q['branch'],M=float(q['Mach']),alpha=float(q['alpha']),
                        cr=cr,ci=ci,l40=l40,source=short,campaign=campaign,
                        chunk=k,source_mode_row=pos,source_json_sha=j_sha,
                        source_npz_sha=doc['npz_sha256'],mode=mode)
                    count+=1
            source_hashes.append({'campaign':campaign,'chunk':k,
                                  'json_sha256':j_sha,'npz_sha256':doc['npz_sha256']})
        invariant(count==expected,f'{short} accepted {count}, expected {expected}')
        source_counts[short]=count
    invariant(len(accepted)==4000,'total accepted source rows != 4000')
    invariant(set(accepted)==set(range(4000)),'accepted sample IDs missing or duplicated')
    invariant(sum(v['branch']=='A' for v in accepted.values())==2000,'A not 2000/2000')
    invariant(sum(v['branch']=='B' for v in accepted.values())==2000,'B not 2000/2000')
    return accepted,mode_y,geom,manifest,source_counts,source_hashes


def print_audit(counts,manifest):
    print('V55_QC_SOURCE_AUDIT_PASS 4000/4000 provisional QC candidates')
    for name,_,_,_,_,_ in SOURCES:
        print(f'  {name}: {counts[name]}')
    print('A: 2000/2000  B: 2000/2000')
    print('V54 replacement zones: 7 low M/alpha + 8 mid M/alpha')
    print('V46 source geometry SHA256:',SHA46)
    print('V54 final geometry SHA256:',manifest['new_geometry_sha256'])
    print('PROVISIONAL ONLY: independent modal/branch/domain certification still required')


def assemble():
    invariant(not OUT.exists(),'V55 destination already exists; refusing overwrite')
    acc,y,geo,man,counts,sources=load_everything()
    print_audit(counts,man)
    invariant(not OUT.exists(),'V55 destination appeared concurrently')
    work=Path(tempfile.mkdtemp(prefix='.C31_V55_BUILD_',dir=RESULTS))
    try:
        csvp=work/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv'
        fields=['sample_id','branch','Mach','alpha','cr_ref','ci_ref','L40_independent_residual',
                'reference_status','source_phase','source_campaign','source_chunk',
                'source_mode_row','source_json_sha256','source_npz_sha256',
                'mode_archive','mode_row']
        with csvp.open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            for i in range(4000):
                z=acc[i];idx=i%2000
                w.writerow(dict(sample_id=i,branch=z['branch'],Mach=f"{z['M']:.10f}",
                    alpha=f"{z['alpha']:.10f}",cr_ref=f"{z['cr']:.17g}",
                    ci_ref=f"{z['ci']:.17g}",L40_independent_residual=f"{z['l40']:.9g}",
                    reference_status='PROVISIONAL_QC_PASS_NOT_INDEPENDENTLY_CERTIFIED',
                    source_phase=z['source'],source_campaign=z['campaign'],
                    source_chunk=z['chunk'],source_mode_row=z['source_mode_row'],
                    source_json_sha256=z['source_json_sha'],source_npz_sha256=z['source_npz_sha'],
                    mode_archive=f"MODES_{z['branch']}_2000_QC_PROVISIONAL.npz",mode_row=idx))
        resultfiles={'csv':csvp.name}
        for br,first in [('A',0),('B',2000)]:
            indices=np.arange(first,first+2000,dtype=np.int64)
            modes=np.stack([acc[int(i)]['mode'] for i in indices])
            npz=work/f'MODES_{br}_2000_QC_PROVISIONAL.npz'
            with npz.open('xb') as f:
                np.savez_compressed(f,sample_id=indices,y=y,
                                    p_real=modes.real.astype(np.float64),
                                    p_imag=modes.imag.astype(np.float64))
            with np.load(npz,allow_pickle=False) as z:
                invariant(z['p_real'].shape==(2000,376) and
                          z['sample_id'][0]==first and z['sample_id'][-1]==first+1999,
                          f'assembled mode {br} invalid')
            resultfiles[f'modes_{br}']=npz.name
        summary=dict(
            campaign='C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1',
            certification_status='PROVISIONAL_QC_NOT_INDEPENDENTLY_CERTIFIED',
            parent_geometry_sha256=SHA46,
            final_geometry_sha256=man['new_geometry_sha256'],
            n_A=2000,n_B=2000,n_total=4000,
            count_by_source=counts,replaced_sample_ids=list(REPLACE_IDS),
            replacement_groups={'LOW_M_LOW_ALPHA':7,'MID_M_MID_ALPHA':8},
            warning=('The 15 B replacement coordinates are deliberately chosen near C11 '
                     'positive-ci support in easier zones. The resulting TEST B is not '
                     'uniform on the original support. Original failed coordinates and '
                     'all previous campaigns remain unchanged.'),
            required_next_steps=['independent branch-continuity audit',
                                 'independent modal/eigenvalue certification',
                                 'domain-sensitivity audit particularly at small alpha',
                                 'freeze new benchmark only after passing audit'],
            source_chunk_hashes=sources,
            output_sha256={v:sha(work/v) for v in resultfiles.values()},
        )
        (work/'MANIFEST_V55_QC_PROVISIONAL.json').write_text(
            json.dumps(summary,indent=2,sort_keys=True)+'\n')
        invariant(not OUT.exists(),'destination appeared during build')
        os.rename(work,OUT)
    except Exception:
        import shutil
        shutil.rmtree(work,ignore_errors=True)
        raise
    print('V55_PROVISIONAL_ASSEMBLY_COMPLETE')
    print('RESULT:',OUT)
    for f in sorted(OUT.iterdir()):print(' ',f.name)
    print('No V46/V47/V48A/V48B/V51/V54 source modified. No new shooting.')


def status():
    invariant(OUT.is_dir(),'assembled V55 directory missing')
    man=json.loads((OUT/'MANIFEST_V55_QC_PROVISIONAL.json').read_text())
    invariant(man['n_A']==man['n_B']==2000 and man['n_total']==4000,
              'assembled manifest counts mismatch')
    for fname, expected in man['output_sha256'].items():
        invariant(sha(OUT/fname)==expected, f'assembled artifact hash mismatch {fname}')
    data=rows(OUT/'CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv')
    invariant(len(data)==4000 and [int(q['sample_id']) for q in data]==list(range(4000)),
              'assembled CSV sample ID mismatch')
    for branch,idx in [('A',0),('B',2000)]:
        with np.load(OUT/f'MODES_{branch}_2000_QC_PROVISIONAL.npz',allow_pickle=False) as z:
            invariant(z['sample_id'].tolist()==list(range(idx,idx+2000)),
                      f'assembled {branch} mode IDs mismatch')
            invariant(z['p_real'].shape==(2000,376) and z['p_imag'].shape==(2000,376),
                      f'assembled {branch} mode shape mismatch')
    print('V55_ASSEMBLED_INTEGRITY_PASS 4000/4000 (A=2000 B=2000)')
    print('STATUS:',man['certification_status'])
    print('FINAL GEOMETRY SHA256:',man['final_geometry_sha256'])


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--audit',action='store_true')
    g.add_argument('--assemble',action='store_true')
    g.add_argument('--status',action='store_true')
    args=p.parse_args()
    invariant(ROOT.name=='Part_III','this script must live at Part_III/code/scripts/analysis')
    if args.status: status();return
    if args.audit:
        _,_,_,man,counts,_=load_everything()
        print_audit(counts,man)
        return
    assemble()

if __name__=='__main__':main()
