"""Synthetic fixture test; never production pressure labels."""
import json, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import prepare as p

def main(train_path,query_path,a_csv,b46_csv,b50_csv):
    with tempfile.TemporaryDirectory(prefix='P9_SYNTHETIC_') as t:
        root=Path(t);stage=root/'stage';direct=root/'direct';out=root/'out'
        stage.mkdir();direct.mkdir()
        shutil.copyfile(train_path,direct/'TRAIN.csv')
        shutil.copyfile(query_path,direct/'QUERY_COORDINATES.csv')
        train=pd.read_csv(train_path,float_precision='round_trip')
        aa=pd.read_csv(a_csv,float_precision='round_trip')
        ap=stage/p.A_TABLE;ap.parent.mkdir(parents=True);shutil.copyfile(a_csv,ap)
        def pressure(M,a,b):
            y=p.Y
            return ((np.tanh(y) if b=='A' else np.ones_like(y))*np.exp(-y*y*(.02+a*.005))*(1+1j*M*.02))
        arows={}
        for r in train.loc[train.model=='A27'].itertuples():
            row=aa.iloc[int(r.anchor_id)]
            hist=row.source=='C11_historical'
            rel=str(Path('classical_ref/modal/C11/slices')/row.modal_slice_file) if hist else row.modal_slice_file
            arows.setdefault(rel,[]).append((row,hist))
        for rel,rows in arows.items():
            f=stage/rel;f.parent.mkdir(parents=True,exist_ok=True)
            hist=rows[0][1]
            rr=[r for r,h in rows]
            v=np.array([pressure(r.Mach,r.alpha,'A') for r in rr])
            kw=dict(y=p.Y,branch=np.array('A'),p_real=v.real if hist else v[0].real,p_imag=v.imag if hist else v[0].imag)
            for k,attr in [('Mach','Mach'),('alpha','alpha'),('cr','cr_ref'),('ci','ci_ref')]:
                kw[k]=np.array([getattr(r,attr) for r in rr]) if hist else np.array(getattr(rr[0],attr))
            if hist:kw['global_index']=np.array([int(r.global_index) for r in rr])
            else:kw['candidate_id']=np.array(int(rr[0].candidate_id))
            np.savez(f,**kw)
        for n,src in [(46,b46_csv),(50,b50_csv)]:
            bt=pd.read_csv(src,float_precision='round_trip')
            dest=stage/f'assets/anchors/C34_B_PAIRED_RELEASE_V1/N{n:03d}';dest.mkdir(parents=True)
            shutil.copyfile(src,dest/f'TRAIN_B_{n}.csv')
            v=np.array([pressure(r.Mach,r.alpha,'B') for r in bt.itertuples()])
            np.savez(dest/f'TRAIN_B_{n}_MODES.npz',y=p.Y,branch=np.array('B'),p_real=v.real,p_imag=v.imag,Mach=bt.Mach,alpha=bt.alpha,cr=bt.cr_ref,ci=bt.ci_ref,global_index=bt.global_index)
        sp=stage/p.C11;sp.parent.mkdir(parents=True)
        rows=[(b,float(i)/1100,float(.05 if i%2 else .2)) for b in ('A','B') for i in range(1100)]
        pd.DataFrame(rows,columns=['branch','Mach','alpha']).to_csv(sp,index=False)
        files=list(stage.rglob('*'));rel=stage/'_release/RELEASE.sha256';rel.parent.mkdir()
        rel.write_text(''.join(f'{p.sha(f)}  {f.relative_to(stage)}\n' for f in files if f.is_file()))
        p.RELEASE_SHA=p.sha(rel);p.TRAIN_SHA=p.sha(direct/'TRAIN.csv');p.QUERY_SHA=p.sha(direct/'QUERY_COORDINATES.csv')
        plan=direct/'PLAN.json'
        plan.write_text(json.dumps(dict(release_sha256=p.RELEASE_SHA,reference_manifest_sha256=p.REF_SHA,inputs={'TRAIN.csv':p.TRAIN_SHA,'QUERY_COORDINATES.csv':p.QUERY_SHA})))
        p.PLAN_SHA=p.sha(plan)
        p.prepare(stage,direct,out)
        m=json.loads((out/'MANIFEST.json').read_text())
        assert m['branch_qualified_union']==77 and m['shared_B46_B50']==46
        assert m['logical_anchor_rows']==123 and m['training_updates']==0
        for f,h in m['artifacts'].items():assert p.sha(out/f)==h
        # Corrupt source -> fail closed; source contents stay untouched.
        with sp.open('a') as f:f.write('A,1,1\n')
        try:p.prepare(stage,direct,root/'should_fail')
        except RuntimeError as e:assert 'SHA' in str(e)
        else:raise AssertionError('mutated source accepted')
        assert not (root/'should_fail').exists()
    print('P9_SYNTHETIC_FIXTURE_PASS; actual anchor coordinates/CSV labels, synthetic modal fields; no model training')
if __name__=='__main__':
    import sys
    main(*sys.argv[1:])
