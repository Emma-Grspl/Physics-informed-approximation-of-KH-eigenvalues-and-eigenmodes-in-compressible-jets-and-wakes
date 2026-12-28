#!/usr/bin/env python3
"""C31 V22 random multistart shooting, exact V8 policy, V19 4000-point geometry.

--prepare: commit geometry WITHOUT cr/ci/modes; only authorized to read V19 here.
--pilot: 8 representative separate test points, reference-blind timings.
--run-chunk: 20 points / sqlite (200 disjoint chunks), resumable and one writer/chunk.
--score-branch: offline reference matching and modal reconstruction, UNTIMED.
--summarize: after both scoring tasks; no trained PINN and no solver modifications.

Random seeds: 4 draws /point, cr~U[-.3,1.3], ci~U[.001,.4]; seed formula
20261019 + 100000*(B) + 9973*sample_id; first numerically certified root,
regardless of whether it is the reference target. Failed starts cost time.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,sqlite3,sys,time,traceback
from pathlib import Path
from collections import Counter
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
SCRIPTS=ROOT/'code/scripts/analysis'
AN=ROOT/'results/analysis'
V19=AN/'C31_V19_FINAL_TEST_AB_2000_V1'
V21=AN/'C31_V21_FINAL_ERRORS_AB_V1'
V22=AN/'C31_V22_RANDOM_SHOOTING_AB_4000_V1'
GEOM=V22/'GEOMETRY_V22.csv'
MANIFEST=V22/'INPUT_MANIFEST_V22.json'
CHUNK_SIZE=20
NCHUNKS=4000//CHUNK_SIZE
PILOT_IDS=(0,500,1000,1500,2000,2500,3000,3500)


def require(c,m):
    if not c:raise RuntimeError(m)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_csv(path):
    require(path.is_file(),'Missing '+str(path))
    with path.open(newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    require(bool(rows),'Empty CSV '+str(path))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def json_write(path,doc):
    with path.open('x') as f:json.dump(doc,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def v8_src():return SCRIPTS/'c31_cold40_run_v8.py'


def prepare():
    require(not V22.exists(),'V22 output directory already exists: never overwrite')
    require(v8_src().is_file(),'Missing C31 V8 solver '+str(v8_src()))
    s21=V21/'SUMMARY_V21.json'
    require(s21.is_file(),'Missing finalized V21 errors. Run V21 first.')
    doc=json.loads(s21.read_text())
    require(all(doc['branches'][b]['GLOBAL_ACCEPTED'] for b in ('A','B')),'V21 global acceptance failed')
    refs=[]
    geom=[]
    for b in ('A','B'):
        p19=V19/f'TEST_{b}_2000.csv'
        p21=V21/f'FINAL_ERRORS_{b}_2000.csv'
        x,y=read_csv(p19),read_csv(p21)
        require(len(x)==len(y)==2000,'V19/V21 missing points '+b)
        for a,z in zip(x,y):
            sid=int(a['sample_id'])
            require(sid==int(z['sample_id']) and a['branch']==z['branch']==b,
                    f'Mismatched ids sid={sid}')
            require(float(a['Mach'])==float(z['Mach']) and float(a['alpha'])==float(z['alpha']),
                    f'V19/V21 geometry mismatch sid={sid}')
            geom.append({'sample_id':sid,'branch':b,'Mach':a['Mach'],'alpha':a['alpha']})
        refs.append(str(p19.relative_to(ROOT)))
    require([int(r['sample_id']) for r in geom]==list(range(4000)),'Wrong V22 geometry order')
    V22.mkdir(parents=True,exist_ok=False)
    try:
        write_csv(GEOM,geom)
        json_write(MANIFEST,{'campaign':V22.name,'n':4000,'chunk_size':CHUNK_SIZE,
            'geometry_sha256':sha(GEOM),
            'v19_test_sha256':{b:sha(V19/f'TEST_{b}_2000.csv') for b in ('A','B')},
            'v21_summary_sha256':sha(s21),
            'v8_solver_source_sha256':sha(v8_src()),
            'policy':'C31 V8 run_strategy (4 random starts, stop first numerical/parity QC success)',
            'seed':'20261019+100000*is_B+9973*sample_id; cr=U(-.3,1.3), ci=U(.001,.4)',
            'references_available_during_timing':False,
            'timed_work':'root solving, fallbacks, independent residual, modal parity/QC, optional V8 polishing, failed starts included; excludes seed RNG, loading, offline comparison',
            'target_matching':'offline complex abs error <1e-5 AND modal phase L2 <0.07',
            'no_pinn_model_loaded':True})
    except BaseException:
        if MANIFEST.exists():MANIFEST.unlink()
        if GEOM.exists():GEOM.unlink()
        V22.rmdir()
        raise
    print('V22 GEOMETRY PREPARED, 4000 rows, reference-blind for runtime',sha(GEOM))


def get_geom():
    require(MANIFEST.is_file() and GEOM.is_file(),'Missing V22 inputs; --prepare first')
    meta=json.loads(MANIFEST.read_text())
    require(meta['campaign']==V22.name and meta['n']==4000 and meta['chunk_size']==CHUNK_SIZE,
            'Wrong V22 input manifest')
    require(sha(GEOM)==meta['geometry_sha256'],'Geometry SHA mismatch')
    require(sha(v8_src())==meta['v8_solver_source_sha256'],'Frozen V8 source has changed')
    data=read_csv(GEOM)
    require(len(data)==4000,'V22 geometry count mismatch')
    require([int(r['sample_id']) for r in data]==list(range(4000)),'V22 ids mismatch')
    require(all(r['branch']==('A' if i<2000 else 'B') and
                math.isfinite(float(r['Mach'])) and math.isfinite(float(r['alpha']))
                for i,r in enumerate(data)),'V22 bad geometry')
    return data,meta


def import_v8():
    # V8 is the preexisting experimental solver, NEVER modify it.
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'code/src'))
    sys.path.insert(0,str(SCRIPTS))
    import torch
    torch.set_num_threads(1)
    import c31_cold40_run_v8 as v8
    require(v8.MAX_STARTS==4,'C31 V8 MAX_STARTS changed')
    return v8


def connect_db(path,read_only=False):
    if read_only:
        require(path.is_file(),f'Missing chunk DB {path}')
        conn=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
        conn.execute('PRAGMA query_only=ON')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        conn=sqlite3.connect(path,timeout=60)
        conn.execute('CREATE TABLE IF NOT EXISTS results '
          '(sample_id INTEGER PRIMARY KEY, branch TEXT NOT NULL, Mach REAL NOT NULL, '
          'alpha REAL NOT NULL, result_json TEXT NOT NULL)')
    return conn


def serialize(obj):
    def safe(o):
        if isinstance(o,np.generic):return o.item()
        if isinstance(o,np.ndarray):return o.tolist()
        if isinstance(o,complex):return {'real':o.real,'imag':o.imag}
        raise TypeError(repr(type(o)))
    return json.dumps(obj,sort_keys=True,allow_nan=False,default=safe)


def do_one(row,meta,v8):
    sid=int(row['sample_id']);b=row['branch'];M=float(row['Mach']);a=float(row['alpha'])
    v8.core.MACH=M;v8.core.ALPHA=a
    # This is the exact V8 policy: random seeds do not depend on predicted pair.
    seeds=v8.draw_seeds(b,a,sid,(0.0,0.0))['random_multistart']
    require(len(seeds)==4,'V8 4 starts expected')
    result=v8.run_strategy(b,M,a,seeds,seed_cost_s=0.)
    require(result['n_initializations']>=1 and result['n_initializations']<=4,
            'V8 abnormal start count')
    return {'status':'TIMED_UNSCORED','campaign':V22.name,'sample_id':sid,'branch':b,
       'Mach':M,'alpha':a,'geometry_sha256':meta['geometry_sha256'],
       'policy':'V8_random_multistart','initializations':seeds,
       'reference_consulted':False,'measurement':result}


def run_ids(ids,pilot):
    data,meta=get_geom()
    v8=import_v8()
    path=(V22/'raw/PILOT_8.sqlite') if pilot else (V22/'raw/chunks'/f'chunk_{ids[0]//CHUNK_SIZE:03d}.sqlite')
    conn=connect_db(path)
    try:
        require(conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok',f'SQLite damage {path}')
        for sid in ids:
            row=data[sid]
            existing=conn.execute('SELECT result_json FROM results WHERE sample_id=?',(sid,)).fetchone()
            if existing:
                record=json.loads(existing[0])
                require(record['geometry_sha256']==meta['geometry_sha256'] and
                        record['sample_id']==sid and record['branch']==row['branch'] and
                        record['Mach']==float(row['Mach']) and record['alpha']==float(row['alpha']),
                        f'Existing result incompatible {sid}')
                print('V22 SKIP VERIFIED',sid,flush=True)
                continue
            record=do_one(row,meta,v8)
            with conn:
                conn.execute('INSERT INTO results(sample_id,branch,Mach,alpha,result_json) VALUES(?,?,?,?,?)',
                    (sid,row['branch'],float(row['Mach']),float(row['alpha']),serialize(record)))
            m=record['measurement']
            print('V22', 'PILOT' if pilot else 'RUN', sid,row['branch'],
                  'qc',m['success_numerical_and_parity'],'starts',m['n_initializations'],
                  'seconds',round(m['end_to_end_time_s'],4),flush=True)
    finally:conn.close()
    print('V22 DONE',path,flush=True)


def preflight():
    data,meta=get_geom()
    require(v8_src().is_file(),'Missing V8 script')
    require((V21/'SUMMARY_V21.json').is_file(),'Missing V21 final table')
    require(sha(V21/'SUMMARY_V21.json')==meta['v21_summary_sha256'],'V21 source changed')
    print('V22 PREFLIGHT PASS: 4000 independent V19 coordinates, V21 frozen, V8 source frozen')
    print('4 reproducible random starts, no PINN, no references during timing; 20 points/chunk * 200')


def load_raw_records():
    data,meta=get_geom()
    out={}
    for k in range(NCHUNKS):
        path=V22/'raw/chunks'/f'chunk_{k:03d}.sqlite'
        conn=connect_db(path,read_only=True)
        try:
            require(conn.execute('PRAGMA quick_check').fetchone()[0]=='ok',f'Corrupt {path}')
            cur=conn.execute('SELECT sample_id,branch,Mach,alpha,result_json FROM results ORDER BY sample_id')
            records=cur.fetchall()
            require(len(records)==CHUNK_SIZE,f'Incomplete chunk {k}: {len(records)}/{CHUNK_SIZE}')
            for sid,b,M,a,payload in records:
                require(k*CHUNK_SIZE<=sid<(k+1)*CHUNK_SIZE,f'Wrong chunk/sample id {sid}')
                require(sid not in out,f'Duplicate result {sid}')
                r=json.loads(payload)
                require(r['sample_id']==sid and r['branch']==b==data[sid]['branch'] and
                        r['Mach']==M==float(data[sid]['Mach']) and
                        r['alpha']==a==float(data[sid]['alpha']) and
                        r['geometry_sha256']==meta['geometry_sha256'] and
                        r['status']=='TIMED_UNSCORED' and r['reference_consulted'] is False,
                        f'Raw identity mismatch {sid}')
                out[sid]=r
        finally:conn.close()
    require(len(out)==4000,'Missing raw records')
    return out


def modal_phase_l2(reference,pred):
    ov=np.vdot(reference,pred)
    return float(np.linalg.norm(np.exp(-1j*np.angle(ov))*pred-reference)/np.linalg.norm(reference))


def score_branch(branch):
    require(branch in ('A','B'),'Bad branch')
    allrec=load_raw_records() # Never part of timing
    rows=read_csv(V19/f'TEST_{branch}_2000.csv')
    require(len(rows)==2000,'Missing V19 reference')
    with np.load(V19/f'MODES_{branch}_2000.npz',allow_pickle=False) as z:
        ref_ids=np.asarray(z['sample_id'],dtype=np.int64)
        y=np.asarray(z['y'],dtype=np.float64)
        p_ref=np.asarray(z['p_real'])+1j*np.asarray(z['p_imag'])
    require(p_ref.shape==(2000,376),'V19 mode shape unexpected')
    require(np.array_equal(ref_ids,np.arange(0,2000) if branch=='A' else np.arange(2000,4000)),
            'Wrong V19 reference IDs')
    v8=import_v8()
    dst=V22/'scores'/f'RANDOM_SHOOTING_{branch}_2000.csv'
    require(not dst.exists(),'Scoring immutable, file already exists '+str(dst))
    output=[]
    for i,row in enumerate(rows):
        sid=int(row['sample_id']);raw=allrec[sid];m=raw['measurement']
        require(float(row['Mach'])==raw['Mach'] and float(row['alpha'])==raw['alpha'],
                f'Reference geometry mismatch {sid}')
        success=bool(m['success_numerical_and_parity'])
        target=False;mode_l2=None;errtext=''; spectral_abs=None;spectral_rel=None;cr_abs=None;ci_abs=None
        if success:
            cr=float(m['accepted_cr']);ci=float(m['accepted_ci'])
            dr=cr-float(row['cr_ref']);di=ci-float(row['ci_ref'])
            spectral_abs=math.hypot(dr,di)
            spectral_rel=spectral_abs/max(math.hypot(float(row['cr_ref']),float(row['ci_ref'])),1e-12)
            cr_abs=abs(dr);ci_abs=abs(di)
            v8.core.MACH=raw['Mach'];v8.core.ALPHA=raw['alpha']
            try:
                p,_=v8.core.reconstruct(branch,cr,ci)
                p=np.asarray(p,dtype=np.complex128)
                require(p.shape==(376,) and np.isfinite(p).all(),f'Bad reconstructed p {sid}')
                mode_l2=modal_phase_l2(p_ref[i],p)
                target=bool(spectral_abs<1e-5 and mode_l2<.07)
            except Exception as e:
                errtext=repr(e)
        else:
            cr=None;ci=None
        output.append({'sample_id':sid,'branch':branch,'Mach':raw['Mach'],'alpha':raw['alpha'],
            'cr_ref':float(row['cr_ref']),'ci_ref':float(row['ci_ref']),
            'numeric_and_parity_qc':success,'target_eigenpair_match':target,
            'accepted_cr':cr,'accepted_ci':ci,
            'cr_abs_error':cr_abs,'ci_abs_error':ci_abs,
            'spectral_abs_error':spectral_abs,'spectral_rel_error':spectral_rel,
            'modal_phase_rel_l2':mode_l2,'offline_mode_error':errtext,
            'elapsed_ms':1000*float(m['end_to_end_time_s']),
            'n_random_starts_used':int(m['n_initializations']),
            'total_objective_calls':int(m['total_objective_calls']),
            'last_attempt_reason':m['trials'][-1].get('reason','') if m['trials'] else '',
            'raw_chunk_id':sid//CHUNK_SIZE,'protocol':'C31_V8_RANDOM_4_SEEDS_STOP_FIRST_QC'})
        if (i+1)%250==0:print('V22 SCORE PROGRESS',branch,i+1,flush=True)
    dst.parent.mkdir(parents=True,exist_ok=True)
    write_csv(dst,output)
    print('V22 SCORE DONE',branch,
          'numerical_qc',sum(r['numeric_and_parity_qc'] for r in output),
          'correct_target',sum(r['target_eigenpair_match'] for r in output),
          'csv_sha',sha(dst),flush=True)


def summarize():
    dst=V22/'scores/SUMMARY_V22.json'
    require(not dst.exists(),'V22 score summary already exists: do not overwrite')
    summary={'campaign':V22.name,'protocol':'V8 random multistart 4 seeds, timed reference blind; score afterwards',
         'target_definition':'complex absolute eigenvalue error <1e-5 AND modal phase L2 <7%',
         'reference':'V19 certified 2000/2000 per branch','branches':{}}
    for b in ('A','B'):
        p=V22/'scores'/f'RANDOM_SHOOTING_{b}_2000.csv'
        r=read_csv(p)
        require(len(r)==2000,'Missing scored results '+b)
        require([int(x['sample_id']) for x in r]==list(range(0,2000) if b=='A' else range(2000,4000)),
                'Wrong sample IDs '+b)
        durations=np.array([float(x['elapsed_ms']) for x in r])
        qc=np.array([x['numeric_and_parity_qc']=='True' for x in r])
        match=np.array([x['target_eigenpair_match']=='True' for x in r])
        require(np.isfinite(durations).all() and (durations>=0).all() and
                np.all(np.logical_not(match)|qc),'Inconsistent V22 score '+b)
        summary['branches'][b]={'n':len(r),'n_numeric_qc':int(np.sum(qc)),
            'n_target_match':int(np.sum(match)),
            'n_wrong_root_but_qc':int(np.sum(qc&~match)),
            'n_no_numeric_root':int(np.sum(~qc)),
            'target_success_fraction':float(np.mean(match)),
            'time_all_points_ms':{'p50':float(np.median(durations)),
                                  'p95':float(np.quantile(durations,.95)),
                                  'mean':float(np.mean(durations)),
                                  'max':float(np.max(durations))},
            'time_correct_target_only_ms':{'p50':float(np.median(durations[match])),
                 'p95':float(np.quantile(durations[match],.95))} if np.any(match) else None,
            'scored_csv_sha256':sha(p)}
    json_write(dst,summary)
    print(json.dumps(summary['branches'],indent=2))



def pilot_check():
    rows,meta=get_geom()
    path=V22/'raw/PILOT_8.sqlite'
    conn=connect_db(path,read_only=True)
    try:
        require(conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Pilot database corruption')
        rec=conn.execute('SELECT sample_id,result_json FROM results ORDER BY sample_id').fetchall()
    finally: conn.close()
    require([x[0] for x in rec]==list(PILOT_IDS),'Pilot 8 IDs incomplete')
    successes=0
    for sid,payload in rec:
        d=json.loads(payload)
        require(d['geometry_sha256']==meta['geometry_sha256'] and
                d['Mach']==float(rows[sid]['Mach']) and d['alpha']==float(rows[sid]['alpha']) and
                d['reference_consulted'] is False, f'Pilot mismatch {sid}')
        m=d['measurement'];successes+=bool(m['success_numerical_and_parity'])
        require(1<=m['n_initializations']<=4 and math.isfinite(m['end_to_end_time_s']) and
                m['end_to_end_time_s']>=0,f'Pilot timing incorrect {sid}')
        print('PILOT',sid,d['branch'],'numerical_qc',m['success_numerical_and_parity'],
              'starts_used',m['n_initializations'],'elapsed_s',m['end_to_end_time_s'])
    print('V22 PILOT 8/8 COMPLETE; successes (not necessarily correct target)',successes)


def status():
    print('V22',V22.name,'input',MANIFEST.is_file())
    chunks=[]; total=0
    for k in range(NCHUNKS):
        p=V22/'raw/chunks'/f'chunk_{k:03d}.sqlite'
        if not p.is_file():continue
        try:
            con=connect_db(p,read_only=True)
            n=con.execute('SELECT COUNT(*) FROM results').fetchone()[0]
            con.close();total+=n;chunks.append((k,n))
        except Exception as exc:print('CHUNK ERROR',k,repr(exc))
    print('V22 RAW',total,'/ 4000','chunks',len(chunks),'/ 200')
    partial=[(k,n) for k,n in chunks if n!=CHUNK_SIZE]
    print('V22 PARTIAL CHUNKS',partial[:25])
    for b in ('A','B'):
        path=V22/'scores'/f'RANDOM_SHOOTING_{b}_2000.csv'
        print('V22 SCORE',b,'READY' if path.is_file() else 'PENDING')
    path=V22/'scores/SUMMARY_V22.json'
    if path.is_file():print('V22 SUMMARY',path)


def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--preflight',action='store_true')
    g.add_argument('--pilot',action='store_true');g.add_argument('--pilot-check',action='store_true');g.add_argument('--run-chunk',type=int)
    g.add_argument('--score-branch',choices=('A','B'));g.add_argument('--summarize',action='store_true')
    g.add_argument('--status',action='store_true')
    args=ap.parse_args()
    if args.prepare:prepare()
    elif args.preflight:preflight()
    elif args.pilot:preflight();run_ids(PILOT_IDS,True)
    elif args.pilot_check:pilot_check()
    elif args.run_chunk is not None:
        require(0<=args.run_chunk<NCHUNKS,'Chunk ID outside 0-199')
        ids=range(args.run_chunk*CHUNK_SIZE,(args.run_chunk+1)*CHUNK_SIZE)
        run_ids(ids,False)
    elif args.score_branch:score_branch(args.score_branch)
    elif args.summarize:summarize()
    elif args.status:status()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('V22 STOP',repr(exc),file=sys.stderr)
        raise SystemExit(2)
