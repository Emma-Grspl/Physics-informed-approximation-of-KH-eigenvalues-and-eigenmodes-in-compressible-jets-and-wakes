#!/usr/bin/env python3
"""V15 C31: audit and independent C11-only reference rescue.

Never modifies V9 reports, C31 compact database, checkpoints, or timed benchmarks.
Recovery results are provisional in a separate SQLite database pending scientific review.
"""
from __future__ import annotations
import argparse
import csv
import contextlib
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / 'code/scripts/analysis'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(SCRIPTS))
BASE = ROOT / 'results/analysis/C31_independent4000_COMPACT_v1'
ORIGINAL = BASE / 'c31_results.sqlite'
OUT = ROOT / 'results/analysis/C31_ORACLE_RESCUE_V15'
DB = OUT / 'rescue_v15.sqlite'
LOCK = OUT / 'rescue_v15.lock'
EVENTS = OUT / 'submissions_v15.log'
TASK = ROOT / 'code/scripts/hpc/C31_ORACLE_RESCUE_V15.slurm'
SCHEMA = '''CREATE TABLE IF NOT EXISTS rescue (
 phase TEXT NOT NULL CHECK(phase IN ('pilot','full')),
 sample_id INTEGER NOT NULL,
 branch TEXT NOT NULL,
 old_sha256 TEXT NOT NULL,
 status TEXT NOT NULL,
 report BLOB NOT NULL,
 mode BLOB,
 report_sha256 TEXT NOT NULL,
 mode_sha256 TEXT,
 PRIMARY KEY(phase, sample_id)
);'''
PILOT_PREFERRED = [503, 733, 846, 2069, 2574, 3571]
REPEAT_SPECTRAL_TOL = 1e-5
REPEAT_MODAL_TOL = 0.07


def iso():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def digest(x):
    return hashlib.sha256(x).hexdigest()


def open_readonly(path):
    if not path.is_file():
        raise RuntimeError('Missing database: '+str(path))
    con = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=60)
    con.execute('PRAGMA query_only=ON')
    return con


def originals():
    with contextlib.closing(open_readonly(ORIGINAL)) as con:
        if con.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise RuntimeError('Original SQLite quick_check failed')
        got = {}
        for sid, br, blob, sha in con.execute(
            "SELECT sample_id,branch,report,report_sha256 FROM reports WHERE kind='oracle'"
        ):
            if digest(blob) != sha:
                raise RuntimeError('Original report digest mismatch '+str(sid))
            obj = json.loads(blob)
            if obj['sample_id'] != sid or obj['branch'] != br:
                raise RuntimeError('Original identity mismatch '+str(sid))
            got[int(sid)] = dict(branch=br, doc=obj, sha=sha)
    if set(got) != set(range(4000)):
        raise RuntimeError('Original oracle does not have 4000 distinct IDs')
    return got


def unresolved(orig):
    return {sid: d for sid, d in orig.items() if d['doc']['status']=='NO_VERIFIED_REFERENCE'}


def saved():
    if not DB.is_file():
        return {}
    with contextlib.closing(open_readonly(DB)) as con:
        return {(phase, sid): (status, old_sha) for phase, sid, status, old_sha in con.execute(
            'SELECT phase,sample_id,status,old_sha256 FROM rescue')}


def success_ids(orig):
    keep = {}
    for (phase,sid),(state,sha) in saved().items():
        if state == 'RESCUED_VERIFIED' and sid in orig and sha == orig[sid]['sha']:
            keep[sid] = phase
    return keep


def audit(write_csv=False):
    orig = originals()
    pending = unresolved(orig)
    prior = saved()
    by_reason, by_branch, outcomes, by_region = Counter(),Counter(),Counter(),Counter()
    geometry_file = ROOT / 'results/analysis/C31_independent4000_v9/FROZEN_OFFGRID_COORDINATES_V9.csv'
    with geometry_file.open(newline='') as f:
        regions = {int(r['sample_id']):r.get('region','UNKNOWN') for r in csv.DictReader(f)}
    with contextlib.closing(open_readonly(ORIGINAL)) as con:
        continuation = {sid:json.loads(raw) for sid,raw in con.execute(
            "SELECT sample_id,report FROM reports WHERE kind='continuation'")}
    details=[]
    print('========== V15 ORACLE C31: AUDIT READ ONLY ==========')
    print('Original oracle reports: ',len(orig))
    print('Unverified originals:     ',len(pending))
    for sid, item in sorted(pending.items()):
        d=item['doc'];br=item['branch']; by_branch[br]+=1
        region=regions.get(sid,'UNKNOWN');by_region[(br,region)]+=1
        att=d.get('attempts',[])
        for t in att:
            by_reason[str(t.get('reason'))]+=1
        if any(t.get('numeric_pass') for t in att):
            outcomes['one_or_more_accepted_attempts']+=1
        else:
            outcomes['no_accepted_attempt']+=1
        c=continuation.get(sid,{})
        details.append(dict(sample_id=sid,branch=br,region=region,Mach=d['Mach'],alpha=d['alpha'],
             attempt_count=len(att),no_accepted_root=sum(x.get('reason')=='NO_ACCEPTED_ROOT' for x in att),
             polish_failed=sum(x.get('reason')=='V8_POLISH_FAILED_OR_MODAL_QC' for x in att),
             accepted_trials=sum(x.get('numeric_pass') is True for x in att),
             continuation_qc=c.get('numeric_qc_success'),
             continuation_cr=c.get('accepted_cr'),continuation_ci=c.get('accepted_ci'),
             min_initial_ci=min((x.get('initial_ci',float('inf')) for x in att),default=None),
             max_initial_ci=max((x.get('initial_ci',float('-inf')) for x in att),default=None)))
    print('By branch:',dict(sorted(by_branch.items())))
    print('By frozen physical region:',dict(sorted(by_region.items())))
    print('Reasons from V9:',dict(by_reason))
    print('Continuation accepted among failures:',[x['sample_id'] for x in details if x['continuation_qc'] is True])
    print('Per-point accepted trial:',dict(outcomes))
    print('Pilot proposed:',[x for x in PILOT_PREFERRED if x in pending])
    print('Rescue DB:', DB, 'exists:',DB.is_file())
    for phase in ('pilot','full'):
        print(phase,'results',Counter(x[0] for (p,_),x in prior.items() if p==phase))
    rescued = success_ids(orig)
    print('Rescued candidates with matching source SHA:',len(rescued))
    print('Still not rescued:',len(set(pending)-set(rescued)))
    if write_csv:
        OUT.mkdir(parents=True,exist_ok=True)
        p=OUT/'audit_unverified_124_v15.csv'
        if p.exists():raise RuntimeError('Refusing to overwrite existing audit CSV: '+str(p))
        with p.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(details[0]))
            writer.writeheader();writer.writerows(details)
        print('Audit CSV on WORK:',p)
    print('Note: 4000 V9 reports remain unchanged; V15 rescue is NOT an official oracle yet.')


@contextlib.contextmanager
def write_db():
    OUT.mkdir(parents=True,exist_ok=True)
    fd=os.open(LOCK,os.O_CREAT|os.O_RDWR,0o660)
    fcntl.flock(fd,fcntl.LOCK_EX)
    try:
        con=sqlite3.connect(DB,timeout=120)
        con.execute('PRAGMA busy_timeout=120000')
        con.execute('PRAGMA journal_mode=DELETE')
        con.execute('PRAGMA synchronous=FULL')
        con.execute(SCHEMA)
        try:
            yield con
        finally:
            con.close()
    finally:
        fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)


def save_result(phase,sid,old_sha,report,mode):
    blob=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')
    with write_db() as con:
        existing=con.execute('SELECT report_sha256 FROM rescue WHERE phase=? AND sample_id=?', (phase,sid)).fetchone()
        if existing:
            if existing[0]!=digest(blob):
                raise RuntimeError('Refusing to overwrite existing V15 rescue result: '+str((phase,sid)))
            return False
        con.execute('BEGIN IMMEDIATE')
        con.execute('INSERT INTO rescue VALUES(?,?,?,?,?,?,?,?,?)',
                    (phase,sid,report['branch'],old_sha,report['status'],blob,mode,digest(blob),
                     digest(mode) if mode is not None else None))
        con.commit()
    return True


def eligible_seeds(branch, M, alpha, n):
    import numpy as np
    import pandas as pd
    from scipy.spatial import cKDTree
    from c31_indep4000_common_v9 import REFERENCE_SPECTRAL
    d=pd.read_csv(REFERENCE_SPECTRAL)
    cols={'branch','Mach','alpha','global_index','cr_final','ci_final'}
    if not cols.issubset(d.columns):raise RuntimeError('C11 spectral schema mismatch')
    d=d[(d.branch==branch)&(d.ci_final>0)].drop_duplicates('global_index').copy()
    if len(d)<=n:raise RuntimeError('Insufficient independent C11 seeds')
    positions=d[['Mach','alpha']].to_numpy(float)
    _dist,ix=cKDTree(positions).query([M,alpha],k=n)
    rows=[]
    for i in np.atleast_1d(ix):
        r=d.iloc[int(i)]
        rows.append(dict(source_C11_global_index=int(r.global_index),
                         seed_cr=float(r.cr_final),seed_ci=float(r.ci_final),
                         seed_source='C11_reference_spectral',
                         source_Mach=float(r.Mach),source_alpha=float(r.alpha)))
    return rows


def root_clusters(accepted, tol=REPEAT_SPECTRAL_TOL):
    """Return all sets of roots agreeing within tol (not just first two)."""
    groups=[]
    for a in accepted:
        root=complex(a['cr'],a['ci'])
        found=False
        for g in groups:
            # strict complete-link agreement, not transitive chaining
            if all(abs(root-complex(x['cr'],x['ci']))<=tol for x in g):
                g.append(a);found=True;break
        if not found:groups.append([a])
    return groups


def decide(accepted, modal_test=None):
    """Returns accepted cluster only if unique numerical group and >=2 C11 sources."""
    groups=root_clusters(accepted)
    eligible=[g for g in groups if len({x['source_C11_global_index'] for x in g})>=2]
    if len(eligible)==0:
        return 'STILL_UNVERIFIED',None,groups
    if len(groups)>1:
        return 'AMBIGUOUS_MULTIPLE_ROOTS',None,groups
    selected=eligible[0]
    if modal_test is not None and not modal_test(selected):
        return 'MODAL_REPEAT_FAILED',None,groups
    return 'RESCUED_VERIFIED',selected,groups


def direct_log_ci(branch,M,alpha,cr,ci):
    """Separate low-growth log-ci root search; SAME STRICT V8 spectral/modal QC."""
    import numpy as np
    import c31_onepoint_run_v2 as core
    from c31_cold40_run_v8 import evaluate_mode_qc
    from classical_solver.riccati_shooting import solve_once, matching_residual
    from code.scripts.classical.c11a_produce_pressure_modes import SETTINGS as C11_SETTINGS
    from code.scripts.classical.c30j42_solve_and_reconstruct_v1 import NUM_CONFIG
    conf=dict(NUM_CONFIG)
    conf.update(root_tolerance=1e-9,max_nfev=300,
                cr_half_width=0.12,ci_factor=100,
                optimizer_xtol=1e-12,optimizer_ftol=1e-12,optimizer_gtol=1e-12)
    r=solve_once(Mach=M,alpha=alpha,seed_cr=float(cr),seed_ci=float(ci),
                 settings=C11_SETTINGS,config=conf,base_flow=core.FLOW,
                 parameterization='log_ci')
    result=dict(success=False,reason='LOG_ROOT_NOT_ACCEPTED',
                objective_calls_total=int(r.get('objective_calls') or 0),
                optimizer_nfev=r.get('optimizer_nfev'),root_solver_accepted=bool(r.get('accepted')),
                root_solver_residual=r.get('residual_norm'))
    if not r.get('accepted') or not float(r.get('residual_norm',math.inf))<1e-8:
        return result
    cr1,ci1=float(r['cr']),float(r['ci'])
    if not np.isfinite([cr1,ci1]).all() or ci1<=0:
        result['reason']='LOG_NONPOSITIVE_OR_NONFINITE';return result
    ind=matching_residual(Mach=M,alpha=alpha,c=complex(cr1,ci1),
                          base_flow=core.FLOW,settings=core.VERIFY)
    ind_res=float(ind['residual_norm'])
    if not ind_res<1e-6:
        result.update(reason='LOG_INDEPENDENT_QC_FAILED',independent_residual=ind_res)
        return result
    _,diag=core.reconstruct(branch,cr1,ci1)
    qc=evaluate_mode_qc(branch,alpha,diag)
    result.update(cr=cr1,ci=ci1,root_residual=float(r['residual_norm']),
                  independent_residual=ind_res,qc=qc,
                  matching_L15=float(diag['match']['complex_gamma_mismatch_at_match']))
    if all(qc.values()):result.update(success=True,reason='LOG_ROOT_SPECTRAL_MODAL_ACCEPTED')
    else:result['reason']='LOG_MODAL_QC_FAILED'
    return result


def slim_trial(t):
    keys=['reason','success','cr','ci','root_residual','independent_residual',
          'objective_calls_total','elapsed_including_polish_s','root_attempts',
          'v8_original_reason','v8_qc','qc','n_fallback_attempts','stage',
          'optimizer_nfev','root_solver_accepted','root_solver_residual','matching_L15',
          'v8_polish','modal_diagnostics']
    result={}
    for k in keys:
        v=t.get(k)
        if v is not None:
            try:json.dumps(v,allow_nan=False)
            except (TypeError,ValueError):result[k]=repr(v)[:500]
            else:result[k]=v
    return result


def numerical_repetition_valid(cluster,branch):
    """Two independently accepted roots must yield phase-aligned modes, not just c."""
    import numpy as np
    import c31_onepoint_run_v2 as core
    a,b=cluster[0],next((x for x in cluster[1:]
                          if x['source_C11_global_index']!=cluster[0]['source_C11_global_index']),None)
    if b is None:return False
    p1,_=core.reconstruct(branch,a['cr'],a['ci'])
    p2,_=core.reconstruct(branch,b['cr'],b['ci'])
    if not (np.isfinite(p1).all() and np.isfinite(p2).all()):return False
    phase=np.exp(-1j*np.angle(np.vdot(p1,p2)))
    relative=np.linalg.norm(p2*phase-p1)/max(np.linalg.norm(p1),1e-15)
    return bool(relative<REPEAT_MODAL_TOL)


def recovery(sid,phase,extra=20,log_fallback=True):
    if phase not in ('pilot','full'):raise RuntimeError('Invalid recovery phase')
    orig=originals()
    if sid not in orig or orig[sid]['doc']['status']!='NO_VERIFIED_REFERENCE':
        raise RuntimeError('Target is not one of 124 unverified original oracle IDs: '+str(sid))
    old=orig[sid]; doc=old['doc'];br=old['branch'];M=float(doc['Mach']);a=float(doc['alpha'])
    import numpy as np
    import torch
    import c31_onepoint_run_v2 as core
    from c31_indep4000_common_v9 import check_sample
    from c31_cold40_run_v8 import attempt_seed
    geom,meta=check_sample()
    if geom.iloc[sid]['sample_id']!=sid or doc['geometry_sha256']!=meta['sample_sha256']:
        raise RuntimeError('Frozen geometry mismatch')
    core.MACH=M;core.ALPHA=a;torch.set_num_threads(1)
    previous=saved().get((phase,sid))
    if previous:
        print('ALREADY_SAVED',phase,sid,previous[0]);return
    prev_by_phase=saved()
    if any((p,sid) in prev_by_phase and prev_by_phase[(p,sid)][0]=='RESCUED_VERIFIED' for p in ('pilot','full')):
        print('ALREADY_RESCUED_IN_OTHER_PHASE',sid);return
    accepted=[];trials=[]
    for t in doc.get('attempts',[]):
        if t.get('numeric_pass') is True and all(k in t for k in ('cr','ci','source_C11_global_index')):
            accepted.append(dict(source_C11_global_index=int(t['source_C11_global_index']),
                                 cr=float(t['cr']),ci=float(t['ci']),
                                 root_residual=t.get('root_residual'),
                                 independent_residual=t.get('independent_L40'),
                                 origin='V9_original_accepted'))
    seeds=eligible_seeds(br,M,a,10+extra)
    # Re-attempt the first 10 failed C11 seeds with explicit log(ci) optimization,
    # then explore NEW independent neighbors 11..(10+extra).
    plan=[]
    if log_fallback:
        for s in seeds[:10]:
            if not any(x['source_C11_global_index']==s['source_C11_global_index'] for x in accepted):
                plan.append((s,'log_ci'))
    for s in seeds[10:]:
        plan.append((s,'v8'))
        if log_fallback:plan.append((s,'log_ci'))
    started=time.monotonic()
    for index,(s,method) in enumerate(plan):
        t0=time.monotonic()
        trial=dict(ordinal_v15=index,initial_cr=s['seed_cr'],initial_ci=s['seed_ci'],
                   source_C11_global_index=s['source_C11_global_index'],
                   source_Mach=s['source_Mach'],source_alpha=s['source_alpha'],
                   method=method)
        try:
            if method=='v8':
                q=attempt_seed(br,M,a,s['seed_cr'],s['seed_ci'])
            else:
                q=direct_log_ci(br,M,a,s['seed_cr'],s['seed_ci'])
            trial.update(slim_trial(q));trial['numeric_pass']=bool(q.get('success'))
            if trial['numeric_pass']:
                accepted.append(dict(source_C11_global_index=s['source_C11_global_index'],
                                     cr=float(q['cr']),ci=float(q['ci']),
                                     root_residual=q.get('root_residual'),
                                     independent_residual=q.get('independent_residual'),
                                     origin=f'V15_{method}'))
        except Exception as exc:
            trial.update(reason='EXCEPTION',numeric_pass=False,error=repr(exc),
                         traceback=traceback.format_exc()[-850:])
        trial['wall_seconds']=round(time.monotonic()-t0,6)
        trials.append(trial)
        print('V15_ATTEMPT',phase,sid,index+1,'/',len(plan),method,
              trial.get('reason'),trial.get('numeric_pass'),
              'seconds',trial['wall_seconds'],flush=True)
        # A new group of independent roots may certify the reference.
        # Distinct numerical branches remain explicitly ambiguous.
        state,cluster,_=decide(accepted,lambda group:numerical_repetition_valid(group,br))
        if state=='RESCUED_VERIFIED':
            break
    state,cluster,clusters=decide(accepted,lambda group:numerical_repetition_valid(group,br))
    mode_bytes=None;selection=None
    if state=='RESCUED_VERIFIED':
        chosen=min(cluster,key=lambda x:float(x.get('independent_residual') or 1e99))
        p,diag=core.reconstruct(br,chosen['cr'],chosen['ci'])
        if not np.isfinite(p).all() or len(p)!=376:
            state='MODE_RECONSTRUCTION_FAILED'
        else:
            fh=io.BytesIO()
            np.savez_compressed(fh,y=core.Y,p_real=np.asarray(p).real,p_imag=np.asarray(p).imag)
            mode_bytes=fh.getvalue()
            selection=dict(cr=chosen['cr'],ci=chosen['ci'],
                           source_C11_global_indices=sorted({x['source_C11_global_index'] for x in cluster}),
                           n_agreeing_roots=len(cluster),
                           spectral_max_pairwise_spread=max(abs(complex(u['cr'],u['ci'])-complex(v['cr'],v['ci']))
                                                        for u in cluster for v in cluster),
                           matching_L15=float(diag['match']['complex_gamma_mismatch_at_match']),
                           root_residual=chosen.get('root_residual'),
                           independent_L40=chosen.get('independent_residual'),
                           mode_grid_n=int(len(p)))
    report=dict(status=state,phase=phase,sample_id=sid,branch=br,Mach=M,alpha=a,
                geometry_sha256=meta['sample_sha256'],old_oracle_report_sha256=old['sha'],
                reference_independent_of_PINN=True,
                seed_sources='Frozen C11 classical roots only; PINN/benchmark/continuation not accessed',
                spectral_repeat_tolerance=REPEAT_SPECTRAL_TOL,
                modal_repeat_tolerance=REPEAT_MODAL_TOL,
                extra_C11_neighbors=extra,explicit_log_ci=log_fallback,
                explicit_log_search_config=dict(max_nfev=300,cr_half_width=0.12,ci_factor=100),
                original_accepted_candidates=sum(x['origin']=='V9_original_accepted' for x in accepted),
                all_accepted_roots=accepted,
                groups=[dict(n=len(g),source_ids=sorted({x['source_C11_global_index'] for x in g}),
                             roots=[[x['cr'],x['ci']] for x in g]) for g in clusters],
                attempts_v15=trials,selected=selection,
                elapsed_wall_s=time.monotonic()-started,finished_utc=iso())
    save_result(phase,sid,old['sha'],report,mode_bytes)
    print('V15',phase,sid,br,state,'accepted',len(accepted),'trials',len(trials),flush=True)


def checks_before_submit():
    if not TASK.is_file():raise RuntimeError('Slurm task script missing: '+str(TASK))
    if not ORIGINAL.is_file():raise RuntimeError('Original SQLite missing')
    if not os.environ.get('WORK') or Path(os.environ['WORK']).resolve()!=ROOT.parent.resolve():
        raise RuntimeError('WORK must be exported and equal project WORK')
    p=subprocess.run(['squeue','-h','-u',os.environ['USER'],'-o','%j'],
                     capture_output=True,text=True,timeout=60)
    if p.returncode:raise RuntimeError('squeue failed: '+p.stderr)
    active=[x for x in p.stdout.splitlines() if x.startswith('C31') or x in ('P3WCTRL','P3O500')]
    if active:raise RuntimeError('Other C31 jobs active; refusing duplicate submission: '+repr(active[:10]))


def submit(phase,extra):
    if not 1<=extra<=70: raise RuntimeError('--extra must be 1..70')
    checks_before_submit()
    orig=originals();pending=unresolved(orig);completed=success_ids(orig)
    if phase=='pilot':ids=[x for x in PILOT_PREFERRED if x in pending and x not in completed]
    else: ids=[x for x in sorted(pending) if x not in completed]
    # Existing same-phase reports are immutable; don't resubmit.
    previous=saved()
    ids=[x for x in ids if (phase,x) not in previous]
    if not ids:
        print('NOTHING_TO_SUBMIT',phase);return
    OUT.mkdir(parents=True,exist_ok=True)
    chunks=[ids[i:i+50] for i in range(0,len(ids),50)]
    if len(chunks)>3:raise RuntimeError('Unexpectedly many chunks')
    prev_job=None
    runid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())
    for j,chunk in enumerate(chunks):
        manifest=OUT/f'{phase}_{runid}_batch_{j:02d}_v15.json'
        if manifest.exists():
            raise RuntimeError('Manifest exists; refusing overwrite: '+str(manifest))
        data=dict(phase=phase,ids=chunk,extra=extra,created_utc=iso(),
                  geometry_source='V9_FROZEN_OFFGRID_COORDINATES',
                  c11_only=True)
        with manifest.open('x') as f:
            json.dump(data,f,indent=2);f.write('\n')
        command=['sbatch','--parsable',f'--array=0-{len(chunk)-1}%2',
                 f'--export=ALL,WORK={ROOT.parent},C31_V15_MANIFEST={manifest}',
                 f'--output={OUT / (phase+"_batch_"+str(j)+"_%A.out")}',
                 f'--error={OUT / (phase+"_batch_"+str(j)+"_%A.err")}']
        if prev_job:command.append(f'--dependency=afterany:{prev_job}')
        command.append(str(TASK))
        p=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=90)
        if p.returncode:
            raise RuntimeError('sbatch failed batch '+str(j)+': '+p.stderr)
        job=p.stdout.strip().split(';')[0]
        if not re.fullmatch(r'\d+',job):raise RuntimeError('Unexpected sbatch job id: '+p.stdout)
        with EVENTS.open('a') as f:
            f.write(f'{iso()} {phase} batch={j} job={job} n={len(chunk)} ids={chunk}\n')
        print(f'SUBMITTED {phase} batch={j} job={job} tasks={len(chunk)} max_parallel=2')
        prev_job=job
    print('Original oracle and benchmark unchanged. V15 writes to',DB)


def status():
    orig=originals();pending=unresolved(orig);rows=saved();rescued=success_ids(orig)
    print('ORIGINAL V9: 4000/4000 reports; unverified:',len(pending))
    for phase in ('pilot','full'):
        print('V15',phase,'statuses',dict(Counter(s for (p,_),(s,_) in rows.items() if p==phase)))
    print('TOTAL RECOVERED (provisional):',len(rescued))
    print('STILL WITHOUT VERIFIED REFERENCE:',len(set(pending)-set(rescued)))
    if DB.is_file():
        with contextlib.closing(open_readonly(DB)) as con:
            print('V15 SQLITE integrity_check:',con.execute('PRAGMA integrity_check').fetchone()[0])
            invalid=[]
            for phase,sid,sha,rsha,r,m,msha,status in con.execute('SELECT phase,sample_id,old_sha256,report_sha256,report,mode,mode_sha256,status FROM rescue'):
                if (sid not in pending or sha!=orig[sid]['sha'] or digest(r)!=rsha
                    or (m is not None and digest(m)!=msha)
                    or (m is None and msha is not None)
                    or ((m is not None) != (status=='RESCUED_VERIFIED'))):
                    invalid.append((phase,sid))
            print('V15 BAD RECORDS:',invalid[:20], 'total',len(invalid))


def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--audit',action='store_true')
    group.add_argument('--audit-csv',action='store_true')
    group.add_argument('--status',action='store_true')
    group.add_argument('--submit',choices=['pilot','full'])
    group.add_argument('--run',type=int,metavar='SAMPLE_ID')
    ap.add_argument('--phase',choices=['pilot','full'])
    ap.add_argument('--extra',type=int,default=None)
    ap.add_argument('--no-log-fallback',action='store_true')
    args=ap.parse_args()
    try:
        if args.audit or args.audit_csv:audit(write_csv=args.audit_csv)
        elif args.status:status()
        elif args.submit:submit(args.submit,args.extra if args.extra is not None else (12 if args.submit=='pilot' else 30))
        elif args.run is not None:
            if not args.phase:ap.error('--run requires --phase pilot|full')
            n=args.extra if args.extra is not None else (12 if args.phase=='pilot' else 30)
            if not 1<=n<=70:ap.error('--extra must be 1..70')
            recovery(args.run,args.phase,n,not args.no_log_fallback)
    except Exception as exc:
        print('V15 STOP:',repr(exc),file=sys.stderr)
        sys.exit(2)

if __name__=='__main__':main()
