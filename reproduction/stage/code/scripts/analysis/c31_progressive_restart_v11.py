#!/usr/bin/env python3
"""Manual C31 one-batch-at-a-time restart independent of non-C31 queue.

Never touches V9 artifacts, never enqueues more than one <=50 task array per call.
Blocks whenever other C31 pointwise tasks remain queued or running. The tool
requires explicit approval and refuses ambiguously submitted or partial outputs.
"""
from __future__ import annotations
import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'results/analysis/C31_independent4000_v9'
LOG = BASE / 'slurm_ids/C31_PROGRESSIVE_V11_SUBMISSIONS.tsv'
LOCK = BASE / 'slurm_ids/C31_PROGRESSIVE_V11_SUBMITTING.lock'
LEGACY_LOG = BASE / 'slurm_ids/C31_PROGRESSIVE_V10_SUBMISSIONS.tsv'
LEGACY_LOCK = BASE / 'slurm_ids/C31_PROGRESSIVE_V10_SUBMITTING.lock'
TASK = ROOT / 'code/scripts/hpc/C31_INDEP4000_TASK_V9.slurm'
V9_COMMON = ROOT / 'code/scripts/analysis/c31_indep4000_common_v9.py'
N = 4000
MAX_PER_BATCH = 50
COLS = ('time_utc','kind','offset','global_ids','job_id')

class Stop(Exception):
    pass

def branch(i):
    return 'A' if i < 2000 else 'B'

def target_files(kind, i, base=BASE):
    stem = f'{i:04d}_{branch(i)}'
    if kind == 'oracle':
        return (base / 'oracle/pointwise' / f'C31V9_REF_{stem}.json',
                base / 'oracle/modes' / f'C31V9_REF_{stem}.npz')
    if kind == 'benchmark':
        return (base / 'benchmark/pointwise' / f'C31V9_{stem}.json',
                base / 'benchmark/modes' / f'C31V9_{stem}_PINN.npz')
    if kind == 'score':
        return (base / 'scores' / f'C31V9_SCORE_{stem}.json', None)
    raise ValueError(kind)

def completed(kind, i, base=BASE):
    out, mode = target_files(kind, i, base)
    if out.is_file():
        return True
    return False

def ready_for_score(i, base=BASE):
    if not (base / 'continuation/pointwise' / f'C31V9_CONT_{i:04d}_{branch(i)}.json').is_file():
        return False
    return all(completed(kind,i,base) for kind in ('oracle','benchmark'))

def read_records(path=LOG):
    if not path.exists():
        return []
    with path.open(newline='') as fh:
        reader=csv.DictReader(fh, delimiter='\t')
        if tuple(reader.fieldnames or ()) != COLS:
            raise Stop(f'Unrecognized submissions journal schema: {path}')
        records=list(reader)
    return records

def read_all_records(path=None):
    """Never retry points submitted under V10 or V11, even if their outputs are absent."""
    if path is None:
        path = LOG
    rows = read_records(path)
    if path == LOG:
        rows.extend(read_records(LEGACY_LOG))
    return rows

def recorded_ids(kind, rows):
    ids=set()
    for r in rows:
        if r['kind'] == kind:
            for value in r['global_ids'].split(','):
                ids.add(int(value))
    return ids

def plan(kind, base=BASE, journal=LOG):
    prev=recorded_ids(kind,read_all_records(journal))
    count=0;ready=[];partial=[];recorded=[]; not_ready=[]
    for i in range(N):
        out, mode=target_files(kind,i,base)
        if out.is_file():
            count += 1
            continue
        if mode is not None and mode.exists():
            partial.append(i)
            continue
        if i in prev:
            recorded.append(i)
            continue
        if kind=='score' and not ready_for_score(i,base):
            not_ready.append(i)
            continue
        ready.append(i)
    # Only one 200-sample V9 block may be submitted at a time.
    selected=[]
    if ready:
        offset = (ready[0]//200)*200
        selected=[i for i in ready if offset <= i < offset+200][:MAX_PER_BATCH]
    else:
        offset=None
    return dict(total_done=count,available=ready,selected=selected,offset=offset,
                partial=partial,previously_submitted=recorded,not_ready=not_ready)

def query_queue(username):
    proc=subprocess.run(['squeue','-r','-h','-u',username,'-o','%i|%j|%t'],
                        capture_output=True,text=True)
    if proc.returncode:
        raise Stop(f'squeue failed: {proc.stderr.strip()}')
    items=[]
    for line in proc.stdout.splitlines():
        fields=line.split('|')
        if len(fields)!=3:
            raise Stop('Unexpected squeue row: '+line)
        items.append(tuple(x.strip() for x in fields))
    return items

def c31_active(items):
    # Isolate only jobs of C31: CGL, N720, KH etc. never block progress.
    # squeue returns only active/queued jobs, including array tasks.
    return [x for x in items if x[1].startswith('C31')]

def compress(indices):
    if not indices:
        raise Stop('Empty array')
    ids=sorted(set(indices));groups=[];st=pr=ids[0]
    for x in ids[1:]:
        if x!=pr+1:
            groups.append(str(st) if st==pr else f'{st}-{pr}')
            st=x
        pr=x
    groups.append(str(st) if st==pr else f'{st}-{pr}')
    return ','.join(groups)

def submit(kind, p, username):
    if os.environ.get('C31_PROGRESSIVE_APPROVE') != 'YES':
        raise Stop('Submission requires C31_PROGRESSIVE_APPROVE=YES; run --plan first.')
    for lock in (LOCK, LEGACY_LOCK):
        if lock.exists():
            raise Stop('Previous submission lock exists: '+str(lock)+'. Inspect manually.')
    if not p['selected']:
        raise Stop('No safe work to submit. Check --plan.')
    if len(p['selected'])>MAX_PER_BATCH:
        raise Stop('Batch too large')
    items=query_queue(username)
    # No global user-pending threshold: only C31 jobs prevent a new C31 batch.
    # Each submission is still at most 50 tasks, with at most 2 running.
    active=c31_active(items)
    if active:
        summary={}
        for _,n,s in active:
            summary[(n,s)]=summary.get((n,s),0)+1
        raise Stop(f'C31 already active or queued: {summary}; submit nothing.')
    if not TASK.exists() or not V9_COMMON.exists():
        raise Stop('Original frozen V9 scripts not present')
    if LOG.parent.exists() is False:
        raise Stop('V9 slurm_ids folder missing')
    # Fast schema/model/hash/geometry checks on frozen V9, not any modifications.
    pr=subprocess.run([sys.executable,'-B',str(V9_COMMON)],cwd=ROOT,
                      capture_output=True,text=True)
    if pr.returncode:
        raise Stop('V9 preflight failed: '+(pr.stderr or pr.stdout)[-2000:])
    # Re-evaluate files after preflight to avoid stale choices.
    for i in p['selected']:
        if completed(kind,i):
            raise Stop(f'Sample {i} became complete during preflight; rerun --plan')
        out,mode=target_files(kind,i)
        if mode is not None and mode.exists():
            raise Stop(f'Sample {i} now has partial mode {mode}; rerun --plan')
        if kind=='score' and not ready_for_score(i):
            raise Stop(f'Score inputs changed for point {i}')
    # Account for journaled submissions, even if a job previously failed.
    after=recorded_ids(kind,read_all_records())
    if any(i in after for i in p['selected']):
        raise Stop('Sample already in V10/V11 submissions journal; refuse duplicate')
    LOCK.write_text('PENDING SUBMISSION: '+datetime.now(timezone.utc).isoformat()+'\n'
                    +f'kind={kind} ids={p["selected"]}\n')
    offset=p['offset']
    array=compress([i-offset for i in p['selected']])+'%2'
    cmd=['sbatch','--parsable','--array='+array,'--job-name=C31Q11_'+{'oracle':'o','benchmark':'b','score':'s'}[kind],
         '--export=ALL,C31_JOB_KIND='+kind+',C31_OFFSET='+str(offset),str(TASK.relative_to(ROOT))]
    pr=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    if pr.returncode:
        raise Stop('sbatch failed: '+pr.stderr.strip()+' (lock retained; check manually before retry)')
    job_id=pr.stdout.strip().split(';',1)[0]
    if not re.fullmatch(r'\d+',job_id):
        raise Stop('Unexpected sbatch reply: '+pr.stdout+' (lock retained; check manually)')
    first=not LOG.exists()
    with LOG.open('a',newline='') as fh:
        wr=csv.DictWriter(fh,fieldnames=COLS,delimiter='\t')
        if first: wr.writeheader()
        wr.writerow(dict(time_utc=datetime.now(timezone.utc).isoformat(),kind=kind,offset=offset,
                        global_ids=','.join(map(str,p['selected'])),job_id=job_id))
    LOCK.unlink()
    print(f'SUBMITTED: {kind} job {job_id}, {len(p["selected"])} tasks, at most 2 running')
    print('IDs:', ','.join(map(str,p['selected'])))
    print('Check: sacct -X -P -j '+job_id+' --format=JobID,State,ExitCode,Elapsed')
    print('Logs: '+str(BASE.relative_to(ROOT)/'slurm_logs')+f'/C31Q11_{ {"oracle":"o","benchmark":"b","score":"s"}[kind] }_{job_id}_*.{{out,err}}')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['oracle','benchmark','score'],required=True)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--plan',action='store_true')
    g.add_argument('--submit',action='store_true')
    args=ap.parse_args()
    try:
        p=plan(args.kind)
        items=query_queue(os.environ.get('USER',''))
        print('C31 progressive V11 | kind:',args.kind)
        print('Complete V9 reports:',p['total_done'],'/4000')
        print('Eligible remaining:',len(p['available']))
        print('Already submitted under V10 or V11, without report:',len(p['previously_submitted']))
        print('Partial mode without JSON:',len(p['partial']),p['partial'][:12])
        if args.kind=='score':
            print('Scoring input pairs unavailable:',len(p['not_ready']))
        print('Proposed next batch:',len(p['selected']), 'offset:',p['offset'],
              'IDs:',p['selected'][:MAX_PER_BATCH])
        print('User pending tasks:',sum(x[2]=='PD' for x in items))
        print('C31 active/queued tasks:',len(c31_active(items)))
        print('Non-C31 pending tasks: informational only; not a gate.')
        if args.submit:
            submit(args.kind,p,os.environ.get('USER',''))
        else:
            print('PLAN ONLY: no jobs submitted or files changed.')
    except Stop as exc:
        print('STOP:',exc,file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':
    sys.exit(main())
