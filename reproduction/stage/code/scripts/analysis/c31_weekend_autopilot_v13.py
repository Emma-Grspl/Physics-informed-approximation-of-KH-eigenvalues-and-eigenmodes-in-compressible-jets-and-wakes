#!/usr/bin/env python3
"""Single-command autonomous Slurm chaining for existing C31 compact V12.

Never edits V9/V10/V11/V12; one <=50 task array %2 at a time. Controller
submissions are afterany-dependent on the previous array so no SSH or
permanently allocated polling job is required. Historical incomplete jobs
are retried only when sacct positively establishes terminal task status.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
V9 = ROOT / 'results/analysis/C31_independent4000_v9'
COMPACT = ROOT / 'results/analysis/C31_independent4000_COMPACT_v1'
DBFILE = COMPACT / 'c31_results.sqlite'
STATE = COMPACT / 'C31_WEEKEND_AUTOPILOT_V13_state.json'
LOCK = COMPACT / 'C31_WEEKEND_AUTOPILOT_V13.lock'
EVENTS = COMPACT / 'C31_WEEKEND_AUTOPILOT_V13_events.log'
RETRIES = COMPACT / 'C31_WEEKEND_AUTOPILOT_V13_retries.tsv'
TASK = ROOT / 'code/scripts/hpc/C31_INDEP4000_TASK_COMPACT_V1.slurm'
CONTROLLER = ROOT / 'code/scripts/hpc/C31_WEEKEND_AUTOPILOT_V13.slurm'
V12 = ROOT / 'code/scripts/analysis/c31_progressive_restart_v12_compact.py'
JOURNALS = [
    V9 / 'slurm_ids/C31_PROGRESSIVE_V10_SUBMISSIONS.tsv',
    V9 / 'slurm_ids/C31_PROGRESSIVE_V11_SUBMISSIONS.tsv',
    V9 / 'slurm_ids/C31_PROGRESSIVE_V12_COMPACT_SUBMISSIONS.tsv',
    RETRIES,
]
COLS = ('time_utc', 'kind', 'offset', 'global_ids', 'job_id')
KINDS = ('oracle', 'benchmark', 'score')
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL',
            'OUT_OF_MEMORY', 'BOOT_FAIL', 'PREEMPTED', 'DEADLINE',
            'REVOKED', 'SPECIAL_EXIT'}
MAX_RETRIES_V13 = 2
TZ = ZoneInfo('Europe/Paris')

class Halt(Exception): pass

def now(): return datetime.now(TZ)

def iso(): return now().isoformat(timespec='seconds')

def log(msg):
    entry = f'[{iso()}] {msg}'
    print(entry, flush=True)
    COMPACT.mkdir(parents=True, exist_ok=True)
    with EVENTS.open('a') as f: f.write(entry+'\n')

def call(cmd, *, env=None, timeout=180):
    try:
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as ex:
        raise Halt(f'Cannot run {cmd[0]}: {ex}')
    if r.returncode:
        raise Halt(f'{cmd[0]} exit={r.returncode}: {(r.stderr or r.stdout)[-3500:]}')
    return r.stdout.strip()

@contextlib.contextmanager
def exclusive():
    COMPACT.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_RDWR|os.O_CREAT, 0o660)
    try:
        try: fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise Halt('An autopilot controller is already running')
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

def state_read():
    if not STATE.exists(): raise Halt('No state: first run --start')
    return json.loads(STATE.read_text())

def state_write(data):
    temporary = STATE.with_suffix('.tmp')
    with temporary.open('w') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')
    os.replace(temporary, STATE)

def queue():
    raw = call(['squeue', '-r', '-h', '-u', os.environ.get('USER', ''),
                '-o', '%i|%j|%t|%R'])
    items=[]
    for line in raw.splitlines():
        fields=line.split('|', 3)
        if len(fields)!=4: raise Halt('Unexpected squeue line '+line)
        items.append(tuple(x.strip() for x in fields))
    return items

def c31_in_queue(items):
    result = {}
    for taskid,name,status,reason in items:
        if not name.startswith('C31'): continue
        m = re.match(r'^(\d+)', taskid)
        if not m: raise Halt('Unrecognized C31 Slurm task '+taskid)
        jid = m.group(1)
        result.setdefault(jid, []).append((taskid, name, status, reason))
    return result

def count_existing():
    sys.path.insert(0, str(ROOT/'code/scripts/analysis'))
    import c31_compact_store_v1 as db
    if not DBFILE.is_file(): raise Halt('Compact database missing; complete the V1 migration first')
    return {k: db.ids(k) for k in KINDS} | {'continuation': db.ids('continuation')}

def read_journals():
    records = {k: {} for k in KINDS}
    retry_counts = {k: {} for k in KINDS}
    combined = []
    for priority, journal in enumerate(JOURNALS):
        if not journal.exists(): continue
        with journal.open(newline='') as fh:
            reader=csv.DictReader(fh,delimiter='\t')
            if tuple(reader.fieldnames or ()) != COLS:
                raise Halt(f'Unexpected submission journal schema: {journal}')
            for r in reader:
                kind = r['kind']
                if kind not in KINDS: raise Halt(f'Unexpected journal kind {kind}')
                job=r['job_id']
                if not re.fullmatch(r'\d+',job): raise Halt(f'Invalid Slurm job ID in {journal}: {job}')
                try:
                    offset=int(r['offset']); ids=[int(x) for x in r['global_ids'].split(',')]
                except ValueError as exc: raise Halt(f'Invalid journal row: {exc}')
                if len(ids)!=len(set(ids)) or any(not 0<=sid<4000 or not offset<=sid<offset+200 for sid in ids):
                    raise Halt(f'Invalid IDs in {journal}: {r}')
                when = r['time_utc']
                combined.append((when,priority,kind,offset,job,ids,journal==RETRIES))
    for when,priority,kind,offset,job,ids,is_retry in sorted(combined):
        for sid in ids:
            records[kind][sid]={'job':job, 'task':sid-offset, 'when':when}
            if is_retry: retry_counts[kind][sid]=retry_counts[kind].get(sid,0)+1
    return records,retry_counts

def sacct_tasks(jobs):
    """Only explicit terminal array TASK records authorize retries."""
    cache={}
    if not jobs:return cache
    unique=sorted(set(jobs),key=int)
    for idx in range(0,len(unique),50):
        chunk=unique[idx:idx+50]
        raw=call(['sacct','-X','-n','-P','-j',','.join(chunk),
                  '--format=JobIDRaw,State%32'], timeout=90)
        for line in raw.splitlines():
            fields=line.split('|')
            if len(fields)<2:continue
            m=re.fullmatch(r'(\d+)_(\d+)',fields[0].strip())
            if not m:continue
            state=fields[1].strip().split()[0].split('+')[0]
            cache[(m.group(1),int(m.group(2)))]=state
    return cache

def classify(done, records, retry_counts, accounting):
    ret = {}
    for kind in KINDS:
        ready=[]; retry=[]; blocked=[]; exhausted=[]
        for sid in range(4000):
            if sid in done[kind]: continue
            if kind=='score' and not (sid in done['oracle'] and sid in done['benchmark'] and sid in done['continuation']):
                continue
            row=records[kind].get(sid)
            if row is None:
                ready.append(sid)
                continue
            if retry_counts[kind].get(sid,0)>=MAX_RETRIES_V13:
                exhausted.append(sid)
                continue
            state=accounting.get((row['job'],row['task']))
            if state in TERMINAL:
                retry.append(sid)
            else:
                blocked.append((sid,row['job'],row['task'],state or 'UNKNOWN'))
        ret[kind] = dict(ready=ready,retry=retry,blocked=blocked,exhausted=exhausted)
    return ret

def choose(groups):
    # Score existing benchmark data first so Monday's statistics are meaningful.
    # Complete oracle next; benchmark and score then alternate naturally.
    for kind,which in [
        ('score','retry'),('score','ready'),
        ('oracle','retry'),('oracle','ready'),
        ('benchmark','retry'),('benchmark','ready')]:
        if groups[kind][which]:
            ids=groups[kind][which]
            offset=(ids[0]//200)*200
            return kind,which,[sid for sid in ids if offset<=sid<offset+200][:50],offset
    return None

def parse_submission(output):
    m=re.search(r'^SUBMITTED:\s*(\d+)\b',output,re.M)
    if not m: raise Halt('V12 submission did not return a job ID: '+output[-1500:])
    return m.group(1)

def submit_regular(kind, ids):
    env=os.environ.copy();env['C31_PROGRESSIVE_APPROVE']='YES'
    out=call([sys.executable,'-B',str(V12.relative_to(ROOT)), '--kind',kind,'--submit'],env=env,timeout=300)
    job=parse_submission(out)
    # Read the actual V12 journal and confirm the submitted array is exactly ours.
    rows=[]
    v12journal=JOURNALS[2]
    with v12journal.open(newline='') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    if not rows or rows[-1]['job_id']!=job or rows[-1]['kind']!=kind:
        raise Halt(f'V12 journal does not match submitted job {job}; inspect before continuation')
    submitted=[int(x) for x in rows[-1]['global_ids'].split(',')]
    if submitted != ids:
        raise Halt(f'V12 submitted different IDs {submitted} (expected {ids})')
    return job

def submit_retry(kind, ids, offset, records, accounting):
    if len(ids)>50 or not ids:raise Halt('Invalid retry batch length')
    # Fail closed if missing, held, running or unknown in Slurm accounting.
    for sid in ids:
        prior=records[kind].get(sid)
        if prior is None or accounting.get((prior['job'],prior['task'])) not in TERMINAL:
            raise Halt(f'Cannot safely retry sample {sid}; prior Slurm task not verified terminal')
    # No concurrent writer; this script also runs only once per controller chain.
    for lock in (
        V9/'slurm_ids/C31_PROGRESSIVE_V10_SUBMITTING.lock',
        V9/'slurm_ids/C31_PROGRESSIVE_V11_SUBMITTING.lock',
        V9/'slurm_ids/C31_PROGRESSIVE_V12_COMPACT_SUBMITTING.lock',
    ):
        if lock.exists():raise Halt('Existing incomplete V10/V11/V12 submission lock: '+str(lock))
    preflight=ROOT/'code/scripts/analysis/c31_indep4000_common_v9.py'
    call([sys.executable,'-B',str(preflight.relative_to(ROOT))],timeout=180)
    latest=count_existing()
    if any(sid in latest[kind] for sid in ids): raise Halt('Retry points became complete')
    cmd=['sbatch','--parsable',f'--array={compress([sid-offset for sid in ids])}%2',
         '--job-name=C31Q12_'+{'oracle':'o','benchmark':'b','score':'s'}[kind],
         f'--export=ALL,WORK={os.environ["WORK"]},C31_JOB_KIND={kind},C31_OFFSET={offset}',
         str(TASK.relative_to(ROOT))]
    reply=call(cmd,timeout=90)
    job=reply.split(';')[0].strip()
    if not re.fullmatch(r'\d+',job): raise Halt('Unexpected sbatch response for retry: '+reply)
    first=not RETRIES.exists()
    with RETRIES.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=COLS,delimiter='\t')
        if first:writer.writeheader()
        writer.writerow(dict(time_utc=now().astimezone(ZoneInfo('UTC')).isoformat(),
                             kind=kind,offset=offset,global_ids=','.join(map(str,ids)),job_id=job))
        f.flush();os.fsync(f.fileno())
    return job

def compress(ids):
    xs=sorted(set(ids));groups=[]
    if not xs:raise Halt('Empty array')
    a=b=xs[0]
    for x in xs[1:]:
        if x!=b+1:
            groups.append(str(a) if a==b else f'{a}-{b}')
            a=x
        b=x
    groups.append(str(a) if a==b else f'{a}-{b}')
    return ','.join(groups)

def submit_controller(dependency=None, delay_minutes=None):
    cmd=['sbatch','--parsable',f'--chdir={ROOT}',
         f'--export=ALL,WORK={ROOT.parent}',
         '--job-name=P3WCTRL',
         f'--output={COMPACT/"C31_WEEKEND_AUTOPILOT_V13.out"}',
         f'--error={COMPACT/"C31_WEEKEND_AUTOPILOT_V13.err"}',
         '--open-mode=append']
    if dependency:cmd.append('--dependency=afterany:'+str(dependency))
    if delay_minutes:cmd.append(f'--begin=now+{delay_minutes}minutes')
    cmd.append(str(CONTROLLER.relative_to(ROOT)))
    last_error = None
    for attempt in range(3):
        try:
            reply=call(cmd,timeout=90)
            job=reply.split(';')[0].strip()
            if not re.fullmatch(r'\d+',job):raise Halt('Invalid controller job ID: '+reply)
            return job
        except Halt as exc:
            last_error = str(exc)
            if attempt < 2: time.sleep(4)
    raise Halt('Controller submission failed after three attempts: '+str(last_error))

def deadline_next_monday():
    today=now()
    days=(7-today.weekday())%7
    candidate=(today+timedelta(days=days)).replace(hour=8,minute=0,second=0,microsecond=0)
    if candidate<=today:candidate+=timedelta(days=7)
    return candidate.isoformat()

def require_files():
    for f in (DBFILE,TASK,CONTROLLER,V12):
        if not f.is_file():raise Halt('Required V12/SQLite input missing: '+str(f))
    if Path.cwd().resolve()!=ROOT.resolve():
        raise Halt(f'Run from {ROOT}')
    if os.environ.get('WORK','')!=str(ROOT.parent):
        raise Halt('WORK must point to '+str(ROOT.parent))

def begin(resume=False):
    with exclusive():
        require_files()
        c31=c31_in_queue(queue())
        controllers=[x for x in queue() if x[1]=='P3WCTRL']
        if controllers:raise Halt('An autopilot controller is already in Slurm')
        if len(c31)>1:raise Halt('Multiple C31 arrays active; stop and inspect: '+str(list(c31)))
        if c31 and any(not v[0][1].startswith('C31Q12_') for v in c31.values()):
            raise Halt('Existing C31 job is not V12; cannot auto-attach')
        if c31 and any('Held' in row[3] or 'held' in row[3] for group in c31.values() for row in group):
            raise Halt('Existing C31 array is held in Slurm; release/diagnose it before starting automation')
        if resume:
            st=state_read()
            if st['status'] not in ('HALTED','BLOCKED','START_FAILED'):
                raise Halt('Cannot resume state '+st['status'])
            if now()>=datetime.fromisoformat(st['deadline']):raise Halt('Original deadline elapsed')
        else:
            if STATE.exists(): raise Halt('Autopilot state exists; use --status or --resume, never double-start')
            st=dict(version=13,started=iso(),deadline=deadline_next_monday(),
                    status='STARTING',controller_submissions=0,array_submissions=0,
                    last_array=None,last_controller=None,last_error=None)
            state_write(st)
        dependency=next(iter(c31)) if c31 else None
        try:
            controller=submit_controller(dependency=dependency)
        except Halt:
            st['status']='START_FAILED';state_write(st)
            raise
        st.update(status='RUNNING',last_controller=controller,controller_submissions=st['controller_submissions']+1)
        state_write(st)
        log(f'STARTED controller={controller} dependency={dependency or "none"} deadline={st["deadline"]}')
        print('Inspect: python -B code/scripts/analysis/c31_weekend_autopilot_v13.py --status')

def step():
    with exclusive():
        st=state_read()
        if st['status'] not in ('RUNNING','STARTING'):
            log(f'Controller exits: state={st["status"]}')
            return
        if now()>=datetime.fromisoformat(st['deadline']):
            st['status']='DEADLINE';state_write(st)
            log('DEADLINE REACHED: no further task arrays submitted')
            return
        require_files()
        active=c31_in_queue(queue())
        if active:
            if len(active)==1:
                parent=next(iter(active))
                cont=submit_controller(dependency=parent)
                st.update(last_controller=cont,controller_submissions=st['controller_submissions']+1)
                state_write(st)
                log(f'C31 array {parent} still active; rescheduled controller {cont} afterany')
                return
            raise Halt('Multiple C31 arrays active; refusing duplicate jobs')
        done=count_existing()
        journals,attempts=read_journals()
        missing_jobs={row['job'] for k in KINDS for sid,row in journals[k].items() if sid not in done[k]}
        accounting=sacct_tasks(missing_jobs)
        groups=classify(done,journals,attempts,accounting)
        log('DB counts '+str({k:len(done[k]) for k in done})+
            '; outstanding '+str({k:{a:len(v) for a,v in groups[k].items()} for k in KINDS}))
        picked=choose(groups)
        if not picked:
            if all(len(done[k])==4000 for k in KINDS):
                st['status']='COMPLETE';state_write(st)
                log('COMPLETE: all 4000 oracle, 4000 benchmark and 4000 score records present')
            else:
                st['status']='BLOCKED';state_write(st)
                log('BLOCKED: no safe jobs left; inspect outstanding counts in log (no duplicate submission)')
            return
        kind,mode,ids,offset=picked
        if mode=='ready':
            job=submit_regular(kind,ids)
        else:
            job=submit_retry(kind,ids,offset,journals,accounting)
        st['array_submissions']+=1
        st['last_array']=job
        state_write(st)
        log(f'ARRAY SUBMITTED job={job} kind={kind} mode={mode} n={len(ids)} sample_range={ids[0]}..{ids[-1]} max_parallel=2')
        # Controller is queued only after task array terminates, even if some tasks fail.
        controller=submit_controller(dependency=job)
        st['last_controller']=controller
        st['controller_submissions']+=1
        state_write(st)
        log(f'NEXT CONTROLLER {controller} scheduled afterany:{job}')

def status():
    if STATE.exists():
        st=state_read()
        print('AUTOPILOT STATUS: '+st['status'])
        print('DEADLINE: '+st['deadline'])
        print('LAST ARRAY: '+str(st['last_array']))
        print('NEXT CONTROLLER: '+str(st['last_controller']))
        print('ARRAY BATCHES SUBMITTED: '+str(st['array_submissions']))
        if st.get('last_error'):print('LAST ERROR: '+st['last_error'])
    else:print('AUTOPILOT: NOT STARTED')
    if DBFILE.is_file():
        print('SQLITE RECORD COUNTS: '+str({k:len(v) for k,v in count_existing().items()}))
    print('C31 QUEUE:')
    for taskid,name,s,reason in queue():
        if name.startswith('C31') or name=='P3WCTRL':
            print(' ',taskid,name,s,reason)
    print('LOG: '+str(EVENTS))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    opts=parser.add_mutually_exclusive_group(required=True)
    opts.add_argument('--start',action='store_true')
    opts.add_argument('--resume',action='store_true')
    opts.add_argument('--step',action='store_true')
    opts.add_argument('--status',action='store_true')
    opts.add_argument('--stop',action='store_true')
    args=parser.parse_args()
    try:
        if args.start:begin()
        elif args.resume:begin(resume=True)
        elif args.step:
            try:step()
            except Exception as ex:
                st=state_read()
                st['status']='HALTED';st['last_error']=str(ex);state_write(st)
                log('HALTED: '+str(ex))
                return 2
        elif args.status:status()
        elif args.stop:
            with exclusive():
                st=state_read();st['status']='STOP_REQUESTED';state_write(st)
                log('STOP REQUESTED: new arrays not submitted; current Slurm array is not cancelled')
    except (Halt,RuntimeError,OSError,ValueError) as ex:
        print('STOP:',ex,file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':raise SystemExit(main())
