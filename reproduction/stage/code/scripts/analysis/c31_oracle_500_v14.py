#!/usr/bin/env python3
"""C31 Oracle V14: one explicitly approved tranche of <=500 samples.

No STORE, no modified frozen code, no mass submission. Slurm dependencies
chain arrays of <=50 tasks with %2 concurrency. Missing oracle records are
rechecked in WORK SQLite before each batch. The next 500-sample tranche must
be started separately by the user.
"""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMPACT = ROOT / 'results/analysis/C31_independent4000_COMPACT_v1'
DB = COMPACT / 'c31_results.sqlite'
TASK = ROOT / 'code/scripts/hpc/C31_INDEP4000_TASK_COMPACT_V1.slurm'
CTL = ROOT / 'code/scripts/hpc/C31_ORACLE_500_V14.slurm'
PREFLIGHT = ROOT / 'code/scripts/analysis/c31_indep4000_common_v9.py'
STATE = COMPACT / 'C31_ORACLE_500_V14_state.json'
LOCK = COMPACT / 'C31_ORACLE_500_V14.lock'
EVENTS = COMPACT / 'C31_ORACLE_500_V14_events.log'
JOURNAL = COMPACT / 'C31_ORACLE_500_V14_submissions.tsv'
MAX_BATCH = 50
MAX_TRANCHE = 500
MAX_ATTEMPTS = 2

class Stop(Exception):
    pass

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def note(msg):
    line = f'[{stamp()}] {msg}'
    print(line, flush=True)
    with EVENTS.open('a') as f:
        f.write(line + '\n')

def run(argv, timeout=180):
    try:
        p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Stop(f'Cannot execute {argv[0]}: {e}')
    if p.returncode:
        raise Stop(f'{argv[0]} failed ({p.returncode}): {(p.stderr or p.stdout)[-1800:]}')
    return p.stdout.strip()

@contextlib.contextmanager
def exclusive():
    COMPACT.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o660)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop('Another V14 controller is running')
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

def load():
    if not STATE.is_file():
        raise Stop('No V14 state; first run --start')
    data = json.loads(STATE.read_text())
    if data.get('version') != 14:
        raise Stop('Unexpected V14 state schema')
    return data

def save(data):
    tmp = STATE.with_suffix('.json.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, STATE)

def ids():
    if not DB.is_file():
        raise Stop('C31 SQLite not found')
    try:
        con = sqlite3.connect(DB.resolve().as_uri() + '?mode=ro', uri=True, timeout=60)
        try:
            data = {int(r[0]) for r in con.execute("SELECT sample_id FROM reports WHERE kind='oracle'")}
        finally:
            con.close()
    except (sqlite3.Error, OSError) as e:
        raise Stop(f'SQLite oracle lookup failed: {e}')
    if any(x < 0 or x >= 4000 for x in data):
        raise Stop('Invalid sample IDs in SQLite')
    return data

def queue():
    raw = run(['squeue','-r','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%R'], timeout=90)
    rows = []
    for line in raw.splitlines():
        parts = line.split('|',3)
        if len(parts) != 4:
            raise Stop('Unexpected Slurm queue response: ' + line)
        jid,name,status,reason = (x.strip() for x in parts)
        if name.startswith('C31') or name in ('P3WCTRL','P3O500'):
            rows.append((jid,name,status,reason))
    return rows

def compress(xs):
    xs=sorted(set(xs))
    if not xs:
        raise Stop('Empty task list')
    result=[];a=b=xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b=x
        else:
            result.append(str(a) if a==b else f'{a}-{b}')
            a=b=x
    result.append(str(a) if a==b else f'{a}-{b}')
    return ','.join(result)

def plan_batch(targets,done,attempts):
    missing = [x for x in targets if x not in done]
    if not missing:
        return [], None, []
    exhausted=[x for x in missing if attempts[x]>=MAX_ATTEMPTS]
    candidates=[x for x in missing if attempts[x]<MAX_ATTEMPTS]
    if not candidates:
        return [],None,exhausted
    first=candidates[0]
    offset=(first//200)*200
    batch=[x for x in candidates if offset <= x < offset+200][:MAX_BATCH]
    return batch,offset,[]

def submit_controller(dependency=None):
    cmd=['sbatch','--parsable',f'--chdir={ROOT}',f'--export=ALL,WORK={ROOT.parent}',
         '--job-name=P3O500',f'--output={COMPACT/"C31_ORACLE_500_V14_controller.out"}',
         f'--error={COMPACT/"C31_ORACLE_500_V14_controller.err"}',
         '--open-mode=append']
    if dependency:
        cmd.append(f'--dependency=afterany:{dependency}')
    cmd.append(str(CTL.relative_to(ROOT)))
    response=run(cmd, timeout=90).split(';')[0].strip()
    if not re.fullmatch(r'\d+', response):
        raise Stop('Cannot parse controller job ID: ' + response)
    return response

def submit_array(batch,offset):
    if not batch or len(batch)>MAX_BATCH or any(not offset<=x<offset+200 for x in batch):
        raise Stop('Invalid batch array')
    cmd=['sbatch','--parsable',f'--array={compress([x-offset for x in batch])}%2',
         '--job-name=C31Q14_o',
         f'--export=ALL,WORK={ROOT.parent},C31_JOB_KIND=oracle,C31_OFFSET={offset}',
         str(TASK.relative_to(ROOT))]
    response=run(cmd,timeout=90).split(';')[0].strip()
    if not re.fullmatch(r'\d+',response):
        raise Stop('Cannot parse task-array ID: ' + response)
    with JOURNAL.open('a') as f:
        f.write(f'{stamp()}\t{response}\t{offset}\t{",".join(map(str,batch))}\n')
        f.flush()
        os.fsync(f.fileno())
    return response

def preflight():
    if Path.cwd().resolve()!=ROOT.resolve():
        raise Stop(f'Please cd {ROOT}')
    if os.environ.get('WORK')!=str(ROOT.parent):
        raise Stop('WORK environment variable incorrect or not exported')
    for path in (DB,TASK,CTL,PREFLIGHT):
        if not path.is_file():
            raise Stop('Missing prerequisite: '+str(path))
    run([sys.executable,'-B',str(PREFLIGHT.relative_to(ROOT))],timeout=180)

def start(resume=False):
    with exclusive():
        preflight()
        active=queue()
        if active:
            raise Stop('Existing C31/controller jobs in Slurm: '+str(active[:8]))
        done=ids()
        if resume:
            state=load()
            if state['status'] not in ('HALTED','STOPPED','START_FAILED'):
                raise Stop('Cannot resume from '+state['status'])
            state['status']='RUNNING'
        else:
            if STATE.is_file():
                prior=load()
                if prior['status']!='COMPLETE':
                    raise Stop('Earlier tranche still '+prior['status']+'; use --status/--resume')
                stage=prior['stage']+1
            else:
                stage=1
            missing=[sid for sid in range(4000) if sid not in done]
            selected=missing[:MAX_TRANCHE]
            if not selected:
                print('COMPLETE: 4000/4000 oracle records, nothing to submit')
                return
            state={'version':14,'stage':stage,'status':'RUNNING','created_utc':stamp(),
                   'targets':selected, 'arrays':[], 'last_array':None,
                   'last_controller':None,'error':None}
        save(state)
        try:
            controller=submit_controller()
        except Stop as ex:
            state['status']='START_FAILED';state['error']=str(ex);save(state)
            raise
        state['last_controller']=controller
        save(state)
        note(f'TRANCHE {state["stage"]} START target={len(state["targets"])} '
             f'ids={state["targets"][0]}..{state["targets"][-1]} '
             f'already_present={sum(x in done for x in state["targets"])} '
             f'controller={controller}')
        print('Follow: python -B code/scripts/analysis/c31_oracle_500_v14.py --status')

def step():
    with exclusive():
        state=load()
        if state['status']!='RUNNING':
            note('Controller exit; state='+state['status'])
            return
        preflight()
        active=queue()
        taskjobs=[row for row in active if row[1].startswith('C31')]
        if taskjobs:
            parents={re.match(r'^\d+',r[0]).group() for r in taskjobs}
            if len(parents)!=1:
                raise Stop('More than one active C31 array: '+str(taskjobs[:8]))
            parent=next(iter(parents))
            if parent != state['last_array']:
                raise Stop('Unexpected C31 array is running: '+parent)
            controller=submit_controller(dependency=parent)
            state['last_controller']=controller;save(state)
            note(f'C31 job {parent} still active: delayed controller {controller}')
            return
        otherctrl=[r for r in active if r[1] in ('P3WCTRL',)]
        if otherctrl:
            raise Stop('Competing V13 controller detected: '+str(otherctrl))
        done=ids()
        attempts=Counter(sid for array in state['arrays'] for sid in array['ids'])
        selected,offset,exhausted=plan_batch(state['targets'],done,attempts)
        if not selected and exhausted:
            state['status']='HALTED';state['error']='Missing after two attempts: '+str(exhausted[:50]);save(state)
            note('HALTED: '+state['error'])
            return
        if not selected:
            state['status']='COMPLETE';save(state)
            note(f'TRANCHE {state["stage"]} COMPLETE all {len(state["targets"])} target reports present; oracle total={len(done)}/4000')
            return
        array=submit_array(selected,offset)
        state['arrays'].append({'job':array,'offset':offset,'ids':selected,'created_utc':stamp()})
        state['last_array']=array;save(state)
        note(f'ARRAY {array} oracle {len(selected)} points ids={selected[0]}..{selected[-1]} max_running=2')
        try:
            nextctl=submit_controller(dependency=array)
        except Stop as ex:
            state['status']='HALTED';state['error']=f'Array {array} submitted but controller failed: {ex}';save(state)
            note('HALTED: '+state['error'])
            return
        state['last_controller']=nextctl;save(state)
        note(f'NEXT CONTROLLER {nextctl} afterany:{array}')

def status():
    if not STATE.exists():
        print('NOT STARTED');return
    state=load();done=ids();targets=state['targets']
    present=sum(x in done for x in targets)
    print(f'TRANCHE: {state["stage"]} | STATUS: {state["status"]}')
    print(f'TARGETS: {len(targets)} | IN SQLITE: {present} | MISSING: {len(targets)-present}')
    print(f'ORACLE GLOBAL: {len(done)}/4000')
    print(f'ARRAYS SUBMITTED: {len(state["arrays"])} | LAST ARRAY: {state["last_array"]}')
    print(f'LAST CONTROLLER: {state["last_controller"]}')
    if state.get('error'):
        print('ERROR:',state['error'])
    print('C31 QUEUE:')
    for item in queue(): print(' ',*item)
    print('LOG:',EVENTS)

def stop():
    with exclusive():
        s=load();s['status']='STOPPED';save(s)
        note('STOP requested: no new arrays; current array not cancelled')

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    for name in ('start','resume','status','step','stop'):
        g.add_argument('--'+name,action='store_true')
    a=ap.parse_args(argv)
    try:
        if a.start:start()
        elif a.resume:start(resume=True)
        elif a.status:status()
        elif a.step:
            try:step()
            except Exception as e:
                with exclusive():
                    state=load()
                    state['status']='HALTED';state['error']=str(e);save(state)
                note('HALTED: '+str(e))
                return 2
        elif a.stop:stop()
    except (Stop,OSError,ValueError,sqlite3.Error) as e:
        print('STOP:',e,file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':
    sys.exit(main())
