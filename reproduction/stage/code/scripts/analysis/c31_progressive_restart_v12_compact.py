#!/usr/bin/env python3
"""V12 compact progressive scheduling. V9/V11 unchanged. Rows live in WORK SQLite."""
import argparse,csv,os,re,subprocess,sys
from pathlib import Path
from datetime import datetime, timezone
import c31_compact_store_v1 as db
import c31_progressive_restart_v11 as legacy

ROOT=db.ROOT
BASE=ROOT/'results/analysis/C31_independent4000_v9'
LOG=BASE/'slurm_ids/C31_PROGRESSIVE_V12_COMPACT_SUBMISSIONS.tsv'
LOCK=BASE/'slurm_ids/C31_PROGRESSIVE_V12_COMPACT_SUBMITTING.lock'
TASK=ROOT/'code/scripts/hpc/C31_INDEP4000_TASK_COMPACT_V1.slurm'
COLS=legacy.COLS

def existing_records():
    rows=legacy.read_records(legacy.LOG)+legacy.read_records(legacy.LEGACY_LOG)
    if LOG.exists():rows+=legacy.read_records(LOG)
    return rows

def plan(kind):
    done=db.ids(kind)
    prev=legacy.recorded_ids(kind,existing_records())
    continuation=db.ids('continuation') if kind=='score' else set()
    oracle=db.ids('oracle') if kind=='score' else set()
    benchmark=db.ids('benchmark') if kind=='score' else set()
    ready=[];pending=[];not_ready=[]
    for i in range(4000):
        if i in done:continue
        if i in prev:pending.append(i);continue
        if kind=='score' and (i not in continuation or i not in oracle or i not in benchmark):
            not_ready.append(i);continue
        ready.append(i)
    first=ready[0] if ready else None
    offset=first//200*200 if first is not None else None
    selected=[i for i in ready if offset<=i<offset+200][:50] if offset is not None else []
    return dict(done=done,pending=pending,not_ready=not_ready,ready=ready,selected=selected,offset=offset)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',required=True,choices=('oracle','benchmark','score'))
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan',action='store_true')
    group.add_argument('--submit',action='store_true')
    args=ap.parse_args()
    try:
        p=plan(args.kind)
        jobs=legacy.query_queue(os.environ['USER'])
        active=legacy.c31_active(jobs)
        print(f'C31 COMPACT V12 | kind={args.kind} | complete={len(p["done"])}/4000 | eligible={len(p["ready"])}')
        print(f'Previously submitted but not complete: {len(p["pending"])}')
        if args.kind=='score':print(f'Missing score inputs: {len(p["not_ready"])}')
        print(f'Next batch: {len(p["selected"])}; offset={p["offset"]}; IDs={p["selected"]}')
        print(f'C31 active/queued tasks: {len(active)}')
        if not args.submit:return 0
        if os.environ.get('C31_PROGRESSIVE_APPROVE')!='YES':raise legacy.Stop('Set C31_PROGRESSIVE_APPROVE=YES')
        if not p['selected']:raise legacy.Stop('Nothing eligible')
        if active:raise legacy.Stop('C31 jobs remain in queue, cannot submit')
        if LOCK.exists() or legacy.LOCK.exists() or legacy.LEGACY_LOCK.exists():
            raise legacy.Stop('Existing V10/V11/V12 submission lock; inspect before proceeding')
        if not TASK.exists() or not db.DB.is_file():raise legacy.Stop('Missing compact task or DB')
        if not (ROOT/'code/scripts/analysis/c31_indep4000_common_v9.py').exists():raise legacy.Stop('Missing frozen V9 common')
        pre=subprocess.run([sys.executable,'-B','code/scripts/analysis/c31_indep4000_common_v9.py'],cwd=ROOT,capture_output=True,text=True)
        if pre.returncode:raise legacy.Stop('V9 geometry validation failed: '+(pre.stderr or pre.stdout)[-2000:])
        # Confirm no completed samples, including the other submission journals.
        fresh=plan(args.kind)
        if fresh['selected']!=p['selected']:raise legacy.Stop('Candidate list changed; retry')
        if legacy.c31_active(legacy.query_queue(os.environ['USER'])):raise legacy.Stop('Another C31 job appeared')
        LOCK.write_text('PENDING SUBMISSION '+datetime.now(timezone.utc).isoformat()+'\n'+str(p['selected']))
        offset=p['offset']
        array=legacy.compress([i-offset for i in p['selected']])+'%2'
        cmd=['sbatch','--parsable','--array='+array,
          '--job-name=C31Q12_'+{'oracle':'o','benchmark':'b','score':'s'}[args.kind],
          '--export=ALL,C31_JOB_KIND='+args.kind+',C31_OFFSET='+str(offset),str(TASK.relative_to(ROOT))]
        proc=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
        if proc.returncode:raise legacy.Stop('sbatch failed: '+proc.stderr+'; submission lock retained')
        job=proc.stdout.strip().split(';',1)[0]
        if not re.fullmatch(r'\d+',job):raise legacy.Stop('Unexpected sbatch reply: '+proc.stdout+'; lock retained')
        first=not LOG.exists()
        with LOG.open('a',newline='') as fh:
            wr=csv.DictWriter(fh,fieldnames=COLS,delimiter='\t')
            if first:wr.writeheader()
            wr.writerow(dict(time_utc=datetime.now(timezone.utc).isoformat(),kind=args.kind,offset=offset,
                 global_ids=','.join(map(str,p['selected'])),job_id=job))
        LOCK.unlink()
        print(f'SUBMITTED: {job}, {len(p["selected"])} tasks, max 2 parallel; writes direct to {db.DB}')
        print(f'Check: sacct -X -P -j {job} --format=JobID,State,ExitCode,Elapsed')
        print(f'Logs: results/analysis/C31_independent4000_COMPACT_v1/slurm_logs/C31Q12_*_{job}.{{out,err}}')
        return 0
    except (legacy.Stop,RuntimeError,ValueError) as exc:
        print('STOP:',exc,file=sys.stderr)
        return 2

if __name__=='__main__':sys.exit(main())
