#!/usr/bin/env python3
"""Read-only diagnostic or guarded repair of ONE failed C31 V9 oracle-array task.

Never edits V9 scripts/results/checkpoints, never changes numerical acceptance,
and never submits a new full array. Run --diagnose first, then --repair once.
"""
from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = Path('results/analysis/C31_independent4000_v9')
ORIGINAL_TASK = Path('code/scripts/hpc/C31_INDEP4000_TASK_V9.slurm')
SMOKE_IDS = {0, 500, 1000, 1500, 2000, 2500, 3000, 3500}
FAILED_STATES = ('FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'CANCELLED', 'PREEMPTED', 'BOOT_FAIL')

class Blocked(RuntimeError):
    pass

def cmd(*args: str, check: bool = True) -> str:
    p = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and p.returncode != 0:
        raise Blocked(f"{' '.join(args)} failed rc={p.returncode}: {p.stderr.strip()}")
    return p.stdout

def read_ids() -> list[tuple[int,int]]:
    f=BASE/'slurm_ids/oracle_full.tsv'
    if not f.is_file():
        raise Blocked(f'Missing {f}')
    with f.open(newline='') as h:
        rows=list(csv.DictReader(h,delimiter='\t'))
    if len(rows)!=20 or [int(x['offset']) for x in rows]!=list(range(0,4000,200)):
        raise Blocked('Expected 20 ordered V9 oracle chunks at offsets 0,200,...,3800')
    pairs=[(int(x['offset']),int(x['job_id'])) for x in rows]
    if len({j for _,j in pairs})!=20:
        raise Blocked('Duplicate oracle chunk job IDs')
    return pairs

def pending_reason(jobid: int) -> str:
    """Return active queue entries; retired jobs are handled by sacct later.

    Slurm's `squeue -j <old job>` can exit 1 with `Invalid job id
    specified` after the completed job has left the active controller.
    That is normal for historical chunks, NOT a reason to block diagnosis.
    All other squeue errors remain fatal (e.g., controller unavailable).
    """
    args = ('squeue', '-h', '-j', str(jobid), '-o', '%T|%r')
    p = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode == 0:
        return p.stdout
    if p.returncode == 1 and 'invalid job id specified' in p.stderr.lower():
        return ''
    raise Blocked(f"{' '.join(args)} failed rc={p.returncode}: {p.stderr.strip()}")

def parse_sacct(output: str, jobid: int) -> dict[int,tuple[str,str]]:
    tasks={}
    for line in output.splitlines():
        fields=line.strip().split('|')
        if len(fields)<3:continue
        m=re.fullmatch(rf'{jobid}_([0-9]+)',fields[0])
        if m:
            idx=int(m.group(1))
            if idx in tasks:
                raise Blocked(f'Duplicate sacct entry for {jobid}_{idx}')
            tasks[idx]=(fields[1].strip(),fields[2].strip())
    return tasks

def select_failure() -> dict:
    pairs=read_ids()
    blocked=[]
    for i in range(1,len(pairs)):
        text=pending_reason(pairs[i][1])
        if 'DependencyNeverSatisfied' in text:
            blocked.append(i)
    if not blocked:
        raise Blocked('No DependencyNeverSatisfied on V9 oracle-full jobs. No repair needed.')
    i=blocked[0]
    offset,previous=pairs[i-1]
    next_offset,next_job=pairs[i]
    if next_offset != offset+200:
        raise Blocked('Unexpected chunk order')
    if pending_reason(previous).strip():
        raise Blocked(f'Previous chunk {previous} still exists in queue; do not repair yet')
    raw=cmd('sacct','-X','-n','-P','-j',str(previous),
            '--format=JobID,State,ExitCode')
    tasks=parse_sacct(raw,previous)
    expected={k for k in range(200) if offset+k not in SMOKE_IDS}
    if set(tasks)!=expected:
        absent=sorted(expected-set(tasks))
        extra=sorted(set(tasks)-expected)
        raise Blocked(f'Incomplete Slurm accounting for {previous}: {len(tasks)}/{len(expected)}, absent={absent[:10]}, extra={extra[:10]}')
    failed=[(idx,state,code) for idx,(state,code) in tasks.items()
            if not state.startswith('COMPLETED')]
    if len(failed)!=1:
        raise Blocked(f'Expected one failed task in {previous}; found {failed[:12]}')
    idx,state,exitcode=failed[0]
    if not state.startswith(FAILED_STATES):
        raise Blocked(f'Unexpected failed task state: {state}')
    point=offset+idx
    branch='A' if point<2000 else 'B'
    path=BASE/'oracle/pointwise'
    missing=[k for k in range(offset,offset+200)
             if not (path/f'C31V9_REF_{k:04d}_{"A" if k<2000 else "B"}.json').is_file()]
    if missing!=[point]:
        raise Blocked(f'Slurm failure {previous}_{idx} not the sole missing reference: {missing[:12]}')
    outfile=path/f'C31V9_REF_{point:04d}_{branch}.json'
    mode=BASE/'oracle/modes'/f'C31V9_REF_{point:04d}_{branch}.npz'
    if outfile.exists() or mode.exists():
        raise Blocked(f'Partial output present for {point}: {outfile.exists()=}, {mode.exists()=}')
    if not ORIGINAL_TASK.is_file():
        raise Blocked(f'Missing frozen V9 SLURM task script: {ORIGINAL_TASK}')
    target_state=pending_reason(next_job)
    if not any(line.startswith('PENDING|') and 'DependencyNeverSatisfied' in line for line in target_state.splitlines()):
        raise Blocked(f'Downstream {next_job} no longer blocked: {target_state.strip()[:300]}')
    return dict(offset=offset,previous=previous,next_job=next_job,
                local=idx,point=point,branch=branch,slurm_state=state,exitcode=exitcode)

def main():
    ap=argparse.ArgumentParser()
    action=ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--diagnose',action='store_true')
    action.add_argument('--repair',action='store_true')
    args=ap.parse_args()
    try:
        z=select_failure()
        print('C31 V9 SINGLE-POINT ORACLE RECOVERY V2',flush=True)
        for k,v in z.items():print(f'  {k}: {v}',flush=True)
        idfile=BASE/'slurm_ids'/f'oracle_repair_{z["point"]:04d}_guarded_v2.tsv'
        lock=BASE/'slurm_ids'/f'oracle_repair_{z["point"]:04d}_guarded_v2.lock'
        if idfile.exists() or lock.exists():
            raise Blocked(f'Repair already recorded/in progress: {idfile} or {lock}. Never resubmit blindly.')
        # Also detect recoveries previously created with older manually versioned scripts.
        for prior in (BASE/'slurm_ids').glob('oracle_repair*.tsv'):
            with prior.open(newline='') as h:
                for item in csv.DictReader(h, delimiter='\t'):
                    if item.get('sample_id') == str(z['point']):
                        raise Blocked(f'Point {z["point"]} already appears in previous recovery {prior}; no duplicate submit')
        if args.diagnose:
            print('DIAGNOSIS PASS: exactly one failed point, no partial outputs, downstream blocked; no jobs changed')
            return 0
        # Exclusive lock survives any interrupted post-sbatch update, preventing duplicate jobs.
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        os.write(fd,f"point={z['point']} original={z['previous']}_{z['local']}\n".encode())
        os.close(fd)
        sbatch=['sbatch','--parsable',f'--array={z["local"]}',
                f'--job-name=C31V9_oR{z["point"]}',
                f'--export=ALL,C31_JOB_KIND=oracle,C31_OFFSET={z["offset"]}',str(ORIGINAL_TASK)]
        try:
            reply=cmd(*sbatch).strip()
            jid=reply.split(';')[0]
            if not re.fullmatch(r'[0-9]+',jid):
                raise Blocked(f'Invalid sbatch response {reply!r}; LOCK retained for manual inspection')
        except Exception:
            # Retain lock even on unusual sbatch errors; user must inspect scheduler before retry.
            raise
        with idfile.open('x') as f:
            f.write('sample_id\tlocal_task\tjob_id\told_chunk\tdownstream_chunk\n')
            f.write(f'{z["point"]}\t{z["local"]}\t{jid}\t{z["previous"]}\t{z["next_job"]}\n')
        print(f'REPAIR SUBMITTED: {jid} (array task {z["local"]}, point {z["point"]})',flush=True)
        print(f'IDFILE: {idfile}',flush=True)
        cmd('scontrol','update',f'JobId={z["next_job"]}',f'Dependency=afterok:{jid}')
        print(f'DEPENDENCY RESTORED: {z["next_job"]} afterok:{jid}',flush=True)
        print('VERIFY:',f'sacct -X -P -j {jid} --format=JobID,State,ExitCode,Elapsed')
        return 0
    except (Blocked,OSError,ValueError) as exc:
        print('STOP:',exc,file=sys.stderr)
        print('Nothing should be resubmitted until the reported condition is reviewed.',file=sys.stderr)
        return 2

if __name__=='__main__':
    sys.exit(main())
