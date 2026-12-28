#!/usr/bin/env python3
"""Migrate and compact C31 V9 on WORK, only when no C31 Slurm jobs exist.

Source JSON and mode NPZ bytes retained in SQLite, SHA-256 checked before unlink.
Old Slurm stdout/stderr archived on WORK in one verified gzip TAR. No STORE.
Re-runnable after interruption. Frozen V9 and V11 scripts not changed.
"""
import argparse, hashlib, io, json, os, re, sqlite3, subprocess, sys, tarfile, shutil
from pathlib import Path
import c31_compact_store_v1 as db

ROOT=db.ROOT
SOURCE=ROOT/'results/analysis/C31_independent4000_v9'
DEST=db.BASE
KIND_DIRS={
 'oracle':'oracle/pointwise', 'benchmark':'benchmark/pointwise',
 'continuation':'continuation/pointwise','score':'scores',
}
PATTERNS={
 'oracle':re.compile(r'C31V9_REF_(\d{4})_([AB])\.json'),
 'benchmark':re.compile(r'C31V9_(\d{4})_([AB])\.json'),
 'continuation':re.compile(r'C31V9_CONT_(\d{4})_([AB])\.json'),
 'score':re.compile(r'C31V9_SCORE_(\d{4})_([AB])\.json'),
}

def stop(msg):raise RuntimeError('STOP: '+msg)

def check_jobs():
    p=subprocess.run(['squeue','-r','-h','-u',os.environ['USER'],'-o','%j'],capture_output=True,text=True)
    if p.returncode: stop('Cannot check Slurm: '+p.stderr.strip())
    active=[x for x in p.stdout.splitlines() if x.strip().startswith('C31')]
    if active:stop('C31 jobs still active or queued: '+str(active[:10]))

def collect():
    rows=[];used_modes=set();all_modes=set()
    for kind,rel in KIND_DIRS.items():
        dr=SOURCE/rel
        if not dr.is_dir():stop(f'Missing input directory: {dr}')
        for path in sorted(dr.iterdir()):
            if path.is_dir() or path.is_symlink():stop(f'Unexpected entry: {path}')
            m=PATTERNS[kind].fullmatch(path.name)
            if not m: stop(f'Unrecognized report: {path}')
            sid=int(m.group(1));branch=m.group(2)
            rp,mp=db.filenames(kind,sid,branch)
            if SOURCE/rp!=path:stop('Report path mismatch: '+str(path))
            raw=path.read_bytes();doc=json.loads(raw)
            need_mode=(kind=='benchmark' or (kind=='oracle' and doc.get('status')=='REPEATED_NUMERICALLY_VERIFIED'))
            mode_path=SOURCE/mp if mp else None
            if need_mode and not mode_path.is_file():
                stop(f'Verified {kind} {sid} is missing required NPZ {mode_path}; no cleanup')
            mode_raw=mode_path.read_bytes() if need_mode else None
            if need_mode:
                used_modes.add(mode_path)
                import numpy as np
                with np.load(io.BytesIO(mode_raw),allow_pickle=False) as z:
                    if set(z.files)!={'y','p_real','p_imag'} or any(z[x].shape!=(376,) for x in z.files):
                        stop(f'Unexpected mode arrays: {mode_path}')
            rows.append((kind,sid,branch,raw,mode_raw,path,mode_path if need_mode else None))
    for folder in (SOURCE/'oracle/modes',SOURCE/'benchmark/modes'):
        if not folder.is_dir():stop('Missing mode directory '+str(folder))
        for p in folder.iterdir():
            if not p.is_file() or p.is_symlink() or p.suffix!='.npz':stop('Unexpected mode entry '+str(p))
            all_modes.add(p)
    if all_modes!=used_modes:
        stop(f'Orphan/mismatched NPZ: {len(all_modes-used_modes)}; e.g. {[str(x) for x in list(all_modes-used_modes)[:5]]}')
    if len(rows)!=len({(r[0],r[1]) for r in rows}):stop('Duplicate report identities')
    return rows

def import_rows(rows):
    with db.connection(write=True) as con:
        existing={ (a,b):(c,d) for a,b,c,d in con.execute('SELECT kind,sample_id,report_sha256,mode_sha256 FROM reports') }
        expected={(k,s):(db.sha(raw),db.sha(mode)) for k,s,br,raw,mode,rp,mp in rows}
        for key,shas in existing.items():
            if key in expected and shas!=expected[key]:stop('Existing database disagrees: '+str(key))
        new=0
        con.execute('BEGIN IMMEDIATE')
        for kind,sid,br,raw,mode,path,mfile in rows:
            if (kind,sid) in existing:continue
            rname,mname=db.filenames(kind,sid,br)
            con.execute('INSERT INTO reports (kind,sample_id,branch,report,mode,report_sha256,mode_sha256,report_name,mode_name) VALUES (?,?,?,?,?,?,?,?,?)',
                        (kind,sid,br,raw,mode,db.sha(raw),db.sha(mode),rname,mname if mode is not None else None))
            new+=1
        con.commit()
        print(f'Imported: {new} reports; existing: {len(existing)}',flush=True)
        assert con.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        for kind,sid,br,raw,mode,path,mfile in rows:
            row=con.execute('SELECT report,mode FROM reports WHERE kind=? AND sample_id=?',(kind,sid)).fetchone()
            if row is None or row[0]!=raw or row[1]!=mode:
                stop(f'Byte-for-byte mismatch for {kind}/{sid}')
    print('All original reports and modes stored and verified byte-for-byte.',flush=True)

def logs_to_tar():
    logs=SOURCE/'slurm_logs'
    DEST.mkdir(parents=True,exist_ok=True)
    archive=DEST/'C31_legacy_slurm_logs_v1.tar.gz'
    paths=sorted(p for p in logs.iterdir() if p.is_file() and not p.is_symlink())
    if any(p.is_symlink() or p.is_dir() for p in logs.iterdir()):stop('Unexpected slurm log entry')
    if not paths:
        print('Old slurm log directory already empty.',flush=True)
        return []
    if not archive.exists():
        temp=archive.with_suffix('.partial')
        if temp.exists():stop('Partial old log archive exists: '+str(temp))
        with tarfile.open(temp,'w:gz') as tar:
            for p in paths:tar.add(p,arcname='slurm_logs/'+p.name,recursive=False)
        os.replace(temp,archive)
    with tarfile.open(archive,'r:gz') as tar:
        mapping={m.name:m for m in tar.getmembers()}
        if any(not m.isfile() for m in mapping.values()):stop('Unexpected tar member')
        for p in paths:
            key='slurm_logs/'+p.name
            if key not in mapping:stop('Log missing from archive '+str(p))
            with tar.extractfile(mapping[key]) as fh:
                if fh.read()!=p.read_bytes():stop('Log differs from archive '+str(p))
    print(f'Verified {len(paths)} Slurm logs in {archive}',flush=True)
    return paths

def restore_originals():
    if not db.DB.is_file():stop('Database unavailable')
    written=0
    with db.connection() as con:
        for name,raw in con.execute('SELECT report_name,report FROM reports'):
            p=SOURCE/name
            if p.exists():
                if p.read_bytes()!=raw:stop('Conflicting existing report: '+str(p))
            else:
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as fh:fh.write(raw)
                written+=1
        for name,raw in con.execute('SELECT mode_name,mode FROM reports WHERE mode IS NOT NULL'):
            p=SOURCE/name
            if p.exists():
                if p.read_bytes()!=raw:stop('Conflicting existing mode: '+str(p))
            else:
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as fh:fh.write(raw)
                written+=1
    archive=DEST/'C31_legacy_slurm_logs_v1.tar.gz'
    if archive.exists():
        import tarfile
        with tarfile.open(archive,'r:gz') as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.startswith('slurm_logs/') or '..' in Path(member.name).parts:
                    stop('Invalid log member in archive')
                path=SOURCE/member.name
                content=tf.extractfile(member).read()
                path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists():
                    if path.read_bytes()!=content:stop('Conflicting existing log '+str(path))
                else:
                    with path.open('xb') as fh:fh.write(content)
                    written+=1
    print('RESTORED individual originals:',written,'files; database unchanged')

def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--migrate-and-compact',action='store_true')
    group.add_argument('--restore-originals',action='store_true')
    args=ap.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve():stop('Run inside $WORK/Part_III')
    check_jobs()
    if args.restore_originals:
        restore_originals()
        return
    rows=collect()
    from collections import Counter
    print('Existing scientific files:',len(rows)+sum(m is not None for *_,m in rows),flush=True)
    print('Reports:',dict(Counter(r[0] for r in rows)),flush=True)
    import_rows(rows)
    # One additional inode provides a readable fallback if the live DB is later damaged.
    backup=DEST/'c31_results_at_migration.sqlite'
    if not backup.exists():
        temp=DEST/'c31_results_at_migration.sqlite.partial'
        if temp.exists():stop('Partial backup exists: '+str(temp))
        with db.connection() as source_con:
            with sqlite3.connect(str(temp)) as backup_con:
                source_con.backup(backup_con)
                if backup_con.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
                    stop('Backup integrity check failed')
        os.replace(temp,backup)
    logs=logs_to_tar()
    (DEST/'slurm_logs').mkdir(exist_ok=True)
    check_jobs()
    # Re-read all originals and verify against DB immediately before removal.
    with db.connection() as con:
        for kind,sid,br,raw,mode,path,mfile in rows:
            actual=con.execute('SELECT report_sha256,mode_sha256 FROM reports WHERE kind=? AND sample_id=?',(kind,sid)).fetchone()
            if actual!=(db.sha(path.read_bytes()),db.sha(mfile.read_bytes()) if mfile else None):
                stop('Source modified before cleanup: '+str(path))
    for kind,sid,br,raw,mode,path,mfile in rows:
        if mfile:mfile.unlink()
        path.unlink()
    for p in logs:p.unlink()
    print('SUCCESS: compact database:',db.DB,flush=True)
    print('Scientific original files removed from WORK (all bytes kept in DB):',len(rows)+sum(r[6] is not None for r in rows),flush=True)
    print('Old Slurm logs compacted:',len(logs),flush=True)
    print('DB counts:',db.counts(),flush=True)
    print('Frozen scripts, geometry, journals and checkpoints unchanged.',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('MIGRATION STOPPED:',e,file=sys.stderr,flush=True)
        sys.exit(2)
