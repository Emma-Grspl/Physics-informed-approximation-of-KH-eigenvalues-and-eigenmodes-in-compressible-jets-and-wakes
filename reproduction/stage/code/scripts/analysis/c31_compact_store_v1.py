"""C31 compact V1: lossless single SQLite database on WORK.

All operations are atomic; scalar JSON bytes and compressed NPZ bytes are kept.
No WAL or multi-writer transaction: short exclusive file lock serializes writers
on the shared filesystem. Original V9/V11 files are not edited.
"""
from __future__ import annotations
import contextlib, fcntl, hashlib, json, os, sqlite3, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/analysis/C31_independent4000_COMPACT_v1'
DB=BASE/'c31_results.sqlite'
LOCK=BASE/'c31_results.lock'
SCHEMA="""
CREATE TABLE IF NOT EXISTS reports (
    kind TEXT NOT NULL CHECK(kind IN ('oracle','benchmark','continuation','score')),
    sample_id INTEGER NOT NULL CHECK(sample_id>=0 AND sample_id<4000),
    branch TEXT NOT NULL CHECK(branch IN ('A','B')),
    report BLOB NOT NULL,
    mode BLOB,
    report_sha256 TEXT NOT NULL,
    mode_sha256 TEXT,
    report_name TEXT NOT NULL,
    mode_name TEXT,
    PRIMARY KEY(kind,sample_id)
);
"""

def filenames(kind, sample_id, branch):
    stem=f'{sample_id:04d}_{branch}'
    mapping={
        'oracle':(f'oracle/pointwise/C31V9_REF_{stem}.json',f'oracle/modes/C31V9_REF_{stem}.npz'),
        'benchmark':(f'benchmark/pointwise/C31V9_{stem}.json',f'benchmark/modes/C31V9_{stem}_PINN.npz'),
        'continuation':(f'continuation/pointwise/C31V9_CONT_{stem}.json',None),
        'score':(f'scores/C31V9_SCORE_{stem}.json',None)
    }
    return mapping[kind]

def sha(x): return hashlib.sha256(x).hexdigest() if x is not None else None

@contextlib.contextmanager
def connection(write=False):
    if not write and not DB.is_file():
        raise RuntimeError(f'C31 compact database missing: {DB}; run migration first')
    if write:
        BASE.mkdir(parents=True,exist_ok=True)
        # A single lock across all array tasks is deliberately preferred to WAL on Lustre.
        fd=os.open(LOCK,os.O_CREAT|os.O_RDWR,0o660)
        fcntl.flock(fd,fcntl.LOCK_EX)
    else:fd=None
    conn=None
    try:
        conn=sqlite3.connect(str(DB),timeout=120)
        conn.execute('PRAGMA busy_timeout=120000')
        if write:
            conn.execute('PRAGMA journal_mode=DELETE')
            conn.execute('PRAGMA synchronous=FULL')
            conn.executescript(SCHEMA)
        yield conn
    finally:
        if conn is not None:conn.close()
        if fd is not None:
            fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)

def put_raw(kind, sid, branch, report_bytes, mode_bytes=None):
    if isinstance(report_bytes,str):report_bytes=report_bytes.encode('utf-8')
    doc=json.loads(report_bytes)
    if doc.get('sample_id')!=sid or doc.get('branch')!=branch:
        raise ValueError(f'Point identity mismatch: {kind}:{sid}:{branch}')
    if branch!=('A' if sid<2000 else 'B'):
        raise ValueError(f'Branch mismatch {sid} {branch}')
    if kind=='oracle' and (doc.get('status')=='REPEATED_NUMERICALLY_VERIFIED')!=(mode_bytes is not None):
        raise ValueError(f'Oracle mode/status mismatch {sid}')
    if kind=='benchmark' and mode_bytes is None:
        raise ValueError(f'Benchmark missing PINN mode {sid}')
    if kind in ('score','continuation') and mode_bytes is not None:
        raise ValueError(f'Unexpected mode for {kind} {sid}')
    rp,mp=filenames(kind,sid,branch)
    expected=(sha(report_bytes),sha(mode_bytes))
    with connection(write=True) as con:
        current=con.execute('SELECT report_sha256,mode_sha256 FROM reports WHERE kind=? AND sample_id=?',(kind,sid)).fetchone()
        if current is not None:
            if tuple(current)!=expected:
                raise ValueError(f'Different result already stored: {kind}/{sid}, refusing overwrite')
            return False
        con.execute('BEGIN IMMEDIATE')
        con.execute('INSERT INTO reports(kind,sample_id,branch,report,mode,report_sha256,mode_sha256,report_name,mode_name) VALUES (?,?,?,?,?,?,?,?,?)',
          (kind,sid,branch,report_bytes,mode_bytes,*expected,rp,mp if mode_bytes is not None else None))
        con.commit()
    return True

def put(kind,doc,mode_bytes=None):
    return put_raw(kind,int(doc['sample_id']),str(doc['branch']),
      (json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=True)+'\n').encode('utf-8'),mode_bytes)

def has(kind,sid):
    with connection() as con:
        return con.execute('SELECT 1 FROM reports WHERE kind=? AND sample_id=?',(kind,int(sid))).fetchone() is not None

def ids(kind):
    with connection() as con:
        return {row[0] for row in con.execute('SELECT sample_id FROM reports WHERE kind=?',(kind,))}

def get(kind,sid):
    with connection() as con:
        row=con.execute('SELECT report FROM reports WHERE kind=? AND sample_id=?',(kind,int(sid))).fetchone()
    if row is None:raise FileNotFoundError(f'No {kind} report for {sid}')
    return json.loads(row[0])

def get_mode(kind,sid):
    with connection() as con:
        row=con.execute('SELECT mode FROM reports WHERE kind=? AND sample_id=?',(kind,int(sid))).fetchone()
    if row is None or row[0] is None:raise FileNotFoundError(f'No {kind} mode for {sid}')
    return row[0]

def all_reports(kind):
    with connection() as con:
        return {sid:json.loads(doc) for sid,doc in con.execute('SELECT sample_id,report FROM reports WHERE kind=?',(kind,))}

def counts():
    with connection() as con:
        return {kind:n for kind,n in con.execute('SELECT kind,COUNT(*) FROM reports GROUP BY kind')}
