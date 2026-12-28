#!/usr/bin/env python3
"""Copy only the audited Part III selection. No execution of scientific code."""
import argparse, csv, hashlib, json, os, re, shutil, stat, subprocess, tempfile
from pathlib import Path, PurePosixPath

REPORT_NAME = 'PARTIII_TARGETED_LINEAGE_V2_20261214_165112'
DEST_NAME = 'Part_III_FINAL_STAGING_V1'
MANIFEST = '_release/RELEASE.sha256'
SUMMARY = '_release/STAGING_SUMMARY.json'

def need(ok, msg):
    if not ok: raise RuntimeError(msg)

def rel(s):
    p=PurePosixPath(s)
    need(bool(s) and not p.is_absolute() and '..' not in p.parts and str(p)==s and s!='.' and '\n' not in s and '\r' not in s and '\\' not in s, 'unsafe relative path: '+s)
    return s

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def regular(base, name):
    p=base/rel(name)
    need(p.resolve(strict=True)==p and p.is_file() and not p.is_symlink(), 'not an independent regular path: '+str(p))
    return p

def hashlist(base, name):
    rows={}
    for line in regular(base,name).read_text().splitlines():
        h, p=line.split('  ',1)
        need(re.fullmatch('[a-f0-9]{64}',h) and rel(p) not in rows,'invalid hash list: '+line)
        rows[p]=h
    need(bool(rows), 'empty hash list: '+name)
    return rows

def verify_hashlist(base, name):
    rows=hashlist(base,name)
    for p,h in rows.items(): need(digest(regular(base,p))==h,'SHA mismatch: '+str(base/p))
    return rows

def readcsv(base,name):
    with regular(base,name).open(newline='') as f:return list(csv.DictReader(f))

def check_targeted(base):
    sealed=verify_hashlist(base,'REPORT.sha256')
    names={'SUMMARY.json','CHECKPOINT_LIVE_SHA.csv','launchers/b_canonical_b42_stage02_v1.py','launchers/b_canonical_pretrain_stage01_v1.py','launchers/c46_b_budget_stage01_v1.py','launchers/c46_b_budget_stage02_b42_v1.py'}
    need(set(sealed)==names,'unexpected targeted report members')
    s=json.loads(regular(base,'SUMMARY.json').read_text())
    need(s['status']=='TARGETED_LINEAGE_PASS' and s['selected_checkpoint_paths_verified']==172 and not s['missing_launchers'] and s['training_updates']==s['new_shooting']==0 and s['deletion_authorized'] is False,'targeted report not validated')
    expected={'validation':'636dfc6cdf94f2c4f1955682c2c64aca26ed4eb7fdb39f3710b6f6372bea620a','spectral_extra':'a3d1d40cf8e551fce203f1ac7365918134a3fba0210f907a646cb522a7c672e3','phys':'308ab0cfbf6be0ca44bd210f99fb6dbeaf603f659c8472b7288d632f0f3d8a72'}
    need(set(s['partition_fingerprints'])==set(expected),'partition names')
    for k,h in expected.items(): need(s['partition_fingerprints'][k]['match'] and s['partition_fingerprints'][k]['sha256']==h,'partition mismatch '+k)
    return sealed

def plan(bundle, work, home):
    b_hash=verify_hashlist(bundle,'BUNDLE.sha256')
    files={}; links={}
    def add(dest,base,src,h,size=None):
        rel(dest);rel(src);need(re.fullmatch('[0-9a-f]{64}',h) and dest not in files,'invalid or duplicate plan path: '+dest)
        p=regular(base,src); n=p.stat().st_size
        need(size is None or size==n,'source size mismatch: '+str(p))
        files[dest]=(p,h,n)
    rows=readcsv(bundle,'COPY_PLAN.csv');need(len(rows)==14001,'unexpected WORK selection count')
    for r in rows:add(r['path'],work,r['path'],r['sha256'],int(r['bytes']))
    rows=readcsv(bundle,'HOME_PLAN.csv');need(len(rows)==22,'unexpected HOME selection count')
    for r in rows:add('_release/home_sources/'+r['name'],home,r['source'],r['sha256'])
    rows=readcsv(bundle,'EVIDENCE_PLAN.csv');need(len(rows)==31,'unexpected evidence count')
    for r in rows:add(r['destination'],home,r['source'],r['sha256'],int(r['bytes']))
    targeted=(home/REPORT_NAME); need(targeted.resolve(strict=True)==targeted,'targeted report path')
    for p,h in check_targeted(targeted).items():add('_release/evidence/'+REPORT_NAME+'/'+p,targeted,p,h)
    add('_release/evidence/'+REPORT_NAME+'/REPORT.sha256',targeted,'REPORT.sha256',digest(regular(targeted,'REPORT.sha256')))
    for p,h in b_hash.items():add('_release/plan/'+p,bundle,p,h)
    add('_release/plan/BUNDLE.sha256',bundle,'BUNDLE.sha256',digest(regular(bundle,'BUNDLE.sha256')))
    rows=readcsv(bundle,'LINK_PLAN.csv');need(len(rows)==35,'unexpected selected link count')
    for r in rows:
        p,t=rel(r['path']),rel(r['target']);need(p not in files and p not in links and t in files and files[t][1]==r['sha256'],'invalid link plan '+p)
        src=work/p
        need(src.parent.resolve(strict=True)==src.parent and src.is_symlink() and os.readlink(src)==r['original_target'] and src.resolve(strict=True)==work/t,'original link changed '+p)
        links[p]=t
    for p in list(files)+list(links):
        need(not any(str(q) in files or str(q) in links for q in PurePosixPath(p).parents if str(q)!='.'),'parent collision '+p)
    return files,links

def tree(root):
    result={}
    if not root.exists():return result
    need(root.resolve(strict=True)==root and root.is_dir(),'unsafe staging root')
    for d,dirs,files in os.walk(root,followlinks=False):
        for n in dirs+files:
            p=Path(d)/n;k=p.relative_to(root).as_posix();mode=p.lstat().st_mode
            if stat.S_ISLNK(mode):result[k]='link'
            elif stat.S_ISREG(mode):result[k]='file'
            elif stat.S_ISDIR(mode):result[k]='dir'
            else:raise RuntimeError('unexpected special file: '+str(p))
    return result

def planned_dirs(paths):return {str(q) for p in paths for q in PurePosixPath(p).parents if str(q)!='.'}

def expect_tree(root, files, links, complete=False):
    entries=tree(root); dirs=planned_dirs(list(files)+list(links)+[MANIFEST,SUMMARY]); expected={**dict.fromkeys(dirs,'dir'),**dict.fromkeys(files,'file'),**dict.fromkeys(links,'link'),MANIFEST:'file',SUMMARY:'file'}
    for p,kind in entries.items():need(expected.get(p)==kind,'unexpected staged entry '+p)
    if complete:need(entries==expected,'staged tree is incomplete')
    return entries,expected

def check_link(root,p,t):
    link=root/p;target=root/t
    need(link.is_symlink() and os.readlink(link)==os.path.relpath(target,link.parent) and link.resolve(strict=True)==target,'bad staged link '+p)

def atomic_copy(src,dst,h,n):
    dst.parent.mkdir(parents=True,exist_ok=True)
    need(dst.parent.resolve(strict=True)==dst.parent and not os.path.lexists(dst),'unsafe copy target '+str(dst))
    fd,tmp=tempfile.mkstemp(prefix='.partiii-copy-',dir=dst.parent); tmp=Path(tmp)
    try:
        with os.fdopen(fd,'wb') as out,src.open('rb') as inp:
            hh=hashlib.sha256(); count=0
            for b in iter(lambda:inp.read(1024*1024),b''):out.write(b);hh.update(b);count+=len(b)
        need(count==n and hh.hexdigest()==h,'source SHA mismatch: '+str(src))
        need(digest(tmp)==h,'destination SHA mismatch: '+str(dst))
        os.chmod(tmp,stat.S_IMODE(src.stat().st_mode)&0o777)
        # Atomic publication without replacing a preexisting path; no hardlink to the original.
        os.link(tmp,dst)
    finally:
        tmp.unlink()

def free_quota(base):
    def df(flag):
        line=subprocess.check_output(['df',flag,str(base)],text=True).splitlines()[-1].split()
        return int(line[-3])
    return df('-Pi'),df('-Pk')*1024

def verify_release(root):
    need(root.resolve(strict=True)==root and root.is_dir(),'staging root missing')
    sealed=verify_hashlist(root,MANIFEST); need(SUMMARY in sealed,'summary not sealed')
    b=root/'_release/plan';verify_hashlist(b,'BUNDLE.sha256')
    summary=json.loads(regular(root,SUMMARY).read_text());need(summary['status']=='STAGING_INTEGRITY_PASS' and summary['closure_proved'] is False and summary['deletion_authorized'] is False,'invalid staging summary')
    links={r['path']:r['target'] for r in readcsv(b,'LINK_PLAN.csv')}
    for p,t in links.items():check_link(root,p,t)
    entries=tree(root); expected={**dict.fromkeys(planned_dirs(list(sealed)+list(links)+[MANIFEST]),'dir'),**dict.fromkeys(sealed,'file'),MANIFEST:'file',**dict.fromkeys(links,'link')}
    need(entries==expected,'staging tree not exact')
    for r in readcsv(b,'COPY_PLAN.csv'):need(sealed[r['path']]==r['sha256'],'WORK manifest mismatch '+r['path'])
    for r in readcsv(b,'HOME_PLAN.csv'):need(sealed['_release/home_sources/'+r['name']]==r['sha256'],'HOME manifest mismatch '+r['name'])
    for r in readcsv(b,'EVIDENCE_PLAN.csv'):need(sealed[r['destination']]==r['sha256'],'evidence manifest mismatch '+r['destination'])
    print('RELEASE_SHA256_PASS',len(sealed));print('INTERNAL_LINKS_PASS',len(links));print('EXACT_TREE_PASS',len(entries));print(json.dumps(summary,indent=2));print('NO_TRAINING NO_SHOOTING NO_STORE_WRITE NO_ORIGINAL_DELETION')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['preflight','build','verify'],required=True);a=ap.parse_args()
    workbase=Path(os.environ['WORK']).resolve(strict=True); root=workbase/DEST_NAME
    if a.mode=='verify':verify_release(root);return
    work=workbase/'Part_III';home=Path(os.environ['HOME']).resolve(strict=True);bundle=Path(__file__).resolve().parent
    need(work.resolve(strict=True)==work and work.is_dir(),'unsafe original root')
    need(not os.path.lexists(root) or (root.is_dir() and not root.is_symlink()),'unsafe staging root')
    if (root/MANIFEST).exists():raise RuntimeError('release already sealed; use --mode verify')
    files,links=plan(bundle,work,home); entries,expected=expect_tree(root,files,links)
    need(SUMMARY not in entries,'unsealed summary exists; inspect before proceeding')
    pending=[p for p in files if p not in entries]
    missing_inodes=len(set(expected)-set(entries))+(not root.exists())+2
    pending_bytes=sum(files[p][2] for p in pending)
    inode_free,byte_free=free_quota(workbase)
    print('PREFLIGHT',json.dumps({'work_source':str(work),'stage':str(root),'regular_payload_files':len(files),'links':len(links),'already_present_regular':len(files)-len(pending),'pending_regular':len(pending),'new_inodes_upper_estimate':missing_inodes,'pending_bytes':pending_bytes,'df_available_inodes':inode_free,'df_available_bytes':byte_free},indent=2))
    need(inode_free>=missing_inodes+5000,'insufficient inodes with 5000-inode reserve')
    need(byte_free>=pending_bytes+512*1024*1024,'insufficient reported bytes with reserve')
    for p in files.keys() & entries.keys():need(digest(regular(root,p))==files[p][1],'existing staged file differs: '+p)
    for p in links.keys() & entries.keys():check_link(root,p,links[p])
    print('STAGING_PREFLIGHT_PASS')
    if a.mode=='preflight':return
    root.mkdir(exist_ok=True)
    for i,p in enumerate(pending,1):
        src,h,n=files[p];atomic_copy(src,root/p,h,n)
        if i%500==0 or i==len(pending):print('COPY_SHA_PASS',i,'/',len(pending),flush=True)
    for p,t in links.items():
        link=root/p
        if not os.path.lexists(link):
            link.parent.mkdir(parents=True,exist_ok=True);need(link.parent.resolve(strict=True)==link.parent,'unsafe link parent '+p);os.symlink(os.path.relpath(root/t,link.parent),link)
        check_link(root,p,t)
    entries,_=expect_tree(root,files,links);need(set(files)<=set(entries) and set(links)<=set(entries),'payload incomplete')
    # Independent read of every staged file before sealing.
    for p,(src,h,n) in files.items():need(digest(regular(root,p))==h,'final staged SHA mismatch '+p)
    summary={'status':'STAGING_INTEGRITY_PASS','work_regular_files':14001,'home_sources':22,'links_selected':35,'links_deferred':129,'payload_regular_files':len(files),'payload_logical_bytes':sum(x[2] for x in files.values()),'closure_proved':False,'deletion_authorized':False,'training_updates':0,'new_shooting':0,'originals_removed':0,'stage':str(root)}
    with (root/SUMMARY).open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
    hashes={p:x[1] for p,x in files.items()};hashes[SUMMARY]=digest(root/SUMMARY)
    with (root/MANIFEST).open('x') as f:
        for p,h in sorted(hashes.items()):f.write(h+'  '+p+'\n')
    verify_release(root)

if __name__=='__main__':main()
