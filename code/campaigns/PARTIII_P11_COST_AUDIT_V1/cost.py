#!/usr/bin/env python3
"""Historical cost evidence collection. Never launch, retrain, solve, or impute costs."""
import argparse, csv, io, hashlib, json, math, os, re, subprocess, tarfile, zipfile, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOTS={'P1':'PARTIII_P1_V3_FULL_RUN_V1_20261215','DIRECT':'PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218','SHOOT':'PARTIII_P2_SHOOTING_RUN_V1_20261219','REF':'PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216','P3':'PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220'}
HASH={'P1':'4c185fe994e14f383b3b0c8515f7a2364aa7d626e5c5f1262b30f773f6c6ebe7','DIRECT':'d6fd4fc4d2be2596ce1fc158cb4d16a099baaea43b2dd6c37da8795e7c9bcaa7','SHOOT':'967bb48778e63727f0d29d90f318a8835d38ea6b080e822a2fb34c037acfe41e','REF':'90001970822b0ebd88f86546d2193a11455013aecbfc15137f9ae6acf46b4922','P3':'50a26a228f24bbf16a87ff8db919f7e377f67be7fd7db8f9781266fd9cdaf738'}
RELEASE='f8d41945e7aa85f1a03df19666b912827e8eed534976df74b8d0b292e0d6c1c1'
ARCHIVES=[
'B_CANONICAL_N050_DEVELOPMENT_FREEZE_V1_20261207/B_CANONICAL_N050_DEVELOPMENT_FREEZE_V1.tar',
'01_HISTORICAL_LOGS/C31_V9_Q10_FINISHED_LOGS_v1.tar.gz',
'01_HISTORICAL_LOGS/Part_III_results_logs_legacy_v1.tar.gz',
'02_HISTORICAL_TRAINING/C18_strict_full_history_v1.tar.gz',
'C31_ARTICLE_FINAL_20261115.tar.gz','C31_HISTORIQUE_HORS_ARTICLE_20261115.tar',
'C31_B42_C2_N042_FINAL_3SEEDS_V1.tar','C31_LEGACY_WAVE1_20261113.tar.gz',
'CLEANUP_V4_J9g8JR/C31_B_C2_N_ABLATION_FINE_V1.tar','CLEANUP_V4_J9g8JR/C31_B_C2_N_ABLATION_V1.tar',
'CLEANUP_V5_AgV8YM/C31_HISTORICAL_ANALYSIS_LOGS.tar','CLEANUP_V6_MwUc3N/C14_C15_C18_HISTORICAL_AUDITS.tar']
FAMILY=re.compile(r'C33_A_STRICT_CURRICULUM_V2|C33_A_(?:TRAIN|FINE)|C46_B_CANONICAL_BUDGET|N46_STAGE0[123]|STAGE03_N46|B_CANONICAL_N050_REPLAY|CANONICAL_B34|CANONICAL_B42|CANONICAL_N50|C11[a-z]?[_/.-]|C12[a-z]?[_/.-]|C26_B34|C31_B42|C34_B_PAIRED',re.I)
LOGNAME=re.compile(r'(?:\.(?:out|err|log|slurm|sbatch)$|JOBID[^/]*\.txt$|(?:TRAIN|TIMING|COST|TIME|ACCOUNTING|SBATCH|JOB)[^/]*\.(?:csv|json|txt)$)',re.I)
TIMEKEY=re.compile(r'(elapsed(?:_s|_seconds)?|duration(?:_s|_seconds)?|wall(?:_s|_seconds|_time)?|time_s|gpu_hours|cpu_hours|train_seconds|training_seconds|training_time_s|total_seconds|total_s)$',re.I)
MAX_MEMBER=8*1024**2; MAX_ARCHIVE_COMPRESSED=3*1024**3; MAX_ARCHIVE_LOGICAL=12*1024**3
def need(x,msg):
    if not bool(x):raise RuntimeError('P11_STOP: '+str(msg))
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def ck(p,h):need(Path(p).is_file() and sha(p)==h,'SHA '+str(p))
def js(p):return json.loads(Path(p).read_text())
def rd(p):return pd.read_csv(p,float_precision='round_trip',low_memory=False)
def write_csv(p,rows,cols):
    pd.DataFrame(rows,columns=cols if not rows else None).to_csv(p,index=False)
def resource_gpu(s):
    # Slurm may report generic and typed GRES; do not sum both.
    a=dict(item.split('=',1) for item in s.split(',') if '=' in item)
    if 'gres/gpu' in a:
        try:return int(a['gres/gpu'])
        except ValueError:return None
    typed=[v for k,v in a.items() if k.startswith('gres/gpu:')]
    if typed:
        try:return sum(map(int,typed))
        except ValueError:return None
    # No GPU appears in a nonempty AllocTRES record.
    return 0 if a else None
def job_from_name(name):
    name=Path(name).name
    m=re.search(r'(?:^|[_-])([0-9]{5,})(?:[_-]([0-9]{1,4}))?\.(?:out|err|log)$',name,re.I)
    return m.group(1)+('_'+m.group(2) if m.group(2) is not None else '') if m else None

def main(roots,stage,work,store,out,test):
    need(not out.exists(),'output exists')
    man={}
    for k,r in roots.items():
        p=r/'FINAL/MANIFEST.json';ck(p,HASH[k]);m=js(p)
        for n,h in m['artifacts'].items():ck(p.parent/n,h)
        man[k]=m
        print('P11_SOURCE_PASS',k,flush=True)
    dr=roots['DIRECT'];plan=js(dr/'PLAN.json');ck(dr/'PLAN.json',man['DIRECT']['plan_sha256']);ck(dr/'TRAIN.csv',plan['inputs']['TRAIN.csv'])
    need(plan['release_sha256']==RELEASE,'release plan')
    release={}
    if not test:
        ck(stage/'_release/RELEASE.sha256',RELEASE)
        release={n:h for h,n in (l.split('  ',1) for l in (stage/'_release/RELEASE.sha256').read_text().splitlines())}
    tmp=Path(tempfile.mkdtemp(prefix='.P11_',dir=out.parent))
    try:
        # Distinguish selected classical labels, training stages, evaluation and historical development.
        train=rd(dr/'TRAIN.csv');anchor=[];coords={}
        for model,g in train.groupby('model'):
            coords[model]=set(map(tuple,g[['Mach','alpha']].to_numpy()))
            n=int(model[1:]);need(len(g)==len(coords[model])==n,'anchor budget')
            anchor.append(dict(model=model,branch=g.branch.iloc[0],paired_spectral_modal_unique=n,expert0_assignments=int(g.local_0.sum()),expert1_assignments=int(g.local_1.sum()),shared_expert_coordinates=int((g.local_0&g.local_1).sum()),independent_training_realizations=3))
        need(len(coords['B46']&coords['B50'])==46,'nested B anchor sets')
        pd.DataFrame(anchor).to_csv(tmp/'ANCHOR_BUDGETS.csv',index=False)
        (tmp/'ANCHOR_UNION.json').write_text(json.dumps(dict(A=len(coords['A27']),B46=len(coords['B46']),B50=len(coords['B50']),B_shared=len(coords['B46']&coords['B50']),B_union=len(coords['B46']|coords['B50']),branch_qualified_union=len(coords['A27'])+len(coords['B46']|coords['B50']),scope='Unique final anchor coordinates, not solve count or measured creation cost.'),indent=2)+'\n')
        line=js(HERE/'LINEAGE.json');need(len(line)==21,'lineage')
        finals={(m['model'],m['seed']):m['checkpoint_sha256'] for m in plan['models']}
        lm=[];timers=[];expected={}
        def leaves(x,p=''):
            if isinstance(x,dict):
                for k,v in x.items():yield from leaves(v,p+'/'+k)
            elif isinstance(x,(int,float)) and not isinstance(x,bool) and TIMEKEY.fullmatch(p.rsplit('/',1)[-1]):yield p,x
        for e in line:
            f=HERE/e['evidence'];ck(f,e['sha256']);j=js(f)
            need(j['seed']==e['seed'],'manifest seed')
            live=stage/e['path']
            if live.is_file():ck(live,e['sha256']);live_status='STAGED_SHA_PASS'
            else:live_status='BUNDLED_PRIOR_VERIFIED_EVIDENCE'
            if e['path'] in release:need(release[e['path']]==e['sha256'],'release mismatch')
            if e['stage'] in ('A_FULL','B46','B50'):need(finals[e['model'],e['seed']]==e['checkpoint_sha256'],'final model hash')
            lm.append({**e,'budget':json.dumps(e['budget'],sort_keys=True),'stage_file_status':live_status})
            expected[e['model'],e['seed'],e['stage']]=e
            for key,value in leaves(j):timers.append(dict(model=e['model'],seed=e['seed'],stage=e['stage'],path=e['path'],sha256=e['sha256'],json_field=key,value=value,interpretation='UNREVIEWED_EXPLICIT_TIMING_FIELD'))
        pd.DataFrame(lm).to_csv(tmp/'TRAINING_LINEAGE.csv',index=False)
        write_csv(tmp/'MANIFEST_TIMER_CANDIDATES.csv',timers,['model','seed','stage','path','sha256','json_field','value','interpretation'])
        # Record validation costs separately, not part of offline construction.
        ref=rd(roots['REF']/'FINAL/SUMMARY.csv');phys=rd(roots['SHOOT']/'FINAL/PHYSICAL_ATTEMPTS.csv');p1=rd(roots['P1']/'FINAL/NUMERICAL_DIAGNOSTICS.csv')
        need(len(ref)==2000 and len(phys)==26055 and not phys.physical_id.duplicated().any() and len(p1)==16388,'evaluation scope')
        costs=[]
        for name,t,fields in [('P2_REFERENCE',ref,['elapsed_s']),('P2_SHOOT_PHYSICAL',phys,['numerical_pipeline_s','raw_s','certification_s','refinement_extra_s']),('P1_PHYSICAL',p1,['total_s','certification_s','refinement_extra_s'])]:
            for field in fields:
                for branch,g in t.groupby('branch'):
                    v=g[field].to_numpy(dtype=float);finite=v[np.isfinite(v)]
                    costs.append(dict(campaign=name,branch=branch,timer=field,n=len(v),finite_n=len(finite),sum_recorded_seconds=float(finite.sum()),median_s=float(np.median(finite)) if len(finite) else None,role='EVALUATION_ONLY_NOT_CONSTRUCTION',unit='sum of recorded elapsed timers; not allocation or CPU consumption'))
        pd.DataFrame(costs).to_csv(tmp/'VALIDATION_COSTS_SEPARATE.csv',index=False)
        # Exact paired P3 timing, maintaining original frozen P2 accuracy evidence.
        panel=rd(roots['P3']/'FINAL/SHOOTING_LOGICAL_MEDIANS.csv');p2=rd(roots['SHOOT']/'FINAL/POINTWISE.csv')
        need(len(panel)==864 and not panel.duplicated(['model','method','seed','sample_id']).any(),'P3 panel')
        panel=panel.merge(p2[['model','method','seed','sample_id','joint']],on=['model','method','seed','sample_id'],how='left',validate='one_to_one')
        need(panel.joint.notna().all(),'P3/P2 pairing')
        # Per seed, baseline matched by identical branch/sample/model, not a row-independent comparison.
        paired=[];scenarios=[];savings=[]
        for model,s in sorted(finals):
            a=panel[(panel.model==model)&(panel.method=='PINN_SEEDED')&(panel.seed==s)]
            for method in ('IDW','NEAREST'):
                b=panel[(panel.model==model)&(panel.method==method)&(panel.seed==0)]
                x=a.merge(b,on=['branch','sample_id'],suffixes=('_pinn','_baseline'),validate='one_to_one')
                need(len(x)==32,'paired panel')
                x['saving_s']=x.end_to_end_s_baseline-x.end_to_end_s_pinn
                x['both_P2_joint_and_P3_certified']=x.joint_pinn&x.joint_baseline&x.certified_pinn&x.certified_baseline
                paired.extend(dict(model=model,seed=s,method=method,branch=r.branch,sample_id=int(r.sample_id),pinn_s=r.end_to_end_s_pinn,baseline_s=r.end_to_end_s_baseline,saving_s=r.saving_s,both_P2_joint_and_P3_certified=bool(r.both_P2_joint_and_P3_certified)) for r in x.itertuples())
                for panel_name,t in [('PRIMARY',x),('WITHOUT_11805',x[~((x.branch=='B')&(x.sample_id==11805))])]:
                    for sample,g in [('ALL_ATTEMPTS',t),('BOTH_P2_JOINT_AND_P3_CERTIFIED',t[t.both_P2_joint_and_P3_certified])]:
                        n=len(g);delta=float(g.saving_s.mean()) if n else np.nan
                        savings.append(dict(model=model,seed=s,baseline=method,panel=panel_name,population=sample,n=n,mean_pinn_s=g.end_to_end_s_pinn.mean(),mean_baseline_s=g.end_to_end_s_baseline.mean(),mean_saving_s=delta,median_paired_saving_s=g.saving_s.median(),p05_saving_s=g.saving_s.quantile(.05),p95_saving_s=g.saving_s.quantile(.95)))
                        for hr in (1,10,100):
                            scenarios.append(dict(model=model,seed=s,baseline=method,panel=panel_name,population=sample,n=n,mean_saving_s=delta,hypothetical_incremental_offline_equivalent_cpu_wall_hours=hr,break_even_queries=math.ceil(hr*3600/delta) if np.isfinite(delta) and delta>0 else None,status='SCENARIO_NOT_MEASURED' if np.isfinite(delta) and delta>0 else 'NO_POSITIVE_MEAN_SAVING'))
        pd.DataFrame(paired).to_csv(tmp/'P3_PAIRED_INCREMENTAL_COST.csv',index=False)
        pd.DataFrame(savings).to_csv(tmp/'P3_SAVINGS_SUMMARY.csv',index=False)
        pd.DataFrame(scenarios).to_csv(tmp/'AMORTIZATION_SCENARIOS.csv',index=False)
        # Direct vs hybrid timing is a different output contract, and is not used to produce an equal-accuracy break-even.
        cp=rd(roots['P3']/'FINAL/FULL_POPULATION_COMPOSED_COST.csv');cp.to_csv(tmp/'P3_FULL_POPULATION_COMPOSED_COST_REUSED.csv',index=False)
        # Collect targeted historical evidence only. No raw checkpoint loading. No tar extraction.
        indexed=rd(HERE/'B50_INDEXED_LOGS.csv');index={r.member.removeprefix('Part_III/'):r.sha256 for r in indexed.itertuples()}
        candidates=[];logs=[];scan=[];confirmed=[];jobids=set();seen=set();anchor_timers=[]
        # B50 exact historical filenames verified by prior index; still candidates until actual contents are checked.
        for r in indexed.itertuples():
            j=job_from_name(r.member)
            if j:jobids.add(j.split('_')[0]);candidates.append(dict(job_id=j,source='PRIOR_INDEX:'+r.member,reason='INDEXED_LOG_NAME_ONLY'))
        def consume(source,name,data,expected_sha=None):
            h=digest(data);v=source+'!'+name
            if (v,h) in seen:return
            seen.add((v,h))
            if expected_sha and h!=expected_sha:
                scan.append(dict(source=v,status='MEMBER_SHA_MISMATCH',size=len(data)));return
            text=data.decode('utf-8',errors='replace')
            jid=job_from_name(name)
            if jid:jobids.add(jid.split('_')[0]);candidates.append(dict(job_id=jid,source=v,reason='LOG_FILENAME'))
            if re.search(r'JOBID[^/]*\.txt$',name,re.I):
                for m in re.finditer(r'(?m)^\s*(\d{5,})(?:;[^\n]+)?\s*$',text):
                    j=m.group(1);jobids.add(j);candidates.append(dict(job_id=j,source=v,reason='JOBID_FILE'))
            matches=[]
            for e in line:
                family=('C33_A_STRICT_CURRICULUM_V2' if e['model']=='A27' else 'C46_B_CANONICAL_BUDGET' if e['model']=='B46' else 'B_CANONICAL_N050_REPLAY')
                # Require source association + actual final/stage digest + successful status marker + seed.
                # A34 identical hashes in separate B families never imply shared job.
                context=(family.lower() in v.lower()) or (e['model']=='B46' and 'n46' in v.lower()) or (e['model']=='B50' and 'n50' in v.lower())
                if context and e['checkpoint_sha256'] in text and e['status'] in text and re.search(r'(?<!\d)'+str(e['seed'])+r'(?!\d)',text):
                    # Only stdout/log, never sbatch scripts or JSON copied from a manifest.
                    if jid and name.lower().endswith(('.out','.log')):
                        confirmed.append(dict(model=e['model'],seed=e['seed'],stage=e['stage'],checkpoint_sha256=e['checkpoint_sha256'],job_id=jid,source=v,log_sha256=h,match='STAGE_STATUS_SEED_CHECKPOINT_DIGEST'))
                        matches.append(f"{e['model']}:{e['seed']}:{e['stage']}")
            # Possible original anchor-generation timers: exact branch/Mach/alpha binding,
            # retain provenance and semantic ambiguity, never substitute evaluation times.
            if name.lower().endswith('.csv') and re.search(r'C11|C12|C26_B34|C31_B42|C34_B_PAIRED',name,re.I):
                try:
                    rr=csv.DictReader(io.StringIO(text));hdr=rr.fieldnames or []
                    keys={k.lower():k for k in hdr}
                    tcols=[k for k in hdr if TIMEKEY.fullmatch(k)]
                    if {'branch','mach','alpha'}<=set(keys) and tcols:
                        for k,row in enumerate(rr,2):
                            b=row[keys['branch']].strip().upper()
                            try:xy=float(row[keys['mach']]),float(row[keys['alpha']])
                            except (ValueError,TypeError):continue
                            labels=[m for m,x in coords.items() if m[0]==b and xy in x]
                            if labels:
                                for col in tcols:
                                    try:value=float(row[col])
                                    except (ValueError,TypeError):continue
                                    if np.isfinite(value) and value>=0:
                                        anchor_timers.append(dict(source=v,sha256=h,row=k,branch=b,Mach=xy[0],alpha=xy[1],models=';'.join(labels),timer=col,value=value,source_status=row.get(keys.get('status',''),'') or '',interpretation='CANDIDATE_ONLY_VERIFY_ORIGINAL_CREATION_SCOPE'))
                except (csv.Error,UnicodeError):pass
            selected=[]
            for i,l in enumerate(text.splitlines(),1):
                if re.search(r'(elapsed|wall.?time|duration|gpu.hours|cpu.hours|TotalCPU|AllocTRES|TRAIN_COMPLETE|LOCKED_NO_REF|STAGE0[123]_COMPLETE|PRETRAIN_COMPLETE|SLURM_JOB_ID)',l,re.I):
                    if len(selected)<60:selected.append(dict(line=i,text=l[:1200]))
            logs.append(dict(source=v,sha256=h,size=len(data),prior_member_sha_verified=bool(expected_sha),job_id=jid or '',matched_stages=';'.join(matches),evidence_lines=selected))
        def candidate(n):return bool(FAMILY.search(n) and (LOGNAME.search(n) or (re.search(r'C11|C12|C26_B34|C31_B42|C34_B_PAIRED',n,re.I) and re.search(r'(SUMMARY|DIAGNOSTICS|POINTWISE|RESULT|TIMING|AUDIT)[^/]*\.csv$',n,re.I))))
        # Sealed staging inventory, explicitly avoid following links or scanning checkpoints.
        for n,h in release.items():
            f=stage/n
            if candidate(n) and f.is_file() and f.stat().st_size<=MAX_MEMBER:
                consume('STAGING',n,f.read_bytes(),h)
        if not test:
            # Search only selected historical project log directories (not unrelated HOME).
            for base in [work/'Part_III/results/learning/global_pinn',stage/'results/learning/global_pinn',work/'Part_III/results/analysis',stage/'results/analysis']:
                if not base.is_dir():continue
                for d in base.iterdir():
                    if not d.is_dir() or not FAMILY.search(d.name):continue
                    for root,dirs,files in os.walk(d,followlinks=False):
                        dirs[:]=[v for v in dirs if v not in ('inputs','assets','code','checkpoints','__pycache__')]
                        for n in files:
                            f=Path(root)/n
                            if candidate(str(f)) and not f.is_symlink() and f.is_file() and f.stat().st_size<=MAX_MEMBER:consume('LOOSE',str(f),f.read_bytes())
            # Known archives from previous STORE inventory; no whole-archive copy. Compressed byte and logical offset limits.
            archive_path_list=[store/n for n in ARCHIVES] if store else []
            # The sealed lineage archive may include scripts/job IDs. Do not recurse into nested archives.
            lineage=stage/'_release/evidence/PARTIII_RELEASE_PLAN_V1_1_20261214_162754/LINEAGE_SOURCES.tar.gz'
            archive_path_list.append(lineage)
            for ap in archive_path_list:
                if not ap.is_file():scan.append(dict(source=str(ap),status='NOT_FOUND',size=None));continue
                size=ap.stat().st_size
                if ap.name.endswith(('.gz','.tgz')) and size>MAX_ARCHIVE_COMPRESSED:scan.append(dict(source=str(ap),status='SKIPPED_COMPRESSED_SIZE_LIMIT',size=size));continue
                print('P11_SCAN_ARCHIVE',ap.name,size,flush=True)
                count=0;status='SCANNED'
                try:
                    with tarfile.open(ap,'r:*') as ar:
                        for m in ar:
                            if ap.name.endswith(('.gz','.tgz')) and m.offset_data+m.size>MAX_ARCHIVE_LOGICAL:status='PARTIAL_LOGICAL_SIZE_LIMIT';break
                            if not m.isfile() or not candidate(m.name):continue
                            if m.size>MAX_MEMBER:scan.append(dict(source=str(ap)+'!'+m.name,status='MEMBER_SIZE_LIMIT',size=m.size));continue
                            f=ar.extractfile(m);data=f.read(MAX_MEMBER+1)
                            expected_sha=index.get(m.name.removeprefix('./').removeprefix('Part_III/')) if 'B_CANONICAL_N050_DEVELOPMENT_FREEZE' in ap.name else None
                            consume(str(ap),m.name,data,expected_sha);count+=1
                except (OSError,tarfile.TarError,EOFError) as e:
                    status='ARCHIVE_READ_ERROR:'+str(e)[:200]
                scan.append(dict(source=str(ap),status=status,size=size,selected_members=count))
        # One accounting query, candidate identities and names retained separately. Never interpret audit/<PID>.json as a Slurm job.
        for j in ('1365511','1366174','1411650','1417814'):jobids.add(j)
        fields=['JobID','JobName','State','ExitCode','ElapsedRaw','AllocCPUS','AllocTRES','TotalCPU','Submit','Start','End','Partition']
        acct=[];errors=[]
        if not test:
            ids=sorted(jobids,key=int)
            for i in range(0,len(ids),80):
                cmd=['sacct','-X','-n','-P','--duplicates','-S','2026-08-01','-E','2026-12-15','-u',os.environ['USER'],'-j',','.join(ids[i:i+80]),'--format=JobID%40,JobName%100,State%30,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES%150,TotalCPU,Submit,Start,End,Partition']
                try:
                    x=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
                    if x.returncode:errors.append(dict(ids=ids[i:i+80],error=x.stderr[-1500:]));continue
                    for v in csv.reader(x.stdout.splitlines(),delimiter='|'):
                        if len(v)==len(fields):acct.append(dict(zip(fields,v)))
                except (OSError,subprocess.TimeoutExpired) as e:errors.append(dict(ids=ids[i:i+80],error=str(e)))
        # Discover relevant accounting-only job names as candidates if logs were not retained.
        # These rows can aid review, but cannot independently establish lineage or costs.
        if not test:
            try:
                cmd=['sacct','-X','-n','-P','--duplicates','-S','2026-08-01','-E','2026-12-15','-u',os.environ['USER'],'--format=JobID%40,JobName%100,State%30,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES%150,TotalCPU,Submit,Start,End,Partition']
                q=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
                if q.returncode:errors.append(dict(scope='NAME_DISCOVERY',error=q.stderr[-1500:]))
                else:
                    for v in csv.reader(q.stdout.splitlines(),delimiter='|'):
                        if len(v)==len(fields) and (FAMILY.search(v[1]) or re.search(r'(?:C33_A|C46_B|N46|N50|B34|B42)',v[1],re.I)):
                            rec=dict(zip(fields,v));candidates.append(dict(job_id=rec['JobID'],source='SACCT_NAME_DISCOVERY:'+rec['JobName'],reason='ACCOUNTING_NAME_ONLY'))
                            acct.append(rec)
            except (OSError,subprocess.TimeoutExpired) as e:errors.append(dict(scope='NAME_DISCOVERY',error=str(e)))
        acct=list({tuple(a[k] for k in fields):a for a in acct}.values())
        write_csv(tmp/'ACCOUNTING_ROWS.csv',acct,fields)
        write_csv(tmp/'ANCHOR_TIMER_CANDIDATES.csv',anchor_timers,['source','sha256','row','branch','Mach','alpha','models','timer','value','source_status','interpretation'])
        (tmp/'ACCOUNTING_ERRORS.json').write_text(json.dumps(errors,indent=2)+'\n')
        (tmp/'LOG_EVIDENCE.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in logs))
        write_csv(tmp/'SCAN_SCOPE.csv',scan,['source','status','size','selected_members'])
        write_csv(tmp/'JOB_CANDIDATES.csv',candidates,['job_id','source','reason'])
        write_csv(tmp/'STAGE_JOB_EVIDENCE.csv',confirmed,['model','seed','stage','checkpoint_sha256','job_id','source','log_sha256','match'])
        records=[];links={};ledger=[]
        for e in line:
            key=e['model'],e['seed'],e['stage']
            jobs=sorted({r['job_id'] for r in confirmed if (r['model'],r['seed'],r['stage'])==key})
            # Completion + exact content stage evidence; repeated rows collapse only by exact accounting identity.
            good=[]
            for j in jobs:
                namepat={'A27':r'C33.*A|A.*C33','B46':r'N46|C46|B46','B50':r'B34|B42|N50|B50|CANONICAL'}[e['model']]
                matches=[a for a in acct if a['JobID']==j and a['State']=='COMPLETED' and a['ExitCode']=='0:0' and re.search(namepat,a['JobName'],re.I)]
                distinct={tuple(a[f] for f in fields):a for a in matches}
                if len(distinct)==1:
                    a=list(distinct.values())[0]
                    if a['ElapsedRaw'].isdigit() and a['AllocCPUS'].isdigit():
                        good.append(a)
            if len(good)==1 and len(jobs)==1:
                a=good[0];sec=int(a['ElapsedRaw']);cpu=int(a['AllocCPUS']);gpu=resource_gpu(a['AllocTRES']);identity=f"{a['JobID']}|{a['Start']}"
                links[key]=identity
                records.append(dict(model=e['model'],seed=e['seed'],stage=e['stage'],status='ATTRIBUTED_JOB_ALLOCATION',job_identity=identity,elapsed_s=sec,allocated_cpu_core_hours=sec*cpu/3600,allocated_gpu_hours=sec*gpu/3600 if gpu is not None else None,alloc_tres=a['AllocTRES'],TotalCPU=a['TotalCPU']))
            else:records.append(dict(model=e['model'],seed=e['seed'],stage=e['stage'],status='AMBIGUOUS_OR_UNAVAILABLE' if jobs else 'NO_CONFIRMED_JOB',job_identity='',elapsed_s=None,allocated_cpu_core_hours=None,allocated_gpu_hours=None,alloc_tres='',TotalCPU=''))
        r=pd.DataFrame(records);r.to_csv(tmp/'STAGE_COST_ATTRIBUTION.csv',index=False)
        for (model,seed),g in r.groupby(['model','seed']):
            ok=g[g.status=='ATTRIBUTED_JOB_ALLOCATION'].drop_duplicates('job_identity');complete=len(g)==len(g[g.status=='ATTRIBUTED_JOB_ALLOCATION'])
            ledger.append(dict(model=model,seed=seed,required_stages=len(g),attributed_stages=int((g.status=='ATTRIBUTED_JOB_ALLOCATION').sum()),unique_attributed_jobs=len(ok),partial_observed_elapsed_s=float(ok.elapsed_s.sum()) if len(ok) else None,partial_observed_cpu_core_hours=float(ok.allocated_cpu_core_hours.sum()) if len(ok) else None,partial_observed_gpu_hours=float(ok.allocated_gpu_hours.sum()) if len(ok) and ok.allocated_gpu_hours.notna().all() else None,training_chain_complete=complete,anchor_creation_cost_status='UNAVAILABLE_UNLESS_EXACT_CLASSICAL_JOB_LINK_ESTABLISHED',full_offline_construction_cost_status='NOT_ESTABLISHED',note='Stage allocations may include guards/preparation; do not sum stage rows or infer GPU active utilization.'))
        pd.DataFrame(ledger).to_csv(tmp/'CONSTRUCTION_COST_REGISTER.csv',index=False)
        # Unique allocations across selected chains; identical weights not proof of same training execution.
        uniq=r[r.status=='ATTRIBUTED_JOB_ALLOCATION'].drop_duplicates('job_identity')
        uniq.to_csv(tmp/'UNIQUE_ATTRIBUTED_JOBS.csv',index=False)
        report=dict(status='P11_LOCAL_TEST_ONLY' if test else 'P11_COST_AUDIT_COMPLETE_WITH_DECLARED_COVERAGE',source_manifests=HASH,n_lineage_stages=len(line),n_models=9,n_attributed_stages=len(links),n_unique_attributed_jobs=len(uniq),n_complete_training_chains=sum(x['training_chain_complete'] for x in ledger),n_log_records=len(logs),n_anchor_timer_candidates=len(anchor_timers),n_accounting_rows=len(acct),n_accounting_errors=len(errors),n_archive_scope_rows=len(scan),n_amortization_scenarios=len(scenarios),anchor_creation_cost_established=False,measured_full_construction_cost_established=False,measured_break_even_established=False,new_training=0,new_shooting=0,new_inference=0,limitations=['Selected labels count is not actual reference generation cost; generation history needs exact job/anchor mapping','Historical stage manifest and job name alone are not time measurements; exact marker/seed/checkpoint digest plus accounting record required for conservative cost attribution','Missing or ambiguous job data remains missing, never zero; no CPU/GPU equivalence assumed','Sum of allocated resource hours is not used CPU/GPU time or monetary cost','Historical archive scan bounded and targeted; nested/oversized/missing logs not exhaustive','P3 matched incremental shooting cost conditional on panel and frozen P2 labels; replay variation retained, matched sensitivity excluding 11805 included','Amortization scenarios are hypothetical equivalent CPU wall hours, not measured construction break-even','P1/P2 validation costs excluded from offline model construction; no comparison of unequal direct and certified output contracts'])
        report['artifacts']={p.name:sha(p) for p in tmp.iterdir() if p.is_file()}
        (tmp/'MANIFEST.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        tmp.rename(out)
        print(report['status'],sha(out/'MANIFEST.json'),json.dumps({k:v for k,v in report.items() if k.startswith('n_')}),flush=True)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True);raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--work',type=Path,required=True);a.add_argument('--store',type=Path);a.add_argument('--out',type=Path,required=True);x=a.parse_args()
    main({k:x.work/v for k,v in ROOTS.items()},x.work/'Part_III_FINAL_STAGING_V1',x.work,x.store,x.out.resolve(),False)
