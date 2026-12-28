#!/usr/bin/env python3
"""Frozen B-expert interface experiment. No training, shooting or router updates."""
import argparse,csv,hashlib,importlib.util,json,math,os,platform,tempfile,traceback
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
RUN="PARTIII_P10_INTERFACE_RUN_V1_20261222"
N=1325
MIDS=(12345,34567,54321)
Y=np.linspace(-15.,15.,751)
CENTER=.1
H=(1e-6,1e-4,1e-3,.005)
LEVELS=(.095,.099,.0999,.099999,.1,.100001,.1001,.101,.105,.11,.125,.15)

def need(x,msg):
    if not bool(x):raise RuntimeError("P10_STOP: "+str(msg))
def sha(f):
    h=hashlib.sha256()
    with Path(f).open("rb") as stream:
        for b in iter(lambda:stream.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def verify(f,h):need(Path(f).is_file() and sha(f)==h,"SHA "+str(f))
def read(f):return json.loads(Path(f).read_text())
def write(f,obj):
    with Path(f).open("x") as stream:json.dump(obj,stream,indent=2,sort_keys=True,allow_nan=False);stream.write("\n")
def rows(f):
    with Path(f).open(newline="") as stream:return list(csv.DictReader(stream))
def csvwrite(f,rr):
    need(bool(rr),"empty table "+str(f))
    with Path(f).open("x",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def imp(f,name):
    spec=importlib.util.spec_from_file_location(name,f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def bundle():
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        h,n=line.split("  ",1);verify(HERE/n,h)
    return sha(HERE/"SHA256SUMS")
def probes():
    g=read(HERE/"GEOMETRY.json")
    verify(HERE/"PROBES.csv",g["probes_sha256"])
    verify(HERE/"geometry/FROZEN/MANIFEST.json",g["original_geometry_sha256"])
    verify(HERE/"geometry/C11_B_COORDINATES.csv",g["support_source_sha256"])
    verify(HERE/"geometry/FROZEN/PRIMARY.csv",g["P2_primary_sha256"])
    data=[dict(probe_id=r["probe_id"],cohort=r["cohort"],source_sample_id=int(r["source_sample_id"]) if r["source_sample_id"] else -1,
        mach_index=int(r["mach_index"]) if r["mach_index"] else -1,alpha_index=int(r["alpha_index"]) if r["alpha_index"] else -1,
        Mach=float(r["Mach"]),alpha=float(r["alpha"]),support=r["support"],routed_expert=int(r["routed_expert"])) for r in rows(HERE/"PROBES.csv")]
    need(len(data)==len({r["probe_id"] for r in data})==N,"probe count")
    grid=[r for r in data if r["cohort"]=="GRID"]
    overlap=[r for r in data if r["cohort"]=="P2_OVERLAP"]
    need(len(grid)==1248 and len(overlap)==77 and grid==data[:1248],"cohorts")
    need(set(r["alpha"] for r in grid)==set(LEVELS) and len({r["Mach"] for r in grid})==104,"grid")
    need(sum(r["support"]=="C11_SUPPORTED" for r in grid)==1234 and sum(r["support"]=="C11_SUPPORTED" and r["alpha"]==.1 for r in grid)==103,"supported counts")
    need(all(r["routed_expert"]==int(r["alpha"]>.1) for r in data),"router")
    need(all(r["support"]=="C11_SUPPORTED" and .095<=r["alpha"]<=.15 for r in overlap),"overlap support")
    return data

def frozen_sources(work):
    b=read(HERE/"SOURCE_FREEZE.json")
    stage=work/"Part_III_FINAL_STAGING_V1";p2=work/"PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218"
    p3=work/"PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220"
    ref=work/"PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216"/"FINAL"
    for f,k in [(stage/"_release/RELEASE.sha256","release"),(p2/"PLAN.json","p2_plan"),(p2/"NUMERICAL_FREEZE.json","p2_freeze"),
            (p2/"FINAL/MANIFEST.json","p2_final"),(p2/"TRAIN.csv","p2_train"),(p2/"QUERY_COORDINATES.csv","p2_query"),(p3/"FINAL/MANIFEST.json","p3_final"),(ref/"MANIFEST.json","reference"),(HERE/"predict.py","predict"),
            (HERE/"geometry/FROZEN/MANIFEST.json","geometry")]:verify(f,b[k])
    pp=read(p2/"PLAN.json");pf=read(p2/"NUMERICAL_FREEZE.json");pm=read(p2/"FINAL/MANIFEST.json")
    need(pm["status"]=="P2_DIRECT_SCORED_COMPLETE" and pm["n_direct"]==9000 and pm["training_updates"]==0 and pm["new_shooting"]==0,"P2 direct gate")
    need(pf["status"]=="ALL_DIRECT_OUTPUTS_SEALED_BEFORE_SCORING" and pf["plan_sha256"]==b["p2_plan"] and pf["worker_sha256"]==b["predict"],"P2 numerical freeze")
    need(pp["models"]==read(HERE/"CHECKPOINTS.json") and pp["source_bindings"]==read(HERE/"SOURCE_BINDINGS.json"),"P2 model bindings")
    need(pp["reference_manifest_sha256"]==b["reference"] and pp["release_sha256"]==b["release"],"P2 reference/release")
    sealed={n:h for h,n in (line.split("  ",1) for line in (stage/"_release/RELEASE.sha256").read_text().splitlines())}
    for n,h in pp["source_bindings"].items():
        need(sealed.get(n)==h,"source outside release "+n);verify(stage/n,h);verify(HERE/"runtime"/n,h)
    models=[r for r in pp["models"] if r["branch"]=="B"]
    need([(r["model"],r["seed"],r["task"]) for r in models]==[(f"B{n}",s,3+i) for i,(n,s) in enumerate((n,s) for n in (46,50) for s in MIDS)],"six checkpoint identities")
    for r in models:
        for filekey,hashkey in [("checkpoint","checkpoint_sha256"),("evaluation_manifest","evaluation_sha256")]:
            need(sealed.get(r[filekey])==r[hashkey],"checkpoint release binding")
            verify(stage/r[filekey],r[hashkey])
    query={int(r["sample_id"]):r for r in rows(p2/"QUERY_COORDINATES.csv") if r["branch"]=="B"}
    need(len(query)==1000,"P2 B population")
    selected=[r for r in probes() if r["cohort"]=="P2_OVERLAP"]
    need({r["source_sample_id"] for r in selected}=={i for i,r in query.items() if .095<=float(r["alpha"])<=.15},"all P2 overlap coordinates")
    for r in selected:
        x=query[r["source_sample_id"]];need((float(x["Mach"]),float(x["alpha"]))==(r["Mach"],r["alpha"]),"P2 geometry binding")
    # Verify the overlap interval is within the actual two experts' alpha spans.
    train=rows(p2/"TRAIN.csv");span={}
    for model in ["B46","B50"]:
        span[model]={}
        for e in (0,1):
            values=[float(r["alpha"]) for r in train if r["model"]==model and r[f"local_{e}"]=="True"]
            need(bool(values),"empty expert anchors")
            span[model][str(e)]=dict(n=len(values),min=min(values),max=max(values))
            need(min(values)<=.095 and max(values)>=.15,"observed shared alpha interval")
    return dict(stage=str(stage),p2=str(p2),p3=str(p3),reference=str(ref),source_freeze=b,models=models,
                p2_mode_chunks={str(r["task"]):pf["chunks"][str(r["task"])] for r in models},
                p2_pointwise_sha256=pm["artifacts"]["POINTWISE.csv"],training_alpha_spans=span)

def prepare(work,out):
    bh=bundle();sources=frozen_sources(work)
    p=dict(status="P10_PLAN_FROZEN",bundle_sha256=bh,worker_sha256=sha(__file__),protocol_sha256=sha(HERE/"PROTOCOL.json"),geometry_sha256=sha(HERE/"GEOMETRY.json"),probes_sha256=sha(HERE/"PROBES.csv"),n_pairs_per_group=N,n_predictions=15900,training_updates=0,new_shooting=0,router_changes=0,reference_labels_in_inference=False,**sources)
    f=out/"PLAN.json"
    if f.exists():
        need(read(f)==p,"existing frozen plan differs")
        verify(f,read(out/"PLAN_SHA.json")["sha256"])
    else:
        need(not (out/"PLAN_SHA.json").exists(),"orphan plan receipt")
        write(f,p);write(out/"PLAN_SHA.json",dict(sha256=sha(f)))
    print("P10_PREFLIGHT_PASS",sha(f),flush=True)
    return p,sha(f)

def load_old_predictions(p,rec,d,probe):
    t=str(rec["task"]);folder=Path(p["p2"])/"chunks"/f"{rec['task']:03d}"
    h=p["p2_mode_chunks"][t];verify(folder/"RESULT.json",h["result_sha256"]);verify(folder/"PREDICTIONS.npz",h["predictions_sha256"])
    z=read(folder/"RESULT.json")
    need(z["model"]==rec and z["plan_sha256"]==p["source_freeze"]["p2_plan"] and z["predictions_sha256"]==h["predictions_sha256"] and z["state_before_sha256"]==z["state_after_sha256"],"P2 output identity")
    with np.load(folder/"PREDICTIONS.npz",allow_pickle=False) as archive:a={k:archive[k] for k in archive.files}
    need(np.array_equal(a["y"],Y) and len(a["sample_id"])==1000,"P2 output grid")
    lookup={int(sid):i for i,sid in enumerate(a["sample_id"])}
    result={}
    for j,r in enumerate(probe):
        if r["cohort"]!="P2_OVERLAP":continue
        i=lookup[r["source_sample_id"]];e=r["routed_expert"]
        need(np.array_equal(a["xy"][i],[r["Mach"],r["alpha"]]) and a["expert"][i]==e,"P2 old routing")
        result[j]=(complex(a["cr"][i],a["ci"][i]),a["p_real"][i]+1j*a["p_imag"][i],a["q_real"][i]+1j*a["q_imag"][i])
    need(len(result)==77,"77 old route canaries")
    return z,result

def replay_check(c,pr,qr,old):
    c0,p0,q0=old
    dc=abs(c-c0);dp=float(np.linalg.norm(pr-p0)/max(1e-30,np.linalg.norm(p0)));dq=float(np.linalg.norm(qr-q0)/max(1e-30,np.linalg.norm(q0)))
    need(dc<=1e-12 and dp<=1e-10 and dq<=1e-10,f"routed P2 replay delta c={dc:.4g} p={dp:.4g} q={dq:.4g}")
    return dict(delta_c=float(dc),delta_p_rel=dp,delta_q_rel=dq)

def worker(out,p,ph,i,d,rt,probe):
    rec=p["models"][i];dest=out/"chunks"/f"{i:03d}"
    need(not dest.exists(),"chunk already committed")
    z,old=load_old_predictions(p,rec,d,probe)
    models=d.load_models(rec,Path(p["stage"]),rt);before=d.state_digest(models)
    need(before==z["state_before_sha256"],"model state differs from P2")
    c=np.full((N,2),np.nan+1j*np.nan);pr=np.full((N,2,751),np.nan+1j*np.nan);qr=pr.copy()
    valid=np.zeros((N,2),dtype=bool);errors=[];replays=[]
    for j,r in enumerate(probe):
        for e in (0,1):
            try:
                ce,pe,qe=rt[1].predict(models[e],r["Mach"],r["alpha"])
                need(np.isfinite(ce) and pe.shape==qe.shape==(751,) and np.isfinite(pe).all() and np.isfinite(qe).all(),"invalid predictor fields")
                need(abs(pe[400]-1)<=1e-12,"pressure gauge")
            except Exception:
                errors.append(dict(probe_id=r["probe_id"],expert=e,error=traceback.format_exc(limit=5)))
                if j in old and e==r["routed_expert"]:raise RuntimeError("P10_STOP: routed P2 prediction failed "+r["probe_id"])
                continue
            c[j,e],pr[j,e],qr[j,e],valid[j,e]=ce,pe,qe,True
            if j in old and e==r["routed_expert"]:
                replays.append(dict(probe_id=r["probe_id"],expert=e,**replay_check(ce,pe,qe,old[j])))
        if (j+1)%200==0:print("P10_PROGRESS",rec["model"],rec["seed"],j+1,"/",N,flush=True)
    need(d.state_digest(models)==before and len(replays)==77,"model/checkpoint replay")
    temp=Path(tempfile.mkdtemp(prefix=".P10_",dir=dest.parent))
    np.savez_compressed(temp/"PREDICTIONS.npz",probe_id=np.array([r["probe_id"] for r in probe]),xy=np.array([[r["Mach"],r["alpha"]] for r in probe]),y=Y,c=c,p=pr,q=qr,valid=valid)
    write(temp/"RESULT.json",dict(status="P10_GROUP_OUTPUT_COMPLETE",group=i,model=rec,plan_sha256=ph,worker_sha256=sha(__file__),predictions_sha256=sha(temp/"PREDICTIONS.npz"),n_predictions=N*2,n_valid=int(valid.sum()),errors=errors,routed_P2_replay=replays,state_before_sha256=before,state_after_sha256=d.state_digest(models),environment=dict(python=platform.python_version(),torch=rt[0].__version__,numpy=np.__version__,host=platform.node(),threads=rt[0].get_num_threads(),interop_threads=rt[0].get_num_interop_threads()),reference_labels_read=False,training_updates=0,new_shooting=0,router_changes=0))
    validate_chunk(temp,p,ph,i,probe)
    temp.rename(dest)
    print("P10_GROUP_COMMITTED",rec["model"],rec["seed"],int(valid.sum()),"/",N*2,flush=True)

def validate_chunk(folder,p,ph,i,probe):
    z=read(folder/"RESULT.json")
    need(z["status"]=="P10_GROUP_OUTPUT_COMPLETE" and z["group"]==i and z["model"]==p["models"][i] and z["plan_sha256"]==ph and z["worker_sha256"]==sha(__file__),"chunk identity")
    need(not z["reference_labels_read"] and z["training_updates"]==z["new_shooting"]==z["router_changes"]==0 and z["state_before_sha256"]==z["state_after_sha256"],"inference scope")
    verify(folder/"PREDICTIONS.npz",z["predictions_sha256"])
    with np.load(folder/"PREDICTIONS.npz",allow_pickle=False) as a:arr={k:a[k] for k in a.files}
    need(set(arr)=={"probe_id","xy","y","c","p","q","valid"},"array names")
    need(np.array_equal(arr["probe_id"],[r["probe_id"] for r in probe]) and np.array_equal(arr["xy"],[[r["Mach"],r["alpha"]] for r in probe]) and np.array_equal(arr["y"],Y),"array geometry")
    c,pr,qr,v=arr["c"],arr["p"],arr["q"],arr["valid"]
    need(c.shape==v.shape==(N,2) and v.dtype==np.bool_ and pr.shape==qr.shape==(N,2,751),"array shape")
    need(np.array_equal(np.isfinite(c),v) and np.array_equal(np.isfinite(pr).all(axis=2),v) and np.array_equal(np.isfinite(qr).all(axis=2),v),"array availability")
    need(np.all(abs(pr[v][:,400]-1)<=1e-12),"pressure normalisation")
    need(z["n_predictions"]==N*2 and z["n_valid"]==int(v.sum()) and len(z["errors"])==N*2-z["n_valid"],"outcome coverage")
    need({(x["probe_id"],x["expert"]) for x in z["errors"]}=={(probe[j]["probe_id"],int(e)) for j,e in np.argwhere(~v)},"error identity")
    need(len(z["routed_P2_replay"])==77 and all(x["delta_c"]<=1e-12 and x["delta_p_rel"]<=1e-10 and x["delta_q_rel"]<=1e-10 for x in z["routed_P2_replay"]),"route replay evidence")
    need({(x["probe_id"],x["expert"]) for x in z["routed_P2_replay"]}=={(r["probe_id"],r["routed_expert"]) for r in probe if r["cohort"]=="P2_OVERLAP"},"route canary coverage")
    return z,arr

def fd4(p):
    q=np.full(p.shape,np.nan+1j*np.nan,dtype=np.complex128)
    q[...,2:-2]=(p[...,:-4]-8*p[...,1:-3]+8*p[...,3:-1]-p[...,4:])/(12*.04)
    return q

def relative(a,b,scale):return float(np.linalg.norm(scale*a-b)/np.linalg.norm(b))
def overlap(a,b):
    return float(np.clip(abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)),0,1))

def pair(c0,p0,q0,f0,v0,a0,c1,p1,q1,f1,v1,a1):
    """No reference: symmetric union mask, pressure-derived complex alignment."""
    nan=float("nan")
    out=dict(pair_valid=bool(v0 and v1),cr0=float(c0.real),ci0=float(c0.imag),cr1=float(c1.real),ci1=float(c1.imag),
        delta_cr_signed=nan,delta_ci_signed=nan,delta_cr_abs=nan,delta_ci_abs=nan,delta_c_abs=nan,delta_cr_reg=nan,delta_ci_reg=nan,delta_omega_i_abs=nan,
        positive_both=False,mask_n=0,p_rel_0_to_1=nan,p_rel_1_to_0=nan,p_rel_max=nan,p_overlap=nan,
        q_fd4_rel_0_to_1=nan,q_fd4_rel_1_to_0=nan,q_fd4_rel_max=nan,q_fd4_overlap=nan,
        q_ad_rel_0_to_1=nan,q_ad_rel_1_to_0=nan,q_ad_rel_max=nan,q_ad_overlap=nan,scale_0_to_1_real=nan,scale_0_to_1_imag=nan,
        agreement_strict=False,agreement_canonical=False,agreement_permissive=False)
    if not out["pair_valid"]:return out
    dc=c1-c0
    out.update(delta_cr_signed=float(dc.real),delta_ci_signed=float(dc.imag),delta_cr_abs=float(abs(dc.real)),delta_ci_abs=float(abs(dc.imag)),delta_c_abs=float(abs(dc)),
        delta_cr_reg=float(abs(dc.real)/max(abs(c0.real),abs(c1.real),.05)),delta_ci_reg=float(abs(dc.imag)/max(abs(c0.imag),abs(c1.imag),.05)),delta_omega_i_abs=float(abs(a1*c1.imag-a0*c0.imag)),positive_both=bool(c0.imag>0 and c1.imag>0))
    mask=(abs(Y)<=12+1e-12)&((abs(p0)>.02*np.max(abs(p0)))|(abs(p1)>.02*np.max(abs(p1))))
    out["mask_n"]=int(mask.sum())
    if out["mask_n"]<32:return out
    u,v=p0[mask],p1[mask];a,b=f0[mask],f1[mask];aa,bb=q0[mask],q1[mask]
    if not all(np.isfinite(x).all() and np.linalg.norm(x)>0 for x in (u,v,a,b,aa,bb)):return out
    s01=np.vdot(u,v)/np.vdot(u,u);s10=np.vdot(v,u)/np.vdot(v,v)
    pp=(relative(u,v,s01),relative(v,u,s10));ff=(relative(a,b,s01),relative(b,a,s10));qq=(relative(aa,bb,s01),relative(bb,aa,s10))
    out.update(p_rel_0_to_1=pp[0],p_rel_1_to_0=pp[1],p_rel_max=max(pp),p_overlap=overlap(u,v),
        q_fd4_rel_0_to_1=ff[0],q_fd4_rel_1_to_0=ff[1],q_fd4_rel_max=max(ff),q_fd4_overlap=overlap(a,b),
        q_ad_rel_0_to_1=qq[0],q_ad_rel_1_to_0=qq[1],q_ad_rel_max=max(qq),q_ad_overlap=overlap(aa,bb),scale_0_to_1_real=float(s01.real),scale_0_to_1_imag=float(s01.imag))
    for label,sa,sr,so,pr,qo in [("strict",.005,.05,.001,.1,.95),("canonical",.01,.1,.002,.35,.8),("permissive",.02,.2,.004,.5,.7)]:
        out["agreement_"+label]=bool(out["positive_both"] and out["delta_cr_abs"]<=sa and out["delta_ci_abs"]<=sa and out["delta_cr_reg"]<=sr and out["delta_ci_reg"]<=sr and out["delta_omega_i_abs"]<=so and out["p_rel_max"]<=pr and out["p_overlap"]>=.9 and out["q_fd4_overlap"]>=qo)
    return out

def region(m):return "M0" if m<1 else "M1" if m<1.4 else "M2"
def zone(a):return "LOW_INTERIOR" if a<.095 else "HIGH_INTERIOR" if a>.15 else "OVERLAP_LOWER_ROUTE" if a<=.1 else "OVERLAP_UPPER_ROUTE"

def summarize(table,keys,metrics,flags):
    out=[]
    for k,g in table.groupby(keys,sort=True,dropna=False):
        if not isinstance(k,tuple):k=(k,)
        row=dict(zip(keys,k));row["n"]=len(g)
        for flag in flags:row[flag+"_n"]=int(g[flag].astype(bool).sum());row[flag+"_rate"]=float(g[flag].astype(bool).mean())
        for col in metrics:
            x=g[col].to_numpy(dtype=float);v=x[np.isfinite(x)]
            row[col+"_finite_n"]=len(v);row[col+"_median"]=float(np.median(v)) if len(v) else np.nan
            row[col+"_p95"]=float(np.quantile(v,.95)) if len(v) else np.nan
            row[col+"_max"]=float(np.max(v)) if len(v) else np.nan
        out.append(row)
    import pandas as pd
    return pd.DataFrame(out)

def report(out,p,ph,probe):
    import pandas as pd
    d=imp(HERE/"predict.py","p10_metric_predictor")
    h,c54=d.scorers()
    # Read classical labels only now, after all six outputs have been sealed.
    freeze=read(out/"NUMERICAL_FREEZE.json");need(freeze["plan_sha256"]==ph and freeze["status"]=="P10_ALL_PREDICTIONS_FROZEN","output freeze")
    ref=Path(p["reference"]);verify(ref/"MANIFEST.json",p["source_freeze"]["reference"])
    rm=read(ref/"MANIFEST.json")
    need(rm["status"]=="P2_PRIMARY_ALL_CERTIFIED" and rm["n_primary"]==rm["n_certified"]==2000 and not rm["reserve_used"],"reference gate")
    for n,x in rm["artifacts"].items():verify(ref/n,x)
    spec=pd.read_csv(ref/"SPECTRUM_CERTIFIED.csv",float_precision="round_trip").set_index("sample_id")
    with np.load(ref/"MODES_B_1000.npz",allow_pickle=False) as z:
        pp=z["p_real"]+1j*z["p_imag"];qq=z["q_real"]+1j*z["q_imag"];ids=z["sample_id"]
        need(z["y"].shape==Y.shape and np.allclose(z["y"],Y,rtol=0,atol=1e-12),"reference grid")
    refs={int(sid):(float(spec.loc[sid,"cr"]),float(spec.loc[sid,"ci"]),pp[j],qq[j]) for j,sid in enumerate(ids)}
    p2=Path(p["p2"]);verify(p2/"FINAL/POINTWISE.csv",p["p2_pointwise_sha256"])
    old=pd.read_csv(p2/"FINAL/POINTWISE.csv",float_precision="round_trip");old=old[old.branch=="B"].copy()
    need(len(old)==6000 and not old.duplicated(["model","seed","sample_id"]).any(),"P2 routed population")
    old["zone"]=old.alpha.map(zone);old["region_M"]=old.Mach.map(region)
    lookup=old.set_index(["model","seed","sample_id"])
    need(not (out/"FINAL").exists(),"FINAL exists")
    temp=Path(tempfile.mkdtemp(prefix=".FINAL_",dir=out));(temp/"REVIEW_MODES").mkdir()
    pairs=[];cross=[];accuracy=[];p2_replay_scores=[];error_rows=[]
    gridmap={(r["mach_index"],r["alpha"]):j for j,r in enumerate(probe) if r["cohort"]=="GRID"}
    for i,rec in enumerate(p["models"]):
        folder=out/"chunks"/f"{i:03d}";z,arr=validate_chunk(folder,p,ph,i,probe)
        verify(folder/"RESULT.json",freeze["chunks"][str(i)]["result_sha256"]);verify(folder/"PREDICTIONS.npz",freeze["chunks"][str(i)]["predictions_sha256"])
        c,pr,qr,v=arr["c"],arr["p"],arr["q"],arr["valid"];ff=fd4(pr)
        # Reuse the exact frozen finite difference implementation; check equality.
        need(np.array_equal(ff,h.deriv(pr,.04),equal_nan=True),"native FD4 kernel agreement")
        base=dict(model=rec["model"],seed=rec["seed"])
        for j,r in enumerate(probe):
            metrics=pair(c[j,0],pr[j,0],qr[j,0],ff[j,0],v[j,0],r["alpha"],c[j,1],pr[j,1],qr[j,1],ff[j,1],v[j,1],r["alpha"])
            pairs.append(dict(**base,**r,region_M=region(r["Mach"]),**metrics))
            if r["cohort"]=="P2_OVERLAP":
                sid=r["source_sample_id"];refrow=spec.loc[sid]
                need(refrow.branch=="B" and float(refrow.Mach)==r["Mach"] and float(refrow.alpha)==r["alpha"],"reference coordinate")
                for e in (0,1):
                    score=d.score_one(c[j,e],pr[j,e],qr[j,e],refs[sid],r["alpha"],(h,c54))
                    score["joint"]=bool(score["joint"] and v[j,e])
                    accuracy.append(dict(**base,**r,region_M=region(r["Mach"]),zone=zone(r["alpha"]),expert=e,is_routed=bool(e==r["routed_expert"]),prediction_valid=bool(v[j,e]),**score))
                    if e==r["routed_expert"]:
                        prev=lookup.loc[(rec["model"],rec["seed"],sid)]
                        fields=["spectral","joint","native_joint","ad_joint","common241_joint","strict_joint","permissive_joint"]
                        need(all(bool(score[k])==bool(prev[k]) for k in fields),"P2 route scoring flags")
                        nums=["cr_pred","ci_pred","native_p_rel","native_q_rel","ad_q_rel","native_q_overlap"]
                        need(all(np.isclose(score[k],prev[k],rtol=1e-10,atol=1e-12,equal_nan=True) for k in nums),"P2 routed numerical scoring replay")
                        p2_replay_scores.append(dict(**base,sample_id=sid,joint=bool(score["joint"])))
        for mi in range(104):
            for width in H:
                low=round(CENTER-width,9);high=round(CENTER+width,9)
                j0=gridmap[(mi,low)];j1=gridmap[(mi,high)];jc=gridmap[(mi,.1)]
                r0,r1,rc=probe[j0],probe[j1],probe[jc]
                support="C11_SUPPORTED" if all(r["support"]=="C11_SUPPORTED" for r in (r0,r1,rc)) else "OUTSIDE_C11_SUPPORT"
                for kind,e0,e1 in [("ROUTED_SWITCH",0,1),("SAME_EXPERT_0",0,0),("SAME_EXPERT_1",1,1)]:
                    result=pair(c[j0,e0],pr[j0,e0],qr[j0,e0],ff[j0,e0],v[j0,e0],low,c[j1,e1],pr[j1,e1],qr[j1,e1],ff[j1,e1],v[j1,e1],high)
                    cross.append(dict(**base,mach_index=mi,Mach=rc["Mach"],region_M=region(rc["Mach"]),half_width=width,alpha_low=low,alpha_high=high,comparison=kind,support=support,**result))
        # Compact local audit sample: all exact seam and independent overlap points,
        # plus all offsets at the physically interesting fixed Mach values.
        keep=np.array([j for j,r in enumerate(probe) if r["cohort"]=="P2_OVERLAP" or r["alpha"]==.1 or r["Mach"] in (0.,1.,1.25,1.4,1.493)],dtype=int)
        np.savez_compressed(temp/"REVIEW_MODES"/f"{i:03d}.npz",probe_id=arr["probe_id"][keep],xy=arr["xy"][keep],y=Y,c=c[keep],p=pr[keep],q=qr[keep],valid=v[keep])
        error_rows.extend(dict(**base,**x) for x in z["errors"])
        print("P10_SCORING_COMPLETE",rec["model"],rec["seed"],flush=True)
    need(len(pairs)==7950 and len(cross)==7488 and len(accuracy)==924 and len(p2_replay_scores)==462,"report denominators")
    pairs=pd.DataFrame(pairs);cross=pd.DataFrame(cross);accuracy=pd.DataFrame(accuracy)
    pairs.to_csv(temp/"PAIR_POINTWISE.csv",index=False);cross.to_csv(temp/"CROSSING_POINTWISE.csv",index=False);accuracy.to_csv(temp/"P2_OVERLAP_ACCURACY.csv",index=False)
    pd.DataFrame(p2_replay_scores).to_csv(temp/"P2_ROUTED_SCORE_REPLAY.csv",index=False)
    pd.DataFrame(error_rows,columns=["model","seed","probe_id","expert","error"]).to_csv(temp/"PREDICTION_ERRORS.csv",index=False)
    flags=["pair_valid","positive_both","agreement_strict","agreement_canonical","agreement_permissive"]
    metrics=["delta_cr_abs","delta_ci_abs","delta_c_abs","delta_omega_i_abs","p_rel_max","p_overlap","q_fd4_rel_max","q_fd4_overlap","q_ad_rel_max","q_ad_overlap"]
    g=pairs[pairs.cohort=="GRID"];seam=g[g.alpha==.1]
    summarize(seam,["model","seed","support"],metrics,flags).to_csv(temp/"INTERFACE_SUMMARY.csv",index=False)
    summarize(seam,["model","seed","support","region_M"],metrics,flags).to_csv(temp/"INTERFACE_REGIONS.csv",index=False)
    summarize(g,["model","seed","support","alpha"],metrics,flags).to_csv(temp/"NEIGHBORHOOD_SUMMARY.csv",index=False)
    summarize(cross,["model","seed","support","half_width","comparison"],metrics,flags).to_csv(temp/"CROSSING_SUMMARY.csv",index=False)
    m2=["cr_abs","ci_abs","omega_i_abs","native_p_rel","native_q_rel","native_q_overlap","ad_q_rel"]
    f2=["prediction_valid","spectral","joint","strict_joint","permissive_joint"]
    summarize(accuracy,["model","seed","zone","expert","is_routed"],m2,f2).to_csv(temp/"P2_OVERLAP_SUMMARY.csv",index=False)
    old["prediction_valid"]=old.inference_status=="PREDICTED"
    summarize(old,["model","seed","zone"],m2,f2).to_csv(temp/"P2_ROUTED_INTERIOR_CONTROL.csv",index=False)
    # Pooled descriptive summaries retain seed identity in raw data, no CI from pseudoreplicates.
    summarize(seam,["model","support"],metrics,flags).to_csv(temp/"INTERFACE_POOLED.csv",index=False)
    summarize(cross,["model","support","half_width","comparison"],metrics,flags).to_csv(temp/"CROSSING_POOLED.csv",index=False)
    summarize(accuracy,["model","zone","expert","is_routed"],m2,f2).to_csv(temp/"P2_OVERLAP_POOLED.csv",index=False)
    # Explicit paired outcome categories; do not choose a better router after reference scoring.
    acc=accuracy.pivot(index=["model","seed","source_sample_id","zone"],columns="is_routed",values="joint").reset_index()
    acc=acc.rename(columns={False:"alternate_joint",True:"routed_joint"})
    need(len(acc)==462,"paired P2 accuracy")
    acc["category"]=np.select([acc.routed_joint & acc.alternate_joint,acc.routed_joint & ~acc.alternate_joint,~acc.routed_joint & acc.alternate_joint],["BOTH_PASS","ROUTED_ONLY","ALTERNATE_ONLY"],default="NEITHER_PASS")
    acc.to_csv(temp/"P2_OVERLAP_PAIRED_OUTCOMES.csv",index=False)
    acc.groupby(["model","seed","zone","category"]).size().rename("n").reset_index().to_csv(temp/"P2_OVERLAP_PAIRED_SUMMARY.csv",index=False)
    (temp/"SCOPE.txt").write_text("Grid: descriptive agreement, not reference accuracy, certified physical continuity, or a proof of global continuity. C11 support classification is geometric. Only P2_OVERLAP has independent reference labels; 5 coordinates lower-route and 72 upper-route. No new classical solutions. Cross-interface metrics include physical change over finite alpha intervals; compare same-expert controls and exact-alpha jumps. Both experts evaluated only within observed shared alpha range, not necessarily shared local support at every Mach. Pooled seed rows share coordinates. No modification of router or thresholds on P2. Full numerical arrays remain in chunks; compact review modes are a fixed geometry-only subset.\n")
    artifacts={f.relative_to(temp).as_posix():sha(f) for f in temp.rglob("*") if f.is_file()}
    manifest=dict(status="P10_INTERFACE_SCORED_COMPLETE",plan_sha256=ph,worker_sha256=sha(__file__),protocol_sha256=p["protocol_sha256"],numerical_freeze_sha256=sha(out/"NUMERICAL_FREEZE.json"),artifacts=artifacts,groups=6,probes_per_group=N,grid_points=1248,grid_supported=1234,exact_seam_points=104,exact_seam_supported=103,P2_overlap_coordinates=77,P2_overlap_lower_route=5,P2_overlap_upper_route=72,n_predictions=15900,n_prediction_errors=len(error_rows),n_pair_rows=len(pairs),n_crossing_rows=len(cross),n_P2_accuracy_rows=len(accuracy),n_P2_routed_score_replays=len(p2_replay_scores),review_modes_probes_per_group=int(len(keep)),reference_manifest_sha256=p["source_freeze"]["reference"],training_updates=0,new_shooting=0,router_changes=0,continuity_certified=False)
    write(temp/"MANIFEST.json",manifest)
    temp.rename(out/"FINAL")
    print("P10_INTERFACE_SCORED_COMPLETE",sha(out/"FINAL/MANIFEST.json"),flush=True)

def run(work,out):
    p,ph=prepare(work,out);probe=probes()
    if (out/"FINAL").exists():raise RuntimeError("P10_STOP: FINAL exists; no rerun")
    (out/"chunks").mkdir(exist_ok=True)
    missing=[i for i in range(6) if not (out/"chunks"/f"{i:03d}").exists()]
    if missing:
        d=imp(HERE/"predict.py","p10_original_predictor")
        rt=d.runtime()
        import scipy
        need(np.__version__=="1.24.4" and scipy.__version__=="1.11.4" and rt[0].__version__.split("+")[0]=="2.1.1","canonical runtime")
        need(rt[0].get_num_threads()==rt[0].get_num_interop_threads()==1 and all(os.environ.get(k)=="1" for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"]),"one thread")
        for i in missing:worker(out,p,ph,i,d,rt,probe)
    chunks={}
    for i in range(6):
        folder=out/"chunks"/f"{i:03d}";z,arr=validate_chunk(folder,p,ph,i,probe)
        chunks[str(i)]=dict(result_sha256=sha(folder/"RESULT.json"),predictions_sha256=z["predictions_sha256"])
    f=out/"NUMERICAL_FREEZE.json";freeze=dict(status="P10_ALL_PREDICTIONS_FROZEN",plan_sha256=ph,chunks=chunks,n_predictions=15900,reference_labels_read=False)
    if f.exists():need(read(f)==freeze,"output freeze changed")
    else:write(f,freeze)
    print("P10_ALL_PREDICTIONS_FROZEN",sha(f),flush=True)
    report(out,p,ph,probe)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--work",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    x=a.parse_args();run(x.work.resolve(),x.out.resolve())
