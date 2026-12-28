"""Synthetic full-size P10 report verification. No real model execution."""
import importlib.util, tempfile, json, os, copy, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path.cwd()
KIT=ROOT/"PARTIII_P10_INTERFACE_V1"
def imp(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
b=imp(KIT/"p10.py","p10_test")
geo=imp(KIT/"freeze_geometry.py","p10_geometry_test")
rr,meta=geo.build()
assert len(rr)==1325 and meta["grid_supported"]==1234 and meta["seam_supported"]==103
probe=b.probes()
y=b.Y;u=np.exp(-.15*(y*y-1));q=-.3*y*u;f=b.fd4(u)
c=.7+.12j
a=b.pair(c,u,q,f,True,.1,c,2j*u,2j*q,2j*f,True,.1)
assert a["agreement_strict"] and a["p_rel_max"]<1e-14 and a["q_fd4_rel_max"]<1e-14
a=b.pair(c,u,q,f,True,.1,c+.1j,u,q,f,True,.1)
assert not a["agreement_canonical"] and a["delta_ci_abs"]>.09
a=b.pair(c,u,q,f,False,.1,c,u,q,f,True,.1)
assert not a["pair_valid"] and not a["agreement_canonical"]
d=imp(KIT/"predict.py","p10_original_scoring_test");h,c54=d.scorers()
ref=ROOT/"p2_reference_review"/"FINAL"
spec=pd.read_csv(ref/"SPECTRUM_CERTIFIED.csv",float_precision="round_trip").set_index("sample_id")
with np.load(ref/"MODES_B_1000.npz",allow_pickle=False) as z:
    pp=z["p_real"]+1j*z["p_imag"];qq=z["q_real"]+1j*z["q_imag"];sids=z["sample_id"]
refs={int(sid):(float(spec.loc[sid,"cr"]),float(spec.loc[sid,"ci"]),pp[j],qq[j]) for j,sid in enumerate(sids)}
old0=pd.read_csv(ROOT/"p2_direct_review/FINAL/POINTWISE.csv",float_precision="round_trip")
old0=old0[old0.branch=="B"].copy()
models=[r for r in b.read(KIT/"CHECKPOINTS.json") if r["branch"]=="B"]
with tempfile.TemporaryDirectory(prefix="P10_SYNTHETIC_") as td:
    root=Path(td);out=root/"out";out.mkdir();(out/"chunks").mkdir()
    p2=root/"p2";(p2/"FINAL").mkdir(parents=True)
    ph="a"*64
    cc=np.full((b.N,2),np.nan+1j*np.nan);pr=np.full((b.N,2,751),np.nan+1j*np.nan);qr=pr.copy();valid=np.ones((b.N,2),dtype=bool)
    errors=[dict(probe_id=probe[0]["probe_id"],expert=1,error="SYNTHETIC FORCED ERROR")]
    for j,r in enumerate(probe):
        for e in (0,1):
            if r["cohort"]=="GRID":
                z=.7+.1j+.001*e+.0001*r["Mach"]
                v=u.astype(complex);w=q.astype(complex)
            else:
                rcr,rci,v,w=refs[r["source_sample_id"]]
                z=complex(rcr,rci)+(0 if e==r["routed_expert"] else .0001j)
            cc[j,e]=z;pr[j,e]=v;qr[j,e]=w
    valid[0,1]=False;cc[0,1]=np.nan+1j*np.nan;pr[0,1]=np.nan+1j*np.nan;qr[0,1]=np.nan+1j*np.nan
    canaries=[dict(probe_id=r["probe_id"],expert=r["routed_expert"],delta_c=0.,delta_p_rel=0.,delta_q_rel=0.) for r in probe if r["cohort"]=="P2_OVERLAP"]
    old=old0.copy()
    # Synthetic routed predictions are the reference, so synthetic P2 metrics
    # are regenerated consistently. No scientific result file is edited.
    for j,r in enumerate(probe):
        if r["cohort"]!="P2_OVERLAP":continue
        e=r["routed_expert"];score=d.score_one(cc[j,e],pr[j,e],qr[j,e],refs[r["source_sample_id"]],r["alpha"],(h,c54))
        mask=old.sample_id==r["source_sample_id"]
        for col,val in score.items():
            if col in old:old.loc[mask,col]=val
    old.to_csv(p2/"FINAL/POINTWISE.csv",index=False)
    p=dict(models=models,reference=str(ref),source_freeze={"reference":b.sha(ref/"MANIFEST.json")},p2=str(p2),p2_pointwise_sha256=b.sha(p2/"FINAL/POINTWISE.csv"),protocol_sha256=b.sha(KIT/"PROTOCOL.json"))
    # Test the original worker driver with deterministic stub predictions.
    oldmap={j:(cc[j,r["routed_expert"]],pr[j,r["routed_expert"]],qr[j,r["routed_expert"]]) for j,r in enumerate(probe) if r["cohort"]=="P2_OVERLAP"}
    stub=SimpleNamespace(load_models=lambda r,s,rt:[0,1],state_digest=lambda m:"synthetic_state")
    old_loader=b.load_old_predictions
    b.load_old_predictions=lambda *args:({"state_before_sha256":"synthetic_state"},oldmap)
    xyindex={(r["Mach"],r["alpha"]):j for j,r in enumerate(probe)}
    assert len(xyindex)==b.N
    def prediction(e,m,a):
        j=xyindex[m,a]
        if not valid[j,e]:raise RuntimeError("SYNTHETIC FORCED ERROR")
        return cc[j,e],pr[j,e],qr[j,e]
    rt=(SimpleNamespace(__version__="synthetic",get_num_threads=lambda:1,get_num_interop_threads=lambda:1),SimpleNamespace(predict=prediction))
    p["stage"]=str(root)
    b.worker(out,p,ph,0,stub,rt,probe)
    b.load_old_predictions=old_loader
    # Share the synthetic arrays for all six groups; each receipt is distinct.
    original=out/"chunks/000";src=b.read(original/"RESULT.json")
    for i,rec in enumerate(models[1:],1):
        folder=out/"chunks"/f"{i:03d}";folder.mkdir();(folder/"PREDICTIONS.npz").symlink_to(original/"PREDICTIONS.npz")
        b.write(folder/"RESULT.json",dict(src,group=i,model=rec))
    chunks={}
    for i in range(6):
        folder=out/"chunks"/f"{i:03d}";z,_=b.validate_chunk(folder,p,ph,i,probe)
        chunks[str(i)]={"result_sha256":b.sha(folder/"RESULT.json"),"predictions_sha256":z["predictions_sha256"]}
    b.write(out/"NUMERICAL_FREEZE.json",dict(status="P10_ALL_PREDICTIONS_FROZEN",plan_sha256=ph,chunks=chunks,n_predictions=15900,reference_labels_read=False))
    b.report(out,p,ph,probe)
    m=b.read(out/"FINAL/MANIFEST.json")
    assert m["status"]=="P10_INTERFACE_SCORED_COMPLETE" and m["n_predictions"]==15900 and m["n_prediction_errors"]==6 and m["n_crossing_rows"]==7488 and m["n_P2_accuracy_rows"]==924
    for name,digest in m["artifacts"].items():b.verify(out/"FINAL"/name,digest)
    a=pd.read_csv(out/"FINAL/INTERFACE_SUMMARY.csv")
    assert len(a)==12 and a.n.sum()==624
    a=pd.read_csv(out/"FINAL/P2_OVERLAP_PAIRED_OUTCOMES.csv")
    assert len(a)==462
    print("P10_SYNTHETIC_FULL_WORKER_REPORT_PASS",m["review_modes_probes_per_group"])
print("P10_LOCAL_GEOMETRY_AND_METRIC_TEST_PASS")
