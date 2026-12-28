#!/usr/bin/env python3
"""P3 timing-only recovery. All strict replay checks remain measured; one
preidentified non-reproduction is recorded, not converted into a scientific pass."""
import argparse
import importlib.util
import json
import math
import os
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH_SHA = "0a1d7fd10c7ece4661208e21b03ab66f7d952ff316f17d54e0f690d6b0048a8c"
TARGET = ("B50", "PINN_SEEDED", 12345, 11805)
TASK = 153
ATTEMPT = 596
FOLDER = "shooting/0153"
POLICY = "P3_TASK153_OBSERVED_TIMING_WITH_REPLAY_AUDIT_V2"
STATUS = "P3_CPU_BENCHMARK_COMPLETE_WITH_DECLARED_REPLAY_VARIATION"


def target(expected):
    r = expected["input"]
    return (r["model"], r["method"], r["seed"], r["sample_id"]) == TARGET


def finite_complex(cr, ci):
    if cr is None or ci is None:
        return None
    z = complex(cr, ci)
    return z if math.isfinite(z.real) and math.isfinite(z.imag) else None


def delta(a, z):
    return float(abs(a-z)) if a is not None and z is not None else None


def relative(a, z):
    if a is None:
        return None
    if not np.isfinite(a).all() or not np.isfinite(z).all():
        return None
    v = float(np.linalg.norm(a-z) / max(1e-30, np.linalg.norm(z)))
    return v if math.isfinite(v) else None


def le(v, t):
    return v is not None and v <= t


def validator(b, events, modes, original):
    def check(result, expected, arrays, j):
        if not target(expected):
            return original(result, expected, arrays, j)
        row, c, raw, extra = result
        s, oc = expected["shoot"], expected["cert"]
        b.need(oc["status"] == "REFINED_CERTIFIED" and oc["refined_certified"], "P2 target changed")
        accepted = bool(row["root_accepted"])
        modal = bool(row["modal_available"])
        certified = bool(c["original_certified"] or c["refined_certified"])
        b.need(not (c["original_certified"] and c["refined_certified"]), "contradictory certificate")
        b.need(raw.shape == (376,) and bool(np.isfinite(raw).all()) == modal, "target raw availability")
        current_raw = finite_complex(row["cr_pred"], row["ci_pred"])
        b.need(not accepted or (current_raw is not None and current_raw.imag > 0), "invalid accepted root")
        b.need(not certified or (accepted and modal), "certificate without raw solution")
        current_cert = None
        if certified:
            current_cert = finite_complex(c["refined_cr"], c["refined_ci"]) if c["refined_certified"] else current_raw
            b.need(current_cert is not None and current_cert.imag > 0, "invalid certified root")
            for name in ("p", "q"):
                b.need(extra[name].shape == (376,) and np.isfinite(extra[name]).all(), "invalid certified field "+name)
            b.need(abs(extra["p"][25]-1) <= 1e-12, "invalid certified gauge")
        raw_d = delta(current_raw, finite_complex(s["cr_pred"], s["ci_pred"]))
        cert_d = delta(current_cert, finite_complex(oc["refined_cr"], oc["refined_ci"]))
        raw_p = relative(raw if modal else None, arrays["raw"][j])
        cert_p = relative(extra.get("p") if certified else None, arrays["p"][j])
        cert_q = relative(extra.get("q") if certified else None, arrays["q"][j])
        # Every original P3 replay criterion remains at exactly its original limit.
        checks = dict(availability=(accepted == s["root_accepted"] and modal == s["modal_available"] and certified),
                      raw_root=le(raw_d,1e-7),raw_pressure=le(raw_p,1e-6),
                      certified_root=le(cert_d,1e-7),certified_pressure=le(cert_p,1e-6),
                      certified_derivative=le(cert_q,1e-6))
        try:
            original(result, expected, arrays, j)
            strict = "PASS"
        except RuntimeError as exc:
            strict = str(exc)
            b.need(strict in {
                "P3_STOP: P2 numerical availability/certification changed",
                "P3_STOP: raw root replay",
                "P3_STOP: raw pressure replay",
                "P3_STOP: certified root replay",
                "P3_STOP: certified mode replay p",
                "P3_STOP: certified mode replay q",
            }, "unexpected replay exception: "+strict)
        # An additional informational scale comparison, not a P3 replay pass
        # and not a new certification or a recalculated P2 success label.
        close = bool(certified and le(cert_d,1e-7) and le(cert_p,1e-3) and le(cert_q,1e-3))
        event = dict(physical_id=ATTEMPT,sample_id=11805,model="B50",seed=12345,
                     repeat_index=len(events),strict_P3_check=strict,strict_checks=checks,
                     strict_failures=[k for k,v in checks.items() if not v],
                     root_accepted=accepted,modal_available=modal,certified=certified,
                     raw_root_delta=raw_d,raw_pressure_relative_delta=raw_p,
                     certified_root_delta=cert_d,certified_pressure_relative_delta=cert_p,
                     certified_derivative_relative_delta=cert_q,
                     certified_output_agreement_diagnostic=close,
                     P2_certificate=oc["status"],current_certificate=c["status"],
                     P2_raw_cr=s["cr_pred"],P2_raw_ci=s["ci_pred"],
                     P2_certified_cr=oc["refined_cr"],P2_certified_ci=oc["refined_ci"],
                     raw_cr=current_raw.real if current_raw is not None else None,
                     raw_ci=current_raw.imag if current_raw is not None else None,
                     certified_cr=current_cert.real if current_cert is not None else None,
                     certified_ci=current_cert.imag if current_cert is not None else None)
        events.append(event)
        missing = np.full(376,np.nan+1j*np.nan,dtype=np.complex128)
        modes.append(dict(raw=raw.copy(),p=np.array(extra["p"],copy=True) if certified else missing.copy(),
                          q=np.array(extra["q"],copy=True) if certified else missing.copy()))
        print("P3_REPLAY_OBSERVATION",json.dumps(event,sort_keys=True,allow_nan=False),flush=True)
    return check


def load_bench(kit):
    spec = importlib.util.spec_from_file_location("original_p3",kit/"bench.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    b.verify(kit/"bench.py",BENCH_SHA)
    return b


def check_plan(b, out):
    p, ph = b.plan(out)
    b.need(p["shooting_tasks"][TASK] == [593,594,595,596] and p["repetitions"] == 7, "unexpected task mapping")
    b.need([i for i in p["shooting_tasks"][TASK] if target(p["archived"][str(i)])] == [ATTEMPT], "target mapping changed")
    b.need(TASK not in p["pilot_tasks"] and len(p["shooting_tasks"]) == 217, "unexpected pilot mapping")
    b.need(p["archived"][str(ATTEMPT)]["cert"]["status"] == "REFINED_CERTIFIED", "unexpected archived target certificate")
    b.verify(out/"expected/0153.npz",p["expected_modes"][str(TASK)])
    return p,ph


def commit_recovery(b,out,folder,records,meta,events,modes,p,ph):
    b.need(folder == FOLDER and len(events) == len(modes) == 7, "seven target repeats required")
    b.need(len(records) == 28 and {(int(r["physical_id"]),int(r["repeat"])) for r in records} ==
           {(i,v) for i in p["shooting_tasks"][TASK] for v in range(7)}, "complete task repetitions")
    b.need(not (out/folder).exists(), "committed output exists")
    # Same atomic directory-commit semantics as bench.commit, plus replay evidence.
    dest = out/folder
    temp = Path(tempfile.mkdtemp(prefix=".P3_rec153_",dir=dest.parent))
    b.csvwrite(temp/"TIMINGS.csv",records)
    np.savez_compressed(temp/"REPLAY_MODES.npz",
                        **{name:np.stack([m[name] for m in modes]) for name in ("raw","p","q")})
    note = dict(policy=POLICY,runner_sha256=b.sha(__file__),original_worker_sha256=BENCH_SHA,
                plan_sha256=ph,target=dict(model=TARGET[0],method=TARGET[1],seed=TARGET[2],
                sample_id=TARGET[3],physical_id=ATTEMPT),events=events,
                strict_limits=dict(root_abs=1e-7,p_rel=1e-6,q_rel=1e-6),
                informational_certified_agreement_limits=dict(root_abs=1e-7,p_rel=1e-3,q_rel=1e-3),
                informational_limit_origin="C53 numerical modal convergence scale; no new scientific certification",
                all_target_strict_replay=all(e["strict_P3_check"]=="PASS" for e in events),
                all_target_certified_output_agreement=all(e["certified_output_agreement_diagnostic"] for e in events),
                replay_modes_sha256=b.sha(temp/"REPLAY_MODES.npz"),
                archived_modes_sha256=p["expected_modes"][str(TASK)],
                numerical_solver_changed=False,P2_results_changed=False,
                prior_failed_jobs=[92128,134326],runner_source=Path(__file__).read_text())
    b.write(temp/"RESULT.json",dict(meta,status="P3_SHOOTING_TIMED_WITH_DECLARED_REPLAY_VARIATION",
                                    rows=len(records),timings_sha256=b.sha(temp/"TIMINGS.csv"),recovery=note))
    temp.rename(dest)
    print("P3_TASK153_V2_COMMITTED",flush=True)


def validate_recovery(b,out,p,ph):
    z = b.validate_result(out,FOLDER,p,ph,28)
    note = z["recovery"]
    b.need(note["policy"]==POLICY and note["runner_sha256"]==b.sha(__file__) and
           note["plan_sha256"]==ph and len(note["events"])==7,"V2 recovery receipt")
    b.need(note["archived_modes_sha256"]==p["expected_modes"][str(TASK)],"archived modes binding")
    b.verify(out/FOLDER/"REPLAY_MODES.npz",note["replay_modes_sha256"])
    timing = [r for r in b.rows(out/FOLDER/"TIMINGS.csv") if int(r["physical_id"])==ATTEMPT]
    b.need(len(timing)==7 and [int(r["repeat"]) for r in timing]==list(range(7)),"target timings")
    for e,r in zip(note["events"],timing):
        b.need(e["repeat_index"]==int(r["repeat"]) and e["physical_id"]==ATTEMPT and
               r["cert_status"]==e["current_certificate"] and (r["certified"]=="True")==e["certified"],
               "timing versus replay receipt")
    return note


def qualified_write(b,note,original,path,m):
    """Qualify the manifest BEFORE the original atomic FINAL directory publish."""
    if Path(path).name != "MANIFEST.json":
        return original(path,m)
    import pandas as pd
    root = Path(path).parent
    b.need(m["status"]=="P3_CPU_BENCHMARK_COMPLETE" and m["panel_logical_attempts"]==864,"original report contract")
    table = pd.read_csv(root/"SHOOTING_LOGICAL_MEDIANS.csv")
    excluded = table[(table.branch=="B") & (table.sample_id==11805)]
    b.need(len(excluded)==16 and len(table)==864,"matched sensitivity panel")
    subset = table[~((table.branch=="B") & (table.sample_id==11805))]
    keys = ["model","method","seed"]
    sensitivity = subset.groupby(keys).agg(n=("end_to_end_s","size"),
                          median_s=("end_to_end_s","median"),p95_s=("end_to_end_s",lambda x:x.quantile(.95)),
                          mean_s=("end_to_end_s","mean")).reset_index()
    b.need(len(subset)==848 and len(sensitivity)==27,"sensitivity coverage")
    sensitivity.to_csv(root/"SHOOTING_PANEL_SUMMARY_WITHOUT_11805.csv",index=False)
    rr = [dict(e,strict_checks=json.dumps(e["strict_checks"],sort_keys=True),
               strict_failures=";".join(e["strict_failures"])) for e in note["events"]]
    b.csvwrite(root/"REPLAY_VARIATIONS.csv",rr)
    scope = root/"TIMING_SCOPE.txt"
    with scope.open("a") as f:
        f.write("Post-hoc declared replay exception: B50/PINN_SEEDED/12345/sample11805. "
                "All actual timings and solver certificate outcomes retained; none relabelled. "
                "Original strict thresholds are still reported, not relaxed. "
                "The full panel is an observed timing benchmark, not an unqualified strict replay of P2. "
                "Matched sensitivity excludes sample11805 from ALL 16 branch-B groups, not only the affected model. "
                "Use the sensitivity table to assess robustness. P2 scientific results unchanged.\n")
    m.update(status=STATUS,replay_variation=note,
             target_strict_replay_pass=note["all_target_strict_replay"],
             target_certified_output_agreement_diagnostic=note["all_target_certified_output_agreement"],
             matched_sensitivity=dict(excluded_branch="B",excluded_sample_id=11805,
                 excluded_logical_observations=16,remaining_logical_observations=848,
                 file="SHOOTING_PANEL_SUMMARY_WITHOUT_11805.csv"),
             full_panel_timing_is_observed=True,unqualified_strict_replay_claim=False)
    m["artifacts"]={f.name:b.sha(f) for f in root.iterdir() if f.is_file() and f.name!="MANIFEST.json"}
    original(path,m)


def main(mode,kit,out):
    b = load_bench(kit)
    p,ph = check_plan(b,out)
    if mode == "retry":
        b.need(not (out/FOLDER).exists() and not (out/"FINAL").exists(),"retry output already present")
        events=[];modes=[]
        b.compare_shooting=validator(b,events,modes,b.compare_shooting)
        b.commit=lambda o,f,r,m:commit_recovery(b,o,f,r,m,events,modes,p,ph)
        b.shooting_worker(out,TASK)
        validate_recovery(b,out,p,ph)
    else:
        note=validate_recovery(b,out,p,ph)
        original=b.write
        b.write=lambda path,m:qualified_write(b,note,original,path,m)
        b.report(out)
        manifest=out/"FINAL/MANIFEST.json"
        m=b.read(manifest)
        b.need(m["status"]==STATUS,"qualified manifest")
        for name,h in m["artifacts"].items():b.verify(manifest.parent/name,h)
        print(STATUS,b.sha(manifest),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("mode",choices=["retry","report"])
    x=a.parse_args()
    main(x.mode,Path(os.environ["KIT"]).resolve(),Path(os.environ["OUT"]).resolve())
