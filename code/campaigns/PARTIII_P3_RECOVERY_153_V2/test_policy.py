"""Pure synthetic unit checks; no scientific data or timings are generated."""
import argparse, copy, importlib.util
from pathlib import Path
import numpy as np
from recover import validator
def main(kit):
    spec=importlib.util.spec_from_file_location("bench",kit/"bench.py")
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    expected=dict(input=dict(model="B50",method="PINN_SEEDED",seed=12345,sample_id=11805),
                  shoot=dict(root_accepted=True,modal_available=True,cr_pred=.7-2e-7,ci_pred=.001),
                  cert=dict(status="REFINED_CERTIFIED",original_certified=False,refined_certified=True,
                            refined_cr=.7,refined_ci=.001))
    r=dict(root_accepted=True,modal_available=True,cr_pred=.7+1e-8,ci_pred=.001)
    c=dict(original_certified=True,refined_certified=False,status="ORIGINAL_CERTIFIED")
    a={k:np.ones((1,376),complex) for k in ("raw","p","q")}
    pp=np.ones(376,complex)*(1+8e-6);pp[25]=1
    x=(r,c,np.ones(376,complex)*(1+2e-5),dict(p=pp,q=np.ones(376,complex)*(1+4.18e-6)))
    events=[];modes=[];f=validator(b,events,modes,b.compare_shooting)
    f(x,expected,a,0)
    assert len(events)==1 and set(events[0]["strict_failures"])=={"raw_root","raw_pressure","certified_pressure","certified_derivative"}
    assert events[0]["certified_output_agreement_diagnostic"]
    bad=copy.deepcopy(x);bad[0]["cr_pred"]=.71
    f(bad,expected,a,0)
    assert not events[-1]["certified_output_agreement_diagnostic"] and "certified_root" in events[-1]["strict_failures"]
    rejected=(dict(root_accepted=False,modal_available=False,cr_pred=None,ci_pred=None),
              dict(original_certified=False,refined_certified=False,status="NO_HISTORICAL_ROOT"),
              np.full(376,np.nan+1j*np.nan),{})
    f(rejected,expected,a,0)
    assert not events[-1]["certified"] and not events[-1]["certified_output_agreement_diagnostic"]
    assert events[-1]["certified_root_delta"] is None
    other=copy.deepcopy(expected);other["input"]["sample_id"]=11806
    try:f(x,other,a,0)
    except RuntimeError as err:assert str(err)=="P3_STOP: raw root replay"
    else:raise AssertionError("non-target bypass")
    invalid=copy.deepcopy(x);invalid[3]["p"][25]=2
    try:f(invalid,expected,a,0)
    except RuntimeError as err:assert "invalid certified gauge" in str(err)
    else:raise AssertionError("invalid mode gauge accepted")
    assert len(events)==len(modes)==3
    print("P3_V2_POLICY_TEST_PASS")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("kit",type=Path);main(a.parse_args().kit.resolve())
