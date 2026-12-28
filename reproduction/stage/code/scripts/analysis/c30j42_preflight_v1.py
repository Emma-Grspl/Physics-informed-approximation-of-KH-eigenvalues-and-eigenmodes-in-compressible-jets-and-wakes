#!/usr/bin/env python3
"""C30-J42 read-only preflight: does NOT calculate or fabricate references."""
from pathlib import Path
from hashlib import sha256
import argparse, csv, importlib.util, json, sys, ast

ROOT = Path(__file__).resolve().parents[3]
CKPT = ('results/learning/global_pinn/C30F0_modehead_v1_train/'
        'A_N030_seed12345_steps2000_wrel0200_f0mode/checkpoint.pt')
EXPECTED_CKPT='c87a4616154028e723cdf12377409702ccda701b3753f6ab0a91a9d13ccd6d14'
ORIG='assets/anchors/C12d/C12D_ANCHORS_A_N030.csv'
MANIFEST='assets/anchors/C30f1/C30F1_MODAL_CANDIDATES_A_N012_V1.csv'
LOCAL='assets/anchors/C30j42/C30J42_CANDIDATES_A_N012_V1.csv'
SOURCES=[
  'code/scripts/classical/c11a_produce_pressure_modes.py',
  'code/src/classical_solver/riccati_shooting.py',
  'code/src/classical_solver/modal_reconstruction.py',
  'code/src/classical_solver/mode_symmetry.py',
  'code/src/base_flows/profiles.py',
  'code/scripts/learning/c28s_train_relative_v1.py',
  'code/scripts/learning/c30f0_train_modehead_v1.py',
  'code/models/global_kh_pinn_A_corefactor_spectral_v1.py',
]
EXPECTED=[(m,a) for m in (1.675,1.725,1.775,1.825) for a in (1.025,1.075,1.125)]

def sha(path):
  h=sha256()
  with path.open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):h.update(b)
  return h.hexdigest()

def read_csv(path):
  with path.open(newline='') as f:return list(csv.DictReader(f))

def pairs(rows):return [(float(r['Mach']),float(r['alpha'])) for r in rows]

def coordset(xs):return {(round(x,9),round(y,9)) for x,y in xs}

def run():
  problems=[];checks=[]
  def check(condition,detail):
    checks.append(('PASS' if condition else 'FAIL',detail))
    if not condition:problems.append(detail)
  check((ROOT/'code/scripts/classical').is_dir(),f'Project root resolved as {ROOT}')
  for s in SOURCES: check((ROOT/s).is_file(),f'required source {s}')
  for s in (ORIG,MANIFEST,LOCAL):check((ROOT/s).is_file(),f'manifest {s}')
  p=ROOT/CKPT
  if p.is_file():
    actual=sha(p);check(actual==EXPECTED_CKPT,f'C30-F0 checksum {actual} (expected {EXPECTED_CKPT})')
  else:check(False,f'C30-F0 checkpoint missing {p}')
  old=ROOT/ORIG; new=ROOT/LOCAL; original=ROOT/MANIFEST
  if old.is_file():
    try:
      xs=read_csv(old);check(len(xs)==30 and len(coordset(pairs(xs)))==30,'30 unique historical anchors')
      check(all({'Mach','alpha','cr_ref','ci_ref','modal_slice_file'}<=set(x) for x in xs),'historical CSV spectral+modal columns present')
    except Exception as e:check(False,f'historical anchor CSV read: {e}');xs=[]
  else:xs=[]
  for path in (original,new):
    if path.is_file():
      try:
        rows=read_csv(path)
        check(len(rows)==12 and coordset(pairs(rows))==coordset(EXPECTED), f'12 exact off-grid coordinates in {path.relative_to(ROOT)}')
        if xs:check(coordset(pairs(rows)).isdisjoint(coordset(pairs(xs))), f'12 disjoint from original 30 in {path.name}')
      except Exception as e:check(False,f'12 candidate manifest {path.name}: {e}')
  if new.is_file() and original.is_file():
    try:check(coordset(pairs(read_csv(new)))==coordset(pairs(read_csv(original))),'versioned manifest equals frozen candidate coordinates')
    except Exception as e:check(False,f'candidate file comparison: {e}')
  for name in ('numpy','scipy','pandas','torch'):
    check(importlib.util.find_spec(name) is not None, f'Python module importable: {name}')
  for s in SOURCES:
    p=ROOT/s
    if p.is_file():
      try:ast.parse(p.read_text(encoding='utf-8'),filename=str(p));check(True,f'syntax parse: {s}')
      except Exception as e:check(False,f'syntax error in {s}: {e}')
  for state,message in checks:print(f'[{state}] {message}')
  print(f'RESULT: {"PASS" if not problems else "FAIL"} ({len(checks)-len(problems)}/{len(checks)} checks)')
  print('NOTE: A PASS is an environment check ONLY; it does NOT certify numerical shooting, mode or training.')
  return 0 if not problems else 2
if __name__=='__main__':sys.exit(run())
