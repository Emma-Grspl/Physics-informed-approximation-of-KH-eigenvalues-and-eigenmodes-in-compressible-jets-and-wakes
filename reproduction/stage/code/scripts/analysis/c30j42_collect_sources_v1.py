#!/usr/bin/env python3
"""Collect unmodified original sources from $WORK/Part_III for precise adapters.
Does not import or run project code, and will NEVER overwrite a pre-existing bundle.
"""
from pathlib import Path
import argparse, ast, csv, hashlib, io, json, tarfile, time, sys, os
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'C30J42_SOURCE_BUNDLE_20261015.tar.gz'
FILES=[
 'code/scripts/classical/c11a_produce_pressure_modes.py',
 'code/scripts/classical/c11f_produce_recovered_modes.py',
 'code/scripts/classical/c11a_build_modal_manifest.py',
 'code/src/classical_solver/riccati_shooting.py',
 'code/src/classical_solver/modal_reconstruction.py',
 'code/src/classical_solver/mode_symmetry.py',
 'code/src/base_flows/profiles.py',
 'code/scripts/learning/c28s_train_relative_v1.py',
 'code/scripts/learning/c30f0_train_modehead_v1.py',
 'code/scripts/learning/c28s_spectral_audit_v2.py',
 'code/scripts/learning/c28s_modal_audit_impl_wrel0200_v1.py',
 'code/scripts/learning/c28s_full_modal_audit_wrel0200_v1.py',
 'code/scripts/learning/c30f0_spectral_audit_v1.py',
 'code/scripts/learning/c30f0_modal_audit_impl_v1.py',
 'code/scripts/learning/c30f0_full_modal_audit_v1.py',
 'code/models/global_kh_pinn_A_corefactor_spectral_v1.py',
 'assets/anchors/C12d/C12D_ANCHORS_A_N030.csv',
 'assets/anchors/C30f1/C30F1_MODAL_CANDIDATES_A_N012_V1.csv',
 'assets/manifests/classical_global_v1/C11_MODAL_SLICE_MANIFEST.csv',
 'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv',
 'code/scripts/hpc/C11a_modal_production.slurm',
 'classical_ref/spectral/C10/reference_jet_all_full.csv',
]
# C10 table may be large; capture only header and the minimal nearby rows in diagnostic text,
# NEVER include a large C10 table itself. The full original remains untouched.
FILES.remove('classical_ref/spectral/C10/reference_jet_all_full.csv')
SMALL_CSV=['assets/anchors/C12d/C12D_ANCHORS_A_N030.csv',
 'assets/anchors/C30f1/C30F1_MODAL_CANDIDATES_A_N012_V1.csv',
 'assets/manifests/classical_global_v1/C11_MODAL_SLICE_MANIFEST.csv',
 'assets/manifests/classical_global_v1/C11_MODAL_PRODUCTION_INDEX.csv',
 'classical_ref/spectral/C10/reference_jet_all_full.csv']

def tiny_schema():
  result={}
  for name in SMALL_CSV:
    p=ROOT/name
    if not p.is_file():result[name]={'missing':True};continue
    with p.open(newline='') as f:
      rdr=csv.DictReader(f);rows=[row for _,row in zip(range(3),rdr)]
      result[name]={'columns':rdr.fieldnames,'first_three_rows':rows,'size_bytes':p.stat().st_size}
  return result

def ast_signatures():
  result={}
  for name in FILES:
    if not name.endswith('.py') or not (ROOT/name).is_file():continue
    try:
      tree=ast.parse((ROOT/name).read_text())
      result[name]=[{'name':n.name,'lineno':n.lineno,'signature':ast.unparse(n.args)}
       for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    except Exception as e:result[name]={'error':repr(e)}
  return result

def sha(path):
  h=hashlib.sha256()
  with path.open('rb') as f:
    for block in iter(lambda:f.read(2**20),b''):h.update(block)
  return h.hexdigest()

def main():
  if OUT.exists():
    print(f'ARCHIVE EXISTS — refusing overwrite: {OUT}\nSHA256: {sha(OUT)}')
    return 2
  missing=[name for name in FILES if not (ROOT/name).is_file()]
  if missing:
    print('FATAL: required source files missing; archive NOT created:')
    for name in missing:print(' -',name)
    return 2
  entries={name:sha(ROOT/name) for name in FILES}
  metadata={'files_sha256':entries,'ast_signatures':ast_signatures(),
            'schemas':tiny_schema(),'collection_purpose':'exact C30-J42 adapters; no checkpoint or NPZ included'}
  tmp=ROOT/'C30J42_SOURCE_BUNDLE_20261015.tar.gz.partial'
  if tmp.exists():
    print('FATAL: partial file already exists; refusing to overwrite',tmp)
    return 2
  try:
    with tarfile.open(tmp,'w:gz') as tf:
      for name in FILES:tf.add(ROOT/name,arcname=name,recursive=False)
      b=json.dumps(metadata,indent=2,ensure_ascii=False).encode('utf8')
      i=tarfile.TarInfo('C30J42_SOURCE_INSPECTION.json');i.size=len(b)
      tf.addfile(i,io.BytesIO(b))
    os.link(tmp,OUT)  # atomic, fail if concurrent output exists
    tmp.unlink()
  finally:
    if tmp.exists():tmp.unlink()
  print('SOURCE BUNDLE CREATED:', OUT)
  print('SHA256:',sha(OUT))
  print('FILES:',len(FILES),'BYTES:',OUT.stat().st_size)
  return 0
if __name__=='__main__':sys.exit(main())
