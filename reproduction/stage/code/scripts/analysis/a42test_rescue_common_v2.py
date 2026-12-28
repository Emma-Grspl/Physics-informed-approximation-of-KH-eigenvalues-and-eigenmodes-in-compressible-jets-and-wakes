"""V2 references: original 76 + independently recovered 4, never overwrite V1."""
from pathlib import Path
from a42test_common_v1 import ROOT, CLASSICAL as ORIGINAL_CLASSICAL, OUT as ORIGINAL_OUT
RESCUE_CLASSICAL = ROOT / 'results/classical/A42_offgrid_rescue_v2'
RESCUE_OUT = ROOT / 'results/learning/global_pinn/A42_offgrid_rescue_v2'
FAILED_IDS = (3, 5, 27, 29)

def source_root(i):
    return RESCUE_CLASSICAL if int(i) in FAILED_IDS else ORIGINAL_CLASSICAL

def ref_mode_path(i):
    return source_root(i) / 'modes' / f'A42TEST_{int(i):03d}.npz'

def ref_diag_path(i):
    return source_root(i) / 'diagnostics' / f'A42TEST_{int(i):03d}.json'
