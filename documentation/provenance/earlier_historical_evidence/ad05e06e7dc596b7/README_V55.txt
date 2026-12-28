C31 V55 PROVISIONAL QC CONSOLIDATION -- READ FIRST

This DOES NOT certify an independent classical reference. It assembles exactly one
provisional QC candidate per final TEST coordinate from:
  V46: 3728, V47: 174, V48A: 21, V48B: 51, V51: 11, V54: 15.

Only V54's 15 replacement coordinates are allowed to differ from V46.
All source JSON/NPZ SHA256 digests are verified, geometry hashes must agree,
per-point (M,alpha,branch) must match final V54, modes must have finite (376,)
values with the y=1 gauge, all modal QC checks must be true and L40 < 1e-6.
No shooting, PINN evaluation, or model training is performed.

Install once on Jean Zay:
  cd "$WORK/Part_III" || exit 1
  unzip -n "$HOME/C31_V55_CONSOLIDATE_QC_KIT_V1.zip" -d .
  python -B code/scripts/analysis/c31_v55_consolidate_qc_v1.py --audit

If audit passes:
  python -B code/scripts/analysis/c31_v55_consolidate_qc_v1.py --assemble
  python -B code/scripts/analysis/c31_v55_consolidate_qc_v1.py --status

New files (4 total):
  results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/
    CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv
    MODES_A_2000_QC_PROVISIONAL.npz
    MODES_B_2000_QC_PROVISIONAL.npz
    MANIFEST_V55_QC_PROVISIONAL.json

No files from V46/V47/V48A/V48B/V51/V54 are written, moved or deleted.
The new output directory is created only after all source audits pass and
refuses any overwrite.

Required before publication and benchmark activation:
 - independent classical certification (including branch identity and modal continuity)
 - domain sensitivity checks for small alpha and weakly growing modes
 - audit separation from TRAIN and old V19 as per earlier frozen geometry
 - disclose selection bias: 15 B coordinates were chosen in easier regions;
   final B dataset is not an unconditional uniform-area draw.
