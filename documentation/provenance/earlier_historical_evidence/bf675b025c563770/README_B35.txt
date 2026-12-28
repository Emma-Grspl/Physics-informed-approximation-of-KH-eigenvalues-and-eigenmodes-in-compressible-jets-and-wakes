C31 B35 V1 — JOINT CONTINUATION of B34 for two comparable experiments

V1 is NEW source code, not a change to B34. Verify exact B34 training/model SHA before execution.
B34 frozen checkpoint SHA: b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509
Existing model source SHA: d0fba3e49b1eea5ca3277c6cf05bfaf5f6c97421d0da83c099db3987e1ed7765
Existing B34 trainer SHA: c61ff3b51e6168f809c2f196fd8e17da2188e63ce5cd6d3e25fc9a34cb515933

KEEP B34 FROZEN. V55 TEST IS NOT USED FOR TRAINING OR SELECTING THE MODEL.
TRAIN original 34 has both spectral and modal labels. 128 new C11 TRAIN candidates
(selected purely geometrically, deterministic) are only spectral labels.
Validation 20% within five alpha strata, deterministic hash of original C11 global_index.
Validation coordinates excluded from *new* PDE collocations and all supervised loss.
An existing C11 modal-index subset is used to report VALIDATION MODAL L2<5% (never optimized).
Historical B34 did use C11 coordinates in its PDE collocations: validation is not completely blind.
Independent new TEST required before final 99% generalization claim.

loss = 100 PDE + 3 Robin + 8 cr + 6 ci + .6 original modal + 100 negativity.
Both variants start from same B34 weights, same optimizer settings, same PDE seed and
same C11 validation data. Variant plus128 balances original 34 and extra 128
at 50/50 inside each spectral term. Other losses remain equal.

Example on Jean Zay (after copying ZIP to ~):
  cd "$WORK/Part_III" || exit 1
  unzip -n "$HOME/C31_B35_JOINT_V1.zip" -d .
  python -B code/scripts/learning/c31_b35_joint_compare_v1.py preflight

  LOGDIR="$PWD/results/learning/global_pinn/C31_B35_JOINT_V1/logs"
  mkdir -p "$LOGDIR"
  sbatch --output="$LOGDIR/PILOT34_%j.out" --error="$LOGDIR/PILOT34_%j.err" \
    code/scripts/hpc/C31_B35_JOINT_V1.slurm pilot joint34 5
  sbatch --output="$LOGDIR/PILOTPLUS_%j.out" --error="$LOGDIR/PILOTPLUS_%j.err" \
    code/scripts/hpc/C31_B35_JOINT_V1.slurm pilot joint34plus128 5

Then examine logs, verify B35_PILOT_COMPLETE for BOTH. Only then submit training:
  sbatch --output="$LOGDIR/TRAIN34_%j.out" --error="$LOGDIR/TRAIN34_%j.err" \
    code/scripts/hpc/C31_B35_JOINT_V1.slurm train joint34 3000
  sbatch --output="$LOGDIR/TRAINPLUS_%j.out" --error="$LOGDIR/TRAINPLUS_%j.err" \
    code/scripts/hpc/C31_B35_JOINT_V1.slurm train joint34plus128 3000

Source, input and outputs are SHA/manifests checked. Preflight, pilot do not write outputs.
Production writes one checkpoint + one manifest per variant after full completion.
At 9-hour SLURM limit, if a job times out without a checkpoint, report logs first;
DO NOT simply re-submit unchanged or resume without analysis.

IMPORTANT: modal objective and PDE constraints are trained in both arms, but C11
validation measures spectral accuracy on ~1075 C11 nonanchor points and modal L2
on a fixed subset of independent C11 nonanchor modes (~200, if available),
while original 34 TRAIN modes are also tracked. The modal validation subset
is still too small to certify a 99% rate; a fresh blinded test and PDE/Robin
audit are required for scientific acceptance.
