C31 V66 + B37 — CONFLICT GRADIENT STUDY, PILOTS ONLY (2026-11-23)

SCIENTIFIC SCOPE
1. V66: read-only first-order comparison of two update directions (six
   original weighted losses, B34 and B35-A checkpoints). Sources/provenance:
   verified B36 + embedded unmodified V65 gradient audit. No optimizer used.
   Symmetric pairwise PCGrad between S=8 Lcr+6 Lci and P=100 LPDE+3 LRobin,
   applied groupwise to encoder/spectral_head (NOT to mode_head). Add
   C=.6 Lmode+100 Lneg unchanged after projection. This is not generic
   multi-objective PCGrad over all six individual tasks.
2. B37: in-memory, short apples-to-apples pilot from SAME frozen B34 checkpoint,
   SAME 34 original TRAIN anchors, C11 NONvalidation PDE points, Adam learning
   rate 2e-6, same six losses and hard-negative loss; compared methods:
     vanilla: plain sum S+P+C
     pcgrad: symmetric paired S/P projection on encoder and spectral head,
             + unmodified C, normal P+C for modal head.
   Never writes a model/optimizer/checkpoint. This is NOT a production B37.

GUARDRAILS
* Frozen B34, B35, B36 unmodified. No V55 TEST labels used.
* B35/B36 sources verified by SHA. C11 split is prior-physics-touched
  validation, not an untouched final test.
* V66 first-order SGD geometry does not imply Adam pilot success.
* Full training should NOT be launched before reviewing both B37 pilot logs.
* No PDE/Robin guarantees from a projection; both metrics are evaluated.
* Projection may not protect spectral/physics descent after other constraints
  are added. V66 prints both signed g·d scores on the fixed sample.

INSTALL
  scp ~/Downloads/C31_V66_B37_PCGRAD_PILOT_V1.zip jeanzay:~/
  cd "$WORK/Part_III" || exit 1
  unzip -n "$HOME/C31_V66_B37_PCGRAD_PILOT_V1.zip" -d .
  sha256sum -c V66_B37_SHA256SUMS.txt
  python -B code/scripts/analysis/c31_v66_pcgrad_direction_audit_v1.py self-test
  python -B code/scripts/learning/c31_b37_pcgrad_pilot_v1.py self-test
  python -B code/scripts/analysis/c31_v66_pcgrad_direction_audit_v1.py preflight
  python -B code/scripts/learning/c31_b37_pcgrad_pilot_v1.py preflight

V66_GPU_AUDIT (recommend first)
  LOGDIR="$PWD/results/analysis/C31_V66_B37_PCGRAD_V1/logs"; mkdir -p "$LOGDIR"
  JOB=$(sbatch --parsable --output="$LOGDIR/V66_%j.out" --error="$LOGDIR/V66_%j.err" \
    code/scripts/hpc/C31_V66_B37_GPU_PILOT_V1.slurm audit)
  echo "$JOB" > "$LOGDIR/V66_JOBID.txt"
  sacct -X -j "$JOB" --format=JobID,State,ExitCode,Elapsed
  cat "$LOGDIR/V66_${JOB}.out"
  cat "$LOGDIR/V66_${JOB}.err"
  # Expect V66_AUDIT_COMPLETE, COMPLETED/0:0. stderr may contain module notices.

B37 50-STEP PILOTS (ONLY after V66 reviewed)
  LOGDIR="$PWD/results/analysis/C31_V66_B37_PCGRAD_V1/logs"
  JP=$(sbatch --parsable --output="$LOGDIR/PCGRAD_%j.out" --error="$LOGDIR/PCGRAD_%j.err" \
    code/scripts/hpc/C31_V66_B37_GPU_PILOT_V1.slurm pcgrad 50)
  JV=$(sbatch --parsable --output="$LOGDIR/VANILLA_%j.out" --error="$LOGDIR/VANILLA_%j.err" \
    code/scripts/hpc/C31_V66_B37_GPU_PILOT_V1.slurm vanilla 50)
  echo "$JP" > "$LOGDIR/PCGRAD_JOBID.txt"
  echo "$JV" > "$LOGDIR/VANILLA_JOBID.txt"
  sacct -X -j "$JP,$JV" --format=JobID,State,ExitCode,Elapsed
  cat "$LOGDIR/PCGRAD_${JP}.out"; cat "$LOGDIR/VANILLA_${JV}.out"
  cat "$LOGDIR/PCGRAD_${JP}.err"; cat "$LOGDIR/VANILLA_${JV}.err"
  # Expect B37_PILOT_COMPLETE pcgrad / vanilla; no checkpoint.

CHECKPOINT SELECTION
None. Audit and pilots only. Compare C11 VAL_SPEC 1074, phase-aligned
VAL_MODAL 229, JOINT_POS 229, NEG_CI 1074, PDE/Robin fixed-sample diagnostics.
Do not use V55 to tune model or claim final 99% success.
