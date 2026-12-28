C31 B38 V1 — Gated short PCGrad pilot with spectral stability on TRAIN-only coordinates

SCIENTIFIC SCOPE
  - Controlled five-step pilot; 1 step is reproduced bit-exactly from frozen B37-V3,
    then only steps 2–5 are newly proposed.
  - Two variants: guard (train-only acceptance and line search); protected (same
    acceptance plus frozen step-1 spectral teacher on 512 NONVALIDATION physics
    coordinates, weighted 100, plus trust-region p95 |Δc| <= 4e-4).
  - Six original weighted losses and PCGrad on encoder/spectral head retained.
  - Each candidate is a fractional Adam update with factors 1,.5,.25,.125,
    .0625,.03125. Reject all => rollback parameters AND Adam moments.
  - Prespecified gate uses only 34 TRAIN anchors, 128 C11 spectral TRAIN references,
    34 anchor modal modes, 512 unlabeled nonvalidation collocations and 128 fixed
    physical residual points. Full C11 validation of 1,074 and 229 modes is used
    ONLY to report metrics after acceptance/rejection, never for optimization/gating.
  - V55 TEST coordinates are used by frozen B35.prepare only for disjointness
    checks; TEST labels are never used for training or model selection.
  - C11 has already been investigated historically and is development data;
    this pilot cannot establish a blind 99% generalization result.
  - No trained checkpoints or original project files modified or overwritten.
    Only RUN_MANIFEST.json diagnostics under new B38 output directories.
  - If both variants reject all further steps, that is an informative negative
    result; do not relax the gates after inspecting validation outcomes.

ONE-TIME INSTALL (Mac):
  scp ~/Downloads/C31_B38_GUARDED_SPECTRAL_PILOT_V1.zip jeanzay:~/

JEAN ZAY: cd "$WORK/Part_III" first
  unzip -n "$HOME/C31_B38_GUARDED_SPECTRAL_PILOT_V1.zip" -d .
  sha256sum -c C31_B38_SHA256SUMS.txt
  python -B code/scripts/analysis/c31_b38_guarded_spectral_pilot_v1.py self-test
  python -B code/scripts/analysis/c31_b38_guarded_spectral_pilot_v1.py preflight

JOBS:
  LOGDIR="$PWD/results/analysis/C31_B38_GUARDED_SPECTRAL_PILOT_V1/logs"
  mkdir -p "$LOGDIR"
  for METHOD in guard protected; do
    J=$(sbatch --parsable --output="$LOGDIR/${METHOD}_%j.out" --error="$LOGDIR/${METHOD}_%j.err" code/scripts/hpc/C31_B38_GUARDED_SPECTRAL_V1.slurm "$METHOD") || exit 1
    echo "$J" > "$LOGDIR/${METHOD}_JOBID.txt"
    echo "$METHOD: $J"
  done

RESULTS:
  for METHOD in guard protected; do
    J=$(cat "$LOGDIR/${METHOD}_JOBID.txt")
    sacct -X -j "$J" --format=JobID,State,ExitCode,Elapsed
    grep -E 'B38_START|B38_STEP|B38_PILOT_COMPLETE' "$LOGDIR/${METHOD}_${J}.out"
    cat "$LOGDIR/${METHOD}_${J}.err"
  done
  python -B code/scripts/analysis/c31_b38_guarded_spectral_pilot_v1.py status

Preflight relies on pre-existing frozen B35, B36, B37-V2/V3 and V68 sources and
checkpoints. If an expected hash fails, stop and inspect instead of force-editing.

LIMITS: this is a deliberately conservative diagnostic, not B38 certified model
training. Both C11 spectral and modal statistics are development metrics only.
