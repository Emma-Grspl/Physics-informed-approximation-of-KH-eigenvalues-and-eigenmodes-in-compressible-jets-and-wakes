C31 V68 -- B37 B35-A deterministic steps 0..5 diagnostic (PCGrad vs Adam)
============================================================================

Scope
-----
- Both methods initialize from the frozen B35-A checkpoint SHA
  8f84cb4e5d5d126aac822467566b6f526a37ed771ff6a61d6740984874a5bf51.
- Exact B37-V2 source and B37-V3 source SHA are verified before GPU work.
- V3 PCGrad/vanilla step-1 checkpoints and manifests are SHA-verified.
- Original B37-V2 minibatch RNG, six losses, gradient construction,
  clip_grad_norm_(max_norm=2), Adam lr=2e-6, starting fresh optimizer,
  and seed 20261122 are used unchanged.
- Each one-step model is compared against its archived V3 checkpoint
  (metric equality and maximum tensor absolute difference <=1e-10).
- C11 development validation only (1074 spectral points, 229 with modes);
  V55 TEST labels are not used. B35 dataset preparation checks coordinate
  overlap against V55 without using TEST labels for fitting/scoring.
- Evaluate steps 0,1,2,3,4,5 separately. Log full C11 spectral accuracy,
  signed real/growth-rate biases, median/P95 errors, physical residuals,
  modal joint pass, train anchor errors, threshold recoveries/losses,
  alpha/Mach regions, actual Adam-update objective dot-products,
  and before/after weighted losses on the IDENTICAL TRAIN minibatch.
- DOES NOT save models or change checkpoints. Writes two small versioned
  C11-only diagnostic artifacts per method: one CSV and one JSON manifest.
  Refuses overwrites of either method output folder.
- GPU V100-32G via gpu_p13, 20 min allocation per job. No long training.

Install
-------
On Mac:
  scp ~/Downloads/C31_V68_B37_STEP1_TO5_DIAGNOSTIC_V1.zip jeanzay:~/
On Jean-Zay:
  cd "$WORK/Part_III" || exit 1
  unzip -n "$HOME/C31_V68_B37_STEP1_TO5_DIAGNOSTIC_V1.zip" -d .
  sha256sum -c C31_V68_SHA256SUMS.txt
  python -B code/scripts/analysis/c31_v68_b37_step1_to5_diagnostic_v1.py self-test
  python -B code/scripts/analysis/c31_v68_b37_step1_to5_diagnostic_v1.py preflight

Run
---
  LOGDIR="$PWD/results/analysis/C31_V68_B37_STEP1_TO5_DIAGNOSTIC_V1/logs"
  mkdir -p "$LOGDIR"
  JP=$(sbatch --parsable --output="$LOGDIR/PCGRAD_%j.out" \
    --error="$LOGDIR/PCGRAD_%j.err" \
    code/scripts/hpc/C31_V68_STEP1_TO5_DIAGNOSTIC_V1.slurm pcgrad)
  JV=$(sbatch --parsable --output="$LOGDIR/VANILLA_%j.out" \
    --error="$LOGDIR/VANILLA_%j.err" \
    code/scripts/hpc/C31_V68_STEP1_TO5_DIAGNOSTIC_V1.slurm vanilla)
  echo "$JP" > "$LOGDIR/PCGRAD_JOBID.txt"
  echo "$JV" > "$LOGDIR/VANILLA_JOBID.txt"

Read
----
  JP=$(cat "$LOGDIR/PCGRAD_JOBID.txt")
  JV=$(cat "$LOGDIR/VANILLA_JOBID.txt")
  sacct -X -j "$JP,$JV" --format=JobID,State,ExitCode,Elapsed
  grep -E 'V68_V3_STEP1_REPRODUCED|V68_STEP|V68_BATCH|V68_CHANGE|V68_ALPHA|V68_COMPLETE' "$LOGDIR/PCGRAD_${JP}.out"
  grep -E 'V68_V3_STEP1_REPRODUCED|V68_STEP|V68_BATCH|V68_CHANGE|V68_ALPHA|V68_COMPLETE' "$LOGDIR/VANILLA_${JV}.out"
  python -B code/scripts/analysis/c31_v68_b37_step1_to5_diagnostic_v1.py status

Interpretation
--------------
An increase of spectral_pass at a single step does not certify 99%.
A positive dot(gradient, old_theta-new_theta) indicates a first-order
improvement on the TRAIN minibatch, not C11. Direct before/after losses on
that same minibatch add a finite-change diagnostic, but do not certify global
physics or generalization. NO C11 labels enter the optimizer.
Do not modify B34, B35, B36, B37-V2, or V3 files.
