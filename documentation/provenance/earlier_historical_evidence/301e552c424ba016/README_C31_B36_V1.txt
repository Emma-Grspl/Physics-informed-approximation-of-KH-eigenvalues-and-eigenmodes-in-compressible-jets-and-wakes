C31 B36 CONSTRAINED JOINT V1 (2026-11-22)
========================================
Research-continuation kit, NOT a final certified 99% model.

Baseline
--------
Frozen B34 SHA256:
  b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509
B35 source SHA256 (required unchanged):
  be4194a0247699c9a43b22252e39d211c55c17badba0e19699307e5b0fe61b2f
Frozen B35-A/B used ONLY in comparative fixed-sample PDE/Robin audit;
B36 always restarts from B34.

Research variants (3000 steps Adam LR 5e-6; float64 GPU)
----------------------------------------------------------
stable34:    original 34 spectral+modal TRAIN anchors
balanced162: same + 128 nonvalidation C11 spectral TRAIN references,
             75% original spectral loss / 25% extra spectral loss.

Both: PDE 100; Robin 3; cr 8; ci 6; modal 0.6; negative-ci 100.
The negative-ci loss is adjusted to the mean squared violation of the
actually negative predictions among TRAIN physics, anchors and extra TRAIN
points (not mean over all mostly-positive collocation samples).
Global norm clipping: 2.0. Source B34 checkpoint never altered.

Fixed C11 validation: 1074 spectral labels and 229 modal references,
modal full-grid pressure L2 after phase alignment exactly as V57/V64.
The C11 points belonged to historical B34 physics collocations; thus this is
NOT a fully untouched blind test. V55 TEST is used ONLY for coordinate overlap
exclusion by the installed B35.prepare() source; NOT for training or scoring.
Do NOT optimize based on V55.

Checkpoint selection
--------------------
Periodic (every 250 steps) checkpoint_latest.pt and checkpoint_best.pt saved
atomically to new B36 run directories. best is ONLY written when ALL gates pass:
- strict gain over B34 in joint+positive C11 subset, or tie with improved
  1074-point spectral validation
- 1074 spectral successes >= B34
- modal successes >= B34 minus two (phase-aligned)
- negative ci count on 1074 <= B34
- fixed-sample PDE/Robin MSE <= max(3 x B34 MSE, 1e-4)
These are precommitted RESEARCH diagnostics, NOT physical certification.
Absence of checkpoint_best.pt means no candidate passed the gates; do not
promote checkpoint_latest.pt automatically.

Package install on Jean-Zay
---------------------------
cd "$WORK/Part_III" || exit 1
unzip -n "$HOME/C31_B36_CONSTRAINED_JOINT_V1.zip" -d .
sha256sum -c B36_SHA256SUMS.txt
python -B code/scripts/learning/c31_b36_constrained_joint_v1.py self-test
python -B code/scripts/learning/c31_b36_constrained_joint_v1.py preflight

GPU physics audit (run before pilots/training)
----------------------------------------------
LOGDIR="$PWD/results/learning/global_pinn/C31_B36_CONSTRAINED_JOINT_V1/logs"
mkdir -p "$LOGDIR"
sbatch --output="$LOGDIR/PHYS_%j.out" --error="$LOGDIR/PHYS_%j.err" \
  code/scripts/hpc/C31_B36_CONSTRAINED_JOINT_V1.slurm physics
# Expect B36_PHYSICS_AUDIT_COMPLETE and compare baseline, B35-A, B35-B.

GPU pilots: once physics audit is validated
-------------------------------------------
sbatch --output="$LOGDIR/PILOT34_%j.out" --error="$LOGDIR/PILOT34_%j.err" \
  code/scripts/hpc/C31_B36_CONSTRAINED_JOINT_V1.slurm pilot stable34 5
sbatch --output="$LOGDIR/PILOT162_%j.out" --error="$LOGDIR/PILOT162_%j.err" \
  code/scripts/hpc/C31_B36_CONSTRAINED_JOINT_V1.slurm pilot balanced162 5
# Expect B36_PILOT_COMPLETE for both before production.

Production: only once physics check and pilots PASS
---------------------------------------------------
sbatch --output="$LOGDIR/TRAIN34_%j.out" --error="$LOGDIR/TRAIN34_%j.err" \
  code/scripts/hpc/C31_B36_CONSTRAINED_JOINT_V1.slurm train stable34 3000
sbatch --output="$LOGDIR/TRAIN162_%j.out" --error="$LOGDIR/TRAIN162_%j.err" \
  code/scripts/hpc/C31_B36_CONSTRAINED_JOINT_V1.slurm train balanced162 3000

Follow-up
---------
python -B code/scripts/learning/c31_b36_constrained_joint_v1.py status
sacct -X -j <reported-job-id> --format=JobID,State,ExitCode,Elapsed
Inspect both Slurm STDOUT and STDERR. Terminal print:
  B36_PRODUCTION_COMPLETE ... BEST_STEP ... BEST_SHA ...
If BEST_STEP None: no candidate satisfied guardrails; keep B34.
Do not run V55 TEST, shooting, or promote B36 solely from these scores.
