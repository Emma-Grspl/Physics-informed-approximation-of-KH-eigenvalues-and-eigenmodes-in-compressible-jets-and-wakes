C31 V56: all-4000 classical reference screening and numerical convergence audit
=========================================================================

SAFETY: DOES NOT MODIFY V55 OR ANY SOURCE CAMPAIGN. DOES NOT READ PINN PREDICTIONS.
Outputs are V56 review metrics and refined modes, not final certified reference labels.

Phase 1, every reference (fast, login CPU):
  python -B code/scripts/analysis/c31_v56_continuity_audit_v1.py --preflight
  python -B code/scripts/analysis/c31_v56_continuity_audit_v1.py --continuity
  python -B code/scripts/analysis/c31_v56_continuity_audit_v1.py --status

Spectral and modal continuity are screened using nearest neighbors within EACH
branch, with 1%-tail and sparse-neighborhood flags. Strong gradients and support
boundaries may explain anomalies; do NOT use flags as an automatic truth label.

Phase 2, full numerical refinement (expensive, each reference gets 3 res-solves):
  python -B code/scripts/analysis/c31_v56_numeric_refinement_v1.py --audit
  sbatch --output="$WORK/Part_III/results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/PILOT_%j.out" \
         --error="$WORK/Part_III/results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/PILOT_%j.err" \
         code/scripts/hpc/C31_V56_NUMERIC.slurm pilot

After pilot confirms solver integration, submit at most 4 concurrent:
  sbatch --array=0-79%4 --output="$WORK/Part_III/results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/NUM_%A_%a.out" \
         --error="$WORK/Part_III/results/analysis/C31_V56_ALL_REFERENCE_AUDIT_V1/NUM_%A_%a.err" \
         code/scripts/hpc/C31_V56_NUMERIC.slurm chunk

No job ID needed:
  python -B code/scripts/analysis/c31_v56_numeric_refinement_v1.py --status
  python -B code/scripts/analysis/c31_v56_numeric_refinement_v1.py --finalize

Numerical settings per point:
  L15 maxstep .2 rtol 1e-12 atol 1e-14
  L15 maxstep .1 rtol 1e-12 atol 1e-14
  L40 maxstep .2 rtol 1e-12 atol 1e-14
All are re-solved from the SAME V55 c; reconstructed modes are compared on y=0..15
after optimal complex scalar alignment. Both eigenvalue delta and modal shape
error are retained; no artificial acceptance threshold is imposed.

Outputs: CONTINUITY_ALL_4000.csv / CONTINUITY_SUMMARY.json,
NUMERIC_RAW_V1/chunk_000..079 .json/.npz,
NUMERIC_CONVERGENCE_ALL_4000.csv / NUMERIC_SUMMARY.json.

Important: A local continuation screen plus seeded numerical refinements cannot by
itself prove global identity of a physical eigenbranch. Inspect all flags, and
only record an independently certified benchmark after an explicit audit verdict.
