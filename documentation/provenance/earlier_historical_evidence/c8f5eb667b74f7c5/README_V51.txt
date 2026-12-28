C31 V51 DIRECT TARGET RECOVERY V1

PURPOSE
  Apply the exact bounded least-squares refinement from the successful V50
  diagnostic to all 24 remaining B points without matching pairs in V48B.
  Neither V49 nor V50 produces scientific output: V51 uses V48B recorded
  donor trace endpoints at the TARGET, as scientifically independent seeds.
  Does not touch 3963 and 3996, the 2 L40 domain-sensitivity cases.

INTEGRITY
  Verifies V46/V47/V48A/V48B through V49 inputs() and fixed geometry SHA.
  No PINN or old V19 labels; no TEST modifications, no QC relaxation.
  Distinct donor IDs, positive c_i, L15 <1e-9, gap <1e-6, original V46
  independent L40/modal QC must all pass. No result overwrite.
  All results are PROVISIONAL until final independent branch/mode certification.
  Preliminary V50 pilot recovered 3576, but V51 still rechecks it.

INSTALL: On Mac transfer zip with scp to jeanzay:~/ ; on Jean-Zay:
  cd "$WORK/Part_III" || exit 1
  unzip -n ~/C31_V51_DIRECT_TARGET_RECOVERY_KIT_V1.zip -d .
  python -B code/scripts/analysis/c31_v51_direct_target_recovery_v1.py --audit

PILOT (recommended for validation of packaging, 3 targets; no scientific files):
  LOGDIR="$PWD/results/analysis/C31_V51_DIRECT_TARGET_RECOVERY_V1/logs"
  mkdir -p "$LOGDIR"
  JOB=$(sbatch --parsable --output="$LOGDIR/PILOT_%j.out" --error="$LOGDIR/PILOT_%j.err" code/scripts/hpc/C31_V51_DIRECT_TARGET_RECOVERY.slurm pilot)
  JOB="${JOB%%;*}"
  sacct -X -j "$JOB" --format=JobID,State,ExitCode,Elapsed
  cat "$LOGDIR/PILOT_${JOB}.out"
  cat "$LOGDIR/PILOT_${JOB}.err"

PRODUCTION (only if pilot satisfactory):
  cd "$WORK/Part_III" || exit 1
  LOGDIR="$PWD/results/analysis/C31_V51_DIRECT_TARGET_RECOVERY_V1/logs"
  # Check no active V51 array / existing outputs before submitting.
  JOB=$(sbatch --parsable --array=0-3%2 --output="$LOGDIR/PROD_%A_%a.out" --error="$LOGDIR/PROD_%A_%a.err" code/scripts/hpc/C31_V51_DIRECT_TARGET_RECOVERY.slurm chunk)
  JOB="${JOB%%;*}"
  echo "JOB=$JOB"
  sacct -X -j "$JOB" --format=JobID,State,ExitCode,Elapsed
  python -B code/scripts/analysis/c31_v51_direct_target_recovery_v1.py --status

INODES
  4 JSON + 4 NPZ scientific files and at most 8 SLURM production logs,
  plus directory entries and temporary atomic output files.

THE CODE WAS SYNTAX-CHECKED OFFLINE but not scientifically run on Jean-Zay.
