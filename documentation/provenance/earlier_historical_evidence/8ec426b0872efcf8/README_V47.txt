C31 V47 / targeted classical MATCH refinement (all 263 V46 unaccepted points with >=2 concordant roots)

From Mac:
  scp ~/Downloads/C31_V47_MATCH_REFINEMENT_KIT_V1.zip jeanzay:~/

On Jean Zay:
  cd "$WORK/Part_III" || exit 1
  unzip -n "$HOME/C31_V47_MATCH_REFINEMENT_KIT_V1.zip" -d .
  python -B code/scripts/analysis/c31_v47_match_refinement_v1.py --audit

If audit says 3728 / 263 / 9, and 14 chunks:
  LOGDIR="$WORK/Part_III/results/analysis/C31_V47_MATCH_REFINEMENT_V1/logs"
  mkdir -p "$LOGDIR"
  JOB=$(sbatch --parsable --array=0-13%4 \
      --output="$LOGDIR/REFINE_%A_%a.out" \
      --error="$LOGDIR/REFINE_%A_%a.err" \
      code/scripts/hpc/C31_V47_MATCH_REFINEMENT.slurm)
  JOB="${JOB%%;*}"; echo "JOB=$JOB"

Status:
  python -B code/scripts/analysis/c31_v47_match_refinement_v1.py --status
  sacct -X -j "$JOB" --format=JobID,State,ExitCode,Elapsed

Each 20-point chunk creates exactly one hashed JSON and one compressed NPZ with successful modes.
No change to V46, no overwrite, no use of V19 or PINNs. Two separate refinements from
V46 accepted roots from distinct C11 source seeds. Optimizer success=False is preserved
as warning and does not automatically invalidate a numerical zero: both local residuals,
root agreement, independent L40 QC and canonical modal QC must pass.

The remaining 9 V46 B points with no concordant accepted root are NOT treated by this
phase. V47 pass is still a provisional classical QC result, not a fully independently
certified TEST label or an automatic replacement for V19.
