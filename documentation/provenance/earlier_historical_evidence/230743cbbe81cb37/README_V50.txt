C31 V50 read-only numerical pilot

Purpose: three remaining B points (3576,3672,3985) close to the neutral edge.
Tests absolute-scale central-difference Jacobian plus bounded least-squares
on 3 recorded V48B donor-origin endpoint candidates per point. Different
numerical method from scipy.optimize.root(method=hybr) used in V48B/V49.
Uses existing V49 inputs() provenance validation. DOES NOT change frozen
geometry, existing solutions, QC thresholds or accepted result counts.

Installation:
unzip -n ~/C31_V50_NEUTRAL_EDGE_PILOT_KIT_V1.zip -d "$WORK/Part_III"

Run from "$WORK/Part_III":
LOGDIR="$WORK/Part_III/results/analysis/C31_V49_ADAPTIVE_RECOVERY_V1/logs"
JOB=$(sbatch --parsable --output="$LOGDIR/V50_%j.out" --error="$LOGDIR/V50_%j.err" code/scripts/hpc/C31_V50_NEUTRAL_EDGE_PILOT.slurm)
JOB="${JOB%%;*}"
echo "JOB=$JOB"

Read:
sacct -X -j "$JOB" --format=JobID,State,ExitCode,Elapsed
cat "$LOGDIR/V50_${JOB}.out"
cat "$LOGDIR/V50_${JOB}.err"

All results are diagnostic-only; even a pair + V46 QC pass remains provisional
until independent branch, modal, and domain-sensitivity certification.
