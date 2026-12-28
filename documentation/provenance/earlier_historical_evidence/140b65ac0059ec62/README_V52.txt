C31 V52 — pilot of damped Newton central-difference correction on 12 V51 unpaired B points

Why: after V51 3985/4000 provisional QC candidates. V51 still lacks two confirmed roots
on 12 B points; 3993 has a confirmed pair but L40 fails. 3963 and 3996 already
failed L40 in V48B. These 3 L40 cases are excluded from V52 automatic acceptance.

The new method (central-difference Jacobian + line search + several finite difference
scales) differs from HYBR and V50 least_squares. This is a research pilot, not a
certification. Neither the number of recoveries nor performance is known in advance.
Each PASS needs positive growth, 2 distinct original classical donor IDs, pair gap
< 1e-6, L15 < 1e-9, independent L40 < 1e-6, and 376-point mode QC.

Installed relative to $WORK/Part_III. Never overwrite originals.

PRE-FLIGHT:
python -B code/scripts/analysis/c31_v52_damped_newton_v1.py --audit

PILOT (recommended first; logs only):
LOGDIR="$PWD/results/analysis/C31_V52_DAMPED_NEWTON_V1/logs"; mkdir -p "$LOGDIR"
JOB=$(sbatch --parsable --output="$LOGDIR/PILOT_%j.out" --error="$LOGDIR/PILOT_%j.err" code/scripts/hpc/C31_V52_DAMPED_NEWTON.slurm pilot)
JOB="${JOB%%;*}"; echo "V52_PILOT_JOB=$JOB"

If results promising, PRODUCTION (three groups of four, max two concurrent):
JOB=$(sbatch --parsable --array=0-2%2 --output="$LOGDIR/PROD_%A_%a.out" --error="$LOGDIR/PROD_%A_%a.err" code/scripts/hpc/C31_V52_DAMPED_NEWTON.slurm chunk)
JOB="${JOB%%;*}"; echo "V52_PROD_JOB=$JOB"

STATUS:
python -B code/scripts/analysis/c31_v52_damped_newton_v1.py --status

Safety: do NOT run production before pilot is checked; all source data remain
unchanged; no manipulation of V19, no PINN predictions; still need independent
spectral, branch-continuity, modal and finite-domain certification.
