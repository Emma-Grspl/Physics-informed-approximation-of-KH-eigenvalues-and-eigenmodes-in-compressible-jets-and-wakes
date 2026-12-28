C31 V59 — ONE START RANDOM SHOOTING, SAME V58 SOLVER/QC
=====================================================

First, DIAGNOSE V58: 1908 MODAL_QC_FAILED cases must be understood
before treating 50.28% as an intrinsic PINN-seeded algorithm failure.

Read-only diagnosis:
  cd "$WORK/Part_III" || exit 1
  python -B code/scripts/analysis/c31_v58_modal_failure_diagnostic_v1.py

V59 preflight (no new files):
  python -B code/scripts/analysis/c31_v59_random_shooting_v1.py --preflight

Frozen and comparably scored as V58:
  V55 4000 coordinates and modal references, geometry SHA fixed
  V58 actual solve_with_fallbacks, config, L40 verify and modal QC imported unchanged
  V58 source SHA256 checked (any mismatch stops)
  V59 initial (cr,ci) uniform random in [-0.3,1.3] x [1e-4,0.4],
  deterministic and keyed by MASTER_SEED=20261120 and sample_id
  exactly ONE random initial seed per TEST point (like V58 one PINN seed)
  V58 inner fallback mechanics may try several seeds, identical in both cases
  V55 c and mode are used ONLY AFTER timed shooting for scoring, not seeding
  no PINN predictions in the random optimizer
  V59 reports root-accepted / L40 accepted / all modal QC / spectral target /
  full target separately. Target exactly V58: complex absolute error < 1e-5
  AND phase-aligned mode relative L2 < 0.07 after complete modal QC.

Pilot (must succeed before production):
  LOGDIR="$PWD/results/analysis/C31_V59_RANDOM_SHOOTING_ONE_SEED_V1/logs"
  mkdir -p "$LOGDIR"
  sbatch --output="$LOGDIR/PILOT_%j.out" --error="$LOGDIR/PILOT_%j.err" \
    code/scripts/hpc/C31_V59_RANDOM_ONE_SEED.slurm pilot

Inspect the pilot:
  cat "$(ls -t "$LOGDIR"/PILOT_*.out | head -1)"
  cat "$(ls -t "$LOGDIR"/PILOT_*.err | head -1)"

Production after pilot:
  sbatch --array=0-79%4 --output="$LOGDIR/RAND_%A_%a.out" \
    --error="$LOGDIR/RAND_%A_%a.err" \
    code/scripts/hpc/C31_V59_RANDOM_ONE_SEED.slurm chunk

Later:
  python -B code/scripts/analysis/c31_v59_random_shooting_v1.py --status
  python -B code/scripts/analysis/c31_v59_random_shooting_v1.py --finalize

Output: 80 JSON+NPZ pairs, POINTWISE_V59_4000.csv, SUMMARY_V59.json.
Never overwrites V55 or V58. 4 random initial seeds is a DISTINCT next experiment,
not aggregated into one-seed baseline. Any B modal-QC bug discovered in V58
must be reconciled in a new audit version for BOTH methods; do not secretly
change V58 success definition and only rerun V59.
