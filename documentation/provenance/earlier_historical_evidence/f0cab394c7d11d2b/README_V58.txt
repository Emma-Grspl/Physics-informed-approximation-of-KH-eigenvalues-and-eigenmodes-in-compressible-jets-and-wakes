C31 V58 — PINN-SEEDED SHOOTING ON FINAL V55 TEST — PROVISIONAL

Copies ONLY V57 spectral prediction cr_pred/ci_pred as shooting initial roots.
No training, no selection of seeds by closeness to classical truth. Does not
modify V55/V56/V56B/V57 or the A42/B34 checkpoints. The single negative-ci
B seed is recorded as a seed failure (not clipped).

Provenance: geometry SHA256 2b4ec3f3fa2810b63ec45a414927b773c9113f2a7f055bd60173827c86f93d57
Policy: frozen C30J42 NUM_CONFIG and classical solver fallbacks; independent
L40 residual; C11 L15 modal reconstruction and odd/even QC. The same policy
should be used in V59 random shooting. A successful numerical root is
separate from matching the V55 target eigenpair, defined by |delta c|<1e-5
AND phase aligned modal relative L2<0.07.

Install: unzip -n "$HOME/C31_V58_PINN_SEEDED_SHOOTING_KIT_V1.zip" -d .

cd "$WORK/Part_III" || exit 1
python -B code/scripts/analysis/c31_v58_pinn_seeded_v1.py --preflight
LOGDIR="$PWD/results/analysis/C31_V58_PINN_SEEDED_SHOOTING_V1/logs"
mkdir -p "$LOGDIR"
sbatch --output="$LOGDIR/PILOT_%j.out" --error="$LOGDIR/PILOT_%j.err" \
    code/scripts/hpc/C31_V58_PINN_SEEDED.slurm pilot
cat "$(ls -t "$LOGDIR"/PILOT_*.out | head -1)"
cat "$(ls -t "$LOGDIR"/PILOT_*.err | head -1)"

After pilot confirms actual Jean-Zay integration:
sbatch --array=0-79%4 --output="$LOGDIR/SHOOT_%A_%a.out" \
   --error="$LOGDIR/SHOOT_%A_%a.err" code/scripts/hpc/C31_V58_PINN_SEEDED.slurm chunk

python -B code/scripts/analysis/c31_v58_pinn_seeded_v1.py --status
python -B code/scripts/analysis/c31_v58_pinn_seeded_v1.py --finalize

Results: 80 JSON and NPZ pairs; 4000-row CSV; branch summary. No outputs
are overwritten. Timing is one-start root+independent QC+modal solve plus the
original V57 spectrum-only PINN inference time; model load and scheduling
excluded. V55 reference used only for final scoring, never as a shooting seed.
Pilot exercises A,B,new V54 points and the negative-ci B point when present.

IMPORTANT: V55/V56 continuity-review flags remain; scientific benchmark
acceptance must be decided separately. Numeric root QC is NOT same as correct
branch or reference eigenpair. Random runs will have different attempt counts
and should report both equal-attempt comparisons and fixed-budget comparisons.
