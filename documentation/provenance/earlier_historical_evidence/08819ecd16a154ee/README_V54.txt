V54: ONLY 15 replacements of previously unresolved B points. No modification of V46-V52.

On Jean Zay, Part_III:
  unzip -n "$HOME/C31_V54_REPLACE_15_B_20261119.zip" -d .
  python -B code/scripts/analysis/c31_v54_replace_15_b_v1.py --prepare
  cat results/analysis/C31_V54_B15_REPLACEMENTS_V1/REPLACEMENTS_15.csv
  LOGDIR="$PWD/results/analysis/C31_V54_B15_REPLACEMENTS_V1/logs"
  sbatch --output="$LOGDIR/CLASSICAL_%j.out" --error="$LOGDIR/CLASSICAL_%j.err" code/scripts/hpc/C31_V54_B15_CLASSICAL.slurm
Later:
  python -B code/scripts/analysis/c31_v54_replace_15_b_v1.py --status
  cat "$(ls -t "$LOGDIR"/CLASSICAL_*.out | head -1)"
  cat "$(ls -t "$LOGDIR"/CLASSICAL_*.err | head -1)"

Input zones fixed, not inferred from PINNs:
  7 LOW_M_LOW_ALPHA: M in [0.05,0.35], alpha in [0.07,0.28].
  8 MID_M_MID_ALPHA: M in [0.35,0.85], alpha in [0.30,0.65].
Sample IDs fixed at: 3672,3827,3902,3950,3956,3962,3963,3985,3992,3993,3995,3996,3997,3998,3999.
Keep all other 3985 coordinates and outputs. Source-near perturbed C11 positive-ci points,
with TRAIN/TEST distance guards and deterministic seed. These points are deliberately
chosen from regions easier for the classical solver. Disclose the resulting conditional
selection bias; cannot claim uniform-area sampling over the original B support.

Results are only provisional classical QC candidates until an independent certification.
Do NOT present mixed old-geometry V46 references under new V54 hash without audited
assembly and row-wise provenance checks. Do not overwrite old TEST or V46 results.
