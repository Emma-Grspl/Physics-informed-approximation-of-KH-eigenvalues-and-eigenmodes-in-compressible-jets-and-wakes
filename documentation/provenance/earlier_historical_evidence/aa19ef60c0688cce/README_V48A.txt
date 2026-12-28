C31 V48A: reconcile 21 near-pass cases of the V47 pipeline.
Read-only V46 and V47 inputs; no V19 or PINN data. V46/V47 are never edited.

Scientific clarification: V47 silently imposed L40 <1e-8 in addition to V46's
original independent check L40 <1e-6. V48A explicitly records both results.
All 21 candidates are independently re-evaluated using V46 modal QC;
for the 3 consensus-center failures, a further local root polishing is tried,
then the best individually refined root can be checked if polishing stalls.
Even a V48A PASS is PROVISIONAL, not final independent branch certification.

Installation on Jean-Zay, from WORK/Part_III:
  unzip -n ~/C31_V48A_QC_RECONCILE_KIT_V1.zip -d .
  python -B code/scripts/analysis/c31_v48a_qc_reconcile_v1.py --audit
  LOGDIR="$PWD/results/analysis/C31_V48A_QC_RECONCILE_V1/logs"
  mkdir -p "$LOGDIR"
  sbatch --output="$LOGDIR/V48A_%j.out" --error="$LOGDIR/V48A_%j.err" \
      code/scripts/hpc/C31_V48A_QC_RECONCILE.slurm
  python -B code/scripts/analysis/c31_v48a_qc_reconcile_v1.py --status

One CPU job, one scientific JSON and one scientific NPZ, two Slurm logs.
The remaining 68 V47 refinement failures and 9 V46 unpaired points are not
modified and require a distinct local continuation/branch-ID campaign.
