C31 V48B - Classical-only local continuation for the 77 unresolved B points

INPUT: fixed V46 geometry / 200 classical chunks, 14 V47 chunks, 1 V48A chunk.
Sources: classically computed B candidate roots with V46/V47/V48A QC only.
No PINN or V19 values used. Originals never rewritten. Results remain provisional.

1. cd "$WORK/Part_III"
2. unzip -n "$HOME/C31_V48B_LOCAL_CONTINUATION_KIT_V1.zip" -d .
3. python -B code/scripts/analysis/c31_v48b_local_continuation_v1.py --audit
4. sbatch --output="$WORK/Part_III/results/analysis/C31_V48B_LOCAL_CONTINUATION_V1/PILOT_%j.out" --error="$WORK/Part_III/results/analysis/C31_V48B_LOCAL_CONTINUATION_V1/PILOT_%j.err" code/scripts/hpc/C31_V48B_LOCAL_CONTINUATION.slurm pilot
   (create output directory before sbatch, e.g. mkdir -p results/analysis/C31_V48B_LOCAL_CONTINUATION_V1)
5. If pilot satisfactory, submit --array=0-3%2 with different output/error names.
6. python -B code/scripts/analysis/c31_v48b_local_continuation_v1.py --status

Pilot prints diagnostics only; no new scientific results are written. Four production
chunks write one JSON + one NPZ each using V46 atomic serializer. No old TEST
will be overwritten or removed.

The two candidate paths from distinct classical origins must converge to same
root and pass the original V46 independent modal QC. Remaining failures are
not silently discarded. A future independent branch/domain audit is required.
