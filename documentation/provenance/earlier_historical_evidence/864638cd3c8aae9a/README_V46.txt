C31 V46 - 4000 NEW COORDINATES (2000 A V2, 2000 B V1) - CLASSICAL ONLY

New, isolated path: results/analysis/C31_V46_UNIFORM_TEST_AB_V1/
No writes into V9/V19/V20/V22/V23/V31/V33/V36/V37 or frozen models.
The classical solver is a versioned copy of the V31 V2 runner (not an edit of V31),
with: new geometry & output, fixed manifest, and a C11 CSV read cache per Slurm task.
Same scientific numerical routines, seed policy and QC thresholds as V31 V2.

On Mac, transfer two CSV geometries + this ZIP into ~/ on Jean-Zay.
Install ZIP at $WORK/Part_III using unzip -n -d .
Place two CSVs in housekeeping/v46_inputs/ on WORK.

1. python -B housekeeping/v46/prepare_test_v46.py
2. python -B code/scripts/analysis/c31_v46_classical_candidates_v1.py --audit
3. sbatch code/scripts/hpc/C31_V46_CLASSICAL_PILOT.slurm
   Two pilot tasks (chunk 0 and 100), one point from each branch.
   Check completed jobs and both pilot JSON reports have n_candidates=1.
4. sbatch code/scripts/hpc/C31_V46_CLASSICAL_RAW.slurm
   200 chunks of 20 points; 8 concurrent CPU tasks by default.
5. python -B code/scripts/analysis/c31_v46_classical_candidates_v1.py --status

WARNING: CLASSICAL_CANDIDATE_QC_PASS is provisional, not equivalent to
V19 reference certification. Every sample must be counted; never silently
remove failed points. Final TEST files and matching modal archives must
be assembled/certified before making V46 active and before old V19/V31
campaigns are archived and retired from WORK.
