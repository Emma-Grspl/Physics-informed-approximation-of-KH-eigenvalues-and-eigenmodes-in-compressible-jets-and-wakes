V57 PINN DIRECT: A42/B34 ON 4000 V55 PROVISIONAL CLASSICAL REFERENCES

WARNING: Branch identity near continuity outliers still requires scientific
review. All V57 errors are labeled PROVISIONAL, even when batch inference works.

Exact frozen checkpoints:
 A42: results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt
 B34: results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt

No V19 imports, no training, no shooting, no changes to V55 or checkpoints.
CPU float64 single-thread inference on same 2000 held-out final TEST coords per branch.
The reference eigenvalues/modes are used exclusively for scoring outside the
model forward calls, never for training or seeding predictions.

To install on Jean-Zay:
 cd "$WORK/Part_III" || exit 1
 unzip -n "$HOME/C31_V57_PINN_DIRECT_AB_KIT_V1.zip" -d .
 python -B code/scripts/analysis/c31_v57_pinn_direct_v1.py --preflight

To submit both branches:
 LOGDIR="$PWD/results/analysis/C31_V57_PINN_DIRECT_AB_V1/logs"
 mkdir -p "$LOGDIR"
 for BR in A B; do
   sbatch --output="$LOGDIR/${BR}_%j.out" --error="$LOGDIR/${BR}_%j.err" \
      code/scripts/hpc/C31_V57_PINN_DIRECT.slurm "$BR"
 done

Results (no job ID needed):
 python -B code/scripts/analysis/c31_v57_pinn_direct_v1.py --status
 tail -n 35 "$(ls -t "$LOGDIR"/A_*.out | head -1)"
 tail -n 35 "$(ls -t "$LOGDIR"/B_*.out | head -1)"

Writes once per branch in results/analysis/C31_V57_PINN_DIRECT_AB_V1/A or B:
 PINN_DIRECT_A_2000.csv / PINN_DIRECT_B_2000.csv
 PINN_MODES_A_2000.npz / PINN_MODES_B_2000.npz
 RUN_SUMMARY.json

Do not use these numbers as final benchmark until the 80 continuity flags
(32 A, 48 B) are adjudicated and the TEST geometry/support disclosure is filed.
