C31 B37 V2, B35-A-initialized PCGrad vs vanilla — pilot only

WHY: V66 showed favorable global first-order PCGrad directions at B35-A but
not at B34. Pilot B37 V1 from B34 did not improve baseline.

INTENT: Compare fresh-Adam PCGrad and vanilla 50-step pilots from the exact
same B35-A step-3000 checkpoint using same seed, C11 splits, 34 original
anchors, 6 weighted losses, positive ci penalty, and learning rate 2e-6.
No B34/B35/B36 checkpoint modification. No model outputs saved. SLURM logs
are the only new results. NO V55 TEST labels for training/selection.

METHODOLOGY: Uses frozen V1 functions for loss construction and groupwise
symmetric paired PCGrad, verified by V1 SHA-256. PCGrad affects encoder and
spectral head only. Logs actual <grad Objective, theta_before-theta_after>
for Adam for spectral, physics and (modal+positivity), all/encoder/spectral
head; positive = first-order decrease on that batch for the actual step.
These diagnostics do not predict changes on held-out validation or finite
step behavior. Adam states are fresh and identical at start of both pilots;
original B35-A optimizer state is not restored.

BASELINE B35-A on C11 validation: spectral 867/1074, modal phase 229/229,
joint 152/229, joint & ci>=0 147/229, neg ci 16/1074, PDE 1.877e-5,
Robin 1.514e-5 (fixed 128 coordinates). No automatic checkpoint promotion.

DEPENDENCIES already installed in Part_III:
 code/scripts/learning/c31_b35_joint_compare_v1.py
 code/scripts/learning/c31_b36_constrained_joint_v1.py
 code/scripts/learning/c31_b37_pcgrad_pilot_v1.py
 B35-A checkpoint / manifest at C31_B35_JOINT_V1/joint34_steps3000_lr2e-05

INSTALL:
 cd "$WORK/Part_III" || exit 1
 unzip -n "$HOME/C31_B37_B35A_50STEP_V2.zip" -d .
 sha256sum -c C31_B37_B35A_V2_SHA256SUMS.txt
 python -B code/scripts/learning/c31_b37_b35a_pilot_v2.py self-test
 python -B code/scripts/learning/c31_b37_b35a_pilot_v2.py preflight

RUN:
 LOGDIR="$PWD/results/analysis/C31_B37_B35A_50STEP_V2/logs";mkdir -p "$LOGDIR"
 JP=$(sbatch --parsable --output="$LOGDIR/PCGRAD_%j.out" --error="$LOGDIR/PCGRAD_%j.err" code/scripts/hpc/C31_B37_B35A_V2.slurm pcgrad 50)
 JV=$(sbatch --parsable --output="$LOGDIR/VANILLA_%j.out" --error="$LOGDIR/VANILLA_%j.err" code/scripts/hpc/C31_B37_B35A_V2.slurm vanilla 50)
 echo "$JP" > "$LOGDIR/PCGRAD_JOBID.txt"; echo "$JV" > "$LOGDIR/VANILLA_JOBID.txt"
 sacct -X -j "$JP,$JV" --format=JobID,State,ExitCode,Elapsed
 cat "$LOGDIR/PCGRAD_${JP}.out";cat "$LOGDIR/VANILLA_${JV}.out"

Stop after 50 steps for comparison. Do NOT launch long training from this kit.
