C31 B37 V3 — Reproduce and preserve ONLY step 1 from the completed B37 V2 pilots.

Rationale:
B37 V2 from B35-A at step 1: PCGrad 887/1074 spectral, 229/229 modal,
160/229 joint+ci>=0, 0 negative ci; vanilla 879/1074 and 156/229.
By step 5 both degraded severely; DO NOT extend the 50-step training.

Requires existing B37-V2 and B36 + B35 sources and original frozen checkpoints.
No V55 TEST labels read for training/selection. C11 is development-only validation.
Output is NEW under results/analysis/C31_B37_B35A_ONE_STEP_REPLAY_V3/<method>/.
No overwrite. Fails closed if original step-1 scores cannot be exactly reproduced.
Saved checkpoint is a development candidate, NOT a certified model and NOT 99%.

Mac:
scp ~/Downloads/C31_B37_B35A_STEP1_REPLAY_V3.zip jeanzay:~/

Jean Zay:
cd "$WORK/Part_III" || exit 1
unzip -n "$HOME/C31_B37_B35A_STEP1_REPLAY_V3.zip" -d .
sha256sum -c C31_B37_V3_SHA256SUMS.txt
python -B code/scripts/learning/c31_b37_b35a_step1_replay_v3.py self-test
python -B code/scripts/learning/c31_b37_b35a_step1_replay_v3.py preflight
LOGDIR="$PWD/results/analysis/C31_B37_B35A_ONE_STEP_REPLAY_V3/logs"
mkdir -p "$LOGDIR"
JP=$(sbatch --parsable --output="$LOGDIR/PCGRAD_%j.out" --error="$LOGDIR/PCGRAD_%j.err" code/scripts/hpc/C31_B37_B35A_STEP1_V3.slurm pcgrad)
JV=$(sbatch --parsable --output="$LOGDIR/VANILLA_%j.out" --error="$LOGDIR/VANILLA_%j.err" code/scripts/hpc/C31_B37_B35A_STEP1_V3.slurm vanilla)
printf '%s\n' "$JP" > "$LOGDIR/PCGRAD_JOBID.txt"
printf '%s\n' "$JV" > "$LOGDIR/VANILLA_JOBID.txt"
sacct -X -j "$JP,$JV" --format=JobID,State,ExitCode,Elapsed
cat "$LOGDIR/PCGRAD_${JP}.out"
cat "$LOGDIR/VANILLA_${JV}.out"
python -B code/scripts/learning/c31_b37_b35a_step1_replay_v3.py verify --method pcgrad
python -B code/scripts/learning/c31_b37_b35a_step1_replay_v3.py verify --method vanilla

No future models are auto-trained and NO conclusions about an independent TEST are made.
