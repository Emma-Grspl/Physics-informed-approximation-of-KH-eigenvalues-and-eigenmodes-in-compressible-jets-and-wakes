#!/bin/bash
# User executes once, after preflight. No set -e in the interactive caller.
set -euo pipefail
cd "$WORK/Part_III" || exit 1
ROOT="$PWD"
export PYTHONPATH="$ROOT:$ROOT/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c30j42_deploy_preflight_v1.py
OUT="results/learning/global_pinn/C30J42_joint_v1"
if [[ -e "$OUT/C30J42_slurm_ids.tsv" || -e "$OUT/A_N042_seed12345_steps2000_joint" ]];then
 echo "REFUSING RESUBMISSION: C30J42 output exists" >&2;exit 1
fi
mkdir -p "$OUT/slurm_logs"
ID_FILE="$OUT/C30J42_slurm_ids.tsv"
printf "stage\tjob_id\n" > "$ID_FILE"
last=""
for stage in CLASSICAL REF_AUDIT BUILD SMOKE TRAIN SPECTRAL MODAL ACCEPT; do
 if [[ -n "$last" ]];then
   jid=$(sbatch --parsable --dependency="afterok:$last" "code/scripts/hpc/C30J42_${stage}_v1.slurm")
 else
   jid=$(sbatch --parsable "code/scripts/hpc/C30J42_${stage}_v1.slurm")
 fi
 jid="${jid%%;*}"
 [[ "$jid" =~ ^[0-9]+$ ]] || { echo "Bad sbatch reply for $stage: $jid" >&2;exit 1; }
 printf "%s\t%s\n" "$stage" "$jid" >> "$ID_FILE"
 echo "$stage submitted: $jid (parent=${last:-none})"
 last="$jid"
done
printf '\nTo monitor:\n  bash code/scripts/hpc/C30J42_CHECK_v1.sh\n'
