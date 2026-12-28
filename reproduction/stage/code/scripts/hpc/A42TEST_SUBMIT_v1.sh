#!/bin/bash
set -euo pipefail
cd "$WORK/Part_III"
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/a42test_preflight_v1.py
DIR=results/learning/global_pinn/A42_offgrid_v1
IDS="$DIR/A42TEST_job_ids.tsv"
if [[ -e "$IDS" || -e "$DIR/pointwise.csv" || -e results/classical/A42_offgrid_v1/audit.json ]]; then
 echo "Existing A42 off-grid campaign; refusing duplicate submission" >&2; exit 1
fi
mkdir -p "$DIR/slurm_logs"
printf 'stage\tjob_id\n' > "$IDS"
last=""
for stage in CLASSICAL REF_AUDIT EVAL ACCEPT; do
 script="code/scripts/hpc/A42TEST_${stage}_v1.slurm"
 if [[ -n "$last" ]]; then
   reply=$(sbatch --parsable --dependency="afterok:$last" "$script")
 else
   reply=$(sbatch --parsable "$script")
 fi
 jid="${reply%%;*}"
 if [[ ! "$jid" =~ ^[0-9]+$ ]];then echo "Invalid job id for $stage: $reply" >&2;exit 1;fi
 printf '%s\t%s\n' "$stage" "$jid" >> "$IDS"
 echo "$stage -> $jid (afterok ${last:-none})"
 last="$jid"
done
echo "Monitor with: bash code/scripts/hpc/A42TEST_CHECK_v1.sh"
