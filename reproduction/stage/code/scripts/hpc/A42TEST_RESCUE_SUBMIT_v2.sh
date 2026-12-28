#!/bin/bash
# No set -e on user's interactive session. This is a standalone batch-submitter.
set -euo pipefail
cd "$WORK/Part_III"
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/a42test_rescue_preflight_v2.py
OUT=results/learning/global_pinn/A42_offgrid_rescue_v2
IDS="$OUT/A42TEST_RESCUE_job_ids_v2.tsv"
if [[ -e "$IDS" || -e "$OUT/pointwise.csv" || -e results/classical/A42_offgrid_rescue_v2/audit.json ]]; then
  echo 'Existing A42 rescue V2 campaign; no duplicate submission' >&2;exit 1
fi
for i in 3 5 27 29; do
  if [[ -e "results/classical/A42_offgrid_rescue_v2/modes/A42TEST_$(printf '%03d' "$i").npz" ||
        -e "results/classical/A42_offgrid_rescue_v2/diagnostics/A42TEST_$(printf '%03d' "$i").json" ]];then
     echo "V2 result $i exists, refusing duplicate submission" >&2;exit 1
  fi
done
mkdir -p "$OUT/slurm_logs"
# Create IDs only after every preflight check passed.
printf 'stage	job_id
' > "$IDS"
last=''
for stage in CLASSICAL REF_AUDIT EVAL ACCEPT;do
  script="code/scripts/hpc/A42TEST_RESCUE_${stage}_v2.slurm"
  if [[ -n "$last" ]];then
    reply=$(sbatch --parsable --dependency="afterok:$last" "$script")
  else
    reply=$(sbatch --parsable "$script")
  fi
  jid="${reply%%;*}"
  if [[ ! "$jid" =~ ^[0-9]+$ ]]; then echo "Bad job ID $reply" >&2;exit 1;fi
  printf '%s	%s
' "$stage" "$jid" >> "$IDS"
  echo "$stage -> $jid"
  last="$jid"
done
