#!/bin/bash
# Run in project root. Non-destructive, one-time submission; no shell set -e on interactive prompt.
set -u
cd "$WORK/Part_III" || exit 2
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
DIR=results/analysis/C31_onepoint_B34_projected_v2
IDS="$DIR/C31_ONEPOINT_job_ids.tsv"
A="$DIR/A_seed12345_M0600_a0650.json"
B="$DIR/B_seed34567_M0600_a0650.json"
if [[ -e "$IDS" || -e "$A" || -e "$B" ]];then
 echo '[STOP] Existing C31 onepoint jobs/results, refusing repeat.' >&2; exit 3
fi
if ! python code/scripts/analysis/c31_onepoint_preflight_v2.py --branch both;then
 echo '[STOP] Preflight failed; no submission.' >&2;exit 4
fi
mkdir -p "$DIR/slurm_logs" || exit 5
for BR in A B;do
 script="code/scripts/hpc/C31_ONEPOINT_${BR}_v2.slurm"
 if ! reply=$(sbatch --parsable "$script");then
  echo "[STOP] sbatch failed for $BR" >&2;exit 6
 fi
 jid="${reply%%;*}"
 if [[ ! "$jid" =~ ^[0-9]+$ ]];then echo "[STOP] Unexpected job id: $reply" >&2;exit 7;fi
 if [[ ! -e "$IDS" ]];then
   printf 'branch\tjob_id\n' > "$IDS" || exit 8
 fi
 printf '%s\t%s\n' "$BR" "$jid" >> "$IDS" || exit 9
 echo "[SUBMITTED] $BR $jid"
done
bash code/scripts/hpc/C31_ONEPOINT_CHECK_v2.sh
