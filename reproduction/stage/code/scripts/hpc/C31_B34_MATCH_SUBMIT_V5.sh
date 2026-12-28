#!/bin/bash
set -euo pipefail
cd "$WORK/Part_III"
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_b34_matching_polish_v5.py --preflight
OUT=results/analysis/C31_b34_matching_polish_v5
IDS="$OUT/job_id_v5.txt"
if [[ -e "$IDS" ]] || [[ -d "$OUT/points" ]] || [[ -d "$OUT/slurm_logs" ]]; then
  echo 'Existing V5 submission/results detected; refusing duplicate' >&2
  exit 1
fi
mkdir -p "$OUT/points" "$OUT/slurm_logs"
reply=$(sbatch --parsable code/scripts/hpc/C31_B34_MATCH_POLISH_V5.slurm)
jid=${reply%%;*}
if [[ ! "$jid" =~ ^[0-9]+$ ]]; then
  echo "Unexpected Slurm reply: $reply" >&2
  exit 1
fi
printf '%s\n' "$jid" > "$IDS"
echo "C31 V5 B matching polish -> $jid"
echo 'Follow with: bash code/scripts/hpc/C31_B34_MATCH_CHECK_V5.sh'
