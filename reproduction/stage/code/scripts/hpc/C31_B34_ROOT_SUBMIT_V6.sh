#!/bin/bash
set -euo pipefail
cd "$WORK/Part_III"
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_b34_root_acceptance_v6.py --preflight
OUT=results/analysis/C31_b34_root_acceptance_v6
IDS="$OUT/job_id_v6.txt"
if [[ -e "$IDS" ]] || [[ -e "$OUT/points" ]] || [[ -e "$OUT/slurm_logs" ]]; then
  echo 'Existing V6 submission/results detected; refusing duplicate' >&2
  exit 1
fi
mkdir -p "$OUT/points" "$OUT/slurm_logs"
reply=$(sbatch --parsable code/scripts/hpc/C31_B34_ROOT_V6.slurm)
jid=${reply%%;*}
if [[ ! "$jid" =~ ^[0-9]+$ ]]; then
  echo "Unexpected Slurm reply: $reply" >&2
  exit 1
fi
printf '%s
' "$jid" > "$IDS"
echo "C31 V6 B34 root-tolerance verification -> $jid"
echo 'Follow with: bash code/scripts/hpc/C31_B34_ROOT_CHECK_V6.sh'
