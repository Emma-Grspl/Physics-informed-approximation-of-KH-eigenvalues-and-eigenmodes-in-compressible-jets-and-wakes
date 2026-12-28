#!/bin/bash
# Safe interactive launcher: no set -e and no session termination on errors.
cd "$WORK/Part_III" || { echo 'ERROR: project missing' >&2; return 2 2>/dev/null || exit 2; }
python code/scripts/analysis/c31_cold40_run_v7.py --preflight || { echo 'ERROR: V7 preflight failed' >&2; return 2 2>/dev/null || exit 2; }
DIR=results/analysis/C31_cold40_v7
if [[ -e "$DIR/JOB_IDS_V7.tsv" ]] || compgen -G "$DIR/pointwise/C31V7_*.json" >/dev/null; then
  echo "ERROR: Existing V7 submission or results in $DIR; refusing duplicate" >&2
  return 2 2>/dev/null || exit 2
fi
mkdir -p "$DIR/slurm_logs"
echo 'Submitting guarded smoke tasks 0 (A low alpha) and 20 (B low alpha)'
response=$(sbatch --parsable --array='0,20%2' code/scripts/hpc/C31_COLD40_TASK_V7.slurm) || { echo "ERROR: smoke sbatch failed" >&2; return 2 2>/dev/null || exit 2; }
smoke=${response%%;*}
if [[ ! "$smoke" =~ ^[0-9]+$ ]]; then echo "Invalid smoke ID $response" >&2; return 2 2>/dev/null || exit 2; fi
# The remaining tasks start ONLY if both smoke tasks succeed.
response2=$(sbatch --parsable --dependency="afterok:$smoke" --array='1-19,21-39%3' code/scripts/hpc/C31_COLD40_TASK_V7.slurm)
if [[ $? -ne 0 ]]; then
  echo "WARNING: smoke $smoke was submitted, follow-up submission failed; manual intervention needed" >&2
  printf 'stage\tjob_id\nsmoke\t%s\n' "$smoke" > "$DIR/JOB_IDS_V7.tsv"
  return 1 2>/dev/null || exit 1
fi
rest=${response2%%;*}
if [[ ! "$rest" =~ ^[0-9]+$ ]]; then
  echo "WARNING: invalid follow-up ID; smoke $smoke submitted" >&2
  printf 'stage\tjob_id\nsmoke\t%s\n' "$smoke" > "$DIR/JOB_IDS_V7.tsv"
  return 1 2>/dev/null || exit 1
fi
printf 'stage\tjob_id\nsmoke\t%s\nremaining_afterok\t%s\n' "$smoke" "$rest" > "$DIR/JOB_IDS_V7.tsv"
echo "SUBMITTED C31 V7 smoke=$smoke rest=$rest (afterok smoke); max 3 CPUs tasks, 4h each"
echo 'Follow: bash code/scripts/hpc/C31_COLD40_CHECK_V7.sh'
