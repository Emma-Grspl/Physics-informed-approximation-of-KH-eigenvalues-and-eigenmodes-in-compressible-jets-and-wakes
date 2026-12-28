#!/bin/bash
# Monitoring (read-only); safe in interactive SSH sessions.
cd "$WORK/Part_III" || { echo 'C30J42: WORK/Part_III unavailable' >&2;return 1 2>/dev/null || exit 1; }
ID_FILE="results/learning/global_pinn/C30J42_joint_v1/C30J42_slurm_ids.tsv"
if [ ! -f "$ID_FILE" ];then echo "Submission IDs not found: $ID_FILE";else
  echo '=== JOBS ==='; squeue -u "$USER" || true
  echo '=== ACCOUNTING ==='
  sed '1d' "$ID_FILE" | while IFS="$(printf '\t')" read -r stage job; do
    echo "--- $stage $job ---"
    sacct -j "$job" --format=JobID,JobName%22,State,ExitCode,Elapsed,MaxRSS -P --noheader | head -12 || true
  done
fi
echo '=== RECENT LOGS ==='
find results/learning/global_pinn/C30J42_joint_v1/slurm_logs -maxdepth 1 -type f \( -name '*.out' -o -name '*.err' \) -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -12 | cut -d' ' -f2- | while IFS= read -r log;do
 echo "--- $log ---";tail -n 12 "$log";done
echo '=== DIAGNOSTICS ==='
for p in results/classical/C30J42_classical_v1/C30J42_classical_audit.json \
 results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/status.json \
 results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/audit/acceptance.json;do
 if [ -f "$p" ];then echo "FOUND $p"; cat "$p" | head -70;fi
done
