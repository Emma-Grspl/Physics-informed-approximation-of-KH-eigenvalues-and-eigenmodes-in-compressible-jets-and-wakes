#!/usr/bin/env bash
set -euo pipefail

# Run manually on Jean Zay. This script is read-only: it does not delete,
# move, extract, or modify any archive.
OUT="${1:-REMOTE_VERIFY_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"

printf 'host=%s\ndate=%s\n' "$(hostname)" "$(date -Is)" > "$OUT/ENVIRONMENT.txt"

verify_path() {
  local p="$1"
  if [ -e "$p" ]; then
    stat "$p" >> "$OUT/STAT.txt"
    if [ -f "$p" ]; then
      shasum -a 256 "$p" >> "$OUT/SHA256.txt"
    else
      printf 'DIRECTORY_NOT_HASHED %s\n' "$p" >> "$OUT/SHA256.txt"
    fi
  else
    printf 'MISSING %s\n' "$p" >> "$OUT/MISSING.txt"
  fi
}

for p in \
  /lustre/fsstor/projects/rech/fdb/usv13rn/Part_III_ARCHIVES/PARTIII_CLEANUP_COLD_V1_20261223/ \
  /lustre/fshomisc/home/rech/gencph01/usv13rn/PARTIII_RELEASE_PLAN_V1_1_20261214_162754.tar.gz \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P2_CLASSICAL_FULL_V1.zip \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P2_DIRECT_PREDICTIONS_V1.zip \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P2_SHOOTING_V1.zip \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P3_CPU_BENCHMARK_V1.zip \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P9_MATCHED_ABLATION_V1.zip \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P10_INTERFACE_V1.zip \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P11_COST_AUDIT_REVIEW_V1_2.tar.gz; do
  verify_path "$p"
done

for a in \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_RELEASE_PLAN_V1_1_20261214_162754.tar.gz \
  /lustre/fshomisc/home/rech/gencph01/usv13rn/PARTIII_RELEASE_PLAN_V1_1_20261214_162754.tar.gz \
  /lustre/fswork/projects/rech/fdb/usv13rn/PARTIII_P11_COST_AUDIT_REVIEW_V1_2.tar.gz; do
  if [ -f "$a" ]; then tar -tf "$a" > "$OUT/$(basename "$a").members.txt"; fi
done

find /lustre -type f \( -name '01_CANONICAL_STAGE.tar.gz' -o -name '02_CAMPAIGNS_AND_DOCUMENTATION.tar.gz' -o -name '03_HOME_PROVENANCE.tar.gz' -o -name '04_COLD_CAMPAIGNS.tar' -o -name '05_HISTORICAL_STORE.tar' \) -print 2>/dev/null | sort > "$OUT/TRANSFER_CONTAINERS_FOUND.txt"
while IFS= read -r p; do [ -n "$p" ] && verify_path "$p"; done < "$OUT/TRANSFER_CONTAINERS_FOUND.txt"

printf 'No deletion or extraction was performed.\n' > "$OUT/READ_ONLY.txt"
echo "$OUT"
