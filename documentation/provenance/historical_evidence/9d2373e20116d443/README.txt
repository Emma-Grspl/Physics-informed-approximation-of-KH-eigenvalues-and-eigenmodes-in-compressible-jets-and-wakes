C31 V16 CLASSICAL CERTIFICATION KIT
==================================

Prerequisite: results/analysis/C31_V16_CLASSICAL_CERTIFICATION_V1
must already contain classical_tasks_124.csv and manifest_v1.json,
and results/analysis/C31_V16_COORDINATES_REBUILD_V1 must contain
coordinates_4000_v1.csv and TEST_A_2000.csv and TEST_B_2000.csv.

Transfer C31_V16_KIT.tar.gz to Jean Zay, then:

cd "$WORK/Part_III"
# Verify kit will not overwrite existing project source files:
for x in code/scripts/analysis/c31_oracle_certify_v16.py code/scripts/hpc/C31_ORACLE_CERTIFY_V16.slurm submit_c31_v16.sh status_c31_v16.sh; do
  if [ -e "$x" ]; then echo "STOP: already exists: $x"; fi
done
# If all four paths are absent, extract with no file overwrites:
tar -xzf ~/C31_V16_KIT.tar.gz -C "$WORK/Part_III" --keep-old-files --strip-components=1

python -B code/scripts/analysis/c31_oracle_certify_v16.py --preflight
bash submit_c31_v16.sh
bash status_c31_v16.sh

Results are immutable within the campaign: use a new version for retries.
Original V9/V15/C11 and TEST_A/B inputs are read only.
