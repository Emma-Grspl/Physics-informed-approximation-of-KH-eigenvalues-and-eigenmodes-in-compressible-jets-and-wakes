#!/usr/bin/env bash
# Safe read-only preflight and source collector. No Slurm jobs are launched.
# Run from $WORK/Part_III after extracting the archive there.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
echo "C30-J42 ROOT: $ROOT"
cd "$ROOT" || { echo 'ERROR: invalid project root'; exit 2; }
python code/scripts/analysis/c30j42_preflight_v1.py
preflight_status=$?
if [ "$preflight_status" -ne 0 ]; then
  echo 'ERROR: preflight failed; bundle collection may still be possible if only Python modules are missing.'
fi
python code/scripts/analysis/c30j42_collect_sources_v1.py
collect_status=$?
if [ "$collect_status" -ne 0 ]; then
  echo 'ERROR: bundle collection did not succeed; inspect above failures.'
fi
if [ "$preflight_status" -ne 0 ] || [ "$collect_status" -ne 0 ]; then exit 2; fi
echo 'PASS: source files collected; no scientific jobs started.'
