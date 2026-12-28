# C31 V8 — versioned recovery of V7 environment/launch issue

**Only use this if the previous V7 job arrays are no longer running and the existing V7 results are incomplete.** Never remove or overwrite V7 files or its `JOB_IDS_V7.tsv`.

Scientific policy: identical to V7. Changes are exclusively new V8 filenames, V8 results destination, preflight Python project-root bootstrapping before Torch import, and PYTHONPATH export in the interactive submit/check wrappers. This is **NOT a new scientific protocol**, still 40 historical C11 calibration points with newly designed cold-start deterministic seeds, **not** the unavailable C9 historical producer. All model checkpoints remain frozen.

Files installed under `code/scripts/analysis/*_v8.py`, `code/scripts/hpc/*_V8.sh` and `tests/test_c31_cold40_v8.py`. Output: `results/analysis/C31_cold40_v8/`. Does not touch V7.

After inspecting old jobs and confirming no useful remaining runs:
```bash
cd "$WORK/Part_III"
unzip -l C31_COLD40_ENV_RECOVERY_V8_20261019.zip
unzip -n C31_COLD40_ENV_RECOVERY_V8_20261019.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -m pytest -q tests/test_c31_cold40_v8.py
python -B code/scripts/analysis/c31_cold40_run_v8.py --preflight
bash code/scripts/hpc/C31_COLD40_SUBMIT_V8.sh
bash code/scripts/hpc/C31_COLD40_CHECK_V8.sh
python -B code/scripts/analysis/c31_cold40_summary_v8.py
```

Slurm policy unchanged: CPU account `fdb@cpu`, smoke array `0,20%2` with remaining points held by afterok dependency; <=3 parallel tasks, 4 h per task. No source or results overwrite allowed. If V7 has partial valid outputs and you want to avoid rerunning them, **do not** launch the whole V8 without first designing a selective continuation workflow; the fallback V8 currently reproduces all 40 cases in its own directory.
