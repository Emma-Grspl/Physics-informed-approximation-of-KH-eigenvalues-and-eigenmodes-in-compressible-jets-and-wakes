# C31 V9 oracle-chain recovery V2

## Problem corrected

V1 queried every historical oracle job with `squeue -h -j <jobid>`. Slurm
returns `slurm_load_jobs error: Invalid job id specified` (exit 1) when
an old completed job is no longer in the active scheduler. This is normal;
its history is available in `sacct`. V1 treated this as a fatal failure,
including for the immediately preceding completed chunk.

V2 changes exactly the **guarded recovery helper**, not frozen C31 V9
scientific code, submission script, sample geometry, reference JSONs, checkpoints,
or benchmark results. It treats only that specific `squeue` exit-1 diagnostic
as a retired job; all other Slurm errors remain fatal. It still verifies full
per-array `sacct` records, only one failed task, exactly one missing oracle
JSON, absent partial mode, a currently blocked downstream array, and no
previous manual or guarded recovery for the sample. At most one task is
submitted per invocation, with a persistent duplicate-prevention lock.

Expected from last known logs: array 1329920 task 17, sample A617
(offset 600 + local task 17), downstream array 1329921. Diagnose again:
results may have changed since this documentation was written.

## Installation (run within `$WORK/Part_III`)

```bash
unzip -n C31_ORACLE_CHAIN_RECOVERY_V2_20261021.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -m pytest -q tests/test_c31_v9_oracle_chain_recovery_v2.py
python -B code/scripts/analysis/c31_v9_oracle_chain_recovery_v2.py --diagnose
```

Only after `DIAGNOSIS PASS` with exactly one failed task:

```bash
python -B code/scripts/analysis/c31_v9_oracle_chain_recovery_v2.py --repair
```

Inspect submitted repair from the emitted job ID via `sacct -X -P -j <id>`;
inspect downstream dependency via `scontrol show job <downstream_id>` and
wait for numerical certification. Do not repeat --repair if a job is recorded.

## Limits

The repeated `FAILED 0:9` at ~2-4 seconds, blank stdout/stderr, and
`.batch CANCELLED 0:9` on several different nodes do **not** prove an OOM.
The root cause of those early SIGKILLs remains unconfirmed. Report repeated
scheduler kills to IDRIS support with example Slurm IDs and node names.
`NO_VERIFIED_REFERENCE` is a scientific non-certification and must never be
reclassified as success by a recovery helper.

Tests are offline Slurm mocks, not an assertion of successful real submission.
