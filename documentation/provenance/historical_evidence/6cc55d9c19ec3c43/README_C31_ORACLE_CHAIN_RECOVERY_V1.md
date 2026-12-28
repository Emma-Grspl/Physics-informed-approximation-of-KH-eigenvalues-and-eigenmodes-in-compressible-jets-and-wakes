# C31 V9 guarded oracle chain recovery V1

This is an additional, separately versioned helper. It does NOT change any frozen V9 numerical code, outputs, training checkpoints or scientific QC.

The command `--diagnose` locates the **first** oracle job with Slurm reason `DependencyNeverSatisfied`, identifies its preceding 200-point oracle chunk from the frozen `oracle_full.tsv`, checks every expected previous array task finished, and requires exactly one failed task, exactly one matching missing JSON, and no partial mode file. It refuses to repair when the failed chunk is still in the queue.

The command `--repair` performs all the same validations and, only if they pass, submits **one** original Slurm V9 task with its original offset/index, writes an immutable ID TSV and an exclusive marker, and updates the next chunk to depend on success of the newly submitted repair. Marker intentionally stays: even an interrupted submission/dependency update must never silently trigger duplicate work.

## On Jean Zay

```bash
cd "$WORK/Part_III"
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -B code/scripts/analysis/c31_v9_oracle_chain_recovery_v1.py --diagnose
python -B code/scripts/analysis/c31_v9_oracle_chain_recovery_v1.py --repair
# See output for new job ID and check that job's accounting.
python -B code/scripts/analysis/c31_indep4000_summary_v9.py
```

Do not run --repair until you have checked the indicated failure and partial-output guard; particularly do not allow a missing scientific verification (NO_VERIFIED_REFERENCE) to be treated as an Slurm failure. `SIGKILL` causes should be investigated if recurring.
