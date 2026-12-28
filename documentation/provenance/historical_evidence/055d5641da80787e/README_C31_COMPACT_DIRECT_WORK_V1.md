# C31 COMPACT DIRECT WORK V1

**Goal**: C31 JSON pointwise reports, numerical modes, and future oracle/benchmark/score outputs live in one transactional SQLite file on WORK. V9 and V11 frozen scripts are untouched. No STORE.

## Install

Copy this ZIP to `$WORK/Part_III/`, `cd "$WORK/Part_III"`, run `unzip -n C31_COMPACT_DIRECT_WORK_V1_20261027.zip`.

## Step 1 — migrate existing files and free inodes

Only when no C31 job appears in `squeue -u "$USER"`:

```bash
python -B code/scripts/analysis/c31_compact_migrate_v1.py --migrate-and-compact
```

This scans and validates all JSON and NPZ, copies them byte-for-byte to a SQLite database, checks all stored bytes again, creates a second SQLite backup and a tar.gz of historic Slurm logs **on WORK**, checks again that no C31 Slurm job is in the queue, and then deletes only the validated legacy pointwise JSON, NPZ, and log files. Original geometry, checkpoints, code, submit journals, manifests and metadata remain. On error before the cleanup phase, none of the originals is deleted. If the cleanup phase is interrupted, the database retains all scientific bytes and is restorable.

**Output**: `results/analysis/C31_independent4000_COMPACT_v1/c31_results.sqlite` and `c31_results_at_migration.sqlite`, `C31_legacy_slurm_logs_v1.tar.gz`, `c31_results.lock`.

## Step 2 — submit future tasks directly to the DB

```bash
C31_PROGRESSIVE_APPROVE=YES python -B code/scripts/analysis/c31_progressive_restart_v12_compact.py --kind oracle --submit
```

Also supported: `--kind benchmark` and `--kind score` (after prerequisites available), `--plan` instead of `--submit`. V12 checks V10/V11/V12 submission journals to prevent re-submission of previously submitted samples without a report, and allows only one C31 batch in flight. It uses the unchanged V9 geometry, checkpoints, numerical pipelines, target definitions and timing procedures. Slurm job arrays are 50 tasks max, running 2 concurrently, but only 2 text log files per array rather than 2 per task.

Updated progress command:

```bash
python -B code/scripts/analysis/c31_indep4000_summary_compact_v1.py
```

**Important**: Once step 1 is complete, do not restart from the old V11 script. The old V11 looks for deleted per-point JSON, while V12 reads the DB.

### Restore original per-point files if absolutely needed

When no C31 jobs are running:

```bash
python -B code/scripts/analysis/c31_compact_migrate_v1.py --restore-originals
```

DB is unchanged; exact original JSON/NPZ and archived legacy Slurm logs are restored on WORK. Restoring increases inode usage.

## Testing

```bash
python -m unittest discover -s tests -p 'test_c31_compact_direct_work_v1.py' -v
```

The archive's tests cover atomic mode+JSON writes, SHA byte validation, migration, deletion, restoration, rejection of inconsistent numeric modes. This SQLite data format supports scalar JSON bytes **and** compressed NPZ bytes, not just flattened numerical CSV. SQLite is serialized with an `fcntl.flock` lock on the same Lustre filesystem and uses the rollback journal (not WAL).
