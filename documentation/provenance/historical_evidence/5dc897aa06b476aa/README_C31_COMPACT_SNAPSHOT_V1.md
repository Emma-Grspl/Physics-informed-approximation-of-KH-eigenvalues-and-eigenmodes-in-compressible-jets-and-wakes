# C31 V9 — snapshot compact V1 (2026-10-26)

## Scope

Creates a **read-only snapshot of V9 scientific results on STORE**. It NEVER
moves, changes, deletes or overwrites the original V9 files on WORK. Frozen
scripts/checkpoints/configuration are left untouched. Adds only new versioned
scripts `c31_compact_snapshot_v1.py` and `C31_COMPACT_SNAPSHOT_V1.slurm`.

V9/V11 and V9 score scripts directly read one JSON per point; deleting any of
those source files before scoring is complete would break scientific work.

## Contents of each new snapshot directory on STORE

- `oracle.csv`, `benchmark.csv`, `continuation.csv`, `scores.csv`:
  all JSON keys become columns. Nested arrays/maps are serialized as JSON
  strings in cells, so their content stays available, even where the columns
  are not directly numeric. The original raw JSON is preserved separately.
- `modes.npz`: six arrays of float64 modes (y, p_real, p_imag for oracle and
  PINN), with `oracle_sample_id`, `oracle_branch`, `pinn_sample_id`,
  `pinn_branch` identifying matrix rows.
- `raw_results.zip`: byte-for-byte original JSON/NPZ content, as well as the
  three frozen geometry/route/manifest files. The ZIP excludes `slurm_logs`,
  `slurm_ids`, code and external checkpoints (these remain on WORK or separately
  archived).
- `RAW_SHA256SUMS.tsv`: original file SHA256 hashes and sizes.
- `snapshot_manifest.json`: counts, provenance, preview vs final status.
- `EXPORT_SHA256SUMS.txt`: hashes of all generated snapshot artifacts.

Every source read is checked for changes during read. ZIP CRC and raw content
hashes are verified before publishing the output directory. A PREVIEW is **not
atomic across simultaneously running jobs** and cannot be used to justify
removing anything from WORK.

## Installation and tests (Jean Zay)

```bash
cd "$WORK/Part_III"
unzip -n C31_COMPACT_SNAPSHOT_V1_20261026.zip
module load pytorch-gpu/py3/2.1.1
python -m unittest discover -s tests -p 'test_c31_compact_snapshot_v1.py' -v
```

## Optional preview while C31 jobs are running

```bash
cd "$WORK/Part_III"
JOB=$(sbatch --parsable \
  --output="$HOME/P3CMPCT_%j.out" --error="$HOME/P3CMPCT_%j.err" \
  code/scripts/hpc/C31_COMPACT_SNAPSHOT_V1.slurm)
echo "JOB=$JOB"
squeue -j "$JOB"
sacct -X -P -j "$JOB" --format=JobID,State,ExitCode,Elapsed
[ -n "$JOB" ] && tail -50 "$HOME/P3CMPCT_${JOB}.out"
[ -n "$JOB" ] && tail -50 "$HOME/P3CMPCT_${JOB}.err"
```

This is only a preview: it may detect a transient partial write and stop. The
source files are never modified. If the job fails, inspect the diagnostics
and only retry after the conflicting writer finishes. A failed snapshot can
leave a `.partial` directory **on STORE**, which must not be removed without
review.

## Final consolidation (AFTER all oracle, benchmark, continuation AND scores are complete)

```bash
cd "$WORK/Part_III"
JOB=$(sbatch --parsable \
  --output="$HOME/P3CMPCT_%j.out" --error="$HOME/P3CMPCT_%j.err" \
  code/scripts/hpc/C31_COMPACT_SNAPSHOT_V1.slurm --final)
echo "JOB=$JOB"
squeue -j "$JOB"
sacct -X -P -j "$JOB" --format=JobID,State,ExitCode,Elapsed
[ -n "$JOB" ] && tail -60 "$HOME/P3CMPCT_${JOB}.out"
[ -n "$JOB" ] && tail -60 "$HOME/P3CMPCT_${JOB}.err"
```

Final mode also refuses submission processing if Slurm still has C31/C30 jobs
pending or running; it requires **4,000 reports each** for oracle, benchmark,
continuation and scores. It does not require 4,000 oracle NPZ because
`NO_VERIFIED_REFERENCE` does not generate modes.

**A final verified snapshot does not by itself authorize deleting originals:**
the post-processing readers still need to be migrated/versioned and validated,
or their source files must remain on WORK until the article calculations are
finished. The ZIP on STORE is the backup for later restoration.
