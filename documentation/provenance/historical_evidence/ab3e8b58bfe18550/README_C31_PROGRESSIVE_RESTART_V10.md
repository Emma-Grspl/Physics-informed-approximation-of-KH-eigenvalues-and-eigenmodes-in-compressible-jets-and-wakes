# C31 progressive restart V10 — no changes to V9 scientific protocol

IDRIS queue relief. All original 4000 V9 points, 4000 continuation reports,
frozen A42/B34 and reference/oracle definitions remain unchanged.

The added Python utility is **not** an automatic background scheduler. Every
submission requires an explicit invocation and `C31_PROGRESSIVE_APPROVE=YES`.
It will submit **only one** array with at most 50 missing sample IDs, at most
2 running. The IDs are chosen from one original 200-point V9 chunk so it can
reuse the unchanged original V9 Slurm task script. It does not pre-submit all
future arrays, and it blocks if any legacy C31 V9 or new V10 task is running
or pending. It also blocks when the user's global queue has >100 pending
individual tasks. It does not submit a point with an existing V9 JSON, a
partial modal NPZ, or a V10 submission-journal record. No data is overwritten.

The oracle's `NO_VERIFIED_REFERENCE` is a complete report; retain it. The
scoring stage requires existing oracle/benchmark/continuation inputs and will
record unverified oracle points as such (not invent precision).

The journal tracks new Slurm jobs in
`results/analysis/C31_independent4000_v9/slurm_ids/C31_PROGRESSIVE_V10_SUBMISSIONS.tsv`.
A `C31_PROGRESSIVE_V10_SUBMITTING.lock` is created before each `sbatch` and
removed only after successful journaling; if it remains, inspect the queue
and the journal rather than deleting blindly. A failed V10 job with no output
will be kept in the journal and will **not** be retried automatically.

## Install

```bash
cd "$WORK/Part_III"
unzip -n C31_PROGRESSIVE_RESTART_V10_20261021.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -m pytest -q tests/test_c31_progressive_restart_v10.py
```

## Read-only plan (safe at any time)

```bash
python -B code/scripts/analysis/c31_progressive_restart_v10.py --kind oracle --plan
python -B code/scripts/analysis/c31_progressive_restart_v10.py --kind benchmark --plan
```

The current >300 pending V9 tasks will block submission. **Do not use
`--submit` until the legacy C31 arrays are completely out of `squeue`.**

## Manually submit one batch when safe

```bash
C31_PROGRESSIVE_APPROVE=YES python -B \
  code/scripts/analysis/c31_progressive_restart_v10.py --kind oracle --submit
```

After it finishes and leaves squeue, manually submit the next 50-point batch.
Choose `--kind benchmark` for cold runs, or `--kind score` for offline scoring
of points whose oracle and benchmark inputs are available. Never use the old
`C31_INDEP4000_SUBMIT_V9.sh ... full` again.

## Monitoring

```bash
squeue -r -u "$USER" -t PENDING,RUNNING -o '%i %j %t %r' | tail -70
cat results/analysis/C31_independent4000_v9/slurm_ids/C31_PROGRESSIVE_V10_SUBMISSIONS.tsv
python -B code/scripts/analysis/c31_indep4000_summary_v9.py
```

If some old outputs remain partial and a V10 selection cannot cover them,
report those sample IDs instead of removing files. One submitted task can
still fail or exceed its time limit; inspect Slurm and do not automatically
resubmit without diagnosis.
