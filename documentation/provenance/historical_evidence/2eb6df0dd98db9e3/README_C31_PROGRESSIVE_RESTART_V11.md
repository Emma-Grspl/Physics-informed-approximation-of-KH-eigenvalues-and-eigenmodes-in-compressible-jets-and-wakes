# C31 Progressive Restart V11 — Other workloads never block C31 by themselves

This is a versioned update to V10's Slurm submission policy only. It reuses the frozen V9 scientific task script, geometry, checkpoint hashes, oracle, reference, and scoring code. It does not edit V9 or V10 sources or any existing results.

**Change:** remove the old global `pending_user > 100` hard stop. Even with CGL, N720, KH, or other non-C31 jobs queued, a single C31 lot may now be submitted. All jobs whose names begin with `C31` still block a new lot if they appear in `squeue` (pending or running). Max 50 tasks per submission, at most 2 concurrently (`%2`), no pre-submission of future lots. This limits incremental queue load and respects the center's request for gradual submission.

**Additional safeguards:** check both V10 and V11 submission journals and locks, inspect output existence and partial mode files, verify original V9 geometry/model preflight, prevent repeated submissions, explicitly require `C31_PROGRESSIVE_APPROVE=YES`. The new journal is `results/analysis/C31_independent4000_v9/slurm_ids/C31_PROGRESSIVE_V11_SUBMISSIONS.tsv` and new names `C31Q11_o`, `C31Q11_b`, `C31Q11_s`. Completed V9 reports are reused. A failed submitted point is NOT silently retried.

## Install

On Mac: `scp ~/Downloads/C31_PROGRESSIVE_RESTART_V11_20261022.zip jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/`

On Jean Zay:

```bash
cd "$WORK/Part_III"
unzip -n C31_PROGRESSIVE_RESTART_V11_20261022.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -m pytest -q tests/test_c31_progressive_restart_v11.py
python -B code/scripts/analysis/c31_progressive_restart_v11.py --kind oracle --plan
C31_PROGRESSIVE_APPROVE=YES python -B code/scripts/analysis/c31_progressive_restart_v11.py --kind oracle --submit
```

After submission, read the journal for the job ID and inspect Slurm:

```bash
cat results/analysis/C31_independent4000_v9/slurm_ids/C31_PROGRESSIVE_V11_SUBMISSIONS.tsv
squeue -r -u "$USER" -o '%i %j %t %r' | grep C31 || true
python -B code/scripts/analysis/c31_indep4000_summary_v9.py
```

To submit another lot, wait for **all C31 tasks** to leave `squeue`, then explicitly run the V11 submit command again. Use `--kind benchmark` and `--kind score` when needed, but keep only one C31 batch in the queue across all kinds. Do not call V9 `full` submission scripts or V10 for further submissions. Never delete results to clear a failure; inspect the journal and Slurm logs instead.
