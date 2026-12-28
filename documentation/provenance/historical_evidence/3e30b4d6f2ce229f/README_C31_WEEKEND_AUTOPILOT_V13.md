# C31 Weekend Autopilot V13 — 30 October 2026

One-time submission automatically chains **one V12 array of at most 50 tasks, max 2 concurrent** into the next using a Slurm `afterany` dependency. No SSH process, daemon, polling allocation, STORE, or changes to V9/V10/V11/V12.

## Installation

Transfer this ZIP into `$WORK/Part_III` and unpack with `unzip -n C31_WEEKEND_AUTOPILOT_V13_20261030.zip`. The existing V12 compact pipeline **must** be installed and migrated (`c31_results.sqlite`).

### Start exactly once

```bash
cd "$WORK/Part_III"
module load pytorch-gpu/py3/2.1.1
python -B code/scripts/analysis/c31_weekend_autopilot_v13.py --start
```

If **one existing C31Q12** array is running or pending (e.g., `1755119`), the first control job waits for its *entire array* via `--dependency=afterany:JOBID`. Otherwise the first control job begins normally.

Controller jobs (`P3WCTRL`) run on `cpu_p1`, take one CPU briefly, and are scheduled only when the prior C31 array is complete. The orchestrator submits new jobs through the **existing V12** submitter (thus retaining geometry/checkpoint preflight, frozen scoring protocols, V12 journal and `%2` parallel limit). It autonomously restores coverage of previously submitted points **only if** Slurm accounting confirms that their last attempt is terminal and no SQLite record exists. It writes retried attempts to a separate V13 TSV journal and stops retrying after two V13 reattempts. No database rows are overwritten.

Order: score all currently ready benchmark results (useful Monday), finish missing oracle results, then benchmark missing points, scoring results as they become available.

**Automatic deadline:** next Monday 08:00 France, i.e. **2026-11-02 08:00 Europe/Paris** for this weekend. It stops submitting *new* batches after the deadline. Jobs already launched are not cancelled. This will likely **not** finish all ~3,400 remaining costly benchmarks by Monday with only two simultaneous tasks. Only results actually completed by then can be analyzed.

### Status on reconnect

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_weekend_autopilot_v13.py --status
python -B code/scripts/analysis/c31_indep4000_summary_compact_v1.py
squeue -u "$USER"
tail -40 results/analysis/C31_independent4000_COMPACT_v1/C31_WEEKEND_AUTOPILOT_V13_events.log
tail -30 results/analysis/C31_independent4000_COMPACT_v1/C31_WEEKEND_AUTOPILOT_V13.err
```

For an array ID shown by status, inspect:

```bash
sacct -X -P -j JOBID --format=JobID,State,ExitCode,Elapsed
ls -l results/analysis/C31_independent4000_COMPACT_v1/slurm_logs/C31Q12_*_JOBID.*
```

### Abort or recover

`python -B code/scripts/analysis/c31_weekend_autopilot_v13.py --stop` stops new submissions without cancelling current tasks. If state is `HALTED` or `BLOCKED`, see the event/error logs; after fixing the underlying issue, run `--resume` **once**. Do not run V11/V12 manually while automation is running. An array stuck in Slurm `JobHeldUser` does **not** satisfy `afterany`, so the controller pauses until Slurm releases/completes it. This script intentionally does not blindly release held jobs.

### Safety

- Only Part_III, only WORK. CGL and other research projects untouched.
- No `--mem` directive, no massive array; one batch of 50 with `%2`.
- Any missing Slurm accounting evidence blocks retries rather than risking duplicate numerical runs.
- Frozen pipelines unchanged; V13 adds only controller, state and retry journal.
- Logs and diagnostics are append-only in a few files on WORK.
- Core Slurm behavior: `afterany:<array job id>` waits for **all** array tasks to finish, even if some fail.

### Local tests

```bash
python -m unittest discover -s tests -p 'test_c31_weekend_autopilot_v13.py' -v
```

These are isolated source tests, not a live Jean Zay integration test.
