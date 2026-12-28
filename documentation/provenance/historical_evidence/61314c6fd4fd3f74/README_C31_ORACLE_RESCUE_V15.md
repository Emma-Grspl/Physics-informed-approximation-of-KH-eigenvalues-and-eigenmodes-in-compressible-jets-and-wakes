# C31 – Oracle classical rescue V15 (Part_III, WORK only)

Goal: diagnose and try to certify the **124 `NO_VERIFIED_REFERENCE`** points of the immutable 4000-point C31 V9 oracle. Does **not** evaluate PINNs, does **not** use benchmarks/continuation/PINN predictions to initialize oracle, does **not** change the 3876 already verified references, does **not** access STORE. All trials are performed with classical C11 reference roots (independent start sources).

**Original frozen database remains intact:** `results/analysis/C31_independent4000_COMPACT_v1/c31_results.sqlite`.

**V15 produces one separate SQLite file:** `results/analysis/C31_ORACLE_RESCUE_V15/rescue_v15.sqlite`. Rescue results are **provisional**: they must be reaudited before any new frozen oracle release. They do not overwrite V9, so old scoring stays unchanged.

## What changes

The V9 oracle tried the ten nearest C11 starts; the V15 searches more independent C11 root starts (default 12 new sources in pilot, 30 new sources for full campaign), and explicitly retries weak-growth roots via `log_ci` optimization with search budgets `max_nfev=300`, `cr_half_width=0.12`, `ci_factor=100`. These are *search* parameters; they are **not** loosened success tolerances.

For every successful classical root it keeps spectral residual, independent Riccati residual at L=40, parity/matching/center/symmetry/phase checks, and modal reconstruction. A provisional rescue requires two different C11 source indices with `abs(c1-c2)<=1e-5`, mode agreement after phase alignment (`relative L2<0.07`), and no conflicting numerically accepted root. Multiple branch roots are marked ambiguous. In particular the V9 provisional success at sample_id=2069 is retained as **one**, not two independent convergences.

Points with no unstable root are **not** fabricated or force-labeled as valid; all 124 may not be recoverable.

## Installation

Copy `C31_ORACLE_RESCUE_V15_20261104.zip` to `$WORK/Part_III` using SCP, then on Jean Zay:

```bash
cd "$WORK/Part_III"
unzip -n C31_ORACLE_RESCUE_V15_20261104.zip
module load pytorch-gpu/py3/2.1.1
python -m unittest discover -s tests -p 'test_c31_oracle_rescue_v15.py' -v
```

## Step 1: initial scientific audit (read-only)

```bash
python -B code/scripts/analysis/c31_oracle_rescue_v15.py --audit
```

To export **one CSV audit file** on WORK:

```bash
python -B code/scripts/analysis/c31_oracle_rescue_v15.py --audit-csv
```

## Step 2: six-point controlled pilot

```bash
python -B code/scripts/analysis/c31_oracle_rescue_v15.py --submit pilot
```

Pilot includes original failed IDs `503,733,846,2069,2574,3571`. An array of six, `%2`, on `cpu_p1` is submitted. No user session has to remain connected. Output grouped by Slurm array ID rather than by sample, to avoid consuming inodes.

```bash
python -B code/scripts/analysis/c31_oracle_rescue_v15.py --status
squeue -h -u "$USER" -o '%i %j %T %R' | grep C31R15 || true
sacct -X -P -S 2026-11-04 -u "$USER" \
  --format=JobID,JobName%15,State%22,ExitCode | grep C31R15 | tail -30
BASE="$WORK/Part_III/results/analysis/C31_ORACLE_RESCUE_V15"
find "$BASE" -maxdepth 1 -name '*.err' -size +0c -print -exec tail -20 {} \;
```

Inspect pilot statuses before committing to full campaign; a scientific acceptance is not merely a successful Slurm exit.

## Step 3: full cohort (only after pilot review)

```bash
python -B code/scripts/analysis/c31_oracle_rescue_v15.py --submit full
```

The script selects only original V9 unverified sample IDs not successfully rescued in the pilot, and splits them into **at most 3 Slurm arrays of 50**, sequentially linked using `afterany`, `%2` concurrency. Existing V15 same-phase results are not overwritten. It submits no job while another C31 job is queued or running. It cannot guarantee that all 124 will be recovered; retry diagnostics indicate what remains.

## Review and freeze policy

```bash
python -B code/scripts/analysis/c31_oracle_rescue_v15.py --status
```

`RESCUED_VERIFIED` means provisionally rescued under the V15 strict spectral/modal QC and two-source rule. `STILL_UNVERIFIED`, `AMBIGUOUS_MULTIPLE_ROOTS`, `MODAL_REPEAT_FAILED`, and `MODE_RECONSTRUCTION_FAILED` require analysis. **No promotion to V9** is performed. After validation, construct a **new immutable oracle release** by merging original 3876 verified data with V15 accepted rescues; do not overwrite the original V9 database, geometry, or training checkpoints.

### Limitations

- Existing V9 error JSON only records summary reason per initial seed. V15 records the solver and modal reasons at higher detail; you can separate root finder failure from mode QC failures.
- The new `log_ci` optimization may be computationally expensive. Per-task CPU time is 8h, concurrency 2. Failures to finish must be diagnosed before retry, no automatic unbounded loop.
- Numerically converged roots do not by themselves establish physical branch identity near neutrality. Before freezing, inspect branch continuity, parity, and numerical convergence at stricter resolutions, especially the B low-growth/low-alpha cases and the three A high-alpha points.
- The B modal QC inherited from V8 treats the far-field boundary amplitude as a diagnostic, unlike A. Decide whether to impose a uniform physical convergence test when certifying the new reference, but never retroactively rewrite QC thresholds silently.
