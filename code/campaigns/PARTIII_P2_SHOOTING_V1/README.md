# P2 initialized shooting — V1

Run the initialized shooting benchmark on the 2,000 frozen P2 primary coordinates.
No training, checkpoint inference, new reference solve or reserve selection occurs.

## Fixed comparison

| Method | Logical attempts |
|---|---:|
| PINN_SEEDED (all nine frozen model/seed groups) | 9,000 |
| NEAREST | 3,000 |
| IDW | 3,000 |
| RANDOM | 6,000 |
| RANDOM_LOGUNIFORM_V1 | 6,000 |
| Total | 27,000 |

The neural and deterministic initializations are exact copies from the completed P2
direct campaign. Random masters are the original Part III masters 20261126,
20261127, 20261128. Uniform and log-uniform families share their real draw and
imaginary quantile. All seeds are generated under the canonical NumPy environment
and written to INITIALIZATIONS.csv before any solve. No seed is selected using
P2 success or reference values.

An exact numerical alias has the same branch, coordinate ID, Mach, alpha and both
initial eigenvalue components. Compute it once, retaining every logical row and
the physical observation ID. Repeated seeds are not independent spatial samples.

## Numerical protocol

The complete original P1 V3 runtime and its `case` driver are retained byte for
byte. The only in-memory kernel edit is the exact external-seed substitution
already used in P1. The root search, fallback sequence, raw reconstruction,
parity checks and C53 original/refined certificate are unchanged. The supplementary
RNG sources and release bindings are checked too.

Workers receive coordinates and initial guesses, never P2 reference eigenvalues
or modes. They do not open reference arrays. The scorer first verifies and seals
every numerical output, then opens the fixed classical reference files. SHA-256
checks bind the direct inputs, classical references, numerical sources and kit.

The main comparison is the **augmented** common certified pipeline. Original and
original_certified views are also recorded. Numerical failures, wrong-parity
roots and uncertified attempts stay in the 1,000-row group denominators. A wrong
root is not replaced using a reference eigenvalue.

Primary modal scoring uses native FD4 pressure derivatives against reference ODE
derivatives, with the frozen P2 thresholds. Common241 and stored reconstructed
ODE-derivative controls are separate. Stored derivatives are not neural AD.

Timings cover numerical shooting, reconstruction and certification. External
initialization generation and prior neural inference are excluded. Aliased
logical rows share one physical timing measurement; do not sum them as repeated
CPU work. CPU model and software versions are retained for each task. This run
does not establish an end-to-end inference speedup.

## Execution

Use the Jean Zay module `pytorch-gpu/py3/2.1.1`, NumPy 1.24.4 and SciPy 1.11.4.
`bash submit.sh` prepares a new WORK run, freezes all initializations and submits:

1. A geometry-selected pilot: one low-alpha and one higher-alpha initialization
   per model/method/seed group, after exact alias deduplication.
2. A pilot execution/provenance check. Numerical nonconvergence is a valid result;
   there is no success-rate threshold and no parameter tuning.
3. The remaining frozen tasks (32 physical attempts each, concurrency 16).
4. Final scoring, automatically dependent on successful task execution.

Pilot numerical outputs are reused. Every array has fewer than 1,000 tasks.
All jobs request one CPU thread on cpu_p1 under fdb@cpu, without a memory flag.
Preparation refuses to overwrite an existing run. A committed chunk is never
overwritten; if Slurm fails, inspect it and resubmit only missing task IDs using
the original frozen plan. Do not rerun submit.sh or change numerical thresholds.

The default locations are:

* Input direct run: `$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218`
* Classical references: `$WORK/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL`
* Sealed release: `$WORK/Part_III_FINAL_STAGING_V1`
* New run: `$WORK/PARTIII_P2_SHOOTING_RUN_V1_20261219`

Monitor using `bash status.sh`. FINAL/MANIFEST.json must report
`P2_SHOOTING_SCORED_COMPLETE` after the report job exits successfully.

## Outputs

PLAN.json and its digest, INITIALIZATIONS.csv, QUERY_COORDINATES.csv, pilot gate,
raw chunk pressures, certified pressures/derivatives, original diagnostics and
NUMERICAL_FREEZE.json precede scoring. FINAL contains POINTWISE.csv (27,000 main
rows), PIPELINES.csv (81,000 rows), SUMMARY.csv (27 groups), POOLED.csv, REGIONS.csv,
PHYSICAL_ATTEMPTS.csv, ALIAS_MAP.csv, NUMERICAL_DIAGNOSTICS.jsonl and MANIFEST.json.
No historical REF2000 reuse is counted as a P2 primary observation. The frozen
C11-supported P2 population has a different sampling density from REF2000.
