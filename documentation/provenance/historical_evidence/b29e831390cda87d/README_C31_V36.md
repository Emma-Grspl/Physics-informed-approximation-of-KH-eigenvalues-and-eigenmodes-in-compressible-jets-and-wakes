# C31 V36 — Modal-only replay of existing V33 roots

**Purpose:** resolve why V33 rejected V19 eigenpairs due to boundary/matching QC, without any new root shooting or PINN inference. V35 pilot validated 8 modal-only reproductions; V36 performs this offline for all 4,000 existing TEST V19 IDs, reusing V33's already accepted modes and reconstructing only its rejected modes **when a root is stored**.

- V33/V19/V20 source files are never edited; a distinct `results/analysis/C31_V36_V19_MODAL_REPLAY_V1/` is created.
- The original 2,328 passing modes are reused directly (1,347 A and 981 B). For the remaining 1,672, 1,648 have roots eligible for modal-only replay, while 24 have no stored root. These are expected counts from V34 and must be confirmed by V36.
- **No calls to `shooting_one` or any root solver.** `c31_onepoint_run_v2.reconstruct` only evaluates modal profiles at frozen V33 roots.
- V19 reference values/modes are never read during `--run-chunk`, only in `--score` to calculate offline spectral and phase-aligned modal L2 errors.
- V33 original numeric/parity/modal QC results and original measured shooting latencies remain intact and are reported separately. New offline agreement with certified V19 is **not** an independent numerical QC certificate; do not claim otherwise.
- The V35 pilot took 2m20 for eight examples. This batch is CPU work for 1,648 modes, not a new shooting campaign. Default Slurm array concurrency 4.

## Installation

Transfer ZIP from Mac to `$WORK/Part_III`. Extract safely using provided installation recipe (no overwriting of any file different to the ZIP). The ZIP contains five files.

## Commands on Jean-Zay

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_v36_modal_replay.py --preflight
bash submit_c31_v36.sh
bash status_c31_v36.sh
```

Only when 200/200 chunks are complete and Slurm reports no failed tasks:

```bash
python -B code/scripts/analysis/c31_v36_modal_replay.py --score
cat results/analysis/C31_V36_V19_MODAL_REPLAY_V1/scores/README_RESULTS.md
```

Outputs: per-chunk JSON/NPZ with SHA256 and provenance, pointwise A/B CSV, `scores/SUMMARY_V36.json` and `scores/README_RESULTS.md`. If the user only wants the 8-pilot conclusion, there is no need to submit the complete V36 batch; a representative pilot by itself cannot certify 4,000 modal pairs.
