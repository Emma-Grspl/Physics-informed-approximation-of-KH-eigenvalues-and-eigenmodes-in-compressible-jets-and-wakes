# C31 V29 — B34 frozen ten-seed sensitivity + fixed-seed replay

## Scientific purpose
1. Preserve the full B34 10-seed V27 study (ten independent initializations, 4/10 satisfying the strict four global criteria). The frozen baseline selected model is B34 seed **34567**.
2. Perform **three new, independent full C26 B34 training runs** with **the same seed 34567** and the same 34 anchors, 10,000 steps, optimizer, loss weights, LR schedule, precision, and GPU type. This examines *repeatability for a fixed seed*, **not robustness to random initialization**.
3. Compare weights and histories to the historical 34567 checkpoint, then rerun the V20 CPU inference 50 times per TEST point and score the same V19 B2000 (diagnostic comparison, not a new untouched test). CPU timing equality is not expected.
4. Leave A42 V28 and every B34 original untouched.

## Freeze contents and semantics

`results/analysis/C31_V29_B34_REPEATABILITY_V1/FREEZE_B34_TEN_SEEDS_V1.json` is a SHA256 manifest, created only once (`open('x')`) and verified before every job. It references the **original files in place**; it does not copy or chmod them. It hashes all files in each of the ten training run directories and B-specific V20/V25/V27 inference folders, pointwise scoring summaries, the V27 10-seed summary, original C26/V27 trainers, inference code, projection code, anchor CSV, modal NPZ slices used by the 34 anchors, training configuration, and V19 B TEST data/manifest/modes. Any content drift halts the new campaign. This is a *scientific freeze*, not a filesystem lock or backup. Make storage backups separately according to project policies.

## Installation

Unzip entries under `C31_V29_B34_FREEZE_REPEAT_KIT/` into `$WORK/Part_III`, strip prefix with installer in ChatGPT message, and refuse overwrite of existing differently sized/content files.

## Commands

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_v29_policy.py --freeze
python -B code/scripts/analysis/c31_v29_policy.py --verify
python -B code/scripts/analysis/c31_v29_policy.py --preflight
bash submit_c31_v29.sh
bash status_c31_v29.sh
```

The freeze is **not** run by the submission script: make it explicitly first and review its output. No existing directories are modified. The new trainer is byte-for-byte identical to V27 except for a Python `import os` and a new output path `.../rep01`, `.../rep02`, `.../rep03` resolved from the Slurm job environment; its `--seed 34567` initializes all RNGs anew on each execution.

## Slurm dependencies

- `TRAIN`: GPU array `0-2%2`, V100-32GB, 10,000 steps per replicate.
- `EVAL`: CPU array `0-2%2`, dependency `afterok:TRAIN`; 2,000 B points × 50 timed reps per checkpoint and V20 scoring.
- `REPORT`: CPU single job, dependency `afterok:EVAL`; compare all replays against historical B34567, summarize any discrepancies.

No `#SBATCH --mem` directive.

## New outputs

```text
results/learning/global_pinn/C31_V29_B34_REPEAT34567_V1/
    rep01/B_N034_seed34567_steps10000/{checkpoint.pt,status.json,history.csv,...}
    rep02/B_N034_seed34567_steps10000/...
    rep03/B_N034_seed34567_steps10000/...
results/analysis/C31_V29_B34_REPEATABILITY_V1/
    FREEZE_B34_TEN_SEEDS_V1.json
    SUBMITTED_V29.txt
    logs/
    B_seed34567_rep01/B/{PINN_PREDICTIONS_B_2000.csv,PINN_MODES_B_2000.npz,...}
    B_seed34567_rep01/scores/{POINTWISE_PINN_DIRECT_B_2000.csv,SUMMARY_V29.json}
    B_seed34567_rep02/...
    B_seed34567_rep03/...
    REPEATABILITY_B34_SEED34567_V29.json
    REPEATABILITY_B34_SEED34567_V29.csv
```

The final report includes exact per-tensor weight comparison, the maximum absolute difference in each historical training-loss series, prediction differences (`c_r`, `c_i`) across 2,000 TEST points, mode profile differences, and the same four global acceptance thresholds. A different serialized checkpoint SHA does not prove different numerical weights; tensorwise comparison is definitive.

## Caveats

- The historical B34 seed34567 was chosen before this repeatability campaign; these repeats do not constitute extra independent seeds or change the 4/10 seed sensitivity result.
- A seeded torch training run may be numerically nonidentical on GPU even if its initial seed is fixed, depending on nondeterministic kernels or environment. We keep the original C26 training protocol unchanged instead of forcibly enabling deterministic algorithms, which would itself be a new training protocol.
- V19 was inspected for previous model selection and diagnostics, so repeating evaluation on V19 does not make it a new independent validation.
- No part of this kit trains or modifies A42 or V28.
