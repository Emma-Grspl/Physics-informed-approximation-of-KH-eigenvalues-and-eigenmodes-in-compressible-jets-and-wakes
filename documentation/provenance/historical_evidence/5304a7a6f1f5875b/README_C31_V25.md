# C31 V25 — Seed robustness, full independent A42 from scratch + B34 existing checkpoints

## Origin and immutable policy
Derived from user-provided `C31_SEED_SOURCES_V1.tar.gz`. Archived original SHA256 values in `code/scripts/analysis/c31_v25_source_hashes.json`. Existing original trainers, models, TEST V19, PINN V20/V21, and checkpoints are read-only; all newly trained A checkpoints reside under `results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1`.

## Exact A42 protocol
For seeds **23456** and **34567**, separately:

1. C28-S: new randomly initialized A architecture, 30 fixed C12D anchors, `wrel=0.20`, **10,000** steps, original C28-S Adam/loss/collocation/LR schedule (V25 clone only changes output directory).
2. C30-F0: loads C28-S **of the same seed**, freezes encoder and spectral head, optimizes 93,282 mode-head parameters, **2,000** steps; original losses and LR. Parent hash recorded and verified.
3. C30J42: loads C30-F0 **of the same seed**, all 189,924 parameters trainable, fixed historical 42 anchors, **2,000** steps; original loss weights and LR schedule (`3e-5` up to 750, `1e-5` to 1,500, `3e-6` thereafter). Parent hash validated.

The A12345 baseline checkpoint from V20/V21 is not modified, and is reused in the six-seed report. These are independent initializations starting from C28-S, not independent training data sets.

## B34 protocol
Do **not** retrain. Historical C26 checkpoints seeds **12345** and **23456** are hashed and checked for 10,000 steps, same 34 anchors, hyperparameters, torch.float64, and PASS status; evaluated with V20, including `ci_final = max(0, ci_raw)`.

## Benchmark and acceptance
For four additional checkpoints (A23456, A34567, B12345, B23456): original V20 functions for predicting and timing 2,000 test points per branch (50 repetitions per point, three warmups, one CPU thread), and V20 spectral/modal scoring with V19 unchanged. All pointwise CSV columns and mode archives come from the original V20 code. Global acceptance per branch/seed: complex relative spectral mean <2%, max <5%; phase-aligned modal relative L2 mean <5%, max <7% (2,000 finite predictions required). Report contains six seeds: A12345/A23456/A34567 and B12345/B23456/B34567 with sample standard deviations across the three seeds, per branch.

## Installation
Extract members under `C31_V25_INDEPENDENT_SEEDS_KIT/` to the project root by stripping the first directory. Do not overwrite existing differing files or follow archive symlinks. The ZIP contains only new versioned script names and the README.

## On Jean-Zay
```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_v25_protocol.py --audit
bash submit_c31_v25.sh
bash status_c31_v25.sh
```

Dependency chain A28 -> AF0 -> AJ42 -> AEVAL; B evaluation independent, summary after both. Each A stage uses a two-item SLURM array with independent GPU jobs; output paths are unique per seed. Outputs under `results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/` and `results/learning/global_pinn/C31_V25_A42_FULLSEEDS_V1/`.

**Note**: CPU reservation `fdb@cpu` and GPU reservation `fdb@v100` match typical Jean-Zay allocations; the user must verify permissions on their account. No `--mem` directives. If Slurm rejects an account/partition, stop and adjust a new copy of the launcher; do not edit the original validated training routines. The job submission creates `SUBMISSION_V25.txt` for tracking and prevents duplicate bulk submissions.

## Expected result files
```
results/analysis/C31_V25_SEED_ROBUSTNESS_EVAL_V1/
  A_seed23456/A/PINN_PREDICTIONS_A_2000.csv
  A_seed23456/A/PINN_MODES_A_2000.npz
  A_seed23456/scores/POINTWISE_PINN_DIRECT_A_2000.csv
  A_seed23456/scores/SUMMARY_V25.json
  [similar for A_seed34567, B_seed12345, B_seed23456]
  SUMMARY_SIX_SEEDS_V25.csv
  SUMMARY_SIX_SEEDS_V25.json
  SUBMISSION_V25.txt
  logs/
```
