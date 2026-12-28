# C31 V27 — 7 new B34 training seeds + 10-seed report + A42 tail/Robin diagnostics

## 1. Versioning and scientific contract

Immutable historical C26 trainer: `code/scripts/learning/c26_train_v1.py`.
New clone: `code/scripts/learning/c31_v27_c26_train_v1.py`.
**Only 2 differences**:
1. Output path `results/learning/global_pinn/C31_V27_B34_7SEEDS_TRAIN_V1` instead of `.../C26_B34_wcr08_v1_train`.
2. The CLI `--budget` choices become `[34]` instead of `[8,...,16]` (the historical C26 B34 launcher dynamically patched this argument).

C26 B34 model, 34 original anchors, loss terms, collocation sampling, optimizer, 10,000 steps, float64, LR schedule, and the training evaluation are unchanged. Training initializes fresh weights for each seed. No frozen files are changed.

### Seeds
Existing: `12345`, `23456`, `34567` (no retraining, source checksums fixed).
New: `45678`, `56789`, `67890`, `78901`, `89012`, `90123`, `91234`.

## 2. B evaluation

Each of the 7 new B checkpoints is evaluated against immutable V19 `TEST_B_2000.csv` and `MODES_B_2000.npz`, using original V20 code **in memory**: CPU float64, 2000 coordinates, 3 warmups then 50 alternated spectrum/full timing repeats/point. Predicted growth is projected to nonnegative `ci_final=max(0,ci_raw)` for B, modes unaffected, exactly as frozen. V19 references are not consulted while timing. V20 `score_branch` and `summary_one` are called unchanged. The evaluation produces a pointwise CSV and V27 summary for each seed.

Global criteria (strict): spectral relative complex mean<0.02 and max<0.05, phase-aligned mode relative L2 mean<0.05 and max<0.07, all 2000 predictions finite. Per-seed acceptance is not a 99% pointwise acceptance target.

### 10-seed report
Reads V20 baseline B34567, V25 B12345/B23456, and V27 7 new score outputs. Verifies 2000 V19 sample identities per seed and recalculates mean/max errors from pointwise CSVs. Reports pass count, observed fraction, exploratory Wilson interval, per-seed metrics, sample standard deviation, and frequent failing sample IDs. Three historical models not retrained or re-scored.

## 3. A42 diagnostic (independent)

`c31_v27_A_tail_audit.py` reads 3 A42 PINN mode archives and certified V19 reference modes. It reproduces the V20 phase-aligned L2 for each of 2000 sample IDs and derives a 4th-order one-sided FD estimate of the effective decay `kappa = -p'(15)/p(15)` from the **reference** and each PINN mode. The FD Robin proxy is the mismatch `p'_PINN(15)+kappa_ref_FD*p_PINN(15)`, both absolute and normalized by `|p'_PINN|+|kappa_ref_FD*p_PINN|`. It also computes the **exact far-field physics coefficient** `alpha*sqrt(1 - Mach^2*c^2)` for each reference/prediction, and evaluates the physical Robin residual with a 4th-order finite-difference derivative. These are **finite-difference diagnostic residuals**, not exact PDE Robin autograd residuals, and is prone to discretization/near-zero mode issues. Includes mode error energy share over y in [8,15], [14,15]. No retraining.

## 4. Installation

From Mac:
```
scp ~/Downloads/C31_V27_B34_7SEEDS_KIT.zip jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

On Jean-Zay: unpack once without overwriting existing files. The archive contains a single top-level folder `C31_V27_B34_7SEEDS_KIT/`; extraction should strip that prefix. See the chat commands.

## 5. Commands on Jean-Zay

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_v27_policy.py --audit
# A audit, independent from B Slurm:
python -B code/scripts/analysis/c31_v27_A_tail_audit.py --preflight
python -B code/scripts/analysis/c31_v27_A_tail_audit.py --write
# B submission:
bash submit_c31_v27.sh
bash status_c31_v27.sh
```

B Slurm chain: `TRAIN` array (7 GPU jobs, concurrency 2) -> `EVAL` array (7 CPU jobs, concurrency 2) -> `REPORT` CPU job. Submission file guards against bulk resubmission and tracks job IDs. Slurm scripts assume current allocations `fdb@v100`, `fdb@cpu`, GPU `gpu_p13`, CPU `cpu_p1`; verify local account permissions and module availability before running.

## 6. Expected outputs

```
results/learning/global_pinn/C31_V27_B34_7SEEDS_TRAIN_V1/
  B_N034_seed45678_steps10000/{checkpoint.pt,status.json,history.csv}
  ...
results/analysis/C31_V27_B34_7SEEDS_EVAL_V1/
  B_seed45678/B/{PINN_PREDICTIONS_B_2000.csv,PINN_MODES_B_2000.npz,RUN_MANIFEST_B.json}
  B_seed45678/scores/{POINTWISE_PINN_DIRECT_B_2000.csv,SUMMARY_V27.json}
  ... (7 seeds)
  TEN_SEEDS_SUMMARY_V27.csv
  TEN_SEEDS_SUMMARY_V27.json
  TEN_SEEDS_WORST_POINTS_V27.csv
  SUBMITTED_V27.txt
  logs/
results/analysis/C31_V27_A42_TAIL_ROBIN_DIAG_V1/
  A_TAIL_ROBIN_FD_6000.csv
  METHODOLOGY.json
```

The kit is syntax-checked, and the cloned C26 train file was diff-checked against the original in the provided source bundle. Runtime cluster preflight and the new training/eval outputs cannot be verified until run on Jean-Zay.
