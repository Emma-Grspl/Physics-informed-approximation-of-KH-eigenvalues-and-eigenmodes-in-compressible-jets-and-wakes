# Part III — Independent direct predictions, V1

CPU inference for the nine already-selected models: A27 (12345, 23456, 34567), B46 and B50 (12345, 34567, 54321). Each uses the 1,000 primary coordinates of its branch. Total: 9,000 direct predictions and 6,000 TRAIN-only nearest/IDW spectral initializations. No training or shooting.

## Numerical implementation

Original source files are copied byte for byte. The original C32 pressure/AD predictor, model classes, B0 spatial adapter, B1 local-ci attachment, C54 modal scoring and FD4 differentiation are reused. Strict checkpoint loading and the original metadata contracts are enforced. Each checkpoint path and SHA256 is committed in CHECKPOINTS.json and checked against the sealed release.

Preparation verifies the final P2 reference-bank file hashes but does not parse spectral or modal labels. Workers receive only frozen coordinates, checkpoint metadata and the spatial grid. They do not open the P2 reference bank. All nine numerical outputs are verified and sealed before the scorer reads reference labels.

The model check replays historical spectral predictions at coordinates selected by geometry. It checks all nine actual checkpoints before P2 inference starts. There are no local checkpoint weights in this bundle, so this real-model check runs on Jean Zay. Local validation uses analytical scoring fixtures, original-baseline arithmetic and a synthetic full scoring run, not real neural inference.

## Jean Zay

Expected existing inputs:

- `$WORK/Part_III_FINAL_STAGING_V1`
- `$WORK/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL`

After installing this bundle:

```bash
module purge
module load pytorch-gpu/py3/2.1.1
bash "$WORK/PARTIII_P2_DIRECT_PREDICTIONS_V1/submit.sh"
```

The output directory must not already exist:
`$WORK/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218`.

Submission creates three linked jobs: model check, nine inference tasks (three concurrent), then numerical freeze and scoring. One CPU thread per task; no `--mem` option. Model and scorer errors are preserved. Failed pointwise predictions remain in the denominator. Task directories are committed atomically and never overwritten.

Monitor with:

```bash
bash "$WORK/PARTIII_P2_DIRECT_PREDICTIONS_V1/status.sh"
```

## Outputs

- `PLAN.json`, `PLAN_SHA.json`: runtime commitments, nine checkpoints, source and input hashes.
- `QUERY_COORDINATES.csv`, `TRAIN.csv`, `INITIALIZATIONS.csv`: coordinate-only queries and fixed TRAIN-only raw baselines.
- `SMOKE_PASS.json`: historical replay of all nine model loaders.
- `chunks/000` through `chunks/008`: predictions on the full native grid and pointwise inference diagnostics; no P2 labels.
- `NUMERICAL_FREEZE.json`: all numerical output commitments before reference scoring.
- `FINAL/POINTWISE.csv`: 9,000 rows, including failed outputs; native FD4/exact-reference, AD and common-241 controls.
- `FINAL/SUMMARY.csv`, `POOLED.csv`, `REGIONS.csv`: fixed-denominator summaries.
- `FINAL/BASELINE_SPECTRAL.csv`, `BASELINE_SUMMARY.csv`, `PAIRED_RAW_SPECTRAL.csv`: raw spectral baselines; not shooting outcomes or modal interpolation.
- `FINAL/NEURAL_INITIALIZATIONS.csv`: the original neural spectral outputs for subsequent shooting; no reference-based correction.
- `FINAL/PREDICTION_ERRORS.json`, `MANIFEST.json`: explicit errors and artifact commitments.

Native scoring preserves the canonical P1 acceptance rules. Common-grid and AD metrics are supplementary controls, not post-hoc replacements of the primary metric. The derivative relative error is reported using the pressure-derived complex alignment, without imposing a new acceptance threshold. Repeated seeds at the same coordinate are not independent samples. Single-pass inference timings include the AD derivative; they are not the separate repeated computational benchmark.

For subsequent shooting, all initialization families must use the same frozen numerical pipeline. No P2 reference eigenvalue may be used for initialization, correction, root selection or stopping.
