# ML-8 — Fixed-Mach train / validation / test split

Status: FROZEN.

Mach number: M = 0.5.

The classical reference is assembled from:
- C4 low-alpha continuation,
- C4 scan,
- the central coarse atlas,
- C4 refined upper-front continuation.

C6 ridge-refinement tables are deliberately excluded because their
strongly non-uniform local density would overweight the most-amplified
region in validation and test metrics.

The test set is sealed before any PINN model selection.

Rules:
1. Training code may read only train_anchors_* and physics/collocation data.
2. Hyperparameter and anchor-budget selection may use validation_reference_*.
3. test_reference_*_SEALED.csv must not be used during architecture,
   loss-weight, optimizer, seed, or anchor-budget selection.
4. The sealed test is opened only after the complete pilot configuration
   has been frozen.
5. Anchor budgets are nested:
      N=2 subset N=4 subset N=8 subset N=16 subset N=32.
6. All classical labels use strict roots satisfying the parity audit and
   the fixed residual threshold recorded in SPLIT_MANIFEST.json.
