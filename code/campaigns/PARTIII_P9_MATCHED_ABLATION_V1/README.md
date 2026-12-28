# P9 — matched physics-loss ablation (V1)

Controlled new scratch study: A27, B46, B50, three seeds each. Each expert starts from one bit-identical state copied into a supervised-only arm and a PINN arm. The two arms share supervised labels, architecture, hard constraints, router and Adam schedule. Only the PINN uses the explicit physics-loss block (PDE, far-field Robin, negative growth). Both retain physical structural inductive biases: this is not a physics-free black-box baseline. Historical loss weights are fixed in PROTOCOL.json, with source evidence included; this is not a replay of the historical multi-stage model selection. No historical fitted weights are loaded. The B1 secondary ci head starts as a copy of the fresh primary ci affine row and is trainable in both arms. No test-point tuning, no fresh classical solve.

Prepared data: 123 model-specific anchor rows (77 unique branch-qualified geometries), matching the prior P2 training table exactly; 27/46/50 per model. The geometric test overlap is zero at 12-decimal precision, including the C11 coordinate-only support. A27 uses one expert, B46/B50 two each. A full campaign comprises nine pairs / 18 arms / 30 expert trainings, with 14,000 Adam steps for each expert. The three-pair pilot uses 100 steps per expert per arm and its weights are not saved or reused. Last-step full checkpoints only; no performance-based selection.

## Jean Zay usage

Use the existing PyTorch module and the unmodified P9 prep run:

    module purge
    module load pytorch-gpu/py3/2.1.1
    bash "$WORK/PARTIII_P9_MATCHED_ABLATION_V1/submit_pilot.sh"
    bash "$WORK/PARTIII_P9_MATCHED_ABLATION_V1/status.sh"

Review all three pilot tasks, numerical losses, integrity and the rough duration extrapolation before submitting:

    bash "$WORK/PARTIII_P9_MATCHED_ABLATION_V1/submit_full.sh"

Once all nine full tasks are committed and verified:

    bash "$WORK/PARTIII_P9_MATCHED_ABLATION_V1/submit_report.sh"

The report worker seals all full checkpoints, then generates and seals 18,000 direct numerical predictions before reading the P2 reference labels. Reuses the P2 native FD4 / exact reference ODE derivative metrics, and AD/common241/strict/permissive controls. Scores paired arms by seed, model and region; canonical historical checkpoints reported separately as descriptive comparators.

Once FINAL exists and status verifies it:

    bash "$WORK/PARTIII_P9_MATCHED_ABLATION_V1/export_review.sh"

The compact review deliberately excludes raw checkpoints and raw prediction NPZs. Preserve these files and the original run on Jean Zay until verified full migration to Mac. Failed tasks are not published; preserve the uncommitted logs for diagnosis. No automatic retries or cleanup. Submission scripts require WORK and the named preexisting preparation/P2 directories. Check partition/account availability and pilot runtime on Jean Zay. 

Local validation covered prepared inputs, original score functions, reference/query alignment, synthetic 18,000-row paired aggregation, and Python/shell syntax. The local environment does not have PyTorch or a GPU: optimizer/autograd/CUDA execution is NOT verified locally. Pilot mandatory; do not infer training results from the local tests.
