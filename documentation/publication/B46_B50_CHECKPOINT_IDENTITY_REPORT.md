# B46/B50 checkpoint identity report

**Status: BLOCKED_AUTO_REVIEW_USAGE_LIMIT_AFTER_OWNER_APPROVAL**

This document defines a read-only, tensor-only inspection protocol. No checkpoint has been loaded, deserialized, or executed. No inference, training, shooting, benchmark, classical solve, or scientific module import is part of the protocol.

## Scope

The inspection is limited to the six canonical B-branch checkpoints listed in `code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json`: B46 seeds `12345`, `34567`, `54321`, and B50 seeds `12345`, `34567`, `54321`. The evaluation manifests and frozen SHA256 commitments must be checked before and after any read.

| model | seed | checkpoint path | expected SHA256 | evaluation manifest |
|---|---:|---|---|---|
| B46 | 12345 | `reproduction/stage/results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed12345/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed12345/CANDIDATE.pt` | `6b36d7d19c9542fefbbccb734e74f916a6119a943798ae218f13a941400a2f8d` | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed12345/MANIFEST.json` |
| B46 | 34567 | `reproduction/stage/results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed34567/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed34567/CANDIDATE.pt` | `b51801389b5d38e7fcc2b67f2b25a99db92b75132009f27bc801d7c7b105cbda` | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed34567/MANIFEST.json` |
| B46 | 54321 | `reproduction/stage/results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed54321/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed54321/CANDIDATE.pt` | `062ed86f968273ad752f0912d8515ccd99e7dce629b62d678ccab7b6515965ff` | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed54321/MANIFEST.json` |
| B50 | 12345 | `reproduction/stage/results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed12345/03_N50_ISOLATED/Part_III/results/learning/global_pinn/C41_B50_B1_LOCAL_CI_V1/N050_seed12345/CANDIDATE.pt` | `852bc1e5b330365eef4022b014dc99dfa959e252199641d550bb50d205e0379b` | `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed12345/MANIFEST.json` |
| B50 | 34567 | `reproduction/stage/results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed34567/03_N50_ISOLATED/Part_III/results/learning/global_pinn/C41_B50_B1_LOCAL_CI_V1/N050_seed34567/CANDIDATE.pt` | `37b38f432c31adff9d1b0b7e26cc99d3accb5d1ac9159d2572b071ee73a70ef1` | `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed34567/MANIFEST.json` |
| B50 | 54321 | `reproduction/stage/results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed54321/03_N50_ISOLATED/Part_III/results/learning/global_pinn/C41_B50_B1_LOCAL_CI_V1/N050_seed54321/CANDIDATE.pt` | `7135192e666ccd16db7db02a31d6eb99a5f833c50e882a45a7c2cdbae76e4a13` | `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed54321/MANIFEST.json` |

## Approval-gated procedure

1. Confirm each checkpoint and manifest path resolves inside ARTICLE_JET_SILLAGE and recompute SHA256. Abort on any mismatch.
2. Read each checkpoint with a tensor-only loader on CPU using `torch.load(path, map_location="cpu", weights_only=True)` when the installed PyTorch supports `weights_only`. If that argument is unavailable, stop; do not fall back to unrestricted pickle loading. Do not import the project model, execute hooks, or call model/inference code.
3. Accept only a mapping whose leaves are tensors or tensor-like state-dictionary values. Record top-level keys, flattened state-dictionary keys, tensor shapes, dtypes, devices and parameter/buffer counts. Reject optimizer states, arbitrary objects or executable payloads.
4. Compare B46 and B50 within each seed and across seeds: exact key-set equality, shape/dtype equality, exact tensor equality, maximum absolute difference, and parameter/buffer identity by expert-specific key prefix.
5. Join the result to the six evaluation manifests and record candidate checkpoint identity, routing configuration, parent/source SHA256 values, optimizer steps, certification status and checkpoint-selection metadata.
6. Recompute checkpoint SHA256 after inspection and verify byte identity with the pre-read value.

The inspection will not run inference and cannot by itself establish why retained modal metrics agree. If expert-1 tensors are identical, the report may classify checkpoint reuse or identical expert parameters as a supported explanation, subject to manifest lineage. If tensors differ while modal metrics remain identical, the report must retain **UNRESOLVED** and must not infer corruption or causality.

## Current evidence before approval

The retained P2 pointwise aggregation reports 3,000 paired B46/B50 model-seed/sample observations, with 2,676 identical retained modal metric tuples concentrated in expert 1 and 324 differing expert-0 tuples. Existing manifests establish shared code/adapter context but do not expose tensor-level identity. This is documented in `B46_B50_MODAL_LINEAGE_REVIEW.md`; it is not a checkpoint finding.

## Execution status

The owner explicitly approved the read-only inspection after this protocol was prepared. The inspection was not executed: the tool call was rejected by the automatic approval reviewer because the Codex usage limit had been reached. No checkpoint was loaded, no serialized object was deserialized, and no tensor-level identity claim can be made. This status remains unresolved until the approved inspection can run.
