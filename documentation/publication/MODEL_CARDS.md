# Canonical model cards

These cards describe the publication-facing canonical identities without loading checkpoint payloads. Exact architecture details remain in `documentation/manuscript_preparation/TECHNICAL_METHODS_EXACT.md` and the frozen campaign manifests.

| Model | Branch / experts | Unique anchors | Seeds | Canonical checkpoint pointer source | Publication role | Limitation |
|---|---|---:|---|---|---|---|
| A27 | A / one expert | 27 | 12345, 23456, 34567 | `code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json` | canonical branch-A model | Development-informed support; no claim of blind domain definition |
| B46 | B / two experts | 46 | 12345, 34567, 54321 | `code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json` | documented lower-budget principal branch-B model | Local seam diagnostics do not certify global continuity; B46/B50 modal lineage equality remains unresolved |
| B50 | B / two experts | 50 | 12345, 34567, 54321 | `code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json` | complementary development-informed branch-B configuration | Not a controlled causal anchor-budget comparison with B46 |

All three identities are metadata-checked by `tests/validate_publication_metadata.py`. Checkpoint deserialization and tensor identity inspection were not run in this task.
