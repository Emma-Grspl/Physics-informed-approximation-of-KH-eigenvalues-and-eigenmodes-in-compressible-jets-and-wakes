# Reproducibility audit

## Evidence available

- `documentation/consolidation/FINAL_LOCAL_VALIDATION.json`: PASS; 1,162 Python compilations, 306 checkpoint ZIP CRC checks, 230 result artifacts, nine canonical models, 14,073 sealed-release entries, no scientific execution or checkpoint deserialization.
- `documentation/consolidation/SOURCE_FINAL_CHECK.json`: PASS; source entries stat-checked with no source changes and no physical links to sources.
- `documentation/consolidation/DEPENDENCY_MATRIX.csv` and `MISSING_DEPENDENCIES.csv`: path and dependency inventory.
- `documentation/scientific_protocol/SCIENTIFIC_CHRONOLOGY.md`, campaign manifests, model registry, and passation: protocol lineage and frozen scope.

## What this establishes

The local release is internally traceable, the canonical checkpoints and campaign bundles are identified, and the source projects were not modified. The release can support an exact article-facing provenance record and a controlled future replay by another operator.

## What this does not establish

This audit did not rerun training, shooting, modal solves, or checkpoint deserialization. It therefore does not claim bitwise numerical reproducibility on the current machine. Jean Zay runtime, external modules and some historical parents remain dependencies documented in the matrices. P3 timing is hardware- and thread-specific. P11 is a partial cost audit, not an end-to-end production benchmark.

## Reproduction handoff

The article package should point to the sealed model registry, C52 native bank, campaign manifests, exact source hashes and environment notes. Any future numerical replay must be a new, explicitly logged campaign; it must not overwrite the frozen results used in this audit.
