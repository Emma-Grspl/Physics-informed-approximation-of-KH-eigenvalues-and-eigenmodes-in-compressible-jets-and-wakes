# Physics-informed approximation of Kelvin–Helmholtz eigenvalues and eigenmodes in compressible Bickley jets and wakes

This research repository is prepared for supervisor review. The associated
manuscript has not yet been accepted for publication, and no authoritative
manuscript source is included here. The repository is a frozen publication
dossier: it supports inspection, retained-result post-processing, figure
regeneration into a fresh output directory and static integrity checks. It does
not claim that training, inference, shooting, benchmarking or classical solves
have been reproduced on a fresh machine.

## Scientific scope and main contributions

The study approximates complex spectral values and pressure eigenmodes for
compressible Bickley jets and wakes using physics-informed neural surrogates.
Branch A uses odd pressure modes and branch B uses even pressure modes. The
canonical model families are A27 (27 unique anchors, one expert), B46 (46
unique anchors, two experts) and B50 (50 unique anchors, two experts).

The main scientific contributions are the solver-certified reference workflow,
complete-anchor neural surrogates, independent P2 test evaluation,
neural-assisted shooting comparisons, the matched P9 training ablation and
component-level P3 timing evidence. The historical C52/C54 development bank
contains 4,000 references and remains separate from the independent P2 bank of
2,000 classically certified coordinates. Geometry, support, architecture and
branch-B design were development-informed. Branch-B interface checks are local
diagnostics and do not certify global continuity. P7 and P8 remain
`INSUFFICIENT_EVIDENCE`; no end-to-end speed-up or measured break-even is
claimed.

## Supervisor scientific navigation

Use the topic map below rather than internal campaign names.

| Scientific topic | Direct entry point | What it provides |
|---|---|---|
| Objectives and contributions | [Article outline](documentation/manuscript_preparation/ARTICLE_OUTLINE.md) | Scientific question, contributions, article structure and relation to ARTICLE_KH. |
| Principal numerical results | [Verified numerical results](documentation/manuscript_preparation/VERIFIED_NUMERICAL_RESULTS.md) | Frozen P2, P3, P4–P6, P9, P10 and P11 values with populations and denominators. |
| Figures and tables | [Figure/table overview](assets_article/README.md), [asset registry](assets_article/ASSET_MASTER_PLAN.csv) | F01–F08, S01–S08, T01–T06 and their exact sources. |
| Classical reference methodology | [Scientific methods](documentation/manuscript_preparation/SCIENTIFIC_METHODS.md), [exact methods](documentation/manuscript_preparation/TECHNICAL_METHODS_EXACT.md), [classical reference guide](reproduction/stage/classical_ref/README.md) | Physical problem, Riccati/root workflow, certification and modal normalization. |
| Neural architectures and training | [Scientific methods](documentation/manuscript_preparation/SCIENTIFIC_METHODS.md), [model cards](documentation/publication/MODEL_CARDS.md), [model registry](assets_article/generated/Tables/T01_MODEL_REGISTRY.md) | Anchor budgets, experts, routing, training boundaries and retained seeds. |
| Datasets and canonical checkpoints | [Data guide](data/README.md), [data dictionary](documentation/publication/DATA_DICTIONARY.md), [models guide](models/README.md), [canonical checkpoint manifest](code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json) | Training/evaluation roles, P2 populations, checkpoint identities and lineage. |
| Reproducibility instructions | [Tests and verification](tests/README.md), [reproducibility matrix](documentation/publication/REPRODUCIBILITY_MATRIX.md) | Read-only checks, their commands and the boundary between static verification and numerical reproduction. |
| Provenance and validation evidence | [Provenance guide](documentation/publication/PROVENANCE_GUIDE.md), [final post-processing report](documentation/final_postprocessing/FINAL_POSTPROCESSING_REPORT.md), [clean-clone receipt](documentation/publication/CLEAN_CLONE_VERIFICATION.json) | Historical/current separation, frozen validation evidence and portability results. |
| Known limitations | [Discussion and limitations](documentation/manuscript_preparation/DISCUSSION_AND_LIMITATIONS.md), [limitations table](assets_article/generated/Tables/T04_LIMITATIONS.md), [B46/B50 identity report](documentation/publication/B46_B50_CHECKPOINT_IDENTITY_REPORT.md) | P3 replay exception, P7/P8 status, P10 interface limits, P11 cost limits and B46/B50 lineage caveat. |

## Evidence trail for the main conclusions

- **P2 direct accuracy and modal reconstruction:** see the frozen values,
  denominators and sources in [VERIFIED_NUMERICAL_RESULTS.md](documentation/manuscript_preparation/VERIFIED_NUMERICAL_RESULTS.md),
  with F04/F05 and T01/T02.
- **Neural-assisted shooting:** see F06 and the method-specific rows in the
  [frozen numerical results](documentation/manuscript_preparation/VERIFIED_NUMERICAL_RESULTS.md).
- **Physics-informed ablation:** see the matched P9 description in [Discussion
  and limitations](documentation/manuscript_preparation/DISCUSSION_AND_LIMITATIONS.md)
  and F07/T04. It does not transfer automatically to historical canonical models.
- **Computational cost:** see F08 and T03. These are component CPU wall-clock
  contracts, not end-to-end acceleration claims.
- **B46/B50 modal equality:** exact expert-1 tensor identity is `VERIFIED`, the
  modal-path explanation is `RESOLVED`, the historical origin is `UNRESOLVED`,
  and a causal anchor-budget comparison is `NOT_ESTABLISHED`.

## Repository map

| Purpose | Location |
|---|---|
| Campaign code and retained portable adapters | `code/` |
| Observed configurations and relocation policy | `configs/` |
| Training, classical and independent-test data | `data/` |
| Canonical model links and lineage | `models/` and `reproduction/stage/results/learning/` |
| Frozen result tables by scientific role | `results/` |
| Sealed historical release tree | `reproduction/stage/` |
| Methods, validation and provenance | `documentation/` |
| Figures, tables and generators | `assets_article/` |

## Safe local checks

```bash
python3 -B tests/validate_publication_metadata.py
python3 -B tests/verify_publication.py
python3 assets_article/figure_generation/run_publication_assets.py --list
python3 assets_article/figure_generation/run_publication_assets.py --asset F06 --dry-run --output-dir /tmp/article_jet_sillage_figures
```

The metadata checker validates seed identities, retained P2 denominators and
generator portability without loading checkpoints. The publication verifier
checks hashes, links, manifests, checkpoint archives and source compilation
without scientific execution. Figure execution requires an explicit fresh
`--output-dir` and `--execute`; it is not run by the integrity checks.

The historical observed environment is recorded in
`configs/requirements-scientific.txt`. Exact plotting versions were not
established. Git LFS pointer identity and hydrated object integrity are
separate checks. A passing static verifier is not a claim of full numerical
reproducibility.

## Administrative publication preparation

Licensing, citation metadata, DOI registration, release tagging and external
archival are separate approval-gated tasks. The tracked [release checklist](documentation/publication/RELEASE_CHECKLIST.md)
records those decisions. The associated manuscript is not yet accepted, and no
license, citation file, DOI or release tag is currently applied.

ARTICLE_KH is a read-only methodological reference and is not a dependency of
this repository.
