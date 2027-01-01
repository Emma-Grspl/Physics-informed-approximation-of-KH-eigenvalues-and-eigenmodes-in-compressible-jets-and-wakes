# Documentation

This directory contains the English scientific navigation layer, exact methods,
frozen numerical results, validation evidence and preserved historical
provenance. It is organized by scientific purpose; internal campaign names are
kept in source records where they are needed for traceability.

## Scientific reading path

1. [Article outline](manuscript_preparation/ARTICLE_OUTLINE.md) — objectives,
   contributions, article structure and the relation to ARTICLE_KH.
2. [Scientific methods](manuscript_preparation/SCIENTIFIC_METHODS.md) and
   [exact technical methods](manuscript_preparation/TECHNICAL_METHODS_EXACT.md)
   — physical problem, classical solver, neural architectures, training,
   routing and evaluation contracts.
3. [Verified numerical results](manuscript_preparation/VERIFIED_NUMERICAL_RESULTS.md)
   — principal values, populations, denominators and source files.
4. [Figure and table assets](../assets_article/README.md) and
   [asset registry](../assets_article/ASSET_MASTER_PLAN.csv) — manuscript and
   supplementary evidence.
5. [Data dictionary](publication/DATA_DICTIONARY.md), [data guide](../data/README.md)
   and [models guide](../models/README.md) — datasets, canonical checkpoints and
   provenance boundaries.
6. [Provenance guide](publication/PROVENANCE_GUIDE.md) and
   [reproducibility matrix](publication/REPRODUCIBILITY_MATRIX.md) — validation
   evidence and the boundary between static checks and numerical reproduction.
7. [Discussion and limitations](manuscript_preparation/DISCUSSION_AND_LIMITATIONS.md)
   — claims supported, exclusions and known limitations.

## Directory roles

- `manuscript_preparation/`: exact methods, verified numerical values, captions,
  source index and scientific limitations.
- `scientific_protocol/`: frozen populations, thresholds and pipeline contracts.
- `final_postprocessing/` and `final_release_audit/`: sealed post-processing and
  release evidence.
- `provenance/` and `consolidation/`: historical source records; original
  language and bytes are preserved.
- `publication/`: current provenance, validation, artifact registries and
  administrative publication planning.

## Current status

The repository is prepared for supervisor review. The associated manuscript has
not yet been accepted for publication, and no authoritative manuscript source
is included in the repository. ARTICLE_KH remains a read-only methodological
reference.

Administrative publication preparation—licensing, citation metadata, DOI,
release tagging and external archival—is kept separate from the scientific
navigation above. The tracked [release checklist](publication/RELEASE_CHECKLIST.md)
records those approval-gated decisions.
