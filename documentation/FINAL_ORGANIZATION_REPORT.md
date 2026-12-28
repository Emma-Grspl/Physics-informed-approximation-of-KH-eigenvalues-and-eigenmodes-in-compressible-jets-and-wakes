# Final organization report

## Status

`ARTICLE_JET_SILLAGE_ORGANIZATION_COMPLETE` is prepared as a navigation and asset-plan closeout. The scientific release remains frozen; no raw result, checkpoint, threshold, protocol or figure was modified or generated.

## Structure

The dossier already follows a publication-oriented separation: `code/` for campaigns and portable scripts, `configs/` for frozen configuration, `models/canonical/` for nine selected models, `data/independent_test/` for independent references, `results/` separated by campaign, `reproduction/` for sealed release material, `documentation/` for audits and provenance, and `assets_article/` for the future figure registry. Historical sealed trees remain in place so their relative paths and manifests stay valid.

Compared with ARTICLE_KH, the reusable conventions are the separation of models/data/results/scripts, `assets_article` as the future production registry, and the publication style contract. KH-specific regime folders, figures and generators are not copied because the jet/sillage problem has different branches, Bickley profiles, routing and independent P2 evidence.

## Cleanup and preservation

The remote receipt verifies all 75 complementary OLD-only items: expected size 1,318,730,752 bytes, corrected SHA256 `a17e07f39dcf56381339e5b0700f4a75df5ac68106e7abb3d5040662f72f06b0b0`, and 7,925 listed members with no missing root. The 7 locally identical OLD-only items are also retained in the publication dossier. The two former source directories and the temporary archive remain present because the deletion command was blocked by the automatic safety review; no data was removed.

Before deletion, the measured recoverable allocation was approximately 37.16 GB for the two old directories plus 1.33 GB for the temporary archive. The current publication dossier is approximately 6.32 GB logical and 6.11 GB allocated for the publication scope.

## Validation

`python3 -B tests/verify_publication.py` passes with 1,162 Python compilations, 306 checkpoint CRC checks, 36,439 selected originals, 92 internal links, 14,073 sealed-release entries, 130 lineage entries, 422 campaign bundles, 230 result artifacts and nine canonical models. The verifier is static: it does not rerun training, shooting, benchmarks or classical solves. No active dependency points to ARTICLE_KH; historical path mappings remain archival records.

## Final state

The dossier is autonomous for the retained publication scope and ready for asset generation after the user reviews `ASSET_MASTER_PLAN.csv` and `ASSET_GENERATION_PLAN.md`. P7/P8 remain `INSUFFICIENT_EVIDENCE`; P3, P9, P10 and P11 restrictions remain explicit in the asset plan.
