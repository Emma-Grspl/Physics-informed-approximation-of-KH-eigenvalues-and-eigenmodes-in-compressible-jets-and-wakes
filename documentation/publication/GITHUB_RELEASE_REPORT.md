# GitHub release report

**Repository:** https://github.com/Emma-Grspl/Physics-informed-approximation-of-KH-eigenvalues-and-eigenmodes-in-compressible-jets-and-wakes

## Published release

- Remote branch: `main`; the dossier commit is `6d998d7269fc6c4a67ddcad3547047a0d2b84d5e`, followed by the publication-report commit. The remote HEAD was checked after the report push and matches the local HEAD.
- The existing remote commit `a01fa7586c0694fa89d2a46c4b4f2032a979a935` was preserved; no force-push, history deletion, or hard reset was used.
- Git tree: 37,178 published paths. Git LFS: 8,799 tracked paths and 8,435 uploaded objects (about 4.0 GB); `git lfs fsck` reports `OK`.
- Local dossier footprint before Git metadata: about 5.7 GB (6.32 GB logical bytes; 6.10 GB allocated in the sealed release audit).
- Publication scope: code, configurations, frozen canonical models and lineage, P2 references/results, P3/P4–P6/P9/P10/P11 retained outputs, F01–F08/S01–S08 assets, tables, manuscript preparation, provenance, manifests and tests.
- Excluded from the Git publication: `.DS_Store`, Python caches, local environments, empty `reproduction/work` staging, and the superseded `assets_article/historical_proposals` symlink. These local scientific files were not deleted.

## Verification

- `python3 -B tests/verify_publication.py` → `PASS` (the verifier JSON records exact counts): no scientific execution, scientific-module import, checkpoint deserialization, or source-directory access.
- The verifier recorded 1,162 Python compilations, 36,439 selected-original hashes, 14,073 sealed-release hashes, 306 checkpoint CRC checks, 9 canonical models and no failures.
- GitHub accepted the commit and all LFS objects. It emitted only recommended-size warnings for six retained regular text files (61–89 MB); none exceeded the regular-file rejection threshold.
- Repository description and the requested scientific topics were set; visibility was already public and was not changed.
- ARTICLE_KH remains strictly read-only and unchanged. Raw scientific results remain unchanged; no training, shooting, benchmark, inference, or classical solve was launched.

Scientific limitations and evidence exclusions remain exactly those documented in the frozen dossier: C52/C54 historical development versus independent P2, development-informed support/design, local branch-B seam evidence without global continuity certification, the P3 replay exception and 11805 sensitivity policy, partial P11 accounting, no end-to-end acceleration claim, and P7/P8 `INSUFFICIENT_EVIDENCE`.
