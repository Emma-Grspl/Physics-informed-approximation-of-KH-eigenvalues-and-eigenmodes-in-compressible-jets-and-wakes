# Release checklist

## Completed local publication engineering

- [x] Correct T01 B46/B50 seeds from `CHECKPOINTS.json`.
- [x] Correct P2 shooting scope to 2,000 coordinates, 27,000 logical attempts, 26,055 physical attempts and 945 exact aliases.
- [x] Distinguish current P2 rows from historical C52/C54 rows in T02.
- [x] Add an English navigation layer and active artifact registry.
- [x] Remove author-specific hard-coded roots from maintained figure generators.
- [x] Add a fresh-output, dry-run-safe figure wrapper.
- [x] Add metadata-only consistency checks.
- [x] Record protected artifacts and actual verification scope.

## Owner decisions required

- [ ] Approve an explicit code/data/model/documentation license, or leave the repository unlicensed.
- [ ] Approve verified citation metadata and author/version fields before creating `CITATION.cff`.
- [ ] Approve a GitHub push and any versioned release tag.
- [ ] Approve a DOI or external archival deposit, if desired.
- [ ] Approve any trusted-checkpoint tensor identity inspection for B46/B50 modal lineage.
- [ ] Provide network access or a fresh-clone receipt if clean-clone verification is required.

## Residual limitations

B46/B50 have an exact modal-metric equality pattern on all expert-1 P2 pairs and differing values on expert-0 pairs. Retained manifests establish shared code/routing context but do not by themselves establish tensor-level component reuse. This remains unresolved without checkpoint tensor inspection. The static verifier does not establish numerical reproducibility. P7/P8 remain `INSUFFICIENT_EVIDENCE`; P3/P10/P11 limitations remain in the scientific dossier.
