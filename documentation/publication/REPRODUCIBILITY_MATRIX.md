# Reproducibility matrix

Static checks below were executed in the repository checkout at HEAD
`09eb86010db264b949c9a7f2a6891228cf1a2253` and, for the portability repair,
in an isolated hydrated checkout with the candidate resolver files overlaid.
They consume retained metadata, manifests and text/CSV outputs.  They do not
load checkpoints or import scientific modules.

| Level | Exact command or evidence | Status | What it establishes | What it does not establish |
|---|---|---|---|---|
| Public path regression | `python3 -B tests/test_public_path_resolution.py` | PASS (`PUBLIC_PATH_RESOLUTION_PASS`) | Strict historical-to-public mapping, boundary safety, recursive JSON handling and six reference SHA256 identities | Numerical correctness or checkpoint loading |
| Publication verifier | `python3 -B tests/verify_publication.py` | PASS; zero failures; 10 plan roots and 12 plan references resolved | Manifest, hash, link, source-compilation, CRC and portable-plan integrity | Training, inference, shooting, benchmarking, classical replay or numerical equivalence |
| Metadata consistency | `python3 -B tests/validate_publication_metadata.py` | PASS in the hydrated isolated checkout | Canonical seeds, P2 denominators and generator-root portability | Scientific correctness or checkpoint loading |
| Markdown links | `python3 -B tests/validate_publication_links.py` | PASS in the hydrated isolated checkout; zero missing links | Local public navigation integrity | Network URL availability |
| Maintained-source syntax | AST parse over maintained generators and metadata tests | PASS | Syntax validity without scientific execution | Runtime behavior or numerical equivalence |
| Protected artifacts | `documentation/publication/PROTECTED_ARTIFACT_INTEGRITY.json` | PASS; zero unexpected protected changes | Raw-result and ARTICLE_KH protection receipt remains valid | Remote object comparison |
| Git LFS inventory and fsck | `git lfs ls-files -l`; `git lfs fsck` after `git lfs install --local --force && git lfs checkout` | PASS in the hydrated isolated checkout; 8,799 paths, `Git LFS fsck OK` | Local pointer and hydrated-object integrity | Remote availability or scientific reproducibility |
| Clean-clone public navigation | README, documentation navigation and expected F01-F08/S01-S08 composite inventory | PASS in the hydrated isolated checkout; 96 expected composites present | Public documentation and figure availability | Figure regeneration or visual identity |
| Checkpoint load/inference | Approved canary | NOT_RUN | None | B46/B50 tensor lineage; investigation remains `UNRESOLVED` |
| Classical solve/shooting/training | Scientific campaign commands | NOT_RUN by constraint | None | All numerical claims and end-to-end reproducibility |

The portability repair preserves every historical PLAN.json and resolves only
the paths recorded in
[`PORTABILITY_PATH_REGISTRY.csv`](PORTABILITY_PATH_REGISTRY.csv).  The 18
previous clean-clone findings are now covered by strict registry resolution;
no failed check was skipped or redefined.  No status here is a claim of full
numerical reproducibility.
