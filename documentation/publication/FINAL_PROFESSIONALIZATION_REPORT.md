# Final professionalization report

**Current status: `PORTABILITY_REPAIR_READY_FOR_REVIEW`**

## Published baseline

The public baseline remains `09eb86010db264b949c9a7f2a6891228cf1a2253` on
`main`.  This portability repair is still uncommitted and unpublished.  The
previous professionalization commit and clean-clone report remain historical
receipts; they are not overwritten.

## Portability repair

The clean-clone verifier's 18 findings were inspected individually.  Six
historical directory roots and twelve reference-artifact references are now
resolved by the explicit registry in `configs/public_path_registry.json` and
the strict standard-library resolver in `code/portable/public_paths.py`.
`documentation/publication/PORTABILITY_PATH_REGISTRY.csv` records the original
plan field, expected artifact, public path, identity evidence, workflow need,
classification and resolution for every finding.  All twelve artifact rows
match their frozen PLAN.json SHA256 values and the retained historical archive
index.  No genuinely missing required artifact remains.

Historical PLAN.json bytes were not modified.  Historical execution paths are
preserved as provenance; they are resolved at verification time to retained
public result roots.  Unknown `/lustre` roots fail strictly, and path
resolution cannot escape the repository.  The P3 benchmark and classical pilot
paths encountered during recursive inspection are also registered; the pilot
is retained as historical evidence and is not an active workflow dependency.

## Checks executed for the candidate repair

| Check | Result | Scope |
|---|---|---|
| `python3 -B tests/test_public_path_resolution.py` | PASS (`PUBLIC_PATH_RESOLUTION_PASS`) | Registry, safety, recursive mapping and six artifact hashes |
| `python3 -B tests/verify_publication.py` | PASS; zero failures; 10 plan roots and 12 plan references resolved | Static hashes, manifests, links, compilation and CRCs; zero scientific executions/imports/checkpoint deserializations |
| Metadata and Markdown-link checks | PASS in the isolated hydrated checkout | Public metadata and local navigation |
| Protected-artifact receipt | PASS; zero unexpected protected changes | Raw results unchanged; ARTICLE_KH untouched |
| Git LFS | PASS in the isolated hydrated checkout; 8,799 tracked paths and `Git LFS fsck OK` | Local hydrated object integrity only |
| Public README, documentation navigation and figures | PASS in the isolated hydrated checkout; 96 expected F01-F08/S01-S08 composites present | Static availability, not figure regeneration |

The isolated checkout required the documented setup step
`git lfs install --local --force && git lfs checkout` because its initial LFS
filters were empty.  This changed only the disposable checkout state.

## Scientific boundaries

No training, inference, shooting, benchmarking, classical solve, figure
generation or checkpoint deserialization was performed.  The B46/B50 tensor
identity investigation remains `UNRESOLVED`; no checkpoint was loaded.  P7/P8
remain `INSUFFICIENT_EVIDENCE`.  These static checks do not demonstrate full
numerical reproducibility or end-to-end replay.

## Protection and review state

`documentation/publication/PROTECTED_ARTIFACT_INTEGRITY.json` remains PASS with
`raw_results_changed=false`, `scientific_execution=false` and
`article_kh_touched=false`.  The candidate diff is not committed or pushed.
The next step is review of the complete diff and explicit approval before any
local commit or remote publication.

## Outstanding publication decisions

License, citation metadata, release naming and DOI registration remain outside
this repair and require separate explicit approval.  No claim of full numerical
reproducibility is made.
