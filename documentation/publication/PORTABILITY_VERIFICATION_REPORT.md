# Portability verification report

## Scope and decision

The published clean-clone verifier previously reported 18 findings: six
`plan_root` failures and twelve `plan_references` failures.  The failures were
caused by preserved historical `/lustre/...` execution paths resolving through
an absent public `reproduction/work` directory.  The frozen `PLAN.json` files
were inspected individually and remain byte-for-byte unchanged.

The resolution is an explicit, strict historical-to-public registry at
[`configs/public_path_registry.json`](../../configs/public_path_registry.json)
and the standard-library resolver in
[`code/portable/public_paths.py`](../../code/portable/public_paths.py).  It uses
boundary-aware longest-prefix matching, rejects an unregistered `/lustre` path,
and requires every resolved path to remain inside the repository.  No broad
substring replacement, failure suppression, or artifact substitution is used.

## Individual inventory

[`PORTABILITY_PATH_REGISTRY.csv`](PORTABILITY_PATH_REGISTRY.csv) contains one
row for each original failure, including the original plan field, expected
artifact, public location, SHA256 evidence, workflow status, classification and
resolution.  The 18 rows resolve as follows:

| Finding class | Count | Result |
|---|---:|---|
| Historical directory roots | 6 | All map to existing retained public roots. |
| Reference artifacts | 12 | All six artifacts are present for both affected plans and match their frozen SHA256 values exactly. |
| Relocated artifacts | 18 | Resolved through the registry without changing PLAN.json. |
| Unnecessary historical public dependency | 18 | The original execution-site path is not required once its retained public path is resolved. |
| Genuinely missing required artifact | 0 | No missing required artifact remains. |

The six root findings are the `reference` and `direct` roots in the P2
shooting plan, the `reference` root in the P2 direct-prediction plan, the
`direct` and `shooting` roots in the P3 benchmark plan, and the `reference`
root in the P10 interface plan.  Their retained public destinations are the
classical-reference, direct-prediction and shooting result directories.

The twelve artifact findings are the six files
`DIAGNOSTICS.jsonl`, `MODES_A_1000.npz`, `MODES_B_1000.npz`, `REVIEW.csv`,
`SPECTRUM_CERTIFIED.csv` and `SUMMARY.csv`, each referenced by the P2 shooting
and P2 direct-prediction plans.  Their retained public copies match the plan
hashes and the hashes recorded in
`documentation/consolidation/HISTORICAL_REMOTE_ARCHIVE_INDEX.csv`.

The registry also covers historical `stage`, P3 benchmark, and classical pilot
paths encountered during strict recursive plan inspection.  The pilot is
retained for historical provenance and is marked `active_workflow=false`; it
is not silently treated as a current evaluation dependency.

## Regression coverage

`tests/test_public_path_resolution.py` verifies all registry rules, exact
prefix boundaries, longest-prefix mapping, recursive JSON relocation, strict
rejection of unknown historical roots, repository containment, and the six
reference-artifact SHA256 values.  It reports `PUBLIC_PATH_RESOLUTION_PASS`.

## Observed static checks

The following checks were run in the current checkout after the repair:

| Check | Observed result |
|---|---|
| `python3 -B tests/test_public_path_resolution.py` | PASS (`PUBLIC_PATH_RESOLUTION_PASS`) |
| `python3 -B tests/verify_publication.py` | PASS; zero failures; 10 plan roots and 12 plan references resolved; scientific executions 0; checkpoint deserialization false |
| `python3 -B tests/validate_publication_metadata.py` | Pending clean-checkout run after review |
| `python3 -B tests/validate_publication_links.py` | Pending clean-checkout run after review |
| Protected-artifact integrity | Existing receipt remains PASS; no raw scientific result or ARTICLE_KH change was made |

These are static integrity and portability checks.  They do not establish
training, inference, shooting, benchmarking, classical-solver replay or full
numerical reproducibility.  The B46/B50 tensor identity investigation remains
`UNRESOLVED`; no checkpoint was loaded.  P7/P8 remain `INSUFFICIENT_EVIDENCE`.

## Change boundary

Only the resolver, its registry, the regression test, the inventory and this
report are introduced for this repair, together with the verifier’s use of the
resolver.  No raw scientific artifact, frozen plan, checkpoint, figure, result
value or ARTICLE_KH file was modified.  No scientific computation was run.
