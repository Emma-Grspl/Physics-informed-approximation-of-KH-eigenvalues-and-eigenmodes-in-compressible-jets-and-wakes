# Physics-informed approximation of Kelvin–Helmholtz eigenvalues and eigenmodes in compressible Bickley jets and wakes

This repository is a frozen publication dossier for a physics-informed neural approximation of complex spectral values and pressure eigenmodes in compressible Bickley jets and wakes. The current public layer supports inspection, retained-result post-processing, figure regeneration into a fresh output directory, and static integrity checks. It does not claim that training, inference, shooting, benchmarking, or classical solves have been reproduced on a fresh machine.

## Scientific scope

The study uses odd pressure modes in branch A and even pressure modes in branch B. Canonical model families are A27 (27 unique anchors, one expert), B46 (46 unique anchors, two experts), and B50 (50 unique anchors, two experts). Retained seeds are A27: 12345, 23456, 34567; B46/B50: 12345, 34567, 54321. The independent P2 bank contains 2,000 classically certified coordinates, 1,000 per branch. P2 labels were produced independently of neural inference, while geometry, support, architecture and branch-B design were development-informed.

The historical C52/C54 bank contains 4,000 references and remains separate from P2. P2 shooting contains 2,000 branch-specific coordinates, 27,000 logical attempts, 26,055 physical attempts and 945 exact aliases. Branch-B interface checks are local diagnostics and do not certify global continuity. P3 reports component CPU wall-clock contracts, including the sample_id=11805 replay exception. P7 and P8 remain `INSUFFICIENT_EVIDENCE`; no end-to-end speed-up or measured break-even is claimed.

## Where to start

- Reader overview: [documentation/README.md](documentation/README.md)
- Exact methods: [TECHNICAL_METHODS_EXACT.md](documentation/manuscript_preparation/TECHNICAL_METHODS_EXACT.md)
- Frozen numerical values: [VERIFIED_NUMERICAL_RESULTS.md](documentation/manuscript_preparation/VERIFIED_NUMERICAL_RESULTS.md)
- Figure and table registry: [ASSET_MASTER_PLAN.csv](assets_article/ASSET_MASTER_PLAN.csv)
- Portable asset entry point: [run_publication_assets.py](assets_article/figure_generation/run_publication_assets.py)
- Publication-engineering evidence: [documentation/publication/PROFESSIONALIZATION_REPORT.md](documentation/publication/PROFESSIONALIZATION_REPORT.md)
- Static verifier: [tests/verify_publication.py](tests/verify_publication.py)

## Repository map

| Purpose | Location |
|---|---|
| Campaign code and retained portable adapters | `code/` |
| Observed configurations and relocation policy | `configs/` |
| Training, classical and independent-test data | `data/` |
| Canonical model links and lineage | `models/` and `reproduction/stage/results/learning/` |
| Frozen result tables by campaign | `results/` |
| Sealed historical release tree | `reproduction/stage/` |
| Methods, audits and provenance | `documentation/` |
| Figures, tables and generators | `assets_article/` |

## Safe local checks

```bash
python3 -B tests/validate_publication_metadata.py
python3 -B tests/verify_publication.py
python3 assets_article/figure_generation/run_publication_assets.py --list
python3 assets_article/figure_generation/run_publication_assets.py --asset F06 --dry-run --output-dir /tmp/article_jet_sillage_figures
```

The metadata checker validates seed identities, retained P2 denominators and generator portability without loading checkpoints. The publication verifier checks hashes, links, manifests, checkpoint archives and source compilation without scientific execution. Figure execution requires an explicit fresh `--output-dir` and `--execute`; it is not run by the integrity checks.

The historical observed environment is recorded in `configs/requirements-scientific.txt` and the retained reports. Exact matplotlib and other plotting versions are not inferred where they were not recorded. Git LFS pointer identity and hydrated object integrity are separate checks. A clean-clone verification receipt is not claimed until it is actually run.

## Publication status

The repository has no owner-approved license, citation file, DOI or release tag. Proposed metadata and remaining owner decisions are listed in [RELEASE_CHECKLIST.md](documentation/publication/RELEASE_CHECKLIST.md). Archived French records remain unchanged; active navigation is maintained in English. ARTICLE_KH is a read-only methodological reference and is not a dependency of this repository.
