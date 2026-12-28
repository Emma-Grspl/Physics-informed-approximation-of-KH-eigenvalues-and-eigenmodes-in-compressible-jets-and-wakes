# Physics-informed approximation of Kelvin–Helmholtz eigenvalues and eigenmodes in compressible jets and wakes

This repository contains the consolidated, frozen publication dossier for a physics-informed neural approximation of complex spectral values and pressure eigenmodes in compressible Bickley jets and wakes. It is organized for inspection, figure regeneration, and future reproduction on a compatible environment; no training or scientific calculation is performed by the publication checks.

## Scientific scope

The study treats two parity branches of the Bickley jet/wake stability problem. Branch A uses odd pressure modes and branch B even pressure modes. The canonical surrogate families are A27 (one expert, 27 unique training anchors), B46 (two experts, 46 unique anchors), and B50 (two experts, 50 unique anchors), each retained with three frozen seeds. The independent P2 test bank contains 2,000 classically certified coordinates (1,000 per branch). Its classical labels were constructed independently of neural inference, while the domain, support, architectures, and branch-B design were informed by development evidence.

The historical C52/C54 development bank (4,000 references) is kept separate from P2. Branch-B expert interfaces are evaluated on their measured supported rows; the dossier does not claim global continuity certification. P9 is a matched scratch-model ablation, distinct from the canonical historical checkpoints. P3 reports component CPU wall-clock contracts and documents the sample_id=11805 replay exception and sensitivity policy. P11 remains partial historical cost accounting. P7 and P8 remain `INSUFFICIENT_EVIDENCE`. No end-to-end speed-up or measured break-even is claimed.

## Representative generated assets

The final figure assets are generated from frozen sources and include titled/notitle PNG, PDF, and SVG variants.

- [F01 — base flows and parity modes](assets_article/generated/F01/F01_titled.png)
- [F04 — direct spectral prediction accuracy](assets_article/generated/F04/F04_titled.png)
- [F05 — pressure modes and derivatives](assets_article/generated/F05/F05_titled.png)
- [F06 — neural-assisted shooting](assets_article/generated/F06/F06_titled.png)
- [F07 — physics-informed ablation](assets_article/generated/F07/F07_titled.png)

The complete registry, scripts, captions, provenance and supplementary assets are indexed in [ASSET_MASTER_PLAN.csv](assets_article/ASSET_MASTER_PLAN.csv), [ASSET_GENERATION_PLAN.md](assets_article/ASSET_GENERATION_PLAN.md), and `assets_article/generated/*/PROVENANCE.md`.

## Repository map

| Purpose | Location |
|---|---|
| Frozen canonical checkpoints and lineage | `models/`, `reproduction/stage/results/learning/` |
| Independent P2 references and retained result tables | `results/`, `data/` |
| Reproducible campaign entry points and configurations | `code/campaigns/`, `code/`, `configs/` |
| Figure generators and style | `assets_article/figure_generation/` |
| Generated figures and tables | `assets_article/generated/` |
| Methods, numerical values, captions and limitations | `documentation/manuscript_preparation/` |
| Consolidation, retention and integrity evidence | `documentation/consolidation/`, `documentation/final_postprocessing/`, `documentation/final_release_audit/` |
| Read-only publication verifier | `tests/verify_publication.py` |

## Environment and checks

The retained execution records specify Python 3.11.6 with NumPy 1.24.4, SciPy 1.11.4, pandas 2.1.3 and PyTorch 2.1.1; see [requirements-scientific.txt](configs/requirements-scientific.txt). Install the documented environment on a compatible machine, then run the campaign entry points with the path adapter and the frozen configurations described in [code/README.md](code/README.md). The repository's publication check is read-only:

```bash
python3 -B tests/verify_publication.py
```

It validates hashes, internal links, checkpoint archives, canonical model identities, manifests and Python path transformations without importing scientific modules or executing training, shooting, benchmarking, or classical solves. Numerical reproducibility should be assessed separately under the documented protocols.

## Interpretation limits

Results are restricted to the certified P2 support, the stated masks, thresholds, seeds and method-specific denominators. C52/C54 historical development results are not pooled with P2. Domain and model design are development-informed, and the branch-B seam evidence is local. Detailed negative results, provenance, cost boundaries and exclusions are recorded in [DISCUSSION_AND_LIMITATIONS.md](documentation/manuscript_preparation/DISCUSSION_AND_LIMITATIONS.md), [COMPUTATIONAL_COST_CLAIMS.md](documentation/final_postprocessing/COMPUTATIONAL_COST_CLAIMS.md), and [FINAL_CLAIM_EVIDENCE_MATRIX.csv](documentation/final_postprocessing/FINAL_CLAIM_EVIDENCE_MATRIX.csv).

This repository does not add a publication DOI, license, or bibliographic reference.
