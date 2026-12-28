# Asset generation plan

This plan records the frozen, publication-scoped figure outputs for ARTICLE_JET_SILLAGE. Figure generation reads existing P2, P3 and P9 files only; no training, inference, shooting, classical solve, benchmark or raw-result rewrite is part of this plan. ARTICLE_KH is read-only. Supplementary figures S01–S08 are generated from the validated frozen plan; they retain diagnostic and provenance limits.

## Main figures

- **F01 — Base flows and symmetry of the eigenmodes.** Compact 1×3 layout: Bickley jet/wake profiles and deterministic classical pressure examples for branches A and B. Classical curves are black solid; M and alpha are in the caption, with normalization Re(p)/max|p|. No reflected curves or independent parity validation is shown.
- **F02 — Certified classical spectra on the P2 test domains.** 2×3 point-only layout from the 2,000 certified P2 references. Shared column colorbars use identical A/B normalization; branch limits are explicit (A: alpha 0–2.05, B: alpha 0–1.10). No interpolation or extrapolation is used.
- **F03 — Neural surrogate construction and expert partitioning.** Four panels separate C11 supports and training anchors, B46/B50 partitioning, unique/shared budgets, and independent architectures/routing. A27 is not a predecessor of B46/B50; the alpha=0.1 router is B-only, and P10 remains local interface evidence rather than a global continuity certification.
- **F04 — Direct spectral prediction accuracy.** Nine P2 maps (rows A27/B46/B50; columns absolute c_r, c_i and omega_i errors), using coordinate-wise medians across the three retained seeds and one common normalization per metric column. Per-seed rate data remain in `F04_SUCCESS_RATES.csv`; CDFs are reserved for S03.
- **F05 — Neural approximation of pressure eigenfunctions and their derivatives.** Deterministically selected pressure and q(y)=dp/dy examples use the frozen gauge and normalization. Predictions use FD4(p); references use stored ODE q. The population column uses one comparable error scale; overlaps are in `F05_MODAL_STATS.csv`. B46/B50 NPZ identity checks are in `F05_DATA_IDENTITY.md`.
- **F06 — Neural-assisted shooting and classical baselines.** Frozen P2 `POINTWISE.csv`, `PIPELINES.csv`, `SUMMARY.csv`, `PHYSICAL_ATTEMPTS.csv` and `ALIAS_MAP.csv` provide initialization quality, augmented-pipeline success, original/original_certified comparison, post-shooting error distributions and certification/failure categories. Random banks are represented once per branch through A_COMMON/B_COMMON. Exact rates and denominators are in `F06_METHOD_RATES.csv`.
- **F07 — Contribution of physics-informed training.** Frozen matched P9 `SUMMARY.csv`, `PAIRED_SEED.csv`, `PAIRED_REGION.csv` and `POINTWISE.csv` provide nine model/seed pairs. PINN and DATA_ONLY endpoints and paired differences are shown for spectral success, joint success, pressure error and derivative error; unfavorable differences remain visible. Exact paired values are in `F07_PAIRED_METRICS.csv`.
- **F08 — Computational performance.** Frozen P3 CPU measurements separate spectral inference, native FD4, native AD, common-grid AD, initialization, shooting and certification. The branch-B aggregate applies the declared `sample_id=11805` leave-one-out sensitivity while retaining the complete panel as a control. Historical P11 cost scenarios and end-to-end speed-up claims are excluded from the figure. The aggregation table is `F08_TIMING_SUMMARY.csv`.

## Supplementary figures and tables

S01–S08 are generated as two-panel supplementary composites for branch certification, historical anchor budgets, inter-seed distributions, derivative/threshold sensitivity, P10 interface diagnostics, P9 detail, P3 replay variation and C52/C54 comparisons. T01–T06 are synchronized Markdown/CSV/LaTeX tables for model lineage, denominators, costs, limitations, sources and deterministic example selection. P7 and P8 remain `INSUFFICIENT_EVIDENCE` and receive no scientific conclusion.

## Source and export contract

The final F06–F08, S01–S08 and T01–T06 generator is `assets_article/figure_generation/generate_final_assets.py` and reuses `jet_sillage_style.py`. Each composite and individual panel has titled and notitle PNG exports at 360 dpi plus vector PDF and SVG. The notitle variants have no figure or panel title but retain panel labels, axes, legends and necessary annotations. Colors follow the common contract: classical black; PINN A pink; PINN B violet; nearest green; IDW gold; random red, with random uniform/log-uniform distinguished by hatch or line style.

The F01–F05 generators and their provenance files remain unchanged scientifically; only the approved layout and caption corrections are reflected. F06 certification and pipeline diagnostics remain available in their frozen source tables and are not duplicated in the main panel layout; S03/S07 retain the detailed diagnostics.

## Generation state

F01–F08 have generated titled/notitle composites and individual panels from frozen sources. F06–F08 and S01–S08 have generated titled/notitle composites and individual panels; T01–T06 have synchronized Markdown/CSV/LaTeX variants. Visual checks are performed on the final PNGs. No new scientific operation is required for these assets.
