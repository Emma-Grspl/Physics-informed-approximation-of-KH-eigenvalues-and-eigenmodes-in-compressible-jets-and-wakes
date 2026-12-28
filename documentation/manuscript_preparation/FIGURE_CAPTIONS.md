# Figure captions

The captions below are the approved scientific wording for the frozen assets. They keep populations, statistics and limitations explicit.

## Main figures

**F01 — Base flows and symmetry of the eigenmodes.** Three horizontal panels show (a) the nondimensional Bickley jet \(U_J=\mathrm{sech}^2 y\) and complementary wake \(U_W=1-\mathrm{sech}^2 y\) with distinct line styles, (b) a deterministic classical odd-pressure mode on branch A, and (c) a deterministic classical even-pressure mode on branch B. Classical eigenfunctions are black solid curves and are normalized as \(\operatorname{Re}(p)/\max|p|\); the selected P2 examples and their M and alpha values are specified in the caption/provenance. Imposed parity is a construction convention and is not presented as an independent validation.

**F02 — Certified classical spectra on the P2 test domains.** Six point-only panels display the 2,000 certified P2 classical references, with branch A and B rows and matched columns for the spectral quantities. Each point is one certified coordinate; no interpolation or extrapolation is used. Column colorbars share a normalization between branches, while the branch-specific axis limits are stated on the axes. The domain is the P2 support, not a global spectral landscape.

**F03 — Neural surrogate construction and expert partitioning.** (a) C11 support and the 27 unique A27 training anchors; (b) C11 branch-B support with the 46 B46 and 50 B50 unique anchors and the frozen two-expert partition; (c) unique budgets, expert assignments and shared coordinates; (d) the canonical model architecture and B-only routing. A27 is an independent one-expert construction, not a predecessor of B46/B50. The alpha=0.1 route is distinct from the Mach-dependent support envelope and smoothstep information. Geometry, support, architectures and partition choices were development-informed; P10 does not certify global continuity.

**F04 — Direct spectral prediction accuracy on the independent P2 test bank.** Rows correspond to A27, B46 and B50; columns show absolute errors in c_r, c_i and omega_i. Each map is the coordinate-wise median across the three retained seeds, with a common normalization within each metric column. Per-model/per-seed spectral, joint and strict-joint rates use n=1,000 and are reported in the synchronized table.

**F05 — Neural approximation of pressure eigenfunctions and their derivatives.** Deterministic examples use the smallest certified P2 sample IDs (A: 10000; B: 11200), mode index 0, and all retained seeds. Black curves are classical pressure components; predictions use the frozen complex gauge and FD4(p), while references use the stored ODE derivative q(y)=dp/dy. The population column reports pressure and derivative error medians and interquartile ranges over n=3,000 model/seed observations per model on a common scale. Pressure and derivative overlaps are tabulated separately.

**F06 — Neural-assisted shooting and classical baselines on the independent P2 test.** Rows are branches A and B; columns show initial spectral error, shooting success and final spectral error for PINN-seeded, nearest, IDW, random-uniform and random-log-uniform initializations. Random banks are shared per branch. Method/model/seed denominators are retained exactly; final-error distributions are conditional on finite corrected outputs and therefore do not represent all attempts. Numerical convergence, certification and branch agreement remain separate statuses.

**F07 — Contribution of physics-informed training from nine matched scratch model/seed pairs.** PINN and DATA_ONLY endpoints are linked for spectral/joint rates, pressure error and derivative error. All paired differences, including unfavorable branch-B outcomes, are retained. The figure is limited to P9 matched scratch pairs and does not establish a claim about canonical historical models.

**F08 — Component-level computational performance on CPU.** Medians with asymmetric Q1--Q3 intervals separate spectral-only inference, native FD4, native AD, common-grid AD, initialization, shooting and certification. Timings are component measurements under matched P3 contracts; loading, I/O, validation and scientific scoring are excluded. The main branch-B shooting aggregate removes sample_id=11805 under the frozen policy; the complete-versus-leave-one-out control appears in S07. No end-to-end speed-up or break-even claim is made.

## Supplementary figures

**S01 — Classical branch selection and certification.** Certified P2 points, branch labels, root/parity/certification diagnostics and failure categories are shown for the retained support. Counts are coordinate-level P2 counts; this is not a proof of global branch completeness.

**S02 — Historical anchor budgets and model selection.** C46 and related historical budget studies are shown as development provenance for A27, B46 and B50. Historical coordinates and scores are not pooled with P2; the panel documents selection logic rather than a new test.

**S03 — Inter-seed robustness and complementary distributions.** Per-seed P2 direct/shooting/modal distributions are shown with the frozen denominators. Random banks shared by branch are not duplicated across models, and no best-seed selection is allowed.

**S04 — Threshold and derivative sensitivity.** P4--P6 diagnostics compare the frozen strict, canonical and permissive thresholds and FD4/AD/stored-ODE derivative contracts. Metrics from distinct derivative definitions are not combined into one score.

**S05 — Detailed expert-interface diagnostics.** P10 seam and neighborhood rows show local expert agreement on routed C11-supported observations, including the alpha=0.1 boundary. Interface rows are not unique P2 coordinates and do not certify global continuity.

**S06 — Matched ablation detail.** The nine P9 pairs are displayed with all spectral, pressure and derivative outcomes and paired differences. PINN and DATA_ONLY are scratch arms under the matched protocol, not the canonical model registry.

**S07 — P3 replay variation and sample_id=11805 sensitivity.** The strict replay failure, certified-output agreement, root/pressure/derivative deltas, and full-versus-leave-one-out timing aggregates for branch B are shown. The strict failure remains an observed result; the exclusion is a timing sensitivity policy, not data deletion.

**S08 — Historical C52/C54 versus P2 comparison.** The 4,000-coordinate historical bank and the 2,000-coordinate P2 bank are compared with their logical and physical denominators. The panel prevents historical development statistics from being presented as independent P2 validation.
