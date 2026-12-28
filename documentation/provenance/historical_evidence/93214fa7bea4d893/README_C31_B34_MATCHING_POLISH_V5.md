# C31 V5 — B34 numerical matching polish

**Purpose.** Only the five B34 PINN-seeded first-start roots rejected on C11 modal matching (`24,25,26,37,38`) are re-solved from the **V3-computed roots**, with the C11 L=15 modal integrator settings. No C11 reference root is used for seeds or stopping. The reference C11 numerical matching criterion remains `<1e-7`; independent matching at L=40 remains `<1e-6`. The optimizer is made **more**, not less, precise. Normalization, even parity, symmetry, and center/phase criteria remain stringent. The amplitude at L=15 is recorded but is not treated as a universal BC: some original C11 modes also violate the former 0.01 amplitude limit.

**Outputs.** Every tested case writes a new result in `results/analysis/C31_b34_matching_polish_v5/points`. None of A42, B34, C11, C31 V1–V4, or frozen files is modified.

**Scope.** This is a *diagnostic numerical refinement* on historical C11 locations. Its time is NOT an end-to-end benchmarking latency. A fair benchmarking V6 must restart all four timed strategies from scratch with revised, predeclared acceptance and include all costs and failures; it must not take credit for previous V3 roots.

**Run.** `python code/scripts/analysis/c31_b34_matching_polish_v5.py --preflight`, `bash code/scripts/hpc/C31_B34_MATCH_SUBMIT_V5.sh`, then `bash code/scripts/hpc/C31_B34_MATCH_CHECK_V5.sh`; finally `python code/scripts/analysis/c31_b34_matching_summary_v5.py`.

**Remaining physics caveat.** Agreement with C11 finite-domain modes and asymptotic logarithmic-derivative endpoint initialization do not by themselves establish domain-size convergence, especially in near-neutral and low-alpha B regimes. That requires an independent numerical L-convergence study, distinct from benchmark optimization.
