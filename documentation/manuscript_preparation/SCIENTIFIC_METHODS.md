# Scientific methods

## Physical problem and nondimensionalization

The retained problem uses the nondimensional Bickley jet

\[U_J(y)=\operatorname{sech}^2(y),\qquad U_W(y)=1-\operatorname{sech}^2(y).\]

The input coordinates are Mach number M and streamwise wavenumber alpha. The complex phase speed is \(c=c_r+i c_i\), and the temporal growth rate is \(\omega_i=\alpha c_i\). The two retained parity branches are defined for the pressure field: A is odd and B is even. The exact governing Riccati formulation and solver constants are those sealed in `reproduction/stage/_release/plan/PASSATION_COMPLETE.md` and the classical source manifests; no alternative PDE is introduced in this preparation.

## Classical modes, boundary conditions and normalization

Classical roots are obtained by the frozen continuation/root workflow (C48--C52) and are re-evaluated with native pressure modes on 751 y points. Modal scoring uses the native mask \(|y|\le 12\) and \(|p_{ref}|>0.02\max|p_{ref}|\), with at least 32 retained points. Complex pressure is aligned with the frozen Hermitian gauge \(a=\langle p,p_{ref}\rangle/\langle p,p\rangle\); overlaps use the normalized Hermitian product. Pressure and derivative references are distinct stored quantities. The parity convention is ordinary odd/even pressure parity; construction-imposed parity is not an independent validation.

The canonical modal thresholds are \(p_{rel}\le0.35\), pressure overlap \(\ge0.90\), and derivative overlap \(q\)-overlap \(\ge0.80\). FD4 is applied to predicted pressure before masking for `fd4_exactref`; AD/stored-q and common-grid 241 diagnostics remain separate metrics.

The harmonized spectral score requires positive predicted c_i, absolute c_r and c_i errors at most 0.01, regularized component errors at most 0.10 using max(reference component, 0.05), and \(\alpha|\Delta c_i|\le0.002\). The historical 2% complex-relative diagnostic is not substituted for the final score.

## Neural models and complete-anchor policy

The canonical models use complete anchors: every supervised coordinate carries a complete complex eigenvalue and pressure mode, and the same coordinates are used for spectral and modal supervision. No spectral-only anchor is counted in the retained strict-budget chain; unlabeled physics collocations are allowed. A27 uses 27 unique anchors and one expert. B46 uses 46 unique anchors and two experts. B50 uses 50 unique anchors and two experts. Retained seeds are A27: 12345, 23456, 34567; B46/B50: 12345, 34567, 54321.

The release preserves the model classes, checkpoint hashes, curriculum histories and source manifests. It does not restate layer widths or learning-rate schedules that are not explicitly available in the canonical manifests. P9 is a matched scratch ablation: identical architecture and paired model/seed endpoints, with the final recorded training step at 14,000 Adam steps; it is not a re-evaluation of the historical canonical models.

## Expert partition and routing

Branch B uses two local experts on C11-supported coordinates. The frozen router is B-only and uses alpha=0.1: alpha \(\le0.1\) routes to expert 0 and alpha >0.1 to expert 1 in the F03 representation. Development also informed a Mach-dependent support envelope and a smoothstep c_i transition around M=1--1.25; this envelope is not a second alpha router. B46/B50 support, architecture, partition and selection therefore remain development-informed. P10 forced-expert comparisons are local interface diagnostics and do not certify global continuity.

## Training, evaluation and denominators

C52/C54 historical development uses 4,000 unique certified coordinates (2,000 per branch); three model/seed rows produce 6,000 logical observations per model, not 6,000 unique coordinates. P2 is a new bank of 2,000 certified coordinates (1,000 per branch), with labels constructed by the classical pipeline independently of direct-prediction inference. P2 direct evaluation contains n=1,000 per model/seed, 9,000 predictions in total. Shooting logical denominators are n=1,000 per method/model/seed row where a seed is present; random banks are shared per branch and are not duplicated across models. The P2 shooting archive contains 27,000 logical attempts and 26,055 physical attempts.

P3 timing measures seven post-warmup repeats per matched point on CPU. Direct timing contracts are SPECTRAL_ONLY, NATIVE751_FD4, NATIVE751_AD and COMMON241_AD; loading, I/O, validation and scientific scoring are excluded. The main branch-B shooting aggregate excludes all 16 logical rows associated with sample_id=11805 (864 to 848); the complete panel is retained as S07.

P9 contains nine matched model/seed pairs, two arms and n=1,000 per arm/row. P10 contains 1,248 geometric grid rows, 1,234 supported rows and 618 supported seam rows; these are routed interface observations, not unique P2 coordinates. P7 and P8 are INSUFFICIENT_EVIDENCE and are excluded from all claims.

## Reproducibility boundary

The release audit verifies path, manifest and hash integrity, but did not rerun training, shooting, modal solves or checkpoint deserialization. P3 timings are hardware- and thread-specific. P11 provides partial observed lineage and hypothetical scenarios; anchor-creation and full offline construction costs are not established.
