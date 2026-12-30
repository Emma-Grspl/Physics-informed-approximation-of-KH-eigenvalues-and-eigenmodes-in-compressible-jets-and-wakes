# Active data dictionary

This compact dictionary covers files used by the publication layer. It does not infer fields from uninspected NPZ payloads.

| File | Key fields | Scope and denominator |
|---|---|---|
| `results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv` | model, branch, seed, sample_id, Mach, alpha, expert, cr/ci predictions and references, spectral/modal flags, p/q errors and overlaps | 9,000 model/seed rows; n=1,000 per model/seed; P2 only |
| `results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/SUMMARY.csv` | model, seed, n, spectral/joint/strict rates and error summaries | Derived from the 9,000 P2 rows; failures remain in n |
| `results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/POINTWISE.csv` | method, model, branch, seed, sample_id, physical_id, initialization, root/certification flags and corrected metrics | 27,000 logical rows; 2,000 branch/sample coordinate keys |
| `results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/PHYSICAL_ATTEMPTS.csv` | physical_id, representative method/model row, root and certification outcomes, timing fields | 26,055 physical attempts after alias accounting |
| `results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/ALIAS_MAP.csv` | logical key, physical_id, representative key and shared-result flags | 945 exact aliases relative to physical attempts |
| `results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL/*.csv` | component, method/model, sample scope, median and dispersion timing fields | P3 measured component contracts; sample_id=11805 policy applies to branch-B aggregates |
| `results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/COUNTS.json` | panel_logical, panel_physical, shooting_measured_calls, shooting_untimed_warmups | 864 logical panel rows (27 groups × 32; A 352, B 512), 6,048 timed repeats (864 × 7), 217 warmups; the B leave-one-out sensitivity retains 496 rows from 16 groups and 848 rows overall |
| `results/ablations/PARTIII_P9_MATCHED_ABLATION_RUN_V1_20261223/FINAL/*.csv` | matched model/seed arms, spectral/modal errors, paired differences and region labels | P9 nine matched scratch model/seed pairs |
| `assets_article/generated/Tables/T02_DENOMINATORS.csv` | phase, method, branch, coordinate, logical and physical counts, status and alias policy | Historical D01-D10 and current P2 P2-01/P2-02 are explicit and not pooled |

NPZ arrays are used only through the existing manifests and figure provenance. No additional array shape or field claim is made here.
