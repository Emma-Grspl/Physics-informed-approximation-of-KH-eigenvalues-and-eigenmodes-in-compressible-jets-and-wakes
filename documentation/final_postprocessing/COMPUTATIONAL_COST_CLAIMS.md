# Computational cost claims

## Measurements allowed in the article

P3 directly measures per-point CPU wall latency on seven repeats (after warmup) for four direct-output contracts, initialization, and a 32-point-per-branch shooting panel. The timing scope excludes loading, I/O, validation and scientific scoring. The reported direct contracts are spectral-only, common-grid AD, native-grid FD4 and native-grid AD. Their means are the values in `results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL/DIRECT_SUMMARY.csv`.

The defensible statement is contract-specific: spectral-only inference is roughly an order of magnitude lower latency than modal contracts in this CPU setup; native AD is slower than native FD4; initialization is a separate measured component; shooting-panel latency is much larger and highly variable. Exact factors must be computed only between rows with the same model, seed, population, contract and hardware.

## P3/P11 distinctions

- **Spectral prediction:** directly measured by P3 `SPECTRAL_ONLY` rows.
- **Modal prediction:** directly measured by `NATIVE751_FD4`, `NATIVE751_AD` and `COMMON241_AD` rows.
- **Initialization:** directly measured in `INITIALIZATION_SUMMARY.csv`; nearest and IDW are not interchangeable with PINN-seeded initialization.
- **Shooting and certification:** P2/P3 outputs include distinct raw, numerical-pipeline and certification timers; they are not direct-model latency.
- **Training:** P11 has only partial observed lineage for some B50 stages; A27/B46 construction chains are incomplete for cost accounting.
- **Historical estimates:** P11 amortization and break-even rows are explicitly `SCENARIO_NOT_MEASURED`; they are not experiments.
- **Insufficient provenance:** anchor-creation cost and full offline construction cost are `NOT_ESTABLISHED`.

No end-to-end speed-up factor is authorized. Do not combine P3 direct latency with P11 hypothetical offline amortization and call the result an observed acceleration. Do not compare unmatched populations or output contracts. P11 may be presented as a cost-accounting limitation and as a set of hypothetical scenarios in the supplement only.
