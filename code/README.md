# Code

This directory contains campaign entry points, frozen runtime sources and path adapters. The campaigns are retained for provenance; the publication layer does not invoke them during static verification.

## Active entry points

- Classical P2 reference: `campaigns/PARTIII_P2_CLASSICAL_FULL_V1/full.py`
- Direct P2 prediction: `campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/predict.py`
- P2 shooting: `campaigns/PARTIII_P2_SHOOTING_V1/shoot.py`
- P3 timing: `campaigns/PARTIII_P3_CPU_BENCHMARK_V1/bench.py`
- P4-P6 retained post-processing: `campaigns/PARTIII_P4_P5_P6_POSTPROCESS_V1/post.py`
- P9 matched ablation: `campaigns/PARTIII_P9_MATCHED_ABLATION_V1/`
- P10 interface diagnostics: `campaigns/PARTIII_P10_INTERFACE_V1/p10.py`
- P11 cost audit: `campaigns/PARTIII_P11_COST_AUDIT_V1/cost.py`

The portable path adapter is `portable/run.py`. It translates documented historical roots into the repository staging layout; it does not select model parents or substitute historical data. Original HPC/Slurm scripts remain archival. Do not start a scientific campaign from the publication checks.

Static commands are listed in the root README and `tests/README.md`. No checkpoint payload is deserialized by those commands.
