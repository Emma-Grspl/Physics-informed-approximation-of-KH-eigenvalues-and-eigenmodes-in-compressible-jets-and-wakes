# T02_DENOMINATORS

Historical C52/C54 rows (D01-D10) and current independent P2 rows (P2-01/P2-02) are intentionally displayed together with an explicit phase/status field. They must never be pooled.

| record_id | phase | method | branch | model_or_seed | unique_coordinates | logical_predictions_or_attempts | physical_calculations | seeds | aggregate_denominator | status | alias_policy | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D01 | C52/C54 | DIRECT | A | A27 | 2000 | 6000 | not applicable | 3 | 6000 | CANONICAL | three seed rows are pooled, not additive coordinate sets | reproduction/stage/results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1/C54_FINAL_SCORING_V2/PER_SEED.csv |
| D02 | C52/C54 | DIRECT | B | B46 | 2000 | 6000 | not applicable | 3 | 6000 | CANONICAL | three seed rows are pooled, not additive coordinate sets | same PER_SEED.csv |
| D03 | C52/C54 | DIRECT | B | B50 | 2000 | 6000 | not applicable | 3 | 6000 | CANONICAL_DEVELOPMENT_NOT_BLIND | development replay; do not call blind | same PER_SEED.csv and MANIFEST.json |
| D04 | C47/C54 | PINN_SEEDED | A | 3 training seeds | 2000 | 6000 | logical attempts are 6000 | 3 | 6000 | CANONICAL_METHOD | augmented/original/original_certified are views, not extra points | C54_FINAL_SCORING_V2/POOLED.csv |
| D05 | C47/C54 | PINN_SEEDED | B | 3 training seeds | 2000 | 6000 | logical attempts are 6000 | 3 | 6000 | CANONICAL_METHOD | augmented/original/original_certified are views, not extra points | C54_FINAL_SCORING_V2/POOLED.csv |
| D06 | C47/C54 | RANDOM | A | 20261126/27/28 | 2000 | 6000 | logical attempts are 6000 | 3 | 6000 | CANONICAL_METHOD | three random seeds; separate from training seeds | C54_FINAL_SCORING_V2/POOLED.csv |
| D07 | C47/C54 | RANDOM | B | 20261126/27/28 | 2000 | 6000 | logical attempts are 6000 | 3 | 6000 | CANONICAL_METHOD | three random seeds; separate from training seeds | C54_FINAL_SCORING_V2/POOLED.csv |
| D08 | C47/C54 | RANDOM_LOGUNIFORM_V1 | A | 20261126/27/28 | 2000 | 6000 | logical attempts are 6000 | 3 | 6000 | HISTORICAL_CONTROL | variant is a control, not pooled with RANDOM | RANDOM_LOGUNIFORM_SCORE_V1/MANIFEST.json |
| D09 | C47/C54 | RANDOM_LOGUNIFORM_V1 | B | 20261126/27/28 | 2000 | 6000 | logical attempts are 6000 | 3 | 6000 | HISTORICAL_CONTROL | variant is a control, not pooled with RANDOM | RANDOM_LOGUNIFORM_SCORE_V1/MANIFEST.json |
| D10 | C54 aggregate | ALL SHOOTING METHODS | A+B | 3 methods | 4000 | 36000 | 26055 in P2 physical replay | 9 | 36000 | LOGICAL_ONLY | 36,000 is logical C47/C54; 26,055 belongs to P2 physical outputs and is not substituted | C54_FINAL_SCORING_V2/MANIFEST.json; P2 shooting FINAL |
| P2-01 | P2 | DIRECT | A+B | A27/B46/B50 | 2000 | 9000 | not applicable | 3 per model | 9000 | CURRENT_P2 | 1000 independent coordinates per model/seed; complete P2 bank is independent of neural inference | results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/SUMMARY.csv |
| P2-02 | P2 | SHOOTING | A+B | all retained methods | 2000 | 27000 | 26055 | method-specific | 27000 logical; 26055 physical | CURRENT_P2 | 945 exact aliases; 81000 pipeline rows are views, not new attempts | results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/MANIFEST.json; POINTWISE.csv; ALIAS_MAP.csv; PHYSICAL_ATTEMPTS.csv |
