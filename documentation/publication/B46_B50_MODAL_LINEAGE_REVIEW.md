# B46/B50 modal lineage review

## Retained P2 observation

The frozen P2 direct pointwise file contains 3,000 paired B46/B50 model-seed/sample observations. Their predicted spectral components differ in all paired rows. Exactly 2,676 pairs have identical values for the retained modal metrics (`native_p_rel`, `native_q_rel`, `native_p_overlap`, `native_q_overlap`, `ad_p_rel`, `ad_q_rel`, `common241_p_rel`, `common241_q_rel` and `ad_vs_fd4_rel`); all 2,676 are expert-1 rows (alpha > 0.1). The 324 expert-0 pairs differ for these metrics.

This is an aggregation of the existing `results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv`; no inference or checkpoint loading was performed.

## Manifest evidence

The evaluation manifests for all three B46 seeds and all three B50 seeds record `C41_B0_EVAL_COMPLETE`, `reference_labels_for_training=false`, `optimizer_steps=0`, `new_shooting=0`, `independent_blind_validation=false` and the same SHA256 values for the code files `global_kh_pinn.py`, `c37_b0_scratch_curriculum_v1.py`, `c39_b0_residual_tail_v1.py` and `c41_b1_local_ci_v1.py`. The exact manifest families are:

- `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed{12345,34567,54321}/MANIFEST.json`
- `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed{12345,34567,54321}/MANIFEST.json`

The manifests establish common code and adapter context, but they do not expose tensor-level state-dict sharing or prove why expert-1 modal metrics are identical. The equality pattern is therefore **UNRESOLVED**, not evidence of corruption or fabrication.

## Scientific handling

B46 remains the documented lower-budget branch-B configuration where supported by historical selection evidence. B50 remains a complementary development-informed configuration. Both complete result sets are retained. The equality pattern must not be presented as an independent modal replication or as a clean causal anchor-budget experiment. The owner approved a tensor-only inspection of the six trusted checkpoint files, but the execution call was blocked by the automatic approval reviewer after the Codex usage limit was reached. No checkpoint was loaded, so the tensor-level origin remains **UNRESOLVED**.
