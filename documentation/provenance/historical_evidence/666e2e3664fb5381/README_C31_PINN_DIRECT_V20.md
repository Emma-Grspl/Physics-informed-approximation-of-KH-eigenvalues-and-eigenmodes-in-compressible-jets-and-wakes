# C31 V20 PINN direct – 4000 certified V19 TEST samples

- **Inputs**: `results/analysis/C31_V19_FINAL_TEST_AB_2000_V1/TEST_A_2000.csv`, `TEST_B_2000.csv` and reference modes.
- **Models**: immutable A42 (`seed=12345`, N42) and B34 (`seed=34567`, N34) with approved B `ci=max(0, ci_raw)` projection (modes unchanged).
- **Jobs**: CPU `cpu_p1`, float64, one Torch thread; 2-element Slurm array, each branch processes 2000 points and saves predictions independently; 50 warm repeats per point after 3 warmups; dependent offline scoring job.
- **Timing**: historical C31 V2 `predict_spectrum` vs `predict_full` (376-node forward **plus a second spectrum call**), including Python input/tensor creation. No checkpoint load/training/shooting/reference scoring inside the clock. Timing is warm CPU and **not cold-start**. p50/p95 for each point, in milliseconds.
- **Output**: `results/analysis/C31_V20_PINN_DIRECT_2000_AB_V1/A`, `/B`, `/scores/POINTWISE_PINN_DIRECT_A_2000.csv` and B, `scores/SUMMARY_V20.json`.
- **Metrics per point**: signed and absolute cr/ci errors; relative cr/ci and complex-eigenvalue errors; omega_i=alpha*ci error; raw vs projected B growth; modal phase-only L2, complex-scale/shape L2, normalized overlap; 50-repeat per-point spectrum/full p50/p95.
- **Reference isolation**: reference `cr_ref`, `ci_ref`, modal reference arrays are consumed only by the scoring stage after both timed jobs succeed. The timed script reads TEST coordinates (file also carries reference columns but never accesses them during prediction).
- **Caveat**: near-zero `ci_ref` can yield very large componentwise relative errors; use absolute ci errors and complex-eigenvalue relative error as complementary measures. Modal metrics compare pressure profiles on the positive half-grid, 376 nodes; zero or nonfinite model modes are labeled invalid.
- **Scientific integrity**: model checkpoints, scripts, original TRAIN and TEST, V9/V16/V18/V19 data untouched. Run source/checkpoint SHA recorded. No PINN-seeded or classical shooting in this campaign. It is **direct PINN inference only**.
- **Restart**: if any array task fails, do not resubmit the same campaign blindly: outputs are immutable, and there may be partial temp folders. Inspect logs and create a versioned recovery strategy instead.
