# C31 V28 A42 — two controlled ablations, NO baseline modification

**Only new versioned paths are written.** Existing A42 frozen seeds 12345, 23456, 34567 (V20/V25), reference TEST V19, all original scripts/configs/anchors, and V27 B34 are read-only. The **three original A42 final checkpoints are not used to initialize these trainings**.

## Design

- Independent cold-start parent for each seed **23456** and **34567**: new C28-S (30 anchors, 10,000 steps, relative weight 0.20), then new C30-F0 (2,000 steps, mode head only). Each seed derives from its *own* fresh C28-S.
- Each new C30-F0 checkpoint is used as a **shared, read-only parent** for two **paired** C30J42 runs (2,000 steps, all 189,924 parameters). Thus V28.1 and V28.2 have identical initial weights at the joint stage for the same seed; seeds are independent of each other. Reusing this **new** shared parent is deliberate for controlled ablation, and is unrelated to the frozen V25 baseline parents.
- **V28.1 — V28_1_COLL:** at each C30J42 step, draw 256 collocation triples from the original C11 support (192 y in 0–4; 64 in 4–15), plus 256 *new, unsupervised* collocation triples from uniform M in [0,0.65], alpha in [0.02,0.08], y in [8,15]. The 512 point batch is jointly permuted to keep M/alpha/y paired. They enter both PDE and Robin collocation terms, because the same M/alpha are evaluated at the boundary; **no new spectral/modal anchors or V19 truth are used in training**.
- **V28.2 — V28_2_ROBIN:** exactly the historical C30J42 collocation distribution and loss weights except replacing `L_robin` by `mean(|R|^2) + 0.01*mean(|R|^2 / max(|p(15)|^2*(|kappa|^2 + 0.05^2), 0.001))`, where `R=p_y+kappa p`, `kappa=alpha*sqrt(1-M^2 c^2)` with nonnegative real sqrt. The normalized denominator is detached for gradient stability. Retains original absolute Robin term; `0.01`, `0.05` and `0.001` are *a priori heuristic experimental hyperparameters*, not derived from V19.
- Original PDE, eigenvalue losses, 42-anchor modal loss, fixed 42 anchor data and learning-rate schedule unchanged. All four full J42 trainings use 2,000 steps, with at most two GPU jobs running concurrently; array indices interleave V28.1 and V28.2 at each seed.
- Each variant receives a 2-step fresh **SMOKE** run (separate smoke output) before production, checking finite loss and all three gradient groups. All four production runs start anew from F0, **not** the smoke checkpoint. Training checkpoints are SHA256 tracked; Slurm waits for successful predecessor stages.
- CPU evaluation uses the unchanged original V20 `run_branch`, `score_branch`, and `summary_one` **for A only**, 2,000 V19 points, 50 repetitions, 3 warmups. V19 was already used to identify low-alpha weaknesses: **new V28 results on V19 are diagnostic, not blind validation**. A new disjoint TEST must be fixed for final paper claims.

## Outputs

New independent parents: `results/learning/global_pinn/C31_V28_A42_PARENTS_V1/{C28S_relative_v1_train,C30F0_modehead_v1_train}/...`

C30J42 variants: `results/learning/global_pinn/C31_V28_A42_ABLATIONS_V1/{V28_1_COLL,V28_2_ROBIN}/A_N042_seed{23456,34567}_steps2000_joint/`

Eval and reports: `results/analysis/C31_V28_A42_ABLATIONS_EVAL_V1/{V28_1_COLL,V28_2_ROBIN}/A_seed{23456,34567}/{A,scores}` plus `REPORT_PAIRED_V28.json`, `REPORT_METRICS_V28.csv`, `POINTWISE_PAIR_V28.csv`.

## Instructions

From the root `$WORK/Part_III`, after installing all kit files:

```bash
python -B code/scripts/analysis/c31_v28_policy.py --audit
bash submit_c31_v28.sh
bash status_c31_v28.sh
```

No `#SBATCH --mem` used. GPU: `gpu_p13` with reservation `fdb@v100`, V100-32G. CPU evaluation: `cpu_p1`, reservation `fdb@cpu`. Change reservation only after confirming actual SLURM allocation; do not alter historical training scripts.

**Important interpretation:** V28.1 and V28.2 share a freshly trained same-seed parent, so their paired difference isolates the last-stage intervention. Comparisons with V25 may additionally reflect retraining the parent on different hardware; a dedicated V28 control starting from the same new parent would be required to isolate that factor if needed.
