# C31 V30 — A42 selected seed12345 frozen + 3 repeats

## Scientific objective
Demonstrate joint learning of non-self-adjoint eigenvalues and eigenmodes with the selected A42 checkpoint, **not** guaranteed seed robustness. Baseline A42 seed12345 accepted; sensitivity seeds23456 and34567 remain documented, untouched. V28.1/V28.2 remain negative diagnostic ablations, untouched.

## Protocol
Each rep01/02/03 performs from scratch, with seed12345:
1. C28-S: 30 original anchors, 10k steps, relative weight 0.20.
2. C30-F0: 30 anchors, 2k steps, freezes all except mode head.
3. C30J42: 42 paired modal+spectral anchors, 2k steps, all three groups trainable. Original physics collocation and Robin loss, no V28.1 or V28.2 modification.
4. V20 CPU evaluation: V19 TEST A 2,000 points, 50 repeated timings per point, original scoring.
5. Tensor-level comparison against frozen seed12345 and all replicate pairs. Checkpoint file SHA may differ due to recorded parent paths; tensor equality is the correct numerical test. Exact latency equality is not expected.

No baseline checkpoint is loaded for training. Reps have completely separated parent paths. Relative runtimes and numeric determinism can depend on hardware and CUDA kernels; Slurm requests V100 32GB, module pytorch-gpu/py3/2.1.1.

## Workflow
`python -B code/scripts/analysis/c31_v30_policy.py --audit`
`python -B code/scripts/analysis/c31_v30_policy.py --freeze`
`bash submit_c31_v30.sh`
`bash status_c31_v30.sh`

The launcher refuses duplicate submission via `SUBMISSION_V30.txt`. Freeze manifests are integrity snapshots, not backups. `--freeze` is idempotent; it does not modify originals. Note: V19 repeated scoring is a verification of a previously selected model, **not an independent test after model selection**.

**Jean-Zay**: GPU jobs account `fdb@v100`, partition `gpu_p13`, `--constraint=v100-32g`, `--gres=gpu:1`, no `--mem`; CPU jobs `fdb@cpu`, partition `cpu_p1`. These mirror the successfully run V28 campaign.
